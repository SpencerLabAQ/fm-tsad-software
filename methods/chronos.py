from typing import Literal, Optional

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from merlion.models.anomaly.base import DetectorConfig
from merlion.evaluate.anomaly import TSADMetric
from merlion.models.anomaly.base import DetectorBase
import logging


class ChronosResidualConfig(DetectorConfig):
    # Any HuggingFace Chronos/Chronos-Bolt model id works (Chronos-2 uses Chronos2Pipeline)
    pretrained_id: str = "amazon/chronos-bolt-tiny"

    # Residual scoring setup (rolling 1-step forecasts)
    context_len: int = 128
    batch_size: int = 128
    score: Literal["abs", "sq"] = "abs"

    # Optional: enforce fixed frequency if timestamps are uneven
    freq: Optional[str] = None  # e.g. "H", "D", "15min"

    # Chronos inference controls
    prediction_length: int = 1          # keep 1 for residual-based anomaly score
    quantile_levels: tuple[float, ...] = (0.5,)  # 0.5 is enough for point residuals
    num_samples: int = 20               # used by original Chronos (sample-based); ignored by Bolt/2

    # Device placement passed to HF accelerate-style loading (common choices: "cpu", "cuda", "auto")
    device_map: str = "cpu"

    def __init__(self, **kwargs):
        """
        Provide model-specific config parameters here, with kwargs to capture any
        general-purpose arguments used by the base class. For DetectorConfig,
        these are transform and post_rule.

        We include the initializer here for clarity. In this case, it may be
        excluded, as it only calls the superclass initializer.
        """
        super().__init__(**kwargs)


class ChronosResidual(DetectorBase):
    config_class = ChronosResidualConfig
    _default_post_rule_train_config = dict(metric=TSADMetric.F1)

    @property
    def require_even_sampling(self) -> bool:
        return False

    @property
    def require_univariate(self) -> bool:
        return True

    def __init__(self, config: ChronosResidualConfig):
        super().__init__(config)
        self._pipeline = None
        self._col = None

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return

        # Chronos-Bolt (chronos-forecasting==2.2.2)
        from chronos import ChronosBoltPipeline

        self._pipeline = ChronosBoltPipeline.from_pretrained(
            self.config.pretrained_id,  # e.g. "amazon/chronos-bolt-tiny" or local dir "models/chronos-bolt-tiny"
            device_map=self.config.device_map,
        )

    def _coerce_series(self, df: pd.DataFrame) -> pd.Series:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("ChronosResidual expects a DatetimeIndex.")
        if df.shape[1] != 1:
            raise ValueError("ChronosResidual expects a single column (univariate).")

        col = df.columns[0]
        s = df[col].astype(float).copy()

        # Optional: enforce regular sampling
        if self.config.freq is not None:
            full_idx = pd.date_range(s.index.min(), s.index.max(), freq=self.config.freq)
            s = s.reindex(full_idx)
            s = s.interpolate(limit_direction="both")

        return s

    @staticmethod
    def _rolling_windows(x: np.ndarray, window: int) -> np.ndarray:
        # shape -> (n-window+1, window)
        if window <= 0 or window > len(x):
            raise ValueError(f"Invalid context_len={window} for series length {len(x)}")
        return np.lib.stride_tricks.sliding_window_view(x, window_shape=window)

    def _predict_one_step(self, contexts_np: np.ndarray) -> np.ndarray:
        """
        contexts_np: (B, context_len) float
        returns: (B,) point forecast for next step
        """
        self._ensure_pipeline()

        pred_len = int(self.config.prediction_length)
        if pred_len != 1:
            raise ValueError("ChronosResidual is implemented for prediction_length=1 (one-step residuals).")

        # Chronos-Bolt expects `inputs` (not `context`)
        inputs = torch.as_tensor(contexts_np.copy(), dtype=torch.float32)

        # Quantile levels; recommend keeping within [0.1, 0.9] for Bolt
        q_levels = list(self.config.quantile_levels) if self.config.quantile_levels else [0.5]

        # Bolt: predict_quantiles(inputs=..., prediction_length=..., quantile_levels=...) -> (quantiles, mean)
        # `mean` is the median prediction (use it as point forecast).
        _, mean = self._pipeline.predict_quantiles(
            inputs=inputs,
            prediction_length=pred_len,
            quantile_levels=q_levels,
        )

        # mean shape: (B, pred_len)
        return mean[:, 0].detach().cpu().numpy()

    def _score_series(self, y: pd.Series) -> pd.Series:
        """
        Returns a score series aligned to y.index (first context_len points are NaN).
        """
        ctx = int(self.config.context_len)
        bs = int(self.config.batch_size)

        values = y.to_numpy(dtype=float)
        n = len(values)

        scores = np.full(n, np.nan, dtype=float)
        if n <= ctx:
            return pd.Series(scores, index=y.index)

        # contexts[k] predicts target at index (ctx + k)
        contexts = self._rolling_windows(values, ctx)[:-1]  # drop last window (no next-point label)
        targets = values[ctx:]                              # one-step-ahead targets

        preds = np.empty_like(targets, dtype=float)
        for start in tqdm(range(0, len(contexts), bs), desc="[Chronos] Processing batches"):
            end = min(start + bs, len(contexts))
            batch_ctx = np.asarray(contexts[start:end], dtype=float)  # (B, ctx)
            preds[start:end] = self._predict_one_step(batch_ctx)

        resid = targets - preds
        if self.config.score == "abs":
            raw = np.abs(resid)
        else:
            raw = resid * resid

        

        # -----------------------------
        # Normalize to [0, 1]
        # -----------------------------
        r_min = np.min(raw)
        r_max = np.max(raw)

        if r_max > r_min:
            norm = (raw - r_min) / (r_max - r_min)
        else:
            # constant signal → all scores 0
            norm = np.zeros_like(raw)

        scores[ctx:] = norm
        return pd.Series(scores, index=y.index)

    def _train(self, train_data: pd.DataFrame, train_config=None) -> pd.DataFrame:
        # Zero-shot: no fitting
        logging.info(f"{self.__class__.__name__} does perform zero-shot forecasting. Skipping fitting.")
        y = self._coerce_series(train_data)
        self._col = train_data.columns[0]
        # score = self._score_series(y)
        return train_data # pd.DataFrame(score, index=score.index, columns=[self._col])

    def _get_anomaly_score(
        self, time_series: pd.DataFrame, time_series_prev: pd.DataFrame = None
    ) -> pd.DataFrame:
        y = self._coerce_series(time_series)
        col = time_series.columns[0]
        score = self._score_series(y)
        return pd.DataFrame(score, index=score.index, columns=[col])
