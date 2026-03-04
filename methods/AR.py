from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

from tqdm import tqdm

from merlion.models.anomaly.base import DetectorBase, DetectorConfig
from merlion.utils import TimeSeries

from merlion.evaluate.anomaly import TSADMetric

import logging

class ARDetectorConfig(DetectorConfig):
    preprocess: str = "min-max" 
    diff_order: int = 1

    p: int = 16
    batch_size: int = 128
    epochs: int = 100
    lr: float = 1e-3
    
    valid_frac: float = 0.1
    patience: int = 3
    step_size: int = 5
    gamma: float = 0.75
    use_cuda: bool = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

class _ARLinear(nn.Module):
    def __init__(self, p: int) -> None:
        super().__init__()
        self.ar = nn.Linear(p, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ar(x)


class _WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, p: int):
        self.x = x.astype(np.float32, copy=False)
        self.p = int(p)
        self.n = max(0, len(self.x) - self.p)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        w = self.x[i : i + self.p]
        y = self.x[i + self.p]
        return torch.from_numpy(w), torch.tensor([y], dtype=torch.float32)


class _EarlyStopper:
    def __init__(self, patience: int):
        self.patience = int(patience)
        self.best = float("inf")
        self.bad = 0
        self.best_state = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best - 1e-12:
            self.best = val_loss
            self.bad = 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.bad += 1
        return self.bad >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


class ARDetector(DetectorBase):

    config_class = ARDetectorConfig
    _default_post_rule_train_config = dict(metric=TSADMetric.F1)

    @property
    def require_even_sampling(self) -> bool:
        return False

    @property
    def require_univariate(self) -> bool:
        return True

    def __init__(self, config: ARDetectorConfig):
        super().__init__(config)

        self.device = (
            torch.device("cuda")
            if self.config.use_cuda and torch.cuda.is_available()
            else torch.device("cpu")
        )

        self.model = _ARLinear(self.config.p).to(self.device)
        self.loss_fn = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=float(self.config.lr))
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=int(self.config.step_size), gamma=float(self.config.gamma)
        )

        self._col: Optional[str] = None
        self._mm_min: Optional[float] = None
        self._mm_max: Optional[float] = None

    def _coerce_series(self, df: pd.DataFrame) -> pd.Series:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("ARDetector expects a DatetimeIndex.")
        if df.shape[1] != 1:
            raise ValueError("ARDetector expects a single column (univariate).")

        col = df.columns[0]
        s = df[col].astype(float).copy()
        return s

    @staticmethod
    def _diff(x: np.ndarray, order: int) -> np.ndarray:
        order = int(order)
        if order <= 0:
            return x
        for _ in range(order):
            x = np.diff(x, n=1)
        return x

    @staticmethod
    def _minmax_fit(x: np.ndarray) -> tuple[float, float]:
        mn = float(np.nanmin(x))
        mx = float(np.nanmax(x))
        return mn, mx

    @staticmethod
    def _minmax_apply(x: np.ndarray, mn: float, mx: float) -> np.ndarray:
        denom = (mx - mn) if (mx - mn) != 0 else 1.0
        return (x - mn) / denom

    def _fit_preprocess(self, y: pd.Series) -> tuple[pd.Index, np.ndarray]:
        idx = y.index
        x = y.to_numpy(dtype=float)

        x = self._diff(x, self.config.diff_order)
        idx = idx[int(self.config.diff_order) :] if self.config.diff_order > 0 else idx

        if self.config.preprocess != "min-max":
            raise ValueError(f"Unsupported preprocess='{self.config.preprocess}' (only 'min-max').")

        self._mm_min, self._mm_max = self._minmax_fit(x)
        x = self._minmax_apply(x, self._mm_min, self._mm_max)
        return idx, x

    def _apply_preprocess(self, y: pd.Series) -> tuple[pd.Index, np.ndarray]:
        if self._mm_min is None or self._mm_max is None:
            raise RuntimeError("Preprocess not fitted. Train the model first.")

        idx = y.index
        x = y.to_numpy(dtype=float)

        x = self._diff(x, self.config.diff_order)
        idx = idx[int(self.config.diff_order) :] if self.config.diff_order > 0 else idx

        x = self._minmax_apply(x, self._mm_min, self._mm_max)
        return idx, x

    def _fit_ar(self, x: np.ndarray) -> None:
        ds = _WindowDataset(x, self.config.p)
        if len(ds) == 0:
            # too short to train
            return

        n = len(ds)
        n_valid = max(1, int(n * float(self.config.valid_frac)))
        n_train = max(1, n - n_valid)

        train_subset, valid_subset = torch.utils.data.random_split(
            ds, [n_train, n_valid], generator=torch.Generator().manual_seed(0)
        )
        train_loader = DataLoader(train_subset, batch_size=self.config.batch_size, shuffle=True)
        valid_loader = DataLoader(valid_subset, batch_size=self.config.batch_size, shuffle=False)

        stopper = _EarlyStopper(self.config.patience)

        for _epoch in tqdm(range(int(self.config.epochs)), desc="[AR] Processing epochs"):
            self.model.train(True)
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                pred = self.model(xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optimizer.step()

            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in valid_loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    pred = self.model(xb)
                    val_losses.append(float(self.loss_fn(pred, yb).item()))

            self.scheduler.step()
            val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
            if stopper.step(val_loss, self.model):
                logging.info("(early) stopping training")
                break

        stopper.restore(self.model)

    def _score_series(self, idx: pd.Index, x: np.ndarray) -> pd.Series:
        """
        Returns scores aligned to idx (first p points are NaN).
        Scores are normalized to [0, 1] like ChronosResidual.
        """
        p = int(self.config.p)
        n = len(x)
        scores = np.full(n, np.nan, dtype=float)
        if n <= p:
            return pd.Series(scores, index=idx)

        ds = _WindowDataset(x, p)
        loader = DataLoader(ds, batch_size=self.config.batch_size, shuffle=False)

        self.model.eval()
        raw = []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                pred = self.model(xb).squeeze(-1)      # (B,)
                tgt = yb.squeeze(-1)                   # (B,)
                mse = (pred - tgt).pow(2)              # (B,)
                raw.append(mse.detach().cpu().numpy())

        raw = np.concatenate(raw, axis=0)  # length n - p

        # normalize to [0, 1]
        r_min = float(np.min(raw))
        r_max = float(np.max(raw))
        norm = (raw - r_min) / (r_max - r_min) if r_max > r_min else np.zeros_like(raw)

        scores[p:] = norm
        return pd.Series(scores, index=idx)

    def _train(self, train_data: pd.DataFrame, train_config=None) -> pd.DataFrame:
        y = self._coerce_series(train_data)
        self._col = train_data.columns[0]

        idx, x = self._fit_preprocess(y)
        self._fit_ar(x)

        score = self._score_series(idx, x)
        return pd.DataFrame(score, index=score.index, columns=[self._col])

    def _get_anomaly_score(
        self, time_series: pd.DataFrame, time_series_prev: pd.DataFrame = None
    ) -> pd.DataFrame:
        y = self._coerce_series(time_series)
        col = time_series.columns[0]

        idx, x = self._apply_preprocess(y)
        score = self._score_series(idx, x)
        return pd.DataFrame(score, index=score.index, columns=[col])