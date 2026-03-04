from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

from tqdm import tqdm

from merlion.models.anomaly.base import DetectorBase, DetectorConfig
from merlion.evaluate.anomaly import TSADMetric

import logging



class LSTMADConfig(DetectorConfig):
    preprocess: str = "min-max"  
    diff_order: int = 0         

    window_size: int = 100
    pred_len: int = 3
    input_size: int = 1          # univariate -> 1
    hidden_dim: int = 20
    num_layer: int = 2
    batch_size: int = 128
    epochs: int = 100
    lr: float = 8e-4
    
    valid_frac: float = 0.1
    patience: int = 3
    step_size: int = 5
    gamma: float = 0.75
    use_cuda: bool = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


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


class _LSTMSeq2Seq(nn.Module):
    def __init__(self, window_size: int, input_size: int, hidden_dim: int, pred_len: int, num_layers: int, device):
        super().__init__()
        self.pred_len = int(pred_len)
        self.input_size = int(input_size)
        self.device = device

        self.lstm_encoder = nn.LSTM(
            input_size=self.input_size, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True
        )
        self.lstm_decoder = nn.LSTM(
            input_size=self.input_size, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True
        )
        self.act = nn.GELU()
        self.fc = nn.Linear(hidden_dim, self.input_size)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # src: (B, W) -> (B, W, 1)
        src = torch.unsqueeze(src, -1)
        _, decoder_hidden = self.lstm_encoder(src)

        bsz = src.shape[0]
        decoder_input = torch.zeros(bsz, 1, self.input_size, device=self.device)  # (B,1,1)
        outputs = torch.zeros(bsz, self.pred_len, self.input_size, device=self.device)  # (B,T,1)

        for t in range(self.pred_len):
            decoder_output, decoder_hidden = self.lstm_decoder(decoder_input, decoder_hidden)  # (B,1,H)
            decoder_output = self.act(decoder_output)
            decoder_input = self.fc(decoder_output)  # (B,1,1)
            outputs[:, t, :] = decoder_input.squeeze(-2)  # (B,1)

        return outputs.squeeze(-1)  # (B, T)


class _WindowForecastDataset(Dataset):
    def __init__(self, x: np.ndarray, window_size: int, pred_len: int):
        self.x = x.astype(np.float32, copy=False)
        self.W = int(window_size)
        self.T = int(pred_len)
        self.n = max(0, len(self.x) - self.W - self.T + 1)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        w = self.x[i : i + self.W]
        y = self.x[i + self.W : i + self.W + self.T]
        return torch.from_numpy(w), torch.from_numpy(y)


# Merlion detector

class LSTMADDetector(DetectorBase):
    config_class = LSTMADConfig
    _default_post_rule_train_config = dict(metric=TSADMetric.F1)

    @property
    def require_even_sampling(self) -> bool:
        return False

    @property
    def require_univariate(self) -> bool:
        return True

    def __init__(self, config: LSTMADConfig):
        super().__init__(config)

        self.device = (
            torch.device("cuda")
            if self.config.use_cuda and torch.cuda.is_available()
            else torch.device("cpu")
        )

        # model
        self.model = _LSTMSeq2Seq(
            window_size=self.config.window_size,
            input_size=self.config.input_size,
            hidden_dim=self.config.hidden_dim,
            pred_len=self.config.pred_len,
            num_layers=self.config.num_layer,
            device=self.device,
        ).to(self.device)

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
            raise ValueError("LSTMADDetector expects a DatetimeIndex.")
        if df.shape[1] != 1:
            raise ValueError("LSTMADDetector expects a single column (univariate).")
        col = df.columns[0]
        return df[col].astype(float).copy()

    @staticmethod
    def _diff(x: np.ndarray, order: int) -> np.ndarray:
        order = int(order)
        if order <= 0:
            return x
        for _ in range(order):
            x = np.diff(x, n=1)
        return x

    @staticmethod
    def _minmax_fit(x: np.ndarray) -> Tuple[float, float]:
        mn = float(np.nanmin(x))
        mx = float(np.nanmax(x))
        return mn, mx

    @staticmethod
    def _minmax_apply(x: np.ndarray, mn: float, mx: float) -> np.ndarray:
        denom = (mx - mn) if (mx - mn) != 0 else 1.0
        return (x - mn) / denom

    def _fit_preprocess(self, y: pd.Series) -> Tuple[pd.Index, np.ndarray]:
        idx = y.index
        x = y.to_numpy(dtype=float)

        x = self._diff(x, self.config.diff_order)
        idx = idx[int(self.config.diff_order) :] if self.config.diff_order > 0 else idx

        if self.config.preprocess != "min-max":
            raise ValueError(f"Unsupported preprocess='{self.config.preprocess}' (only 'min-max').")

        self._mm_min, self._mm_max = self._minmax_fit(x)
        x = self._minmax_apply(x, self._mm_min, self._mm_max)
        return idx, x

    def _apply_preprocess(self, y: pd.Series) -> Tuple[pd.Index, np.ndarray]:
        if self._mm_min is None or self._mm_max is None:
            raise RuntimeError("Preprocess not fitted. Train the model first.")

        idx = y.index
        x = y.to_numpy(dtype=float)

        x = self._diff(x, self.config.diff_order)
        idx = idx[int(self.config.diff_order) :] if self.config.diff_order > 0 else idx

        x = self._minmax_apply(x, self._mm_min, self._mm_max)
        return idx, x
    
    def _fit_lstm(self, x: np.ndarray) -> None:
        ds = _WindowForecastDataset(x, self.config.window_size, self.config.pred_len)
        if len(ds) == 0:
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

        for _epoch in tqdm(range(int(self.config.epochs)), desc="[LSTMAD] Processing epochs"):
            self.model.train(True)
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                pred = self.model(xb)          # (B, T)
                loss = self.loss_fn(pred, yb)  # yb: (B, T)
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

    @staticmethod
    def _aggregate_diagonal(mse_mat: np.ndarray, pred_len: int) -> np.ndarray:
        L, T = mse_mat.shape
        if T != pred_len:
            pred_len = T

        out_len = L - pred_len
        if out_len <= 0:
            return np.zeros((L,), dtype=float)

        new_scores = np.zeros((out_len, pred_len), dtype=float)
        for i in range(pred_len):
            new_scores[:, i] = mse_mat[pred_len - i : L - i, i]

        s = np.mean(new_scores, axis=1)  # (out_len,)
        s = np.pad(s, (0, pred_len - 1), mode="constant", constant_values=0.0)  # (out_len + pred_len - 1,) == (L-1,)
        return s

    def _score_series(self, idx: pd.Index, x: np.ndarray) -> pd.Series:

        W = int(self.config.window_size)
        T = int(self.config.pred_len)

        n = len(x)
        scores = np.full(n, np.nan, dtype=float)
        ds = _WindowForecastDataset(x, W, T)
        if len(ds) == 0:
            return pd.Series(scores, index=idx)

        loader = DataLoader(ds, batch_size=self.config.batch_size, shuffle=False)

        self.model.eval()
        all_mse = []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)             
                pred = self.model(xb)               
                mse = (pred - yb).pow(2)             
                all_mse.append(mse.detach().cpu().numpy())

        mse_mat = np.concatenate(all_mse, axis=0)    
        diag_score = self._aggregate_diagonal(mse_mat, T) 

        start = W + T - 1
        end = start + len(diag_score)
        end = min(end, n)
        diag_score = diag_score[: max(0, end - start)]

        scores[start:end] = diag_score

        # normalize to [0, 1] 
        finite = np.isfinite(scores)
        if np.any(finite):
            smin = float(np.nanmin(scores[finite]))
            smax = float(np.nanmax(scores[finite]))
            if smax > smin:
                scores[finite] = (scores[finite] - smin) / (smax - smin)
            else:
                scores[finite] = 0.0

        return pd.Series(scores, index=idx)

    def _train(self, train_data: pd.DataFrame, train_config=None) -> pd.DataFrame:
        y = self._coerce_series(train_data)
        self._col = train_data.columns[0]

        idx, x = self._fit_preprocess(y)
        self._fit_lstm(x)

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

