from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import json
import numpy as np
import pandas as pd

from merlion.utils import TimeSeries

class UTSLoader:

    def __init__(
        self,
        root: Union[str, Path],
        uts_subdir: str = "UTS",
        value_col: str = "value",
        label_col: str = "label",
        default_freq: str = "S",
        timestamp_unit: Optional[str] = None,
    ):
        self.root = Path(root).expanduser().resolve()
        self.uts_dir = self.root / uts_subdir

        self.value_col = value_col
        self.label_col = label_col
        self.default_freq = default_freq
        self.timestamp_unit = timestamp_unit

        if not self.uts_dir.exists():
            raise FileNotFoundError(f"UTS directory not found: {self.uts_dir}")

    def list_datasets(self):
        return sorted(p.name for p in self.uts_dir.iterdir() if p.is_dir())

    def list_series(self, dataset: str):
        d = self.uts_dir / dataset
        if not d.exists():
            raise FileNotFoundError(f"Dataset not found: {d}")
        return sorted(p.name for p in d.iterdir() if p.is_dir())

    def load(
        self,
        dataset: str,
        series: str,
        *,
        resample_freq: Optional[str] = None,
        interpolate: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        sdir = self._series_dir(dataset, series)

        y_train = self._load_1d(sdir / "train.npy")
        y_test = self._load_1d(sdir / "test.npy")

        ts_train = self._load_optional_1d(sdir / "train_timestamp.npy")
        ts_test = self._load_optional_1d(sdir / "test_timestamp.npy")

        idx_train = self._make_index(len(y_train), ts_train)
        idx_test = self._make_index(len(y_test), ts_test)

        train_df = pd.DataFrame({self.value_col: y_train}, index=idx_train)
        test_df = pd.DataFrame({self.value_col: y_test}, index=idx_test)

        train_lbl = self._load_optional_1d(sdir / "train_label.npy")
        test_lbl = self._load_optional_1d(sdir / "test_label.npy")

        train_lbl_df = (
            pd.DataFrame({self.label_col: train_lbl.astype(int)}, index=idx_train)
            if train_lbl is not None
            else None
        )
        test_lbl_df = (
            pd.DataFrame({self.label_col: test_lbl.astype(int)}, index=idx_test)
            if test_lbl is not None
            else None
        )

        if resample_freq is not None:
            train_df = self._resample(train_df, resample_freq, interpolate)
            test_df = self._resample(test_df, resample_freq, interpolate)

            if train_lbl_df is not None:
                train_lbl_df = train_lbl_df.reindex(train_df.index, fill_value=0)
            if test_lbl_df is not None:
                test_lbl_df = test_lbl_df.reindex(test_df.index, fill_value=0)

        meta = self._load_optional_json(sdir / "info.json")

        return {
            "train": train_df,
            "test": test_df,
            "train_label": train_lbl_df,
            "test_label": test_lbl_df,
            "meta": meta,
        }
    

    def _series_dir(self, dataset: str, series: str) -> Path:
        p = self.uts_dir / dataset / series
        if not p.exists():
            raise FileNotFoundError(f"Series not found: {p}")
        return p

    @staticmethod
    def _load_1d(path: Path) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(path)
        arr = np.asarray(np.load(path)).squeeze()
        if arr.ndim != 1:
            raise ValueError(f"{path} must be 1-D, got shape {arr.shape}")
        return arr.astype(float)

    @staticmethod
    def _load_optional_1d(path: Path) -> Optional[np.ndarray]:
        return np.asarray(np.load(path)).squeeze() if path.exists() else None

    def _make_index(self, n: int, timestamps: Optional[np.ndarray]) -> pd.DatetimeIndex:
        if timestamps is None:
            start = pd.Timestamp("1970-01-01")
            return pd.date_range(start=start, periods=n, freq=self.default_freq)

        ts = np.asarray(timestamps)

        if np.issubdtype(ts.dtype, np.datetime64):
            idx = pd.to_datetime(ts)
        elif ts.dtype.kind in {"U", "S", "O"}:
            idx = pd.to_datetime(ts)
        else:
            unit = self.timestamp_unit or self._infer_epoch_unit(ts)
            idx = pd.to_datetime(ts.astype(np.int64), unit=unit)

        return pd.DatetimeIndex(idx)

    @staticmethod
    def _infer_epoch_unit(ts: np.ndarray) -> str:
        m = float(np.nanmedian(np.abs(ts)))
        if m >= 1e17:
            return "ns"
        if m >= 1e14:
            return "us"
        if m >= 1e11:
            return "ms"
        return "s"

    @staticmethod
    def _resample(df: pd.DataFrame, freq: str, interpolate: bool) -> pd.DataFrame:
        out = df.resample(freq).mean()
        if interpolate:
            out = out.interpolate("time", limit_direction="both")
        return out

    @staticmethod
    def _load_optional_json(path: Path) -> Optional[dict]:
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def ts_from_pd(df: Optional[pd.DataFrame]) -> Optional[TimeSeries]:
    return None if df is None or df.empty else TimeSeries.from_pd(df)


def single_col(df: pd.DataFrame) -> pd.DataFrame:
    return df if df.shape[1] == 1 else df.iloc[:, [0]]