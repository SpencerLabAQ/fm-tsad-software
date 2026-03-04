from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import pandas as pd

import logging

from merlion.models.anomaly.base import DetectorBase, DetectorConfig

def pad_time_series_to_min_length(
    df: pd.DataFrame,
    min_length: int = 513,
    timestamp_column: str = "timestamp",
    target_columns: Optional[list] = None,
):
    n = len(df)
    if n >= min_length:
        return df, 0

    if timestamp_column not in df.columns:
        raise ValueError("timestamp_column not found in DataFrame")

    if target_columns is None:
        target_columns = df.select_dtypes(include="number").columns.tolist()

    # Infer time delta
    ts = pd.to_datetime(df[timestamp_column])
    if len(ts) < 2:
        raise ValueError("Need at least 2 timestamps to infer frequency")

    delta = ts.iloc[1] - ts.iloc[0]

    pad_len = min_length - n

    # Build padded timestamps (left padding)
    start_ts = ts.iloc[0]
    padded_timestamps = [start_ts - delta * (i + 1) for i in reversed(range(pad_len))]

    # Build padded values (repeat first row)
    first_row = df.iloc[0]
    padded_rows = []

    for t in padded_timestamps:
        row = {timestamp_column: t}
        for col in target_columns:
            row[col] = first_row[col]
        padded_rows.append(row)

    padded_df = pd.DataFrame(padded_rows)
    padded_df = pd.concat([padded_df, df], ignore_index=True)

    return padded_df, pad_len


@dataclass
class TSPulseConfig(DetectorConfig):
    model_id: str = "ibm-granite/granite-timeseries-tspulse-r1"
    revision: str = "main"
    device: Optional[str] = None 
    aggregation_length: int = 64   
    aggr_function: str = "max"
    smoothing_length: int = 16      
    timestamp_column: str = "timestamp"
    target_columns: Optional[List[str]] = None 

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class TSPulseDetector(DetectorBase):
    config_class = TSPulseConfig

    def __init__(self, config: Optional[TSPulseConfig] = None):
        super().__init__(config or TSPulseConfig())
        self._pipe = None
        self._is_trained = True  # zero-shot

    @property
    def require_even_sampling(self) -> bool:
        return False

    @property
    def require_univariate(self) -> bool:
        return False

    def _train(self, train_data: pd.DataFrame, train_config=None) -> pd.DataFrame:
        logging.info(f"{self.__class__.__name__} does perform zero-shot forecasting. Skipping fitting.")
        self._is_trained = True
        return train_data

    def _init_pipe(self, target_cols: List[str]):
        if self._pipe is not None:
            return

        import torch
        from tsfm_public.models.tspulse.modeling_tspulse import TSPulseForReconstruction
        from tsfm_public.toolkit.ad_helpers import AnomalyScoreMethods
        from tsfm_public.toolkit.time_series_anomaly_detection_pipeline import (
            TimeSeriesAnomalyDetectionPipeline,
        )

        device = self.config.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        # Minimal: use frequency reconstruction + predictive (as in the demo)
        prediction_mode = [
            AnomalyScoreMethods.FREQUENCY_RECONSTRUCTION.value,
            AnomalyScoreMethods.PREDICTIVE.value,
        ]

        model = TSPulseForReconstruction.from_pretrained(
            self.config.model_id,
            revision=self.config.revision,
            num_input_channels=len(target_cols),
            mask_type="user",
        )

        self._pipe = TimeSeriesAnomalyDetectionPipeline(
            model,
            timestamp_column=self.config.timestamp_column,
            target_columns=target_cols,
            prediction_mode=prediction_mode,
            aggregation_length=self.config.aggregation_length,
            aggr_function=self.config.aggr_function,
            smoothing_length=self.config.smoothing_length,
            least_significant_scale=0.01,
            least_significant_score=0.1,
            batch_size=256
        )

        self._device = device

    def _get_anomaly_score(
        self,
        time_series: pd.DataFrame,
        time_series_prev: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        if not isinstance(time_series, pd.DataFrame):
            time_series = pd.DataFrame(time_series)

        numeric = time_series.select_dtypes(include=[np.number])
        if numeric.shape[1] == 0:
            raise ValueError("TSPulseDetector: input has no numeric columns.")

        target_cols = self.config.target_columns or list(numeric.columns)
        
        df = time_series.reset_index(drop=False)
        if self.config.timestamp_column not in df.columns:
            df = df.rename(columns={df.columns[0]: self.config.timestamp_column})

        self._init_pipe(target_cols)

        logging.info("TSPulse inference started")
        
        logging.info("len(df):" + str(len(df)))
        if len(df) < 513:
            df_padded, pad_len = pad_time_series_to_min_length(
                df,
                min_length=513,
                timestamp_column=self.config.timestamp_column,
                target_columns=target_cols,
            )
            out = self._pipe(df_padded)
            logging.info("padded len(df):" + str(len(df_padded)))
        else:
            out = self._pipe(df)

        scores = np.asarray(out["anomaly_score"]).reshape(-1)
        n = min(len(scores), len(time_series))
        return pd.DataFrame({"anom_score": scores[:n]}, index=time_series.index[:n])
