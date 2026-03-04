from adtk.detector import QuantileAD
from adtk.data import validate_series
from merlion.utils import TimeSeries
import pandas as pd
import numpy as np

def detect_outliers(test_scores: TimeSeries, q: float = 0.99):
    scores = validate_series(test_scores.to_pd().iloc[:, 0])
    m = ~scores.isna()

    threshold = float(scores[m].quantile(q)) if m.any() else np.nan

    y = np.zeros(len(scores), dtype=int)
    if m.any():
        d = QuantileAD(high=q)
        d.fit(scores[m])
        y[m] = d.detect(scores[m]).fillna(0).astype(int).values

    return TimeSeries.from_pd(pd.Series(y, scores.index, name="anomaly")), threshold

def detect_outliers_from_scores(scores: pd.Series, q=0.99):
    scores = validate_series(scores)
    m = ~scores.isna()
    th = float(scores[m].quantile(q)) if m.any() else np.nan

    y = np.zeros(len(scores), dtype=int)
    if m.any():
        d = QuantileAD(high=q).fit(scores[m])
        y[m] = d.detect(scores[m]).fillna(0).astype(int).values

    return pd.Series(y, index=scores.index, name="predict"), th


def detect_outliers_iqr(test_scores: TimeSeries, k: float = 1.5):
    scores = validate_series(test_scores.to_pd().iloc[:, 0])
    m = ~scores.isna()

    # Default bounds
    lower_bound = np.nan
    upper_bound = np.nan

    y = np.zeros(len(scores), dtype=int)

    if m.any():
        q1 = scores[m].quantile(0.25)
        q3 = scores[m].quantile(0.75)
        iqr = q3 - q1

        upper_bound = float(q3 + k * iqr)

        y[m] = (scores[m] > upper_bound).astype(int)

    return (
        TimeSeries.from_pd(pd.Series(y, scores.index, name="anomaly")),
        upper_bound,
    )


def detect_outliers_by_threshold(test_scores: TimeSeries, t: float):
    scores = validate_series(test_scores.to_pd().iloc[:, 0])
    m = ~scores.isna()

    y = np.zeros(len(scores), dtype=int)
    if m.any():
        y[m] = (scores[m] > t).astype(int).values

    return TimeSeries.from_pd(
        pd.Series(y, scores.index, name="anomaly")
    )