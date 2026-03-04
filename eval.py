import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve, auc
from tqdm import tqdm

from label import detect_outliers_by_threshold
from merlion.utils import TimeSeries
from pandas.tseries.frequencies import to_offset

from merlion.evaluate.anomaly import TSADMetric

from dataloader import UTSLoader
from functools import reduce


naive_models = ["AR", "IsolationForest", "LSTMAD", "VAE"]
zeroshot_loo_models = ["TSPulse", "ChronosResidual"]

def get_range_proba(predict, label, delay=7):
    label = np.asarray(label) 
    splits = np.where(label[1:] != label[:-1])[0] + 1
    is_anomaly = label[0] == 1
    new_predict = np.array(predict)

    for sp in splits:
        if is_anomaly:
            if 1 in predict[pos:min(pos + delay + 1, sp)]:
                new_predict[pos: sp] = 1
            else:
                new_predict[pos: sp] = 0
        is_anomaly = not is_anomaly
        pos = sp
    sp = len(label)

    if is_anomaly:  # anomaly in the end
        if 1 in predict[pos: min(pos + delay + 1, sp)]:
            new_predict[pos: sp] = 1
        else:
            new_predict[pos: sp] = 0

    return new_predict

def to_ns(ts):
    t = pd.to_datetime(ts, errors="coerce")
    if t.notna().mean() >= 0.8: return t.view("int64").to_numpy()
    x = pd.to_numeric(ts, errors="coerce")
    if x.isna().any(): raise ValueError("bad timestamp")
    a = x.astype("int64").to_numpy()
    m = int(np.median(np.abs(a))) if a.size else 0
    if m < 10_000_000_000: a *= 1_000_000_000
    elif m < 10_000_000_000_000: a *= 1_000_000
    elif m < 10_000_000_000_000_000: a *= 1_000
    return a

def get_delay(d_col):
    freq = pd.infer_freq(d_col)
    if freq == None:
        s = pd.to_datetime(d_col).sort_values()
        d = s.diff().dropna()
        d = d[d > pd.Timedelta(0)]
        approx = d.mode().iloc[0] if not d.mode().empty else d.median()
        freq = to_offset(approx).freqstr
    
    if "min" in freq:
        return freq, 7
    if freq == "H" or freq == "h":
        return freq, 3
    # D or other
    return freq, 1

def eval(df_labels, df_scores):

    assert len(df_labels) == len(df_scores), "mismatch between labels and scores size"

    df = (
        df_labels.rename(columns={"label": "label"})
          .merge(df_scores.rename(columns={"anom_score": "anom_score"}),
                 on="timestamp", how="inner")
          .sort_values("timestamp")
    )

    precision, recall, thresholds = precision_recall_curve(df['label'], df['anom_score'])
    auprc = auc(recall, precision)

    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
    best_idx = np.argmax(f1)

    best_threshold = thresholds[best_idx]

    scores_ts = TimeSeries.from_pd(
        pd.DataFrame(df['anom_score'].values, index=df_scores["timestamp"], columns=["score"])
    )

    pred_ts = detect_outliers_by_threshold(scores_ts, t=best_threshold)
    y_pred_raw = pred_ts.to_pd()

    mttd = str(TSADMetric.MeanTimeToDetect.value(
        ground_truth = TimeSeries.from_pd(
            pd.DataFrame(df['label'].values, index=df_scores["timestamp"], columns=["score"])
        ), 
        predict = TimeSeries.from_pd(
            pd.DataFrame(y_pred_raw['anomaly'].values, index=df_scores["timestamp"], columns=["score"])
        )
    ))

    res_dict = {
        "best_threshold": best_threshold,
        "best_F1": f1[best_idx],
        "precision_at_best": precision[best_idx],
        "recall_at_best": recall[best_idx],
        'auprc': auprc,
        'mttd': mttd
    }

    freq, delay = get_delay(df_scores["timestamp"])
    y_pred_adj = get_range_proba(y_pred_raw['anomaly'].values, df['label'].values, delay)

    res_dict.update({
        'freq': freq,
        'delay': int(delay),
        'adj_f1': float(f1_score(df['label'], y_pred_adj, zero_division=0)),
        'adj_precision': float(precision_score(df['label'], y_pred_adj, zero_division=0)),
        'adj_recall': float(recall_score(df['label'], y_pred_adj, zero_division=0)),
    })

    return res_dict

def align_per_model(y_true, y_scores):

    joined_timestamps = pd.Index(
        y_true["timestamp"]
    ).intersection(y_scores["timestamp"])

    y_true_j = y_true[y_true["timestamp"].isin(joined_timestamps)]
    y_scores_j = y_scores[y_scores["timestamp"].isin(joined_timestamps)]

    nan_timestamps = y_scores_j.loc[
        y_scores_j.isna().any(axis=1),
        "timestamp"
    ]

    y_true_j = y_true_j[~y_true_j["timestamp"].isin(nan_timestamps)]
    y_scores_j = y_scores_j[~y_scores_j["timestamp"].isin(nan_timestamps)]

    return y_true_j, y_scores_j

def get_common_timestamps(dataset, series, models, data):

    timestamp_sets = []

    for model in models:

        mode = "train_per_series" if model in naive_models else "zeroshot_loo_seq"

        df_labels = data['test_label'].copy().reset_index().rename(columns={"index": "timestamp"})
        df_scores = pd.read_csv(Path("results") / "scores" / dataset / series / mode / f"{model}_test.csv", parse_dates=['timestamp'])

        _, df_scores = align_per_model(df_labels, df_scores)
        
        timestamp_sets.append(set(df_scores["timestamp"]))
    
    common_timestamps = sorted(reduce(set.intersection, timestamp_sets))

    return common_timestamps


if __name__ == '__main__':

    
    datasets = ["AIOPS", "CloudMonitoring"]

    results = []

    for dataset in datasets:
        print(dataset)

        loader = UTSLoader(root="datasets")
        series_list = loader.list_series(dataset)

        for series in tqdm(series_list):

            data = loader.load(dataset, series, resample_freq=None)

            if data['test_label'].label.sum() == 0:
                print(series, "contains all zero labels. Skipping")
                continue

            common_timestamps = get_common_timestamps(
                dataset = dataset,
                series = series, 
                models = naive_models + zeroshot_loo_models,
                data = data
            )

            df_labels = data['test_label'].copy().reset_index().rename(columns={"index": "timestamp"})
            df_labels = df_labels[df_labels["timestamp"].isin(common_timestamps)]

            if df_labels.label.sum() == 0:
                print(f"{series} contains all zero labels after NaN removal. Skipping")
                continue
            
            for model in naive_models + zeroshot_loo_models:
                mode = "train_per_series" if model in naive_models else "zeroshot_loo_seq"

                df_scores = pd.read_csv(Path("results") / "scores" / dataset / series / mode / f"{model}_test.csv", parse_dates=['timestamp'])
                df_scores = df_scores[df_scores["timestamp"].isin(common_timestamps)]

                res = eval(df_labels, df_scores)
                res.update({"dataset": dataset, "series": series, "mode": mode, "model": model})
                
                results.append(res)


    res_df = pd.DataFrame(results)
    res_df.to_csv("results/eval.csv")