from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional, Callable

import pandas as pd

from dataloader import UTSLoader, ts_from_pd, single_col
from label import detect_outliers
from merlion.evaluate.anomaly import TSADMetric
from merlion.models.anomaly.base import DetectorBase
from merlion.transform.normalize import MeanVarNormalize
from merlion.utils import TimeSeries

from misc import ensure_dir, dump_scores, save_plot, set_seeds

from methods.VAE import VAEDetector, VAEDetectorConfig
from merlion.models.anomaly.isolation_forest import IsolationForest, IsolationForestConfig
from methods.AR import ARDetector, ARDetectorConfig
from methods.LSTMalpha import LSTMADDetector, LSTMADConfig
from methods.chronos import ChronosResidual, ChronosResidualConfig
from methods.TSPulse import TSPulseDetector, TSPulseConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

RESULTS_DIR = Path("results")
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
PLOTS_DIR = RESULTS_DIR / "plots"
SCORES_DIR = RESULTS_DIR / "scores"

def eval_metrics(test_labels: Optional[TimeSeries], scores_or_labels: TimeSeries) -> dict[str, Any]:
    if test_labels is None:
        return {}
    lbl_df = single_col(test_labels.to_pd())
    scr_df = single_col(scores_or_labels.to_pd())
    aligned = lbl_df.join(scr_df, how="inner", lsuffix="_label", rsuffix="_score").dropna()
    if aligned.empty:
        return {}
    labels_aligned = TimeSeries.from_pd(aligned.iloc[:, [0]])
    predict_aligned = TimeSeries.from_pd(aligned.iloc[:, [1]])
    return {
        "precision": float(TSADMetric.Precision.value(ground_truth=labels_aligned, predict=predict_aligned)),
        "recall": float(TSADMetric.Recall.value(ground_truth=labels_aligned, predict=predict_aligned)),
        "f1": float(TSADMetric.F1.value(ground_truth=labels_aligned, predict=predict_aligned)),
        "mttd": str(TSADMetric.MeanTimeToDetect.value(ground_truth=labels_aligned, predict=predict_aligned)),
    }


def save_artifacts(
    *,
    dataset: str,
    series_id: str,
    model_name: str,
    model: DetectorBase,
    test_ts: TimeSeries,
    test_scores: TimeSeries,
    test_labels: Optional[TimeSeries],
    threshold: float,
    mode_tag: str,
) -> None:
    ckpt_dir = ensure_dir(CHECKPOINTS_DIR / dataset / model_name / mode_tag / series_id)
    model.save(str(ckpt_dir))

    plot_dir = ensure_dir(PLOTS_DIR / dataset / model_name / mode_tag)
    save_plot(
        out_path=plot_dir / f"{series_id}.png",
        test_ts=test_ts,
        test_scores=test_scores,
        test_labels=test_labels,
        title=f"{dataset} | {mode_tag} | {series_id} | {model_name}",
        threshold=threshold,
    )

    dump_scores(
        out_dir=ensure_dir(SCORES_DIR / dataset / series_id / mode_tag),
        model_name=model_name,
        test_scores=test_scores,
    )


def _state_path(dataset: str) -> Path:
    return RESULTS_DIR / f"{dataset}__state.json"


def load_state(dataset: str) -> dict[str, Any]:
    p = _state_path(dataset)
    if not p.exists():
        return {"done": {}, "timings": [], "metrics": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def save_state(dataset: str, state: dict[str, Any]) -> None:
    tmp = _state_path(dataset).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(_state_path(dataset))


def key_done(mode: str, model: str, series_id: str) -> str:
    return f"{mode}|{model}|{series_id}"


def already_done(state: dict[str, Any], mode: str, model: str, series_id: str) -> bool:
    return state.get("done", {}).get(key_done(mode, model, series_id), False)


def mark_done(state: dict[str, Any], mode: str, model: str, series_id: str) -> None:
    state.setdefault("done", {})[key_done(mode, model, series_id)] = True


def build_models() -> dict[str, dict[str, Any]]:
    
    return {
        # Train-per-series
        "VAE": {"factory": lambda: VAEDetector(VAEDetectorConfig(transform=MeanVarNormalize())), "mode": "train",},
        "IsolationForest": {"factory": lambda: IsolationForest(IsolationForestConfig(verbose=True)), "mode": "train"},
        "AR": {"factory": lambda: ARDetector(ARDetectorConfig()), "mode": "train"},
        "LSTMAD": {"factory": lambda: LSTMADDetector(LSTMADConfig()), "mode": "train"},

        # Pre-trained models
        "ChronosResidual": {"factory": lambda: ChronosResidual(ChronosResidualConfig()), "mode": "zeroshot"},
        "TSPulse": {"factory": lambda: TSPulseDetector(TSPulseConfig()), "mode": "zeroshot"},
    }


def run_dataset(loader: UTSLoader, dataset: str, *, resample_freq: Optional[str] = None) -> None:
    for p in (RESULTS_DIR, CHECKPOINTS_DIR, PLOTS_DIR, SCORES_DIR):
        ensure_dir(p)

    built = build_models()
    train_factories: dict[str, Callable[[], DetectorBase]] = {k: v["factory"] for k, v in built.items() if v["mode"] == "train"}
    zs_factories: dict[str, Callable[[], DetectorBase]] = {k: v["factory"] for k, v in built.items() if v["mode"] == "zeroshot"}

    series_list = loader.list_series(dataset)
    logging.info("Processing dataset %s (%d series)", dataset, len(series_list))

    state = load_state(dataset)
    state.setdefault("timings", [])
    state.setdefault("metrics", {name: [] for name in built})
    state.setdefault("done", {})

    dataset_t0 = time.perf_counter()

    # train-and-test models 
    for idx, sid in enumerate(series_list, 1):
        logging.info("[%s] train-per-series %s (%d/%d)", dataset, sid, idx, len(series_list))
        data = loader.load(dataset, sid, resample_freq=resample_freq)

        idx = data["train"].index.sort_values().unique()
        deltas = pd.Series(idx[1:] - idx[:-1])
        freq = deltas.mode().iloc[0]  # most common time step (Timedelta)
        logging.info(f"Inferred freq: {freq}")

        train_ts = TimeSeries.from_pd(data["train"])
        train_ts = train_ts.align(granularity=freq)
        
        test_ts = TimeSeries.from_pd(data["test"])
        test_labels = ts_from_pd(data.get("test_label"))

        for model_name, make_model in train_factories.items():
            mode = "train_per_series"
            if already_done(state, mode, model_name, sid):
                logging.info("SKIP (done) [%s|%s|%s]", mode, model_name, sid)
                continue

            model = make_model() 

            t0 = time.perf_counter()
            t_train0 = time.perf_counter(); model.train(train_ts); t_train1 = time.perf_counter()
            t_score0 = time.perf_counter(); test_scores = model.get_anomaly_score(test_ts); t_score1 = time.perf_counter()
            test_pred, thr = detect_outliers(test_scores, q=0.995)
            t1 = time.perf_counter()

            anomalies = test_pred.to_pd().iloc[:, 0]
            logging.info("[%s/%s] anoms=%d/%d | thr=%.4g",
                         model_name, sid, int(anomalies.sum()), anomalies.notna().sum(), thr)

            state["timings"].append({
                "dataset": dataset,
                "series": sid,
                "model": model_name,
                "mode": mode,
                "train_seconds": t_train1 - t_train0,
                "score_seconds": t_score1 - t_score0,
                "total_seconds": t1 - t0,
            })

            save_artifacts(
                dataset=dataset,
                series_id=sid,
                model_name=model_name,
                model=model,
                test_ts=test_ts,
                test_scores=test_scores,
                test_labels=test_labels,
                threshold=thr,
                mode_tag=mode,
            )

            m = eval_metrics(test_labels, test_pred)
            if m:
                state["metrics"].setdefault(model_name, []).append({"series_id": sid, "mode": mode, **m})

            mark_done(state, mode, model_name, sid)
            save_state(dataset, state)

    # foundation models (the script is designed to also support leave-one-out LOO evaluation of the models)
    for idx, target_id in enumerate(series_list, 1):
        if not zs_factories:
            break

        logging.info("[%s] zero-shot (sequential) target=%s (%d/%d)", dataset, target_id, idx, len(series_list))
        other_ids = [sid for sid in series_list if sid != target_id]

        data_t = loader.load(dataset, target_id, resample_freq=resample_freq)
        test_ts = TimeSeries.from_pd(data_t["test"])
        test_labels = ts_from_pd(data_t.get("test_label"))

        for model_name, make_model in zs_factories.items():
            mode = "zeroshot_loo_seq"
            if already_done(state, mode, model_name, target_id):
                logging.info("SKIP (done) [%s|%s|%s]", mode, model_name, target_id)
                continue

            model = make_model()  # fresh per target

            t0 = time.perf_counter()
            t_train0 = time.perf_counter()

            

            # [Optional] train on ALL other series, one at a time (no concatenation)
            for s_idx, sid in enumerate(other_ids):
                logging.info(f"LOO experiment using : {sid} ({s_idx + 1} / {len(other_ids)})")
                d = loader.load(dataset, sid, resample_freq=resample_freq)
                idx = d["train"].index.sort_values().unique()
                deltas = pd.Series(idx[1:] - idx[:-1])
                freq = deltas.mode().iloc[0]  # most common time step (Timedelta)
                logging.info(f"Inferred freq: {freq}")

                train_ts = TimeSeries.from_pd(d["train"])
                train_ts = train_ts.align(granularity=freq)
                
                model.train(train_ts)

            t_train1 = time.perf_counter()

            t_score0 = time.perf_counter()
            test_scores = model.get_anomaly_score(test_ts)
            t_score1 = time.perf_counter()

            test_pred, thr = detect_outliers(test_scores, q=0.995)
            t1 = time.perf_counter()

            anomalies = test_pred.to_pd().iloc[:, 0]
            logging.info("[%s/LOO %s] anoms=%d/%d | thr=%.4g",
                         model_name, target_id, int(anomalies.sum()), anomalies.notna().sum(), thr)

            state["timings"].append({
                "dataset": dataset,
                "series": target_id,
                "model": model_name,
                "mode": mode,
                "train_seconds": t_train1 - t_train0,
                "score_seconds": t_score1 - t_score0,
                "total_seconds": t1 - t0,
            })

            save_artifacts(
                dataset=dataset,
                series_id=target_id,
                model_name=model_name,
                model=model,
                test_ts=test_ts,
                test_scores=test_scores,
                test_labels=test_labels,
                threshold=thr,
                mode_tag=mode,
            )

            m = eval_metrics(test_labels, test_pred)
            if m:
                state["metrics"].setdefault(model_name, []).append({"series_id": target_id, "mode": mode, **m})

            mark_done(state, mode, model_name, target_id)
            save_state(dataset, state)

    # summarize results
    dataset_t1 = time.perf_counter()
    timing_df = pd.DataFrame(state["timings"])

    metrics_out: dict[str, Any] = {
        "dataset": dataset,
        "num_series": len(series_list),
        "models": {
            name: {
                "num_evaluated_series": len(state["metrics"].get(name, [])),
                "per_series": state["metrics"].get(name, []),
            }
            for name in built
        },
        "timing": {
            "dataset_total_seconds": dataset_t1 - dataset_t0,
            "per_run": state["timings"],
        },
        "resume_state_file": str(_state_path(dataset)),
    }

    timing_df.to_csv(RESULTS_DIR / f"{dataset}__times.csv", index=False)

    tmp = (
        timing_df
        .groupby(["mode", "model"])[["train_seconds", "score_seconds", "total_seconds"]]
        .sum()
        .to_dict(orient="index")
    )

    metrics_out["timing"]["per_model_total_seconds"] = {
        f"{k[0]}__{k[1]}": v for k, v in tmp.items()
    }

    with open(RESULTS_DIR / f"{dataset}__metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    logging.info("[%s] done. state saved to %s", dataset, _state_path(dataset))


if __name__ == "__main__":
    set_seeds(42)
    loader = UTSLoader(root="datasets", default_freq="H")
    run_dataset(loader, dataset="AIOPS", resample_freq=None)
    run_dataset(loader, dataset="CloudMonitoring", resample_freq=None)
