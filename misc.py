from merlion.plot import plot_anoms
from typing import Any, Optional
from merlion.utils import TimeSeries
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import matplotlib.dates as mdates
import os

def set_seeds(seed = 42):

    # =========================
    # Global reproducibility
    # =========================

    import os
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    print(f"✅ Random seeds set to {seed}")



def save_plot(
    out_path: Path,
    test_ts: TimeSeries,
    test_scores: TimeSeries,
    test_labels: Optional[TimeSeries],
    *,
    title: str,
    threshold: float | None = None,
) -> None:
    """Save a 2-panel PNG: signal (top) and anomaly scores (bottom)."""
    fig, (ax_sig, ax_scr) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    # Signal
    test_ts.to_pd().plot(ax=ax_sig, color="black", lw=0.8, legend=False)
    ax_sig.set(title=f"{title} — signal", ylabel="value")

    # Scores + optional threshold styling
    scr = test_scores.to_pd()
    scr.plot(ax=ax_scr, color="grey", lw=0.8, legend=False)
    if threshold is not None and np.isfinite(threshold):
        y = scr.iloc[:, 0]
        ax_scr.axhline(threshold, ls="--", lw=1, label=f"thr={threshold:.3g}")
        m = y > threshold
        ax_scr.scatter(scr.index[m].astype(object), y[m], s=15, color="red", zorder=3, label="above threshold")

    # Annotations (same labels on both panels)
    if test_labels is not None:
        for ax in (ax_sig, ax_scr):
            plot_anoms(ax=ax, anomaly_labels=test_labels)

    ax_scr.set(title=f"{title} — anomaly scores", ylabel="score")
    ax_scr.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def dump_scores(
    out_dir: Path,
    model_name: str,
    test_scores: TimeSeries,
) -> None:
    """Write train/test anomaly scores to CSV for a single series+model."""
    ensure_dir(out_dir)

    df = test_scores.to_pd().copy()
    df.index.name = "timestamp"
    df.reset_index().to_csv(out_dir / f"{model_name}_test.csv", index=False)

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path