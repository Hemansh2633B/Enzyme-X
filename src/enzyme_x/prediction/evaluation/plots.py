"""Residual/prediction plots for training runs (Phase 3 §9.3).

Rendered with matplotlib (Agg backend) into the run artifact directory.
Failures to render are non-fatal: the run records which plots were made.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def render_run_plots(
    y_true: Any, y_pred: Any, output_dir: str | Path, *, title_prefix: str = ""
) -> list[str]:
    """Write predicted-vs-actual, residual-vs-predicted, residual histogram."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return []
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[mask], pred[mask]
    if true.size < 3:
        return []
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(true, pred, s=18, alpha=0.75)
    lo = float(min(true.min(), pred.min()))
    hi = float(max(true.max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1, label="perfect")
    ax.set_xlabel("observed (target units)")
    ax.set_ylabel("predicted")
    ax.set_title(f"{title_prefix} predicted vs observed")
    ax.legend()
    path = out_dir / "predicted_vs_observed.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path.name)

    residuals = true - pred
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(pred, residuals, s=18, alpha=0.75)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xlabel("predicted")
    ax.set_ylabel("residual (observed − predicted)")
    ax.set_title(f"{title_prefix} residuals vs predicted")
    path = out_dir / "residuals_vs_predicted.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path.name)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(residuals, bins=min(20, max(5, residuals.size // 5)))
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_xlabel("residual (observed − predicted)")
    ax.set_ylabel("count")
    ax.set_title(f"{title_prefix} residual distribution")
    path = out_dir / "residual_histogram.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path.name)
    return written
