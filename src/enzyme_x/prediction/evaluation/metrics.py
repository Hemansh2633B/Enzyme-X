"""Regression evaluation (Phase 3 §9): explicit metrics, per-group, residuals.

Every metric is computed in original target units from out-of-fold or
held-out predictions. NaN handling is explicit: constant targets and
degenerate ranks yield ``None`` with the reason recorded, never 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def regression_metrics(y_true: Any, y_pred: Any, *, prefix: str = "") -> dict[str, Any]:
    """Core regression metrics for one prediction set."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[mask], pred[mask]
    n = int(true.size)
    out: dict[str, Any] = {f"{prefix}n": n}
    if n == 0:
        out[f"{prefix}mae"] = None
        out[f"{prefix}rmse"] = None
        out[f"{prefix}median_absolute_error"] = None
        out[f"{prefix}r2"] = None
        out[f"{prefix}spearman"] = None
        out[f"{prefix}bias"] = None
        return out
    errors = pred - true
    out[f"{prefix}mae"] = float(np.mean(np.abs(errors)))
    out[f"{prefix}rmse"] = float(np.sqrt(np.mean(errors**2)))
    out[f"{prefix}median_absolute_error"] = float(np.median(np.abs(errors)))
    # R² (undefined when the target is constant)
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    ss_res = float(np.sum(errors**2))
    out[f"{prefix}r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    out[f"{prefix}spearman"] = _spearman(true, pred)
    out[f"{prefix}bias"] = float(np.mean(errors))
    return out


def _spearman(true: np.ndarray, pred: np.ndarray) -> float | None:
    if true.size < 3:
        return None
    try:
        import warnings

        from scipy.stats import spearmanr

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = spearmanr(true, pred)
        value = float(result.statistic)
    except Exception:  # noqa: BLE001
        return None
    return None if not np.isfinite(value) else value


def per_group_metrics(
    y_true: Any, y_pred: Any, groups: Any, *, min_n: int = 3
) -> dict[str, dict[str, Any]]:
    """Metrics per group key (groups below ``min_n`` are still listed)."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    keys = [str(g) for g in groups]
    results: dict[str, dict[str, Any]] = {}
    for key in sorted(set(keys)):
        idx = [i for i, g in enumerate(keys) if g == key]
        results[key] = regression_metrics(true[idx], pred[idx])
    return results


def residual_analysis(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Residual distribution summary + decile bias (predicted-value bins)."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[mask], pred[mask]
    residuals = true - pred  # positive = under-prediction
    if residuals.size == 0:
        return {"n": 0, "residuals": []}
    summary: dict[str, Any] = {
        "n": int(residuals.size),
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals, ddof=1)) if residuals.size > 1 else 0.0,
        "min": float(np.min(residuals)),
        "max": float(np.max(residuals)),
        "q05": float(np.quantile(residuals, 0.05)),
        "q25": float(np.quantile(residuals, 0.25)),
        "median": float(np.median(residuals)),
        "q75": float(np.quantile(residuals, 0.75)),
        "q95": float(np.quantile(residuals, 0.95)),
        "skewness": float(
            ((residuals - residuals.mean()) ** 3).mean() / (residuals.std() ** 3 + 1e-12)
        ),
        "decile_bias": [],
    }
    if residuals.size >= 20:
        edges = np.quantile(pred, np.linspace(0, 1, 11))
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        for decile in range(10):
            in_bin = (pred > edges[decile]) & (pred <= edges[decile + 1])
            if np.any(in_bin):
                summary["decile_bias"].append(
                    {
                        "decile": decile,
                        "n": int(np.sum(in_bin)),
                        "mean_residual": float(np.mean(residuals[in_bin])),
                        "pred_range": [
                            float(edges[decile]),
                            float(edges[decile + 1]),
                        ],
                    }
                )
    return summary


def aggregate_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean ± std across folds for headline metrics."""
    summary: dict[str, Any] = {}
    for metric in ("mae", "rmse", "median_absolute_error", "r2", "spearman", "bias"):
        values = [
            float(m[metric])
            for m in fold_metrics
            if m.get(metric) is not None and np.isfinite(float(m[metric]))
        ]
        if values:
            summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "n_folds": len(values),
            }
        else:
            summary[metric] = {"mean": None, "std": None, "n_folds": 0}
    return summary
