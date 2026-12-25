"""Uncertainty quantification (Phase 3 §10).

Two complementary, clearly-labelled sources:

1. **Split-conformal interval (primary).** A single symmetric half-width
   ``q`` calibrated from out-of-fold absolute residuals with the standard
   finite-sample correction ``ceil((n+1)(1-alpha))/n`` quantile. Under
   exchangeability this gives marginal coverage >= 1-alpha. It is *not*
   conditional coverage per subgroup — per-group coverage is reported in
   run artifacts so users can see where it degrades.
2. **Ensemble spread (secondary, when available).** Standard deviation of
   individual tree predictions for fitted forests. Reported alongside,
   never substituted for the conformal interval.

Bootstrap refits can be requested explicitly (`bootstrap_predictions`)
but are off by default because they multiply training cost.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def conformal_half_width(
    y_true: Any,
    y_pred: Any,
    *,
    alpha: float = 0.1,
) -> dict[str, Any]:
    """Finite-sample-corrected conformal half-width from residuals."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    residuals = np.abs(true[mask] - pred[mask])
    n = int(residuals.size)
    if n == 0:
        return {"alpha": alpha, "n_calibration": 0, "half_width": None}
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    half_width = float(np.quantile(residuals, level, method="higher"))
    covered = residuals <= half_width
    return {
        "alpha": alpha,
        "n_calibration": n,
        "quantile_level": float(level),
        "half_width": half_width,
        "empirical_coverage_at_q": float(np.mean(covered)) if n else None,
        "method": "split_conformal_oof_absolute_residuals",
    }


def apply_interval(
    prediction: float, half_width: float | None
) -> tuple[float | None, float | None]:
    if half_width is None or not np.isfinite(half_width):
        return None, None
    return float(prediction - half_width), float(prediction + half_width)


def per_group_coverage(
    y_true: Any,
    y_pred: Any,
    groups: Any,
    half_width: float | None,
) -> dict[str, dict[str, Any]]:
    """Empirical conformal coverage per group (diagnostic)."""
    if half_width is None:
        return {}
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    keys = [str(g) for g in groups]
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(keys)):
        idx = [i for i, g in enumerate(keys) if g == key]
        covered = np.abs(true[idx] - pred[idx]) <= half_width
        out[key] = {
            "n": int(len(idx)),
            "coverage": float(np.mean(covered)) if len(idx) else None,
        }
    return out


def _unwrap_forest(pipeline: Any) -> Any | None:
    """Locate a fitted forest estimator inside a pipeline/TTR wrapper."""
    candidates = [pipeline]
    regressor = getattr(pipeline, "regressor_", None)  # TransformedTargetRegressor
    if regressor is not None:
        candidates.append(regressor)
    for candidate in candidates:
        steps = getattr(candidate, "named_steps", None)
        if steps and "model" in steps:
            model = steps["model"]
            if hasattr(model, "estimators_"):
                return model
    return None


def ensemble_std(pipeline: Any, X: Any) -> float | None:
    """Std of individual tree predictions (forests only), else None."""
    forest = _unwrap_forest(pipeline)
    if forest is None:
        return None
    try:
        preprocess = pipeline
        regressor = getattr(pipeline, "regressor_", None)
        if regressor is not None:
            preprocess = regressor
        X_transformed = preprocess.named_steps["preprocess"].transform(X)
        per_tree = np.array([est.predict(X_transformed) for est in forest.estimators_], dtype=float)
        return float(np.std(per_tree))
    except Exception:  # noqa: BLE001
        return None


def bootstrap_predictions(
    make_pipeline: Any,
    X: Any,
    y: np.ndarray,
    *,
    n_bootstrap: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Optional bootstrap-refit spread (explicitly requested only)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    predictions: list[np.ndarray] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        pipeline = make_pipeline(int(n))
        pipeline.fit(X.iloc[idx] if hasattr(X, "iloc") else X[idx], y[idx])
        predictions.append(np.asarray(pipeline.predict(X), dtype=float))
    matrix = np.vstack(predictions)
    return {
        "n_bootstrap": n_bootstrap,
        "mean_std_across_rows": float(np.mean(np.std(matrix, axis=0))),
        "per_row_std": np.std(matrix, axis=0).tolist(),
    }
