"""Uncertainty quantification (Phase 3 §10; audited/extended Sprint 5E, §22).

Methods, in order of claim strength:

1. **Group-disjoint split-conformal** (:func:`group_disjoint_calibration`).
   Groups (sequence clusters or publications) are partitioned: the model
   trains on train groups only and the half-width calibrates on entire
   held-out groups. This is the correct design for "unseen protein /
   unseen study" claims: calibration rows are exchangeable with future
   *groups*, not with individual rows.
2. **OOF-residual interval** (:func:`conformal_half_width`, legacy).
   AUDIT NOTE (Sprint 5): this calibrates on out-of-fold residuals from
   grouped CV. The finite-sample correction is arithmetically correct,
   but OOF residuals are not an independent calibration sample — each
   residual comes from a model that saw other folds, and rows within a
   group are correlated. Marginal coverage >= 1-alpha is therefore NOT
   guaranteed under group shift; the interval is an approximate,
   empirically-calibrated width. It remains useful for comparing models
   on the same folds, but unseen-group claims should use method (1).
3. **Cross-conformal (leave-fold-out quantiles)**
   (:func:`cross_conformal_half_widths`): per-point half-widths from OOF
   residuals excluding the point's own fold — closer to jackknife+
   reasoning than (2), still approximate under grouping.
4. **Ensemble spread (secondary).** Tree disagreement for forests;
   GP predictive std for Gaussian processes. Reported alongside, never
   substituted for a calibrated interval.

Bootstrap refits can be requested explicitly (`bootstrap_predictions`)
but are off by default because they multiply training cost.

Every method must be read with :func:`coverage_report`: empirical
coverage overall and per cluster/publication, plus interval width.
High uncertainty means "insufficient confidence", never high activity.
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
        "validity_note": (
            "OOF residuals are not an independent calibration sample; "
            "finite-sample marginal coverage is NOT guaranteed under group "
            "shift. Prefer group-disjoint calibration for unseen-group claims."
        ),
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


def _corrected_quantile(residuals: np.ndarray, alpha: float) -> float | None:
    n = int(residuals.size)
    if n == 0:
        return None
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(residuals, level, method="higher"))


def group_disjoint_calibration(
    make_model: Any,
    X: Any,
    y: Any,
    groups: Any,
    *,
    alpha: float = 0.1,
    calibration_fraction: float = 0.3,
    seed: int = 42,
) -> dict[str, Any]:
    """Split-conformal with whole groups held out for calibration.

    ``make_model()`` returns a fresh unfitted estimator/pipeline. Unique
    groups are shuffled (seeded); the last ``calibration_fraction`` of
    groups form the calibration set. Coverage guarantees are marginal
    over *groups* under group exchangeability — conditional coverage
    per cluster/publication is reported by :func:`coverage_report`.
    """
    y_arr = np.asarray(y, dtype=float)
    group_list = [str(g) for g in groups]
    unique = sorted(set(group_list))
    if len(unique) < 3:
        return {
            "method": "group_disjoint_split_conformal",
            "estimable": False,
            "reason": f"needs >= 3 independent groups, found {len(unique)}",
            "alpha": alpha,
        }
    rng = np.random.default_rng(seed)
    order = rng.permutation(unique).tolist()
    n_cal_groups = max(1, int(round(len(unique) * calibration_fraction)))
    cal_groups = set(order[-n_cal_groups:])
    cal_mask = np.array([g in cal_groups for g in group_list])
    train_mask = ~cal_mask
    if train_mask.sum() < 3 or cal_mask.sum() < 1:
        return {
            "method": "group_disjoint_split_conformal",
            "estimable": False,
            "reason": "group partition left an empty train or calibration side",
            "alpha": alpha,
        }

    def _rows(mask: np.ndarray) -> Any:
        return X.iloc[mask] if hasattr(X, "iloc") else np.asarray(X)[mask]

    model = make_model()
    model.fit(_rows(train_mask), y_arr[train_mask])
    cal_pred = np.asarray(model.predict(_rows(cal_mask)), dtype=float)
    residuals = np.abs(y_arr[cal_mask] - cal_pred)
    half_width = _corrected_quantile(residuals, alpha)
    return {
        "method": "group_disjoint_split_conformal",
        "estimable": True,
        "alpha": alpha,
        "half_width": half_width,
        "n_train_groups": int(len(unique) - n_cal_groups),
        "n_calibration_groups": int(n_cal_groups),
        "n_calibration_rows": int(cal_mask.sum()),
        "empirical_coverage_on_calibration": (
            float(np.mean(residuals <= half_width)) if half_width is not None else None
        ),
        "calibration_groups": sorted(cal_groups),
        "validity_note": (
            "marginal coverage over exchangeable groups; not conditional "
            "coverage per cluster/publication — see coverage_report"
        ),
    }


def cross_conformal_half_widths(
    y_true: Any,
    oof_pred: Any,
    fold_ids: Any,
    *,
    alpha: float = 0.1,
) -> dict[str, Any]:
    """Leave-fold-out (cross-conformal style) per-point half-widths.

    For each point, the quantile is computed from OOF residuals of all
    *other* folds. Labels the method honestly: approximate under
    grouping, stronger than pooled-OOF calibration.
    """
    y_arr = np.asarray(y_true, dtype=float)
    pred = np.asarray(oof_pred, dtype=float)
    folds = np.asarray(fold_ids)
    residuals = np.abs(y_arr - pred)
    widths = np.full(len(y_arr), np.nan)
    for fold in sorted(set(folds.tolist())):
        others = residuals[folds != fold]
        others = others[np.isfinite(others)]
        q = _corrected_quantile(others, alpha)
        if q is not None:
            widths[folds == fold] = q
    covered = np.isfinite(widths) & (residuals <= widths)
    return {
        "method": "cross_conformal_leave_fold_out_oof",
        "alpha": alpha,
        "half_widths": [None if not np.isfinite(w) else float(w) for w in widths],
        "mean_half_width": float(np.nanmean(widths)) if np.isfinite(widths).any() else None,
        "empirical_coverage": float(np.mean(covered)) if len(covered) else None,
        "n": int(len(y_arr)),
        "validity_note": (
            "approximate under grouped folds; per-point widths exclude the "
            "point's own fold from calibration"
        ),
    }


def coverage_report(
    y_true: Any,
    y_pred: Any,
    half_width: float | np.ndarray | None,
    *,
    groups: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Empirical coverage + width overall and per grouping (diagnostic)."""
    y_arr = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if half_width is None:
        return {"estimable": False, "reason": "no half-width supplied"}
    width = np.asarray(half_width, dtype=float)
    if width.ndim == 0:
        width = np.full(len(y_arr), float(width))
    covered = np.abs(y_arr - pred) <= width
    finite = np.isfinite(y_arr) & np.isfinite(pred) & np.isfinite(width)
    report: dict[str, Any] = {
        "estimable": bool(finite.any()),
        "n": int(finite.sum()),
        "empirical_coverage": float(np.mean(covered[finite])) if finite.any() else None,
        "mean_interval_width": float(np.mean(2 * width[finite])) if finite.any() else None,
        "per_group": {},
    }
    for name, keys in (groups or {}).items():
        report["per_group"][name] = (
            per_group_coverage(
                y_arr, pred, [str(k) for k in keys], float(width[0]) if width.size else None
            )
            if np.all(width == width.flat[0])
            else {
                key: {
                    "n": int(sum(1 for k in keys if str(k) == key)),
                    "coverage": float(
                        np.mean(covered[[i for i, k in enumerate(keys) if str(k) == key]])
                    )
                    if any(str(k) == key for k in keys)
                    else None,
                }
                for key in sorted({str(k) for k in keys})
            }
        )
    return report
