"""Applicability domain / out-of-distribution detection (Phase 3 §11).

The reference is built from the *training* dataset only (persisted in the
registered-model manifest):

- per-feature observed ranges (min/max + 10% margin band),
- embedding centroid + training distance percentiles (p50/p95/p99),
- target value range.

Statuses: ``in_domain`` | ``borderline`` | ``out_of_domain`` |
``insufficient_data``. Missing features are never treated as in-domain:
when too little of the candidate is observed, the honest answer is
``insufficient_data``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

IN_DOMAIN = "in_domain"
BORDERLINE = "borderline"
OUT_OF_DOMAIN = "out_of_domain"
INSUFFICIENT = "insufficient_data"


def build_domain_reference(
    X: pd.DataFrame,
    *,
    embedding_cols: list[str],
    y: np.ndarray | None = None,
) -> dict[str, Any]:
    reference: dict[str, Any] = {"feature_ranges": {}, "embedding": None}
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    for col in numeric_cols:
        values = pd.to_numeric(X[col], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        lo, hi = float(values.min()), float(values.max())
        span = hi - lo
        reference["feature_ranges"][col] = {
            "min": lo,
            "max": hi,
            "margin": float(0.1 * span) if span > 0 else 0.0,
            "n_observed": int(values.size),
        }
    if embedding_cols and all(c in X.columns for c in embedding_cols):
        matrix = X[embedding_cols].to_numpy(dtype=float)
        complete = matrix[np.isfinite(matrix).all(axis=1)]
        if len(complete) >= 3:
            centroid = np.mean(complete, axis=0)
            distances = np.linalg.norm(complete - centroid, axis=1)
            reference["embedding"] = {
                "dim": int(matrix.shape[1]),
                "centroid": centroid.tolist(),
                "n_reference": int(len(complete)),
                "distance_percentiles": {
                    "p50": float(np.percentile(distances, 50)),
                    "p90": float(np.percentile(distances, 90)),
                    "p95": float(np.percentile(distances, 95)),
                    "p99": float(np.percentile(distances, 99)),
                    "max": float(np.max(distances)),
                },
            }
    if y is not None and len(y):
        reference["target_range"] = {
            "min": float(np.min(y)),
            "max": float(np.max(y)),
        }
    return reference


def assess_domain(
    features: dict[str, Any],
    reference: dict[str, Any],
    *,
    expected_numeric: list[str] | None = None,
    min_observed_fraction: float = 0.5,
) -> dict[str, Any]:
    """Assess one candidate feature dict against the reference."""
    reasons: list[str] = []
    ranges: dict[str, Any] = reference.get("feature_ranges") or {}
    expected = expected_numeric or list(ranges.keys())
    observed = {
        col: features.get(col)
        for col in expected
        if features.get(col) is not None
        and isinstance(features.get(col), (int, float))
        and np.isfinite(float(features[col]))
    }
    observed_fraction = (len(observed) / len(expected)) if expected else 0.0

    worst = IN_DOMAIN
    outside: list[str] = []
    borderline_cols: list[str] = []
    for col, value in observed.items():
        stats = ranges.get(col)
        if not stats:
            continue
        assert isinstance(value, (int, float))
        value = float(value)
        margin = float(stats.get("margin") or 0.0)
        lo, hi = float(stats["min"]), float(stats["max"])
        if value < lo - margin or value > hi + margin:
            outside.append(col)
        elif value < lo or value > hi:
            borderline_cols.append(col)
    if outside:
        worst = OUT_OF_DOMAIN
        reasons.append(f"features_outside_training_range:{','.join(sorted(outside))}")
    elif borderline_cols:
        worst = BORDERLINE
        reasons.append(f"features_near_range_edge:{','.join(sorted(borderline_cols))}")

    embedding_info: dict[str, Any] = {}
    emb_ref = reference.get("embedding")
    emb_vector = features.get("__embedding__")
    if emb_ref is not None:
        if emb_vector is None:
            embedding_info["status"] = "missing_embedding"
            if worst == IN_DOMAIN:
                worst = BORDERLINE
                reasons.append("embedding_missing_for_candidate")
        else:
            vec = np.asarray(emb_vector, dtype=float)
            centroid = np.asarray(emb_ref["centroid"], dtype=float)
            if vec.shape[0] != centroid.shape[0] or not np.isfinite(vec).all():
                embedding_info["status"] = "invalid_embedding"
            else:
                distance = float(np.linalg.norm(vec - centroid))
                pct = emb_ref.get("distance_percentiles") or {}
                embedding_info.update(
                    {
                        "status": "assessed",
                        "centroid_distance": distance,
                        "training_p95": pct.get("p95"),
                        "training_p99": pct.get("p99"),
                    }
                )
                if pct.get("p99") is not None and distance > float(pct["p99"]):
                    worst = OUT_OF_DOMAIN
                    reasons.append("embedding_distance_above_training_p99")
                elif pct.get("p95") is not None and distance > float(pct["p95"]):
                    if worst == IN_DOMAIN:
                        worst = BORDERLINE
                    reasons.append("embedding_distance_above_training_p95")

    if (
        expected
        and observed_fraction < min_observed_fraction
        and emb_ref is not None
        and emb_vector is None
    ):
        return {
            "status": INSUFFICIENT,
            "observed_fraction": float(observed_fraction),
            "embedding": embedding_info,
            "reasons": reasons + ["insufficient_observed_features"],
        }
    if not expected and emb_ref is not None and emb_vector is None:
        return {
            "status": INSUFFICIENT,
            "observed_fraction": 0.0,
            "embedding": embedding_info,
            "reasons": reasons + ["no_reference_features_observed"],
        }
    return {
        "status": worst,
        "observed_fraction": float(observed_fraction),
        "embedding": embedding_info,
        "reasons": reasons,
    }
