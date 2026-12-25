"""Cross-validation training loop (Phase 3 §8/§9).

The factory is called once per fold with that fold's training size, so
every fitted object (imputer statistics, scalers, PCA, encoder categories)
sees training data only. Out-of-fold predictions are pooled for headline
metrics; fold metrics and per-group metrics are retained verbatim.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from enzyme_x.prediction.evaluation.metrics import (
    aggregate_fold_metrics,
    per_group_metrics,
    regression_metrics,
    residual_analysis,
)


def run_cross_validation(
    make_pipeline: Callable[[int], Any],
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    cluster_groups: list[str] | None = None,
    publication_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Fit per-fold pipelines; return OOF predictions + metric bundles."""
    oof = np.full(len(y), np.nan, dtype=float)
    fold_metrics: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    for fold_index, (train_idx, test_idx) in enumerate(splits):
        pipeline = make_pipeline(int(len(train_idx)))
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        predictions = np.asarray(pipeline.predict(X.iloc[test_idx]), dtype=float)
        oof[test_idx] = predictions
        metrics = regression_metrics(y[test_idx], predictions)
        fold_metrics.append(metrics)
        fold_records.append(
            {
                "fold": fold_index,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                **metrics,
            }
        )
    observed = np.isfinite(oof)
    result: dict[str, Any] = {
        "oof_predictions": oof,
        "fold_metrics": fold_records,
        "fold_summary": aggregate_fold_metrics(fold_metrics),
        "oof_metrics": regression_metrics(y[observed], oof[observed]),
        "residuals": residual_analysis(y[observed], oof[observed]),
        "per_cluster_metrics": (
            per_group_metrics(y[observed], oof[observed], np.asarray(cluster_groups)[observed])
            if cluster_groups is not None
            else {}
        ),
        "per_publication_metrics": (
            per_group_metrics(y[observed], oof[observed], np.asarray(publication_groups)[observed])
            if publication_groups is not None
            else {}
        ),
    }
    return result
