"""Baseline scientific evaluation (Sprint 1, Task 6).

For every registered target: build a versioned dataset with the existing
builder (eligibility gates are **never** relaxed), and — only if the build
is ``ready`` — compare dummy / Ridge / RandomForest / ExtraTrees
(+ CatBoost/XGBoost when installed) under sequence-cluster GroupKFold and
leave-one-publication-out evaluation. Insufficient targets report their
exact missing evidence instead of a fabricated score.

Synthetic rows (``source == synthetic_test`` datasets) are flagged
``evidence_class: synthetic`` and must never be quoted as real performance.

Usage:
    PYTHONPATH=src python3 scripts/baseline_evaluation.py [--out PATH]
Environment: ENZYME_X_DATA_DIR / ENZYME_X_DATABASE_URL as usual.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from enzyme_x.config import Settings  # noqa: E402
from enzyme_x.database.models import Base, Experiment  # noqa: E402
from enzyme_x.database.prediction_models import PredictionDataset  # noqa: E402
from enzyme_x.database.session import create_engine_and_sessionmaker  # noqa: E402
from enzyme_x.datasets.audit import audit_by_target  # noqa: E402
from enzyme_x.prediction.data.builder import load_dataset_rows  # noqa: E402
from enzyme_x.prediction.data.conditions import CONDITION_NUMERIC_FEATURES  # noqa: E402
from enzyme_x.prediction.features.matrix import assemble_matrix  # noqa: E402
from enzyme_x.prediction.models.catalog import create_estimator, is_available  # noqa: E402
from enzyme_x.prediction.service import PredictionService  # noqa: E402
from enzyme_x.prediction.targets.registry import TARGET_REGISTRY  # noqa: E402

BASELINE_MODELS = ("dummy_mean", "ridge", "random_forest", "extra_trees")
OPTIONAL_MODELS = ("catboost", "xgboost")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rho = None
    if len(y_true) >= 3 and np.std(y_pred) > 0 and np.std(y_true) > 0:
        value = spearmanr(y_true, y_pred).statistic
        rho = float(value) if np.isfinite(value) else None
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
        "spearman": rho,
        "n": int(len(y_true)),
    }


def _pipeline(model_key: str, numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    from enzyme_x.prediction.models.catalog import MODEL_CATALOG

    estimator = create_estimator(model_key)
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if MODEL_CATALOG[model_key].requires_scaling:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(numeric_steps), numeric_cols)]
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            )
        )
    return Pipeline(
        [("pre", ColumnTransformer(transformers, remainder="drop")), ("model", estimator)]
    )


def _evaluate(
    model_key: str, x: pd.DataFrame, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> dict[str, Any]:
    numeric_cols = [
        c for c in x.columns if not c.startswith("cond_") or c[5:] in CONDITION_NUMERIC_FEATURES
    ]
    categorical_cols = [c for c in x.columns if c.startswith("cond_") and c not in numeric_cols]
    oof = np.full(len(y), np.nan)
    for train_idx, test_idx in splits:
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        pipe = _pipeline(model_key, numeric_cols, categorical_cols)
        pipe.fit(x.iloc[train_idx], y[train_idx])
        oof[test_idx] = pipe.predict(x.iloc[test_idx])
    mask = ~np.isnan(oof)
    return {
        "available": True,
        "metrics": _metrics(y[mask], oof[mask]) if mask.sum() else None,
        "covered": int(mask.sum()),
    }


def evaluate_target(
    session: Any, settings: Settings, target_key: str, dataset_summary: dict[str, Any]
) -> dict[str, Any]:
    """Cluster- and publication-aware baseline for one *ready* dataset."""
    dataset = session.get(PredictionDataset, dataset_summary["id"])
    rows = load_dataset_rows(session, settings, dataset)
    x_frame, _blocks = assemble_matrix(rows, blocks=["conditions", "descriptors"])
    y = np.array([float(r["y"]) for r in rows], dtype=float)
    clusters = np.array([str(r.get("cluster_key")) for r in rows])
    publications = np.array([str(r.get("publication_id")) for r in rows])

    models: dict[str, Any] = {}
    candidate_models = list(BASELINE_MODELS) + [m for m in OPTIONAL_MODELS if is_available(m)]
    unavailable_optional = [m for m in OPTIONAL_MODELS if not is_available(m)]

    cluster_splits: list[tuple[np.ndarray, np.ndarray]] | None = None
    if len(set(clusters)) >= 3 and len(rows) >= 6:
        cluster_splits = list(GroupKFold(n_splits=3).split(x_frame, y, groups=clusters))
    publication_splits: list[tuple[np.ndarray, np.ndarray]] | None = None
    known_pubs = publications[publications != "None"]
    if len(set(known_pubs)) >= 3:
        publication_splits = list(LeaveOneGroupOut().split(x_frame, y, groups=publications))

    if cluster_splits is None and publication_splits is None:
        return {
            "status": "insufficient_for_grouped_evaluation",
            "reason": (
                "ready dataset but <3 sequence clusters and <3 linked "
                "publications — grouped evaluation unavailable; random "
                "splits are not substituted."
            ),
            "n_observations": len(rows),
            "models_unavailable_reason": "no leakage-safe split possible",
        }

    for model_key in candidate_models:
        entry: dict[str, Any] = {}
        if cluster_splits is not None:
            entry["cluster_groupkfold"] = _evaluate(model_key, x_frame, y, cluster_splits)
        if publication_splits is not None:
            entry["leave_one_publication_out"] = _evaluate(
                model_key, x_frame, y, publication_splits
            )
        models[model_key] = entry
    return {
        "status": "evaluated",
        "n_observations": len(rows),
        "n_clusters": int(len(set(clusters))),
        "n_publications": int(len(set(known_pubs))),
        "models": models,
        "optional_models_unavailable": unavailable_optional,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Enzyme-X baseline evaluation (Sprint 1)")
    parser.add_argument("--out", default="hpc/reports/baseline_evaluation.json")
    args = parser.parse_args()

    settings = Settings()
    engine, factory = create_engine_and_sessionmaker(settings)
    Base.metadata.create_all(engine)
    results: dict[str, Any] = {}
    with factory() as session:
        experiments = list(session.query(Experiment).all())
        audit = audit_by_target(experiments)
        service = PredictionService(session, settings=settings)
        service.register_targets()
        for target_key in sorted(TARGET_REGISTRY):
            summary = service.build_dataset(target_key)
            dataset = session.get(PredictionDataset, summary["id"])
            entry: dict[str, Any] = {
                "dataset_id": summary["id"],
                "dataset_version": summary["version"],
                "dataset_status": summary["status"],
                "is_synthetic": bool(summary.get("is_synthetic")),
                "evidence_class": (
                    "synthetic" if summary.get("is_synthetic") else "experimental_data"
                ),
                "audit": audit[target_key],
                "eligibility": summary.get("eligibility"),
                "manifest_summary": {
                    "source_version": (dataset.manifest or {}).get("source_version"),
                    "transformation_version": (dataset.manifest or {}).get(
                        "transformation_version"
                    ),
                    "feature_schema_version": (dataset.manifest or {}).get(
                        "feature_schema_version"
                    ),
                    "dataset_checksum": (dataset.manifest or {}).get("dataset_checksum"),
                    "included_observation_count": (dataset.manifest or {}).get(
                        "included_observation_count"
                    ),
                    "excluded_count": (dataset.manifest or {}).get("excluded_count"),
                },
            }
            if summary["status"] != "ready":
                entry["baseline"] = {
                    "status": "insufficient_data",
                    "reason": (
                        "eligibility gates not met — see eligibility.reasons; "
                        "gates were NOT relaxed"
                    ),
                }
            else:
                entry["baseline"] = evaluate_target(session, settings, target_key, summary)
            results[target_key] = entry

    report = {
        "evidence_class_note": (
            "Counts/audits describe EXPERIMENTAL stored records. Model "
            "metrics (when present) are computational evaluations; "
            "synthetic datasets are flagged and prove nothing scientifically."
        ),
        "targets": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    for target_key, entry in sorted(results.items()):
        audit = entry["audit"]
        print(
            f"{target_key}: dataset={entry['dataset_status']} "
            f"raw={audit['raw_measurement_count']} "
            f"eligible_polymer={audit['eligible_pet_polymer_count']} "
            f"baseline={entry['baseline']['status']}"
        )
    print(f"Report written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
