"""Multimodal feature ablation / representation benchmark (Sprint 2/3, Phase J).

For every registered target this harness:

1. builds the versioned dataset with the existing builder (eligibility
   gates are **never** relaxed — ineligible targets report exact counts);
2. assembles feature blocks (conditions / sequence descriptors /
   embeddings / structural) with ``assemble_matrix``;
3. evaluates each available block alone and all blocks fused, under
   **identical** sequence-cluster GroupKFold splits (dummy / Ridge /
   RandomForest), so block comparisons are apples-to-apples;
4. writes a JSON report with per-group metrics, the fusion manifest
   (block boundaries) and precise blockers for anything unavailable.

No numbers are fabricated: if the corpus is too small, embeddings were
never generated, or no leakage-safe split exists, the report says so
explicitly. Synthetic datasets are flagged ``evidence_class: synthetic``.

Usage:
    PYTHONPATH=src python3 scripts/multimodal_ablation.py [--out PATH]
Environment: ENZYME_X_DATA_DIR / ENZYME_X_DATABASE_URL as usual.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from enzyme_x.config import Settings  # noqa: E402
from enzyme_x.database.models import Base, Experiment  # noqa: E402
from enzyme_x.database.prediction_models import PredictionDataset  # noqa: E402
from enzyme_x.database.session import create_engine_and_sessionmaker  # noqa: E402
from enzyme_x.datasets.audit import audit_by_target  # noqa: E402
from enzyme_x.prediction.data.builder import load_dataset_rows  # noqa: E402
from enzyme_x.prediction.data.conditions import CONDITION_NUMERIC_FEATURES  # noqa: E402
from enzyme_x.prediction.features.matrix import assemble_matrix  # noqa: E402
from enzyme_x.prediction.service import PredictionService  # noqa: E402
from enzyme_x.prediction.targets.registry import (  # noqa: E402
    TARGET_REGISTRY,
)
from enzyme_x.protein_intelligence.consolidation.multimodal import fuse_groups  # noqa: E402

MODELS = ("dummy_mean", "ridge", "random_forest")


def _estimator(model_key: str) -> Any:
    if model_key == "dummy_mean":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyRegressor()),
            ]
        )
    if model_key == "ridge":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=2)),
        ]
    )


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    if len(y_true) == 0:
        return {"mae": None, "rmse": None}
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
    }


def evaluate_groups(
    groups: dict[str, np.ndarray],
    y: np.ndarray,
    clusters: np.ndarray,
    *,
    models: tuple[str, ...] = MODELS,
) -> dict[str, Any]:
    """Evaluate each numeric block + fused matrix on identical cluster splits."""
    groups = {k: np.asarray(v, dtype=float) for k, v in groups.items() if v.size}
    unique_clusters = sorted({str(c) for c in clusters})
    if len(unique_clusters) < 3 or len(y) < 6:
        return {
            "status": "insufficient_for_grouped_evaluation",
            "reason": (
                f"n={len(y)}, clusters={len(unique_clusters)}; grouped ablation "
                "requires >=6 observations and >=3 sequence clusters"
            ),
            "n_observations": int(len(y)),
            "n_clusters": len(unique_clusters),
        }
    splits = list(GroupKFold(n_splits=3).split(np.zeros(len(y)), y, groups=clusters))

    def run(x: np.ndarray) -> dict[str, Any]:
        per_model: dict[str, Any] = {}
        for model_key in models:
            oof = np.full(len(y), np.nan)
            for train_idx, test_idx in splits:
                if len(train_idx) == 0 or len(test_idx) == 0:
                    continue
                est = _estimator(model_key)
                est.fit(x[train_idx], y[train_idx])
                oof[test_idx] = est.predict(x[test_idx])
            mask = ~np.isnan(oof)
            per_model[model_key] = {
                "metrics": _metrics(y[mask], oof[mask]) if mask.any() else None,
                "covered": int(mask.sum()),
            }
        return per_model

    results: dict[str, Any] = {name: run(arr) for name, arr in sorted(groups.items())}
    fused = fuse_groups(groups, strategy="concat_with_manifest")
    fusion_manifest = fused["manifest"]
    results["__fused__"] = run(np.asarray(fused["matrix"], dtype=float))
    return {
        "status": "evaluated",
        "n_observations": int(len(y)),
        "n_clusters": len(unique_clusters),
        "splits": "sequence_cluster_groupkfold3_identical_across_groups",
        "groups": {
            name: {"shape": [int(s) for s in arr.shape]} for name, arr in sorted(groups.items())
        },
        "fusion_manifest": fusion_manifest,
        "models": results,
    }


def _numeric_block(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if not columns:
        return np.zeros((len(frame), 0))
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    return numeric.to_numpy(dtype=float)


def evaluate_target(
    session: Any,
    settings: Settings,
    target_key: str,
    audit: dict[str, Any] | None = None,
    service: PredictionService | None = None,
) -> dict[str, Any]:
    """Build → assemble blocks → ablate. Blockers are data, not exceptions."""
    service = service or PredictionService(session, settings=settings)
    built = service.build_dataset(target_key)
    status = str(built.get("status") or "")
    if status != "ready" or not built.get("id"):
        return {
            "status": "not_eligible",
            "dataset_status": status,
            "eligibility": built.get("eligibility"),
            "audit": audit or {},
            "note": "eligibility gates not met — gates were NOT relaxed",
        }
    dataset = session.get(PredictionDataset, built["id"])
    rows = load_dataset_rows(session, settings, dataset)
    y = np.array([float(r["y"]) for r in rows], dtype=float)
    clusters = np.array([str(r.get("cluster_key")) for r in rows])
    evidence_class = "synthetic" if built.get("is_synthetic") else "experimental_data"

    block_names = ["conditions", "descriptors"]
    has_embedding = any(r.get("embedding") is not None for r in rows)
    has_structure = any(r.get("structure") is not None for r in rows)
    if has_embedding:
        block_names.append("embedding")
    if has_structure:
        block_names.append("structural")
    frame, block_columns = assemble_matrix(rows, blocks=block_names)

    groups: dict[str, np.ndarray] = {}
    unavailable: dict[str, str] = {}
    for block_name in block_names:
        cols = list(block_columns.get(block_name, []))
        if block_name == "conditions":
            cols = [c for c in cols if c[5:] in CONDITION_NUMERIC_FEATURES]
        if cols:
            groups[block_name] = _numeric_block(frame, cols)
    if not has_embedding:
        unavailable["embedding"] = (
            "no stored embeddings joined to this dataset; generate embeddings "
            "first (embeddings generate) — block absent, not zero-filled"
        )
    if not has_structure:
        unavailable["structural"] = (
            "no structural features joined to this dataset; extract structural "
            "features first (structures features) — block absent, not zero-filled"
        )
    if not groups:
        return {
            "status": "insufficient_for_grouped_evaluation",
            "reason": "no numeric feature blocks available for ablation",
            "evidence_class": evidence_class,
            "unavailable_blocks": unavailable,
        }
    ablation = evaluate_groups(groups, y, clusters)
    ablation["evidence_class"] = evidence_class
    ablation["unavailable_blocks"] = unavailable
    ablation["dataset_id"] = dataset.id
    return ablation


def main() -> int:
    parser = argparse.ArgumentParser(description="Enzyme-X multimodal ablation (Sprint 2/3)")
    parser.add_argument("--out", default="hpc/reports/multimodal_ablation.json")
    args = parser.parse_args()

    settings = Settings()
    engine, factory = create_engine_and_sessionmaker(settings)
    Base.metadata.create_all(engine)
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "ablation": "feature-block ablation under identical sequence-cluster splits",
        "targets": {},
    }
    with factory() as session:
        experiments = list(session.query(Experiment).all())
        audit = audit_by_target(experiments)
        service = PredictionService(session, settings=settings)
        service.register_targets()
        # Disabled targets are *registered* (so the endpoint audit can name and propose them)
        # but never evaluated: building one would fail by design.
        for target_key in sorted(key for key, target in TARGET_REGISTRY.items() if target.enabled):
            try:
                report["targets"][target_key] = evaluate_target(
                    session, settings, target_key, audit=audit.get(target_key), service=service
                )
            except Exception as exc:  # noqa: BLE001 - one target must not kill the report
                report["targets"][target_key] = {"status": "error", "error": str(exc)}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    for target_key, entry in sorted(report["targets"].items()):
        print(f"{target_key}: {entry.get('status')} evidence={entry.get('evidence_class', 'n/a')}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
