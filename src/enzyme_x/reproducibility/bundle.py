"""Research-bundle export and replay verification (Phase 7, §8).

A bundle is a JSON document capturing everything needed to *inspect and
replay* a historical training run: run configuration (feature config, split
strategy, hyperparameters, seed), the exact dataset version (with
observation experiment ids and dataset checksum), registered-model lineage
and artifact checksums, evaluation metrics, and the software environment.

Bundles deliberately exclude model weights and raw sequences: artifacts are
referenced by path + SHA-256 so a bundle stays small and shareable.

Replay semantics are reported honestly: ``verify_run_bundle`` checks that
every referenced object still exists and matches its checksum. Re-running
training with the recorded configuration reproduces results *approximately*
(numerically similar), not bit-exactly, across library/hardware versions.
"""

from __future__ import annotations

import platform
import sys
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x import __version__
from enzyme_x.config import Settings
from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.core.security import confined_path, sha256_file
from enzyme_x.database.prediction_models import (
    DatasetObservation,
    PredictionDataset,
    RegisteredModel,
    TrainingRun,
)

_BUNDLE_SCHEMA = "enzyme-x/research-bundle@1"
_MAX_EXPERIMENT_IDS = 10000


def _package_version(name: str) -> str | None:
    try:
        import importlib.metadata

        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_run_bundle(session: Session, settings: Settings, run_id: str) -> dict[str, Any]:
    """Build the reproducibility bundle for one training run."""
    run = session.get(TrainingRun, run_id)
    if run is None:
        raise NotFoundError("TrainingRun", run_id)
    dataset = session.get(PredictionDataset, run.dataset_id)
    models = session.query(RegisteredModel).filter(RegisteredModel.run_id == run.id).all()
    experiment_ids: list[str] = []
    truncated = False
    if dataset is not None:
        rows = (
            session.query(DatasetObservation.experiment_id)
            .filter(
                DatasetObservation.dataset_id == dataset.id,
                DatasetObservation.experiment_id.is_not(None),
            )
            .order_by(DatasetObservation.row_index)
            .limit(_MAX_EXPERIMENT_IDS + 1)
            .all()
        )
        experiment_ids = [str(r[0]) for r in rows[:_MAX_EXPERIMENT_IDS] if r[0]]
        truncated = len(rows) > _MAX_EXPERIMENT_IDS

    bundle: dict[str, Any] = {
        "schema": _BUNDLE_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "enzyme_x_version": __version__,
        "run": {
            "id": run.id,
            "run_key": run.run_key,
            "target_key": run.target_key,
            "model_key": run.model_key,
            "feature_config_id": run.feature_config_id,
            "split_strategy": run.split_strategy,
            "target_transform": run.target_transform,
            "seed": run.seed,
            "hyperparameters": _jsonable(run.hyperparameters),
            "status": run.status,
            "n_neighbors": run.n_neighbors,
            "artifact_checksum": run.artifact_checksum,
            "artifact_path": run.artifact_path,
            "created_at": run.created_at.isoformat() if run.created_at else None,
            "metrics": _jsonable(run.metrics),
            "cv_summary": _jsonable(run.cv_summary),
            "uncertainty_summary": _jsonable(run.uncertainty_summary),
        },
        "dataset": None,
        "dataset_experiment_ids": experiment_ids,
        "dataset_experiment_ids_truncated": truncated,
        "registered_models": [
            {
                "id": m.id,
                "model_key": m.model_key,
                "version": m.version,
                "status": m.status,
                "target_key": m.target_key,
                "artifact_path": m.artifact_path,
                "artifact_checksum": m.artifact_checksum,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in models
        ],
        "environment": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": {
                name: _package_version(name)
                for name in ("numpy", "scipy", "scikit-learn", "pandas", "catboost", "xgboost")
            },
            "seeds": {"training_seed": run.seed, "note": "split/data seeds derive from run seed"},
        },
        "notes": [
            "Model weights are referenced by path+SHA-256, not embedded.",
            "Replay is numerically similar across library/hardware versions, not bit-exact.",
            "Predictions in this bundle's lineage are computational estimates, not measurements.",
        ],
    }
    if dataset is not None:
        bundle["dataset"] = {
            "id": dataset.id,
            "target_key": dataset.target_key,
            "version": dataset.version,
            "status": dataset.status,
            "observation_count": dataset.observation_count,
            "raw_experiment_count": dataset.raw_experiment_count,
            "protein_count": dataset.protein_count,
            "publication_count": dataset.publication_count,
            "cluster_count": dataset.cluster_count,
            "aggregation_method": dataset.aggregation_method,
            "artifact_checksum": dataset.artifact_checksum,
            "eligibility": _jsonable(dataset.eligibility),
            "summary": _jsonable(dataset.summary),
            "is_synthetic": dataset.is_synthetic,
        }
    return bundle


def verify_run_bundle(
    session: Session, settings: Settings, bundle: dict[str, Any]
) -> dict[str, Any]:
    """Replay check: every referenced object exists and checksums match.

    Returns ``replayable`` (all references resolve), ``exact`` (always False:
    cross-environment replay is numerically similar, not bit-exact), plus a
    list of issues and notes.
    """
    issues: list[str] = []
    run_info = bundle.get("run") or {}
    run = session.get(TrainingRun, str(run_info.get("id") or ""))
    if run is None:
        return {
            "replayable": False,
            "exact": False,
            "issues": [f"training run {run_info.get('id')!r} not found in this database"],
            "notes": ["Bundle may come from a different Enzyme-X database."],
        }

    dataset_info = bundle.get("dataset") or {}
    dataset = session.get(PredictionDataset, str(dataset_info.get("id") or ""))
    if dataset is None:
        issues.append(f"dataset {dataset_info.get('id')!r} not found (version missing)")
    else:
        if dataset.id != run.dataset_id:
            issues.append("bundle dataset does not match the run's dataset_id")
        if dataset.observation_count != dataset_info.get("observation_count"):
            issues.append(
                f"dataset observation_count drift: bundle={dataset_info.get('observation_count')} "
                f"db={dataset.observation_count}"
            )
        if dataset.artifact_checksum != dataset_info.get("artifact_checksum"):
            issues.append("dataset checksum differs from bundle (dataset was rebuilt?)")

    for model_info in bundle.get("registered_models") or []:
        path_text = model_info.get("artifact_path")
        expected = model_info.get("artifact_checksum") or run.artifact_checksum
        if not path_text:
            issues.append(f"model {model_info.get('model_key')} has no artifact path in bundle")
            continue
        try:
            path = confined_path(settings.data_dir, str(path_text))
        except Exception:  # noqa: BLE001
            issues.append(f"model {model_info.get('model_key')} artifact path escapes data dir")
            continue
        if not path.is_file():
            issues.append(f"model {model_info.get('model_key')} artifact missing: {path_text}")
        elif expected and sha256_file(path).lower() != str(expected).lower():
            issues.append(f"model {model_info.get('model_key')} artifact checksum mismatch")

    return {
        "replayable": not issues,
        "exact": False,
        "run_id": run.id,
        "dataset_id": dataset.id if dataset else None,
        "issues": issues,
        "notes": [
            "Re-running `enzyme-x prediction train` with this bundle's "
            "dataset/config/seed reproduces metrics within numerical tolerance.",
            "GPU/library differences may shift results slightly; the locked-test "
            "protocol (Phase 3) still applies on replay.",
        ],
    }
