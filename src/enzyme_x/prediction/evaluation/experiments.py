"""Unified experiment manifests + equivalence-aware comparison (Sprint 5F).

An experiment manifest binds a training run to its dataset version and
checksum, feature configuration, split protocol, hyperparameters, seed,
hardware and metrics — the same identity the run_key already commits to,
presented as one auditable document. Failed runs keep manifests too.

Comparison is *equivalence-checked*: two runs are only comparable when
dataset version+checksum, target, canonical unit, split strategy,
feature configuration and row population match. Champion promotion
across non-equivalent protocols is refused by construction (the checker
reports the differences; callers must not promote).
"""

from __future__ import annotations

from typing import Any

from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.manifest import build_experiment_manifest, canonical_sha256
from enzyme_x.prediction.evaluation.metrics import regression_metrics  # noqa: F401  (re-export convenience)


def build_run_experiment_manifest(
    *,
    run_summary: dict[str, Any],
    dataset_manifest: dict[str, Any],
    dataset_id: str,
    dataset_version: Any,
    dataset_checksum: str | None,
    target_key: str,
    target_unit: str | None = None,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One sealed manifest for a completed (or failed) training run."""
    manifest = build_experiment_manifest(
        experiment_id=str(run_summary.get("run_id") or run_summary.get("id") or "unknown-run"),
        operation="prediction_training",
        config={
            "target_key": target_key,
            "target_unit": target_unit,
            "model_key": run_summary.get("model_key"),
            "feature_config_id": run_summary.get("feature_config_id"),
            "split_strategy": run_summary.get("split_strategy"),
            "target_transform": run_summary.get("target_transform"),
            "seed": run_summary.get("seed"),
            "hyperparameters": run_summary.get("hyperparameters") or {},
            "run_key": run_summary.get("run_key"),
            "status": run_summary.get("status"),
        },
        dataset={
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "dataset_checksum": dataset_checksum,
            "manifest": dataset_manifest,
        },
        models=[
            {
                "model_key": run_summary.get("model_key"),
                "is_synthetic_dataset": bool(run_summary.get("is_synthetic")),
            }
        ],
        seed=run_summary.get("seed") if isinstance(run_summary.get("seed"), int) else None,
        outputs={
            "artifact_path": run_summary.get("artifact_path"),
            "artifact_checksum": run_summary.get("artifact_checksum"),
        },
        metrics={
            "oof": run_summary.get("oof_metrics") or run_summary.get("metrics") or {},
            "cv_summary": run_summary.get("cv_summary") or {},
            "uncertainty": run_summary.get("uncertainty_summary") or {},
        },
        warnings=list(run_summary.get("warnings") or []),
        failures=[run_summary["error"]] if run_summary.get("error") else [],
    )
    manifest["hardware"] = hardware if hardware is not None else discover_hardware()
    manifest["manifest_sha256"] = canonical_sha256(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    )
    return manifest


def _identity_fields(manifest: dict[str, Any]) -> dict[str, Any]:
    config = manifest.get("config") or {}
    dataset = manifest.get("dataset") or {}
    return {
        "dataset_id": dataset.get("dataset_id"),
        "dataset_version": dataset.get("dataset_version"),
        "dataset_checksum": dataset.get("dataset_checksum"),
        "target_key": config.get("target_key"),
        "target_unit": config.get("target_unit"),
        "split_strategy": config.get("split_strategy"),
        "feature_config_id": config.get("feature_config_id"),
        "n_rows": ((dataset.get("manifest") or {}).get("included_observation_count")),
    }


def compare_manifests(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Equivalence check between two experiment manifests."""
    fa, fb = _identity_fields(a), _identity_fields(b)
    checks: dict[str, dict[str, Any]] = {}
    differences: list[str] = []
    for field in (
        "dataset_id",
        "dataset_version",
        "dataset_checksum",
        "target_key",
        "target_unit",
        "split_strategy",
        "feature_config_id",
        "n_rows",
    ):
        equal = fa.get(field) == fb.get(field)
        checks[field] = {"a": fa.get(field), "b": fb.get(field), "equal": equal}
        if not equal:
            differences.append(field)
    comparable = all(
        c["equal"] for c in checks.values() if c["a"] is not None and c["b"] is not None
    )
    incomparable_reason = None if comparable else "protocols differ in: " + ", ".join(differences)
    return {
        "comparable": comparable,
        "differences": differences,
        "checks": checks,
        "incomparable_reason": incomparable_reason,
        "champion_promotion_allowed": comparable,
        "note": (
            "champion promotion across non-equivalent protocols is refused; "
            "hyperparameters/seeds may differ freely within equivalence"
        ),
    }


def summarise_run_identity(run_summary: dict[str, Any]) -> dict[str, Any]:
    """Lightweight identity projection of a run summary (for comparisons)."""
    return {
        "run_id": run_summary.get("id") or run_summary.get("run_id"),
        "model_key": run_summary.get("model_key"),
        "feature_config_id": run_summary.get("feature_config_id"),
        "split_strategy": run_summary.get("split_strategy"),
        "target_transform": run_summary.get("target_transform"),
        "seed": run_summary.get("seed"),
        "dataset_id": (run_summary.get("dataset") or {}).get("id"),
        "dataset_version": (run_summary.get("dataset") or {}).get("version"),
        "status": run_summary.get("status"),
        "oof_metrics": run_summary.get("oof_metrics")
        or (run_summary.get("metrics") or {}).get("oof"),
        "is_synthetic": bool(run_summary.get("is_synthetic")),
    }
