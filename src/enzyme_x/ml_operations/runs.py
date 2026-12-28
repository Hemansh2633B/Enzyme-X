"""Training orchestration: approved configurations, planning, execution, inspection.

Every run goes through `PredictionService.train_runs`, so the M7 layer adds no
fitting code. What it adds is the contract around the call: an explicit approved
configuration (no implicit dataset rebuild, no unregistered model), a budget and
approval gate, a seed sweep so a single seed can never become the result, a frozen
locked-test protocol, and a report that states provenance, runtime and limitations.
"""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import Field, ValidationError, field_validator

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.ml_operations.budget import (
    MlBudget,
    budget_violations,
    enforce_budget,
    estimate_training_cost,
    needs_approval,
    require_approval,
)
from enzyme_x.ml_operations.datasets import (
    SPLIT_STRATEGIES,
    load_frame,
    resolve_dataset,
)
from enzyme_x.ml_operations.envelope import (
    ClaimClass,
    OperationOutcome,
    OperationStatus,
    default_ml_store,
    failed,
    outcome,
    unavailable,
)
from enzyme_x.ml_operations.semantics import (
    ML_OPERATIONS_VERSION,
    DataProvenance,
    LockedTestDenied,
    LockedTestProtocol,
    MlError,
    SelectionBasis,
    data_provenance,
    guard_no_eligibility_override,
    provenance_note,
    summarise_seeds,
    target_snapshot,
    verify_locked_test_protocol,
)
from enzyme_x.prediction.features.groups import (
    FEATURE_CONFIGURATIONS,
    get_feature_configuration,
    list_feature_configurations,
)
from enzyme_x.prediction.models.catalog import MODEL_CATALOG, is_available, list_model_specs
from enzyme_x.prediction.service import library_versions
from enzyme_x.prediction.targets.registry import get_target, list_targets

ALLOWED_TRANSFORMS: tuple[str, ...] = ("identity", "log1p")
PREDICTED_LABEL_MARKERS: tuple[str, ...] = ("predicted", "imputed_label", "model_generated")
PREDICTED_LABEL_SOURCES: frozenset[str] = frozenset(
    {"prediction", "predicted", "model", "model_generated", "imputed_label", "synthetic_label"}
)


class ApprovedTrainingConfig(NormalizedModel):
    """One reviewed training request.

    This is the only shape the executor accepts: models and feature configurations
    must be registered, the dataset must be named explicitly, and seeds are a list so
    a single seed cannot stand in for a result.
    """

    target_key: str
    dataset_id: str
    model_keys: list[str]
    feature_config_ids: list[str]
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44])
    split_strategy: str = "sequence_cluster"
    target_transform: str = "identity"
    n_splits: int = 5
    alpha: float = 0.1
    purpose: str = ""
    approval_reference: str | None = None

    @field_validator("target_key", "dataset_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("must not be empty")
        return value.strip()

    @field_validator("model_keys")
    @classmethod
    def _known_models(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one model key is required")
        unknown = [key for key in value if key not in MODEL_CATALOG]
        if unknown:
            raise ValueError(f"unknown model key(s) {unknown}; registered: {sorted(MODEL_CATALOG)}")
        return list(dict.fromkeys(value))

    @field_validator("feature_config_ids")
    @classmethod
    def _known_configs(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one feature configuration is required")
        unknown = [key for key in value if get_feature_configuration(key) is None]
        if unknown:
            raise ValueError(
                f"unknown feature configuration(s) {unknown}; registered: "
                f"{sorted(FEATURE_CONFIGURATIONS)}"
            )
        return list(dict.fromkeys(value))

    @field_validator("seeds")
    @classmethod
    def _seeds(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("at least one seed is required")
        unique = list(dict.fromkeys(int(seed) for seed in value))
        return unique

    @field_validator("split_strategy")
    @classmethod
    def _strategy(cls, value: str) -> str:
        if value not in SPLIT_STRATEGIES:
            raise ValueError(f"split_strategy must be one of {list(SPLIT_STRATEGIES)}")
        return value

    @field_validator("target_transform")
    @classmethod
    def _transform(cls, value: str) -> str:
        if value not in ALLOWED_TRANSFORMS:
            raise ValueError(f"target_transform must be one of {list(ALLOWED_TRANSFORMS)}")
        return value

    @field_validator("n_splits")
    @classmethod
    def _folds(cls, value: int) -> int:
        if int(value) < 2:
            raise ValueError("n_splits must be at least 2")
        return int(value)

    def plan_signature(self) -> dict[str, Any]:
        return {
            "target_key": self.target_key,
            "dataset_id": self.dataset_id,
            "model_keys": sorted(self.model_keys),
            "feature_config_ids": sorted(self.feature_config_ids),
            "seeds": sorted(self.seeds),
            "split_strategy": self.split_strategy,
            "target_transform": self.target_transform,
            "n_splits": self.n_splits,
        }


class Approval(NormalizedModel):
    """Who allowed a larger request, and why."""

    reviewer: str
    reference: str
    rationale: str = ""

    @field_validator("reviewer", "reference")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("must not be empty")
        return value.strip()


def guard_experimental_labels(rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse rows whose label came from a model rather than a measurement."""
    offenders: list[str] = []
    for row in rows:
        source = str(row.get("y_source") or row.get("label_source") or "").lower()
        if source in PREDICTED_LABEL_SOURCES:
            offenders.append(str(row.get("row_index")))
            continue
        for marker in PREDICTED_LABEL_MARKERS:
            if row.get(marker):
                offenders.append(str(row.get("row_index")))
                break
    if offenders:
        raise MlError(
            "refusing to train on predicted or generated labels; offending row indexes: "
            f"{offenders[:10]}"
        )


def coerce_config(config: Any) -> tuple[ApprovedTrainingConfig | None, str | None]:
    """Accept an approved configuration or a raw mapping, and say why it was rejected."""
    if isinstance(config, ApprovedTrainingConfig):
        return config, None
    try:
        return ApprovedTrainingConfig.model_validate(config), None
    except ValidationError as exc:
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first.get("loc", ()))
        return None, f"{location}: {first.get('msg')}"


def _hardware() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# catalogue
# ---------------------------------------------------------------------------


def training_catalogue(service: Any, *, target_key: str | None = None) -> OperationOutcome:
    """Everything a caller may legitimately pick from, with availability flags."""
    models = []
    for spec in list_model_specs():
        models.append(
            {
                "key": spec.key,
                "name": spec.name,
                "family": spec.family,
                "optional": bool(spec.optional),
                "available": bool(is_available(spec.key)),
                "requires_scaling": bool(spec.requires_scaling),
                "description": spec.description,
            }
        )
    targets = []
    for target in list_targets() if not target_key else [get_target(target_key)]:
        if target is None:
            continue
        targets.append(
            {
                "target_key": target.id,
                "name": target.name,
                "canonical_unit": target.canonical_unit,
                "permitted_transformations": list(target.permitted_transformations),
                "enabled": target.enabled,
            }
        )
    datasets = service.list_datasets(target_key) if target_key else []
    settings = service.settings
    warnings: list[str] = []
    unavailable_models = [item["key"] for item in models if not item["available"]]
    if unavailable_models:
        warnings.append(
            f"optional dependencies are not installed for {len(unavailable_models)} model(s): "
            f"{unavailable_models}"
        )
    return outcome(
        "training.catalogue",
        result={
            "targets": targets,
            "models": models,
            "feature_configurations": [
                {
                    "id": config.id,
                    "name": config.name,
                    "blocks": list(config.blocks),
                    "description": getattr(config, "description", ""),
                }
                for config in list_feature_configurations()
            ],
            "split_strategies": list(SPLIT_STRATEGIES),
            "target_transforms": list(ALLOWED_TRANSFORMS),
            "datasets": [
                {
                    "dataset_id": item["id"],
                    "version": item["version"],
                    "status": item["status"],
                    "is_synthetic": item["is_synthetic"],
                    "n_rows": item["observation_count"],
                }
                for item in datasets
            ],
            "budget": MlBudget.from_settings(settings).describe(),
            "locked_test_enabled": bool(getattr(settings, "ml_locked_test_enabled", False)),
            "default_seeds": [int(getattr(settings, "prediction_random_seed", 42))],
        },
        status=OperationStatus.OK,
        warnings=warnings,
        parameters={"target_key": target_key},
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        limitations=[
            "this lists what is registered, not what is scientifically adequate: a baseline "
            "model is required before any improvement claim",
            "optional families reported unavailable cannot be trained until the dependency is "
            "installed",
        ],
        provenance={"ml_operations_version": ML_OPERATIONS_VERSION},
    )


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


def _validate_target_transform(target_key: str, target_transform: str) -> None:
    target = get_target(target_key)
    if target is None:
        raise MlError(f"unknown prediction target {target_key!r}")
    if target_transform == "log1p" and "log1p" not in target.permitted_transformations:
        raise MlError(
            f"target {target_key!r} does not permit a log1p transformation "
            f"(permitted: {list(target.permitted_transformations)})"
        )


def plan_training(
    service: Any,
    config: ApprovedTrainingConfig | Mapping[str, Any],
    *,
    budget: MlBudget | None = None,
) -> OperationOutcome:
    """Check a request against the dataset, the registry and the budget. No fitting."""
    raw = (
        config.model_dump(mode="json")
        if isinstance(config, ApprovedTrainingConfig)
        else dict(config)
    )
    guard_no_eligibility_override(raw)
    approved, invalid = coerce_config(config)
    if approved is None:
        return unavailable(
            "training.plan",
            f"the request is not an approved training configuration — {invalid}",
            hints=[
                "supply target_key, dataset_id, model_keys, feature_config_ids and seeds; the "
                "schema rejects unknown model/configuration keys"
            ],
            parameters={"request": sorted(raw)},
        )
    config = approved
    budget = budget or MlBudget.from_settings(service.settings)
    try:
        _validate_target_transform(config.target_key, config.target_transform)
        frame = load_frame(service, config.target_key, dataset_id=config.dataset_id)
    except (MlError, EnzymeXError) as exc:
        return unavailable(
            "training.plan",
            str(exc),
            hints=["inspect the dataset version and the available feature blocks"],
            parameters=config.plan_signature(),
        )
    selectable = [key for key in config.model_keys if is_available(key)]
    estimate = estimate_training_cost(
        models=selectable,
        feature_configs=config.feature_config_ids,
        seeds=config.seeds,
        n_splits=config.n_splits,
        n_rows=frame.n_rows,
        family_factors={key: _family_factor(key) for key in config.model_keys},
    )
    violations = budget_violations(budget, estimate)
    approval_required = needs_approval(budget, estimate)
    provenance = data_provenance(is_synthetic=frame.is_synthetic)
    warnings: list[str] = []
    if not selectable:
        warnings.append("none of the requested models has its optional dependency installed")
    if len(config.seeds) < budget.min_seeds_for_selection:
        warnings.append(
            f"{len(config.seeds)} seed(s) requested but {budget.min_seeds_for_selection} are "
            "required before any selection claim; the runs may still be executed as a pilot"
        )
    if config.split_strategy == "random":
        warnings.append(
            "a random split is diagnostic only; related proteins can straddle the split"
        )
    if provenance is DataProvenance.SYNTHETIC_FIXTURE:
        warnings.append(provenance_note(provenance))
    status = OperationStatus.OK
    if violations:
        status = OperationStatus.FAILED
    elif not selectable or frame.n_rows < 3:
        status = OperationStatus.PARTIAL
    return outcome(
        "training.plan",
        result={
            "approved_config": config.model_dump(mode="json"),
            "dataset": frame.describe(),
            "selectable_models": selectable,
            "skipped_models": [key for key in config.model_keys if key not in selectable],
            "cost_estimate": estimate.describe(),
            "budget": budget.describe(),
            "budget_violations": violations,
            "approval_required": approval_required,
            "executes_anything": False,
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=status,
        warnings=warnings,
        parameters=config.plan_signature(),
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[config.dataset_id],
        checksums={"dataset_checksum": str(frame.dataset_checksum or "")},
        limitations=[
            "runtime is an estimate from rows x folds x family factor; only a run records the "
            "real duration",
            "planning does not create a dataset version and does not fit a model",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": frame.dataset_checksum,
        },
    )


_FAMILY_FACTORS = {
    "baseline": 0.05,
    "linear": 0.2,
    "tree_ensemble": 1.0,
    "boosting": 1.5,
    "svm_kernel": 1.2,
    "gaussian_process": 3.0,
    "multi_task": 2.0,
}


def _family_factor(model_key: str) -> float:
    spec = MODEL_CATALOG.get(model_key)
    return _FAMILY_FACTORS.get(spec.family if spec else "", 1.0)


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


def _fold_metrics(service: Any, run_id: str) -> list[dict[str, Any]]:
    detail = service.get_run(run_id)
    split_summary = detail.get("split_summary") or {}
    folds = split_summary.get("fold_metrics")
    if isinstance(folds, list):
        return [fold for fold in folds if isinstance(fold, dict)]
    oof = detail.get("oof_metrics") or {}
    return [oof] if oof else []


def execute_training(
    service: Any,
    config: ApprovedTrainingConfig | Mapping[str, Any],
    *,
    budget: MlBudget | None = None,
    approval: Approval | Mapping[str, Any] | None = None,
    locked_test_protocol: LockedTestProtocol | Mapping[str, Any] | None = None,
    locked_test_checksum: str | None = None,
    operator_locked_test: bool = False,
) -> OperationOutcome:
    """Run an approved configuration through the prediction service.

    Refusals come back as typed outcomes, not exceptions, except for the guard cases
    that must never look like a scientific result: an eligibility override, a budget
    breach, an unapproved large request, or locked-test access without a frozen
    protocol.
    """
    raw = (
        config.model_dump(mode="json")
        if isinstance(config, ApprovedTrainingConfig)
        else dict(config)
    )
    guard_no_eligibility_override(raw)
    approved, invalid = coerce_config(config)
    if approved is None:
        return unavailable(
            "training.execute",
            f"the request is not an approved training configuration — {invalid}",
            hints=["call training.plan first and pass the configuration it validated"],
            parameters={"request": sorted(raw)},
        )
    config = approved
    budget = budget or MlBudget.from_settings(service.settings)
    _validate_target_transform(config.target_key, config.target_transform)
    try:
        stored = resolve_dataset(service, config.target_key, config.dataset_id)
        frame = load_frame(service, config.target_key, dataset_id=config.dataset_id)
    except EnzymeXError as exc:
        return unavailable(
            "training.execute",
            f"the approved dataset cannot be used: {exc}",
            hints=["inspect the dataset version and rebuild it if it is not ready"],
            parameters=config.plan_signature(),
        )
    if stored.id != config.dataset_id:
        raise MlError(
            "the approved configuration named a different dataset than the one resolved; "
            "refusing to train on a dataset the caller did not approve"
        )
    guard_experimental_labels(frame.rows)
    selectable = [key for key in config.model_keys if is_available(key)]
    estimate = estimate_training_cost(
        models=selectable,
        feature_configs=config.feature_config_ids,
        seeds=config.seeds,
        n_splits=config.n_splits,
        n_rows=frame.n_rows,
        family_factors={key: _family_factor(key) for key in config.model_keys},
    )
    enforce_budget(budget, estimate)
    approval_record = (
        approval.model_dump(mode="json") if isinstance(approval, Approval) else approval
    )
    approval_required = require_approval(budget, estimate, approval=approval_record)

    protocol: LockedTestProtocol | None = None
    if locked_test_protocol is not None:
        protocol = (
            locked_test_protocol
            if isinstance(locked_test_protocol, LockedTestProtocol)
            else LockedTestProtocol.model_validate(locked_test_protocol)
        )
        if protocol.dataset_id != config.dataset_id or protocol.target_key != config.target_key:
            raise LockedTestDenied(
                "the locked-test protocol names a different dataset or target than this request"
            )
        verify_locked_test_protocol(
            protocol,
            expected_checksum=locked_test_checksum or protocol.protocol_id,
            operator_enabled=operator_locked_test,
        )

    if not selectable:
        return unavailable(
            "training.execute",
            "no requested model is installed; nothing was trained",
            hints=["install the optional dependency or pick an available model family"],
            parameters=config.plan_signature(),
        )

    seed_summaries: dict[int, list[dict[str, Any]]] = {}
    run_records: list[dict[str, Any]] = []
    seed_runtimes: dict[int, float] = {}
    warnings: list[str] = []
    for seed in config.seeds:
        started = time.perf_counter()
        try:
            summary = service.train_runs(
                target_key=config.target_key,
                dataset_id=config.dataset_id,
                model_keys=selectable,
                feature_config_ids=config.feature_config_ids,
                split_strategy=config.split_strategy,
                target_transform=config.target_transform,
                seed=int(seed),
                n_splits=int(config.n_splits),
                locked_test_fraction=(
                    float(protocol.locked_test_fraction) if protocol is not None else 0.0
                ),
                evaluate_locked_test=bool(protocol is not None),
                alpha=float(config.alpha),
            )
        except EnzymeXError as exc:
            return failed(
                "training.execute",
                f"seed {seed} failed before producing a run: {exc}",
                parameters={**config.plan_signature(), "failed_seed": seed},
            )
        seed_runtimes[int(seed)] = round(time.perf_counter() - started, 3)
        warnings.extend(str(item) for item in summary.get("warnings") or [])
        if summary.get("status") != "completed":
            reasons = summary.get("reasons") or [summary.get("status")]
            return unavailable(
                "training.execute",
                f"training did not run: {reasons}",
                hints=[
                    "the dataset or split is not estimable; inspect eligibility and leakage "
                    "before retrying"
                ],
                parameters={**config.plan_signature(), "seed": seed},
            )
        fold_rows: list[dict[str, Any]] = []
        for run in summary.get("runs") or []:
            run_id = str(run.get("id"))
            record = {
                "run_id": run_id,
                "seed": int(seed),
                "model_key": run.get("model_key"),
                "feature_config_id": run.get("feature_config_id"),
                "status": run.get("status"),
                "oof_metrics": run.get("oof_metrics"),
                "fold_summary": run.get("fold_summary"),
                "locked_test_metrics": run.get("locked_test_metrics"),
                "artifact_checksum": run.get("artifact_checksum"),
                "artifact_path": run.get("artifact_path"),
                "is_synthetic": run.get("is_synthetic"),
            }
            run_records.append(record)
            if run.get("status") == "failed":
                warnings.append(f"run {run_id} ({run.get('model_key')}) failed: {run.get('error')}")
            fold_rows.extend(_fold_metrics(service, run_id))
        seed_summaries[int(seed)] = fold_rows

    metric_summaries = summarise_seeds(seed_summaries)
    provenance = data_provenance(is_synthetic=frame.is_synthetic)
    settings = service.settings
    limitations = [
        "metrics are cross-validated on this dataset version only; they are not a claim "
        "about unseen enzymes",
        "the locked test, when evaluated, was held out from fitting and selection and is "
        "reported separately",
        "a selection requires several seeds, several metrics and a baseline run",
    ]
    report = {
        "operation": "training.execute",
        "ml_operations_version": ML_OPERATIONS_VERSION,
        "approved_config": config.model_dump(mode="json"),
        "target": target_snapshot(get_target(config.target_key)),
        "dataset": frame.describe(),
        "cost_estimate": estimate.describe(),
        "approval": approval_record,
        "approval_required": approval_required,
        "budget": budget.describe(),
        "locked_test_protocol": protocol.model_dump(mode="json") if protocol else None,
        "locked_test_used_for_selection": False,
        "runs": run_records,
        "metrics": metric_summaries,
        "seed_runtimes_seconds": seed_runtimes,
        "hardware": _hardware(),
        "software": {**library_versions(), "enzyme_x_ml_operations": ML_OPERATIONS_VERSION},
        "data_provenance": provenance.value,
        "provenance_note": provenance_note(provenance),
        "warnings": warnings,
        "limitations": limitations,
    }
    handle = default_ml_store(settings).write_json(
        report,
        kind="ml",
        name=f"training-{config.target_key}-{config.dataset_id[:8]}",
        description="training request report",
    )
    checksums = {
        "dataset_checksum": str(frame.dataset_checksum or ""),
        "report_checksum": handle.checksum,
    }
    if len(config.seeds) < budget.min_seeds_for_selection:
        warnings.append(
            f"{len(config.seeds)} seed(s) executed; a selection claim needs at least "
            f"{budget.min_seeds_for_selection}"
        )
    status = OperationStatus.OK if run_records else OperationStatus.PARTIAL
    return outcome(
        "training.execute",
        result={
            "run_ids": [record["run_id"] for record in run_records],
            "run_count": len(run_records),
            "runs": run_records,
            "metrics": metric_summaries,
            "seed_runtimes_seconds": seed_runtimes,
            "hardware": report["hardware"],
            "cost_estimate": estimate.describe(),
            "approval_required": approval_required,
            "locked_test_protocol_id": protocol.protocol_id if protocol else None,
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=status,
        warnings=warnings,
        artifacts=[handle],
        parameters=config.plan_signature(),
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[record["run_id"] for record in run_records],
        checksums=checksums,
        limitations=limitations,
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": frame.dataset_checksum,
            "report_checksum": handle.checksum,
        },
    )


# ---------------------------------------------------------------------------
# inspection
# ---------------------------------------------------------------------------


def inspect_run(service: Any, run_id: str) -> OperationOutcome:
    """One run's record, seeds, folds, provenance and reproducibility checks."""
    try:
        detail = service.get_run(run_id)
        manifest = service.experiment_manifest(run_id)
    except EnzymeXError as exc:
        return unavailable(
            "run.inspect",
            str(exc),
            hints=["list runs first, then inspect a run id that exists"],
            parameters={"run_id": run_id},
        )
    fold_metrics = _fold_metrics(service, run_id)
    provenance = data_provenance(is_synthetic=bool(detail.get("is_synthetic")))
    warnings: list[str] = []
    if detail.get("status") != "completed":
        warnings.append(f"run status is {detail.get('status')!r}: {detail.get('error')}")
    if detail.get("split_strategy") == "random":
        warnings.append("random split: diagnostic only, not generalization evidence")
    locked = (detail.get("split_summary") or {}).get("locked_test") or {}
    if locked.get("evaluated"):
        warnings.append(
            f"the locked test was evaluated on {locked.get('n_locked')} row(s); it must not be "
            "reused for selection"
        )
    if provenance is DataProvenance.SYNTHETIC_FIXTURE:
        warnings.append(provenance_note(provenance))
    record = {
        "run_id": detail.get("id"),
        "run_key": detail.get("run_key"),
        "target_key": detail.get("target_key"),
        "dataset_id": detail.get("dataset_id"),
        "model_key": detail.get("model_key"),
        "feature_config_id": detail.get("feature_config_id"),
        "split_strategy": detail.get("split_strategy"),
        "target_transform": detail.get("target_transform"),
        "seed": detail.get("seed"),
        "status": detail.get("status"),
        "oof_metrics": detail.get("oof_metrics"),
        "fold_summary": detail.get("fold_summary"),
        "fold_metrics": fold_metrics,
        "locked_test_metrics": detail.get("locked_test_metrics"),
        "conformal": detail.get("conformal"),
        "hyperparameters": detail.get("hyperparameters"),
        "artifact_path": detail.get("artifact_path"),
        "artifact_checksum": detail.get("artifact_checksum"),
        "created_at": detail.get("created_at"),
    }
    manifest_dataset = (manifest or {}).get("dataset") or {}
    return outcome(
        "run.inspect",
        result={
            "run": record,
            "manifest": manifest,
            "dataset_checksum": manifest_dataset.get("dataset_checksum"),
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
            "locked_test_used_for_selection": False,
        },
        status=OperationStatus.OK
        if detail.get("status") == "completed"
        else OperationStatus.PARTIAL,
        warnings=warnings,
        parameters={"run_id": run_id},
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[run_id],
        checksums={
            "artifact_checksum": str(detail.get("artifact_checksum") or ""),
            "dataset_checksum": str(manifest_dataset.get("dataset_checksum") or ""),
        },
        limitations=[
            "a single run is one configuration at one seed; it is not a model comparison",
            "cross-validated metrics describe this dataset version, not new enzymes",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": manifest_dataset.get("dataset_checksum"),
            "seed": detail.get("seed"),
        },
    )


def list_runs(service: Any, *, target_key: str | None = None, limit: int = 50) -> OperationOutcome:
    """Recent training runs with seeds, statuses and provenance labels."""
    rows = service.list_runs(target_key, limit=limit)
    return outcome(
        "run.list",
        result={
            "runs": [
                {
                    "run_id": item.get("id"),
                    "target_key": item.get("target_key"),
                    "dataset_id": item.get("dataset_id"),
                    "model_key": item.get("model_key"),
                    "feature_config_id": item.get("feature_config_id"),
                    "split_strategy": item.get("split_strategy"),
                    "seed": item.get("seed"),
                    "status": item.get("status"),
                    "oof_metrics": item.get("oof_metrics"),
                    "is_synthetic": item.get("is_synthetic"),
                    "created_at": item.get("created_at"),
                }
                for item in rows
            ],
            "count": len(rows),
        },
        status=OperationStatus.OK if rows else OperationStatus.PARTIAL,
        warnings=[] if rows else ["no training runs are recorded yet"],
        parameters={"target_key": target_key, "limit": limit},
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        limitations=["listing a run does not validate it; inspect the run before quoting it"],
        provenance={"ml_operations_version": ML_OPERATIONS_VERSION},
    )


def seed_coverage(service: Any, *, target_key: str) -> dict[str, Any]:
    """Group recorded runs by model/configuration to show which seeds exist."""
    grouped: dict[tuple[str, str], set[int]] = {}
    for item in service.list_runs(target_key, limit=1000):
        key = (str(item.get("model_key")), str(item.get("feature_config_id")))
        seed = item.get("seed")
        if seed is None:
            continue
        grouped.setdefault(key, set()).add(int(seed))
    return {
        f"{model}|{config}": sorted(seeds) for (model, config), seeds in sorted(grouped.items())
    }


def comparison_basis_from_runs(service: Any, run_ids: Iterable[str]) -> SelectionBasis:
    """Derive the seeds/metrics a set of recorded runs actually covers."""
    basis = SelectionBasis()
    for run_id in run_ids:
        detail = service.get_run(run_id)
        if detail.get("seed") is not None and str(detail.get("seed")) not in {
            str(seed) for seed in basis.seeds
        }:
            basis.seeds = [*basis.seeds, int(detail.get("seed"))]
        metrics = detail.get("oof_metrics") or {}
        for metric in metrics:
            if metric not in basis.metrics:
                basis.metrics = [*basis.metrics, str(metric)]
    return basis


__all__ = [
    "ALLOWED_TRANSFORMS",
    "coerce_config",
    "PREDICTED_LABEL_SOURCES",
    "Approval",
    "ApprovedTrainingConfig",
    "comparison_basis_from_runs",
    "execute_training",
    "guard_experimental_labels",
    "inspect_run",
    "list_runs",
    "plan_training",
    "seed_coverage",
    "training_catalogue",
]
