"""Guardrails and report primitives for agent-controlled scientific ML.

The ML layer is where a plausible number can quietly become a scientific claim, so
this module holds the rules as code rather than prose:

* **data provenance** — real experimental data, synthetic fixtures and retrospective
  simulation are different evidence, and a result says which one it used;
* **selection policy** — a model is never chosen on one seed or one metric;
* **target/eligibility freezing** — a request cannot pass its own thresholds;
* **locked-test protocol** — the locked holdout is evaluated only against a frozen,
  checksummed protocol, and only when the operator has enabled it.

Everything here is pure and deterministic: no database, no model, no clock beyond an
explicitly passed value.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import Field

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.protein_intelligence.operations.artifacts import utcnow_iso

ML_OPERATIONS_VERSION = "1.0.0"

SELECTION_METRICS: tuple[str, ...] = ("rmse", "mae", "r2", "spearman")
DEFAULT_FOLD_METRICS: tuple[str, ...] = SELECTION_METRICS


class MlError(EnzymeXError):
    """Base class for a refused ML operation."""

    reason = "ml_refused"


class EligibilityGuardError(MlError):
    """A request tried to change a target definition or eligibility threshold."""

    reason = "eligibility_override"


class SelectionPolicyError(MlError):
    """A selection claim rested on one seed or one metric."""

    reason = "selection_policy"


class LockedTestDenied(MlError):
    """Locked-test access without an operator-enabled, frozen protocol."""

    reason = "locked_test_denied"


class BudgetExceeded(MlError):
    """The request exceeded the configured compute/storage budget."""

    reason = "budget_exceeded"


class ApprovalRequired(MlError):
    """The request needs an explicit approval before it may run."""

    reason = "approval_required"


class DataProvenance(StrEnum):
    """What kind of data a result rests on."""

    REAL_EXPERIMENTAL = "real_experimental"
    SYNTHETIC_FIXTURE = "synthetic_fixture"
    RETROSPECTIVE_SIMULATION = "retrospective_simulation"
    MIXED = "mixed"
    UNKNOWN = "unknown"


PROVENANCE_NOTES: dict[str, str] = {
    DataProvenance.REAL_EXPERIMENTAL.value: (
        "Metrics come from experimentally reported measurements imported from a source. "
        "They are only as good as the source records and the eligibility rules applied."
    ),
    DataProvenance.SYNTHETIC_FIXTURE.value: (
        "Metrics come from synthetic fixture data written by tests or seeding tools. They "
        "demonstrate that the pipeline works and say nothing about PET degradation."
    ),
    DataProvenance.RETROSPECTIVE_SIMULATION.value: (
        "This is a retrospective simulation over already-observed labels. It measures the "
        "simulated value of a selection strategy, not the outcome of new experiments."
    ),
    DataProvenance.MIXED.value: (
        "This result mixes real and synthetic records. Separate the parts before quoting "
        "any number from it."
    ),
    DataProvenance.UNKNOWN.value: (
        "The provenance of this data could not be established; treat every number as unverified."
    ),
}


def data_provenance(*, is_synthetic: bool | None, retrospective: bool = False) -> DataProvenance:
    """Classify the evidence behind a result."""
    if retrospective:
        return DataProvenance.RETROSPECTIVE_SIMULATION
    if is_synthetic is None:
        return DataProvenance.UNKNOWN
    return DataProvenance.SYNTHETIC_FIXTURE if is_synthetic else DataProvenance.REAL_EXPERIMENTAL


def provenance_note(provenance: DataProvenance | str) -> str:
    key = provenance.value if isinstance(provenance, DataProvenance) else str(provenance)
    return PROVENANCE_NOTES.get(key, PROVENANCE_NOTES[DataProvenance.UNKNOWN.value])


GUARDRAILS: tuple[str, ...] = (
    "target definitions and eligibility thresholds are never changed to make a run "
    "eligible; a request that tries to is refused",
    "predicted or generated values are never used as experimental training labels",
    "the locked test set is never used for model selection; evaluation needs a frozen "
    "protocol and an operator-enabled deployment",
    "splits are grouped by sequence cluster, protein or publication where the target "
    "requires it; a random split is diagnostic only",
    "no model is selected on one seed or one metric: mean, dispersion, per-fold values "
    "and sample counts are reported",
    "real experimental data, synthetic fixtures and retrospective simulation stay labelled",
    "active-learning simulation keeps labels hidden from the selection policy and logs "
    "every selection",
    "a higher R² alone is not success: robustness, error distribution, calibration and "
    "applicability domain are reported",
)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


class MetricSummary(NormalizedModel):
    """Mean and dispersion of one metric across folds, plus the per-fold values."""

    metric: str
    mean: float | None = None
    std: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    n: int = 0
    per_fold: list[float | None] = Field(default_factory=list)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def summarise_folds(
    fold_metrics: Sequence[Mapping[str, Any]],
    *,
    metrics: Iterable[str] = DEFAULT_FOLD_METRICS,
) -> list[MetricSummary]:
    """Mean/std/min/max and per-fold values for each requested metric."""
    summaries: list[MetricSummary] = []
    for metric in metrics:
        values = [_finite(fold.get(metric)) for fold in fold_metrics]
        present = [value for value in values if value is not None]
        if not present:
            summaries.append(MetricSummary(metric=metric, per_fold=values))
            continue
        mean = sum(present) / len(present)
        variance = sum((value - mean) ** 2 for value in present) / len(present)
        summaries.append(
            MetricSummary(
                metric=metric,
                mean=mean,
                std=variance**0.5,
                minimum=min(present),
                maximum=max(present),
                n=len(present),
                per_fold=values,
            )
        )
    return summaries


def summarise_seeds(
    seed_metrics: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    metrics: Iterable[str] = DEFAULT_FOLD_METRICS,
) -> dict[str, Any]:
    """Per-seed and across-seed summaries (dispersion is never optional)."""
    per_seed = {
        int(seed): [
            item.model_dump(mode="json") for item in summarise_folds(folds, metrics=metrics)
        ]
        for seed, folds in seed_metrics.items()
    }
    across: dict[str, Any] = {}
    for metric in metrics:
        means: list[float] = []
        for seed in sorted(seed_metrics):
            for summary in summarise_folds(seed_metrics[seed], metrics=[metric]):
                if summary.mean is not None:
                    means.append(summary.mean)
        if not means:
            across[metric] = {"mean": None, "std": None, "min": None, "max": None, "n_seeds": 0}
            continue
        mean = sum(means) / len(means)
        spread = (sum((value - mean) ** 2 for value in means) / len(means)) ** 0.5
        across[metric] = {
            "mean": mean,
            "std": spread,
            "min": min(means),
            "max": max(means),
            "n_seeds": len(means),
        }
    return {
        "per_seed": per_seed,
        "across_seeds": across,
        "seeds": sorted(int(seed) for seed in seed_metrics),
        "n_seeds": len(seed_metrics),
    }


# ---------------------------------------------------------------------------
# selection policy
# ---------------------------------------------------------------------------


class SelectionBasis(NormalizedModel):
    """The evidence a comparison must rest on before it may name a winner."""

    seeds: list[int] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    baseline_run_id: str | None = None
    justification: str = ""

    def normalised_metrics(self) -> list[str]:
        return sorted({metric.strip().lower() for metric in self.metrics if metric.strip()})


def selection_violations(
    basis: SelectionBasis,
    *,
    min_seeds: int,
    min_metrics: int = 2,
) -> list[str]:
    """Why this basis is not yet enough to declare a winner."""
    violations: list[str] = []
    unique_seeds = sorted({int(seed) for seed in basis.seeds})
    if len(unique_seeds) < max(1, min_seeds):
        violations.append(
            f"{len(unique_seeds)} seed(s) supplied; at least {min_seeds} are required to "
            "separate a real effect from seed noise"
        )
    metrics = basis.normalised_metrics()
    if len(metrics) < min_metrics:
        violations.append(
            f"{len(metrics)} metric(s) supplied; at least {min_metrics} are required "
            "(an accuracy-style metric alone hides error distribution and calibration)"
        )
    unknown = [metric for metric in metrics if metric not in SELECTION_METRICS]
    if unknown:
        violations.append(f"metrics outside the registered set: {unknown}")
    if not basis.baseline_run_id:
        violations.append(
            "no predefined baseline run was named; a comparison without a baseline "
            "cannot show that anything improved"
        )
    return violations


def require_selection_basis(basis: SelectionBasis, *, min_seeds: int, min_metrics: int = 2) -> None:
    """Raise when a selection claim would rest on one seed or one metric."""
    violations = selection_violations(basis, min_seeds=min_seeds, min_metrics=min_metrics)
    if violations:
        raise SelectionPolicyError("; ".join(violations))


# ---------------------------------------------------------------------------
# eligibility freezing
# ---------------------------------------------------------------------------


FORBIDDEN_OVERRIDE_FIELDS: tuple[str, ...] = (
    "min_observations",
    "min_proteins",
    "min_publications",
    "min_clusters",
    "sequence_identity_threshold",
    "eligible_material_categories",
    "substrate_abbreviations",
    "endpoint_aliases",
    "permitted_transformations",
    "canonical_unit",
    "dimension",
)


def guard_no_eligibility_override(request_fields: Mapping[str, Any]) -> None:
    """Refuse a request that tries to move a target's eligibility threshold."""
    offenders = sorted(field for field in FORBIDDEN_OVERRIDE_FIELDS if field in request_fields)
    if offenders:
        raise EligibilityGuardError(
            "eligibility and target-definition fields are frozen configuration and cannot "
            f"be set per request: {offenders}. Change the deployment configuration (and say "
            "so in the report) instead of making a run eligible."
        )


def target_snapshot(target: Any) -> dict[str, Any]:
    """The frozen definition a run was executed against, for the run record."""
    if target is None:
        return {}
    payload = target.model_dump(mode="json") if hasattr(target, "model_dump") else dict(target)
    payload["definition_version"] = ML_OPERATIONS_VERSION
    return payload


# ---------------------------------------------------------------------------
# locked test
# ---------------------------------------------------------------------------


class LockedTestProtocol(NormalizedModel):
    """A frozen, checksummed plan for exactly one locked-test evaluation."""

    protocol_id: str
    target_key: str
    dataset_id: str
    dataset_checksum: str | None = None
    split_strategy: str
    model_keys: list[str]
    feature_config_ids: list[str]
    seed: int
    n_splits: int
    locked_test_fraction: float
    metrics: list[str] = Field(default_factory=lambda: list(SELECTION_METRICS))
    created_at: str = Field(default_factory=utcnow_iso)
    notes: str = ""

    def canonical(self) -> dict[str, Any]:
        """Everything that must not change between freezing and evaluating."""
        return {
            "target_key": self.target_key,
            "dataset_id": self.dataset_id,
            "dataset_checksum": self.dataset_checksum,
            "split_strategy": self.split_strategy,
            "model_keys": sorted(self.model_keys),
            "feature_config_ids": sorted(self.feature_config_ids),
            "seed": self.seed,
            "n_splits": self.n_splits,
            "locked_test_fraction": round(float(self.locked_test_fraction), 6),
            "metrics": sorted(self.metrics),
        }


def protocol_checksum(canonical: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def build_locked_test_protocol(
    *,
    target_key: str,
    dataset_id: str,
    dataset_checksum: str | None,
    split_strategy: str,
    model_keys: Sequence[str],
    feature_config_ids: Sequence[str],
    seed: int,
    n_splits: int,
    locked_test_fraction: float,
    metrics: Sequence[str] = SELECTION_METRICS,
    notes: str = "",
) -> LockedTestProtocol:
    """Freeze one locked-test protocol; the id is a checksum of its content."""
    if not model_keys:
        raise LockedTestDenied("a locked-test protocol needs at least one model")
    if not feature_config_ids:
        raise LockedTestDenied("a locked-test protocol needs at least one feature configuration")
    if not 0.0 < float(locked_test_fraction) < 1.0:
        raise LockedTestDenied("locked_test_fraction must be strictly between 0 and 1")
    canonical_metrics = sorted({str(metric).lower() for metric in metrics})
    unknown = [metric for metric in canonical_metrics if metric not in SELECTION_METRICS]
    if unknown:
        raise LockedTestDenied(f"unknown metrics in protocol: {unknown}")
    prototype = LockedTestProtocol(
        protocol_id="pending",
        target_key=target_key,
        dataset_id=dataset_id,
        dataset_checksum=dataset_checksum,
        split_strategy=split_strategy,
        model_keys=sorted({str(key) for key in model_keys}),
        feature_config_ids=sorted({str(key) for key in feature_config_ids}),
        seed=int(seed),
        n_splits=int(n_splits),
        locked_test_fraction=float(locked_test_fraction),
        metrics=canonical_metrics,
        notes=notes,
    )
    return prototype.model_copy(update={"protocol_id": protocol_checksum(prototype.canonical())})


def verify_locked_test_protocol(
    protocol: LockedTestProtocol,
    *,
    expected_checksum: str | None,
    operator_enabled: bool,
) -> None:
    """The two gates: operator action, and an unmodified protocol."""
    if not operator_enabled:
        raise LockedTestDenied(
            "locked-test evaluation is disabled for this deployment; an operator must set "
            "the locked-test switch explicitly and record why"
        )
    if not expected_checksum:
        raise LockedTestDenied(
            "locked-test evaluation requires the frozen protocol checksum; call the freeze "
            "step and pass the protocol_id it returns"
        )
    actual = protocol_checksum(protocol.canonical())
    if actual != protocol.protocol_id:
        raise LockedTestDenied(
            "the supplied protocol no longer matches its own checksum; it was modified after "
            f"freezing ({actual} != {protocol.protocol_id})"
        )
    if expected_checksum != protocol.protocol_id:
        raise LockedTestDenied(
            "the supplied protocol checksum does not match the frozen protocol; re-freeze the "
            "protocol rather than editing the expected value"
        )


__all__ = [
    "DEFAULT_FOLD_METRICS",
    "FORBIDDEN_OVERRIDE_FIELDS",
    "GUARDRAILS",
    "ML_OPERATIONS_VERSION",
    "PROVENANCE_NOTES",
    "SELECTION_METRICS",
    "ApprovalRequired",
    "BudgetExceeded",
    "DataProvenance",
    "EligibilityGuardError",
    "LockedTestDenied",
    "LockedTestProtocol",
    "MetricSummary",
    "MlError",
    "SelectionBasis",
    "SelectionPolicyError",
    "build_locked_test_protocol",
    "data_provenance",
    "guard_no_eligibility_override",
    "provenance_note",
    "protocol_checksum",
    "require_selection_basis",
    "selection_violations",
    "summarise_folds",
    "summarise_seeds",
    "target_snapshot",
    "verify_locked_test_protocol",
]
