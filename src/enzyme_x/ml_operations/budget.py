"""Compute, storage and runtime budgets for ML requests.

Budgets are configuration, not negotiation: a request that would exceed a cap is
refused with the numbers, and a request above the approval threshold needs an
explicit approval record before it runs. The runtime estimate is a deterministic
model (rows x folds x family factor), documented as an estimate rather than a
promise.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.ml_operations.semantics import ApprovalRequired, BudgetExceeded

# Relative per-fold cost by model family. Calibrated only as an order-of-magnitude
# guide for planning; the recorded runtime of a run is the authority afterwards.
FAMILY_COST_FACTOR: dict[str, float] = {
    "baseline": 0.05,
    "linear": 0.2,
    "tree_ensemble": 1.0,
    "boosting": 1.5,
    "svm_kernel": 1.2,
    "gaussian_process": 3.0,
    "neural": 4.0,
    "multi_task": 2.0,
}
DEFAULT_COST_FACTOR = 1.0
# Seconds of wall clock per fold per row at factor 1.0 (conservative, CPU-only).
SECONDS_PER_ROW_PER_FOLD = 0.0025
REPORT_BYTES_ESTIMATE = 64_000


class MlBudget(NormalizedModel):
    """Operator-configured caps for one ML request."""

    max_runs: int = 12
    max_models: int = 6
    max_feature_configs: int = 6
    max_seeds: int = 5
    max_folds: int = 5
    max_planner_experiments: int = 6
    max_runtime_minutes: float = 240.0
    max_artifact_bytes: int = 50_000_000
    approval_above_runs: int = 4
    min_seeds_for_selection: int = 3

    @classmethod
    def from_settings(cls, settings: Any) -> MlBudget:
        return cls(
            max_runs=int(getattr(settings, "ml_max_runs_per_request", 12)),
            max_models=int(getattr(settings, "ml_max_models_per_request", 6)),
            max_feature_configs=int(getattr(settings, "ml_max_feature_configs_per_request", 6)),
            max_seeds=int(getattr(settings, "ml_max_seeds_per_request", 5)),
            max_folds=int(getattr(settings, "ml_max_folds", 5)),
            max_planner_experiments=int(getattr(settings, "ml_max_planner_experiments", 6)),
            max_runtime_minutes=float(getattr(settings, "ml_max_runtime_minutes", 240.0)),
            max_artifact_bytes=int(getattr(settings, "ml_max_artifact_bytes", 50_000_000)),
            approval_above_runs=int(getattr(settings, "ml_require_approval_above_runs", 4)),
            min_seeds_for_selection=int(getattr(settings, "ml_min_seeds_for_selection", 3)),
        )

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class CostEstimate(NormalizedModel):
    """What a proposed request would spend, in the same units the caps use."""

    runs: int
    folds: int
    models: int
    feature_configs: int
    seeds: int
    estimated_runtime_minutes: float
    estimated_artifact_bytes: int
    per_run_minutes: dict[str, float] = Field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def estimate_training_cost(
    *,
    models: list[str],
    feature_configs: list[str],
    seeds: list[int],
    n_splits: int,
    n_rows: int,
    family_factors: dict[str, float] | None = None,
) -> CostEstimate:
    """Deterministic order-of-magnitude estimate for a training request."""
    factors = family_factors or FAMILY_COST_FACTOR
    folds = max(1, int(n_splits))
    per_run: dict[str, float] = {}
    for model in models:
        factor = factors.get(model, DEFAULT_COST_FACTOR)
        seconds = SECONDS_PER_ROW_PER_FOLD * max(1, int(n_rows)) * folds * factor
        per_run[f"{model}"] = round(seconds / 60.0, 4)
    runs = len(models) * len(feature_configs) * len(seeds)
    total_minutes = sum(per_run.values()) * len(feature_configs) * len(seeds)
    return CostEstimate(
        runs=runs,
        folds=folds,
        models=len(models),
        feature_configs=len(feature_configs),
        seeds=len(seeds),
        estimated_runtime_minutes=round(total_minutes, 3),
        estimated_artifact_bytes=REPORT_BYTES_ESTIMATE * max(1, runs),
        per_run_minutes=per_run,
    )


def budget_violations(budget: MlBudget, estimate: CostEstimate) -> list[str]:
    """Every cap this request would break, stated with the numbers."""
    violations: list[str] = []
    if estimate.runs > budget.max_runs:
        violations.append(f"{estimate.runs} runs > max_runs={budget.max_runs}")
    if estimate.models > budget.max_models:
        violations.append(f"{estimate.models} models > max_models={budget.max_models}")
    if estimate.feature_configs > budget.max_feature_configs:
        violations.append(
            f"{estimate.feature_configs} feature configurations > "
            f"max_feature_configs={budget.max_feature_configs}"
        )
    if estimate.seeds > budget.max_seeds:
        violations.append(f"{estimate.seeds} seeds > max_seeds={budget.max_seeds}")
    if estimate.folds > budget.max_folds:
        violations.append(f"{estimate.folds} folds > max_folds={budget.max_folds}")
    if estimate.estimated_runtime_minutes > budget.max_runtime_minutes:
        violations.append(
            f"~{estimate.estimated_runtime_minutes:.1f} min > "
            f"max_runtime_minutes={budget.max_runtime_minutes}"
        )
    if estimate.estimated_artifact_bytes > budget.max_artifact_bytes:
        violations.append(
            f"~{estimate.estimated_artifact_bytes} bytes > "
            f"max_artifact_bytes={budget.max_artifact_bytes}"
        )
    return violations


def enforce_budget(budget: MlBudget, estimate: CostEstimate) -> None:
    """Refuse a request that breaks a cap; there is no silent downgrade."""
    violations = budget_violations(budget, estimate)
    if violations:
        raise BudgetExceeded(
            "the request exceeds the configured ML budget: "
            + "; ".join(violations)
            + ". Split it, or have an operator raise the cap and record why."
        )


def needs_approval(budget: MlBudget, estimate: CostEstimate) -> bool:
    return estimate.runs > budget.approval_above_runs


def require_approval(
    budget: MlBudget,
    estimate: CostEstimate,
    *,
    approval: Any | None,
) -> bool:
    """Return whether approval was needed; raise when it was needed and absent."""
    required = needs_approval(budget, estimate)
    if required and approval is None:
        raise ApprovalRequired(
            f"this request would execute {estimate.runs} runs, above the approval threshold "
            f"of {budget.approval_above_runs}; supply an approval record (reviewer, "
            "reference, rationale) or split the request"
        )
    return required


def estimate_rows_per_fold(n_rows: int, n_splits: int) -> int:
    return max(1, math.ceil(n_rows / max(1, n_splits)))


__all__ = [
    "DEFAULT_COST_FACTOR",
    "FAMILY_COST_FACTOR",
    "REPORT_BYTES_ESTIMATE",
    "SECONDS_PER_ROW_PER_FOLD",
    "CostEstimate",
    "MlBudget",
    "budget_violations",
    "enforce_budget",
    "estimate_rows_per_fold",
    "estimate_training_cost",
    "needs_approval",
    "require_approval",
]
