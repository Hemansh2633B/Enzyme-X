"""Constrained, Pareto-aware experiment planner.

The planner looks at what the target already has — dataset version, recorded runs,
seed coverage, leakage verdict, calibration and domain evidence, simulation history —
and proposes a *small* set of experiments. Each proposal carries an information-gain
proxy, an expected cost, a feasibility estimate and the residual uncertainty it would
address. Nothing here trains, writes or schedules: a proposal is a suggestion that
still has to go through `training.execute` (or an operator) to happen.

Ranking is Pareto-based rather than a single score: a cheap hypothesis that removes a
blocking uncertainty is allowed to outrank an expensive sweep, and a proposal that
another proposal dominates (no more information, no less cost) is dropped instead of
being reported as a separate option.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.ml_operations.budget import MlBudget, estimate_training_cost
from enzyme_x.ml_operations.datasets import SPLIT_STRATEGIES, load_frame
from enzyme_x.ml_operations.envelope import (
    ClaimClass,
    OperationOutcome,
    OperationStatus,
    outcome,
    unavailable,
)
from enzyme_x.ml_operations.evaluation import grouped_cv_leakage_audit
from enzyme_x.ml_operations.runs import _family_factor
from enzyme_x.ml_operations.semantics import ML_OPERATIONS_VERSION
from enzyme_x.prediction.features.groups import (
    get_feature_configuration,
    list_feature_configurations,
)
from enzyme_x.prediction.models.catalog import MODEL_CATALOG, is_available

BASELINE_MODELS: tuple[str, ...] = ("dummy_mean", "dummy_median", "ridge")
DEFAULT_SEED_POOL: tuple[int, ...] = (42, 43, 44)
AUDIT_COST_MINUTES = 0.5
SIMULATION_COST_MINUTES = 5.0
MAX_PROPOSALS_PER_KIND = 2
GROUPED_STRATEGIES: tuple[str, ...] = tuple(
    strategy for strategy in SPLIT_STRATEGIES if strategy != "random"
)


class ExperimentProposal(NormalizedModel):
    """One suggested experiment, with the numbers behind its ranking."""

    proposal_id: str
    kind: str
    target_key: str
    summary: str
    rationale: str
    information_gain: float = Field(ge=0.0, le=1.0)
    expected_cost_minutes: float = Field(ge=0.0)
    feasibility: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    expected_runs: int = 0
    requires_approval: bool = False
    pareto_optimal: bool = True
    blocked_by: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)

    def value(self) -> float:
        """Gain per minute, discounted by residual uncertainty and infeasibility."""
        cost = max(self.expected_cost_minutes, AUDIT_COST_MINUTES)
        return (self.information_gain * self.feasibility) / cost


def _dominates(left: ExperimentProposal, right: ExperimentProposal) -> bool:
    at_least = (
        left.information_gain >= right.information_gain
        and left.expected_cost_minutes <= right.expected_cost_minutes
        and left.feasibility >= right.feasibility
    )
    strictly_better = (
        left.information_gain > right.information_gain
        or left.expected_cost_minutes < right.expected_cost_minutes
        or left.feasibility > right.feasibility
    )
    return at_least and strictly_better


def pareto_front(proposals: Sequence[ExperimentProposal]) -> list[ExperimentProposal]:
    """Mark and return the non-dominated proposals (stable order preserved)."""
    front: list[ExperimentProposal] = []
    for proposal in proposals:
        if any(_dominates(other, proposal) for other in proposals if other is not proposal):
            front.append(proposal.model_copy(update={"pareto_optimal": False}))
        else:
            front.append(proposal.model_copy(update={"pareto_optimal": True}))
    return front


def _bound(minutes: float, runs: int, budget: MlBudget) -> tuple[float, int]:
    return round(max(0.0, minutes), 3), max(0, runs)


def _approval_floor(runs: int, budget: MlBudget) -> bool:
    return runs > budget.approval_above_runs


def _seed_gap(seeds: set[int], min_seeds: int) -> list[int]:
    missing = [seed for seed in DEFAULT_SEED_POOL if seed not in seeds]
    return missing[: max(0, min_seeds - len(seeds))]


def _coverage(service: Any, target_key: str) -> dict[str, Any]:
    runs = service.list_runs(target_key, limit=1000)
    by_config: dict[str, set[int]] = {}
    by_model: dict[str, set[int]] = {}
    completed = 0
    random_split = 0
    for run in runs:
        if run.get("status") != "completed":
            continue
        completed += 1
        seed = run.get("seed")
        if run.get("split_strategy") == "random":
            random_split += 1
        if seed is None:
            continue
        by_config.setdefault(str(run.get("feature_config_id")), set()).add(int(seed))
        by_model.setdefault(str(run.get("model_key")), set()).add(int(seed))
    return {
        "n_runs": len(runs),
        "n_completed": completed,
        "n_random_split": random_split,
        "seeds_by_config": {key: sorted(value) for key, value in sorted(by_config.items())},
        "seeds_by_model": {key: sorted(value) for key, value in sorted(by_model.items())},
        "models_tried": sorted(by_model),
        "configs_tried": sorted(by_config),
    }


def plan_experiments(
    service: Any,
    target_key: str,
    *,
    dataset_id: str | None = None,
    max_experiments: int | None = None,
    budget: MlBudget | None = None,
    strategy: str = "sequence_cluster",
    objective: str = "minimise out-of-fold error with honest uncertainty",
    include_simulation: bool = True,
) -> OperationOutcome:
    """Propose a bounded, Pareto-filtered experiment set for one target."""
    settings = service.settings
    budget = budget or MlBudget.from_settings(settings)
    cap = int(max_experiments or budget.max_planner_experiments)
    cap = max(1, min(cap, budget.max_planner_experiments))
    coverage = _coverage(service, target_key)
    try:
        frame = load_frame(service, target_key, dataset_id=dataset_id)
    except Exception as exc:  # noqa: BLE001 - reported as an explicit gap
        return unavailable(
            "planner.plan",
            f"no usable dataset for target {target_key!r}: {exc}",
            hints=["build a dataset version first; the planner does not create one"],
            parameters={"target_key": target_key, "dataset_id": dataset_id},
        )
    audit = grouped_cv_leakage_audit(
        service,
        target_key,
        dataset_id=frame.dataset.id,
        strategy=strategy,
        n_splits=5,
    )
    audit_result = audit.result or {}
    leakage_detected = (
        audit_result.get("verdict") == "leakage_detected"
        or int(audit_result.get("n_critical") or 0) > 0
        or not bool(audit_result.get("usable_for_selection", True))
    )
    min_seeds = budget.min_seeds_for_selection
    proposals: list[ExperimentProposal] = []
    registry = {key: is_available(key) for key in MODEL_CATALOG}
    available_models = [key for key, ready in registry.items() if ready]
    config_ids = [config.id for config in list_feature_configurations()]
    base_rows = frame.n_rows

    def add(proposal: ExperimentProposal) -> None:
        proposals.append(proposal)

    # 1. The gate: an untrustworthy split must be fixed before anything else is worth running.
    if leakage_detected:
        add(
            ExperimentProposal(
                proposal_id="repair-split",
                kind="leakage_repair",
                target_key=target_key,
                summary=f"re-audit the split under a grouped strategy instead of {strategy!r}",
                rationale=(
                    "the current split fails the leakage audit; every metric produced on it is "
                    "unusable for selection, so no model comparison is informative until the "
                    "split is grouped correctly"
                ),
                information_gain=1.0,
                expected_cost_minutes=AUDIT_COST_MINUTES * len(GROUPED_STRATEGIES),
                feasibility=1.0,
                uncertainty=0.9,
                expected_runs=0,
                blocked_by=[
                    f"leakage_verdict:{audit_result.get('verdict')}",
                    f"critical_findings:{audit_result.get('n_critical')}",
                ],
                parameters={"strategies": list(GROUPED_STRATEGIES)},
            )
        )

    # 2. A baseline is mandatory before any improvement can be claimed.
    baseline_present = any(model in coverage["models_tried"] for model in BASELINE_MODELS)
    if not baseline_present:
        seed_gap = _seed_gap(set(), min_seeds)
        estimate = estimate_training_cost(
            models=["dummy_mean"],
            feature_configs=[config_ids[0]] if config_ids else ["A_conditions_only"],
            seeds=seed_gap or [42],
            n_splits=5,
            n_rows=base_rows,
            family_factors={"dummy_mean": _family_factor("dummy_mean")},
        )
        minutes, runs = _bound(estimate.estimated_runtime_minutes, estimate.runs, budget)
        add(
            ExperimentProposal(
                proposal_id="baseline",
                kind="baseline",
                target_key=target_key,
                summary="train the dummy-mean baseline on the simplest feature block",
                rationale=(
                    "no baseline run exists for this target; without one, a lower RMSE cannot "
                    "be shown to mean anything"
                ),
                information_gain=0.9,
                expected_cost_minutes=minutes,
                feasibility=1.0 if registry.get("dummy_mean") else 0.2,
                uncertainty=0.8,
                expected_runs=runs,
                requires_approval=_approval_floor(runs, budget),
                blocked_by=[] if registry.get("dummy_mean") else ["model_unavailable:dummy_mean"],
                parameters={
                    "model_keys": ["dummy_mean"],
                    "feature_config_ids": [config_ids[0]] if config_ids else [],
                    "seeds": seed_gap or [42],
                },
            )
        )

    # 3. Representation ablation: which feature block actually carries signal?
    untried_configs = [
        config_id for config_id in config_ids if config_id not in coverage["configs_tried"]
    ]
    for config_id in untried_configs[:3]:
        config = get_feature_configuration(config_id)
        model = "ridge" if registry.get("ridge") else "dummy_mean"
        estimate = estimate_training_cost(
            models=[model],
            feature_configs=[config_id],
            seeds=_seed_gap(set(), min_seeds) or [42],
            n_splits=5,
            n_rows=base_rows,
            family_factors={model: _family_factor(model)},
        )
        minutes, runs = _bound(estimate.estimated_runtime_minutes, estimate.runs, budget)
        add(
            ExperimentProposal(
                proposal_id=f"ablation-{config_id}",
                kind="representation_ablation",
                target_key=target_key,
                summary=f"train {model} on {config.name if config else config_id}",
                rationale=(
                    "this feature configuration has no recorded run; a matched pair with an "
                    "existing configuration isolates what the block contributes"
                ),
                information_gain=0.6 if coverage["configs_tried"] else 0.5,
                expected_cost_minutes=minutes,
                feasibility=1.0 if registry.get(model) else 0.3,
                uncertainty=0.5,
                expected_runs=runs,
                requires_approval=_approval_floor(runs, budget),
                parameters={
                    "model_keys": [model],
                    "feature_config_ids": [config_id],
                    "seeds": _seed_gap(set(), min_seeds) or [42],
                },
            )
        )

    # 4. Model-family sweep: one cheap representative per untried family.
    families: dict[str, str] = {}
    for key, spec in MODEL_CATALOG.items():
        if key in coverage["models_tried"] or not registry.get(key):
            continue
        if spec.family == "multi_task":
            continue
        families.setdefault(spec.family, key)
    for family, model in sorted(families.items()):
        estimate = estimate_training_cost(
            models=[model],
            feature_configs=[config_ids[-1]] if config_ids else ["H_all"],
            seeds=_seed_gap(set(), min_seeds) or [42],
            n_splits=5,
            n_rows=base_rows,
            family_factors={model: _family_factor(model)},
        )
        minutes, runs = _bound(estimate.estimated_runtime_minutes, estimate.runs, budget)
        add(
            ExperimentProposal(
                proposal_id=f"family-{family}",
                kind="model_family_sweep",
                target_key=target_key,
                summary=f"try {model} as the {family} representative",
                rationale=(
                    f"no {family} model has been run; a single representative tests whether "
                    "the family is worth a larger sweep"
                ),
                information_gain=0.55,
                expected_cost_minutes=minutes,
                feasibility=1.0,
                uncertainty=0.6,
                expected_runs=runs,
                requires_approval=_approval_floor(runs, budget),
                parameters={
                    "model_keys": [model],
                    "feature_config_ids": [config_ids[-1]] if config_ids else [],
                    "seeds": [42],
                },
            )
        )

    # 5. Seed replication: seed noise is the most common false discovery.
    thin_configs = [
        config_id
        for config_id, seeds in coverage["seeds_by_config"].items()
        if len(seeds) < min_seeds
    ]
    for config_id in sorted(thin_configs)[:2]:
        seeds = set(coverage["seeds_by_config"][config_id])
        model = next(
            (key for key in coverage["models_tried"] if key in available_models),
            "ridge" if registry.get("ridge") else "dummy_mean",
        )
        missing = _seed_gap(seeds, min_seeds) or list(DEFAULT_SEED_POOL[:1])
        estimate = estimate_training_cost(
            models=[model],
            feature_configs=[config_id],
            seeds=missing,
            n_splits=5,
            n_rows=base_rows,
            family_factors={model: _family_factor(model)},
        )
        minutes, runs = _bound(estimate.estimated_runtime_minutes, estimate.runs, budget)
        add(
            ExperimentProposal(
                proposal_id=f"seeds-{config_id}",
                kind="seed_replication",
                target_key=target_key,
                summary=f"repeat {config_id} on seed(s) {missing}",
                rationale=(
                    f"{config_id} has {len(seeds)} seed(s); a difference smaller than seed "
                    "dispersion cannot be interpreted, so dispersion must be measured first"
                ),
                information_gain=0.7,
                expected_cost_minutes=minutes,
                feasibility=1.0 if registry.get(model) else 0.4,
                uncertainty=0.7,
                expected_runs=runs,
                requires_approval=_approval_floor(runs, budget),
                parameters={
                    "model_keys": [model],
                    "feature_config_ids": [config_id],
                    "seeds": missing,
                },
            )
        )

    # 6. Evidence about the predictions themselves.
    if coverage["n_completed"]:
        add(
            ExperimentProposal(
                proposal_id="uncertainty-audit",
                kind="uncertainty_calibration",
                target_key=target_key,
                summary="audit interval coverage on the best completed run",
                rationale=(
                    "an error point estimate without calibration cannot support a decision "
                    "about which enzyme to test next"
                ),
                information_gain=0.65,
                expected_cost_minutes=AUDIT_COST_MINUTES,
                feasibility=1.0,
                uncertainty=0.6,
                expected_runs=0,
                parameters={"operation": "uncertainty.audit"},
            )
        )
        add(
            ExperimentProposal(
                proposal_id="domain-audit",
                kind="applicability_domain",
                target_key=target_key,
                summary="build the applicability-domain reference for this dataset version",
                rationale=(
                    "proteins outside the training feature range get predictions that look "
                    "confident and are not supported; the domain must be recorded"
                ),
                information_gain=0.5,
                expected_cost_minutes=AUDIT_COST_MINUTES,
                feasibility=1.0,
                uncertainty=0.45,
                expected_runs=0,
                parameters={"operation": "domain.assess"},
            )
        )
        add(
            ExperimentProposal(
                proposal_id="replay-check",
                kind="replay_reproducibility",
                target_key=target_key,
                summary="replay the run you intend to cite",
                rationale=(
                    "a performance statement is only evidence if the recorded configuration "
                    "reproduces its metrics"
                ),
                information_gain=0.45,
                expected_cost_minutes=max(AUDIT_COST_MINUTES, 1.0),
                feasibility=1.0,
                uncertainty=0.4,
                expected_runs=1,
                parameters={"operation": "experiment.replay"},
            )
        )
    if coverage["n_random_split"]:
        add(
            ExperimentProposal(
                proposal_id="replace-random-split",
                kind="leakage_repair",
                target_key=target_key,
                summary="re-run random-split results under a grouped split",
                rationale=(
                    f"{coverage['n_random_split']} recorded run(s) used a random split; those "
                    "metrics are diagnostic only and cannot be cited as generalization"
                ),
                information_gain=0.8,
                expected_cost_minutes=AUDIT_COST_MINUTES * 2,
                feasibility=1.0,
                uncertainty=0.8,
                expected_runs=0,
                blocked_by=["random_split_runs_present"],
                parameters={"strategies": list(GROUPED_STRATEGIES)},
            )
        )

    # 7. Retrospective active learning, when the pool is large enough to be meaningful.
    if include_simulation and (frame.dataset.protein_count or 0) >= 12:
        add(
            ExperimentProposal(
                proposal_id="active-learning-benchmark",
                kind="retrospective_simulation",
                target_key=target_key,
                summary="benchmark acquisition strategies retrospectively",
                rationale=(
                    "selecting the next measurement is itself a decision that should be "
                    "compared against random selection before it is trusted"
                ),
                information_gain=0.5,
                expected_cost_minutes=SIMULATION_COST_MINUTES,
                feasibility=0.9,
                uncertainty=0.5,
                expected_runs=0,
                parameters={
                    "strategies": ["combined", "random", "uncertainty"],
                    "seeds": list(DEFAULT_SEED_POOL),
                },
            )
        )

    front = pareto_front(proposals)
    # Diversity: never let one kind take the whole budget.
    selected: list[ExperimentProposal] = []
    counts: dict[str, int] = {}
    for proposal in sorted(
        (item for item in front if item.pareto_optimal),
        key=lambda item: (-item.value(), item.proposal_id),
    ):
        if counts.get(proposal.kind, 0) >= MAX_PROPOSALS_PER_KIND:
            continue
        if len(selected) >= cap:
            break
        selected.append(proposal)
        counts[proposal.kind] = counts.get(proposal.kind, 0) + 1
    deferred = [item for item in front if item not in selected]
    expected_runs = sum(item.expected_runs for item in selected)
    expected_minutes = round(sum(item.expected_cost_minutes for item in selected), 3)
    warnings: list[str] = []
    if leakage_detected:
        warnings.append(
            "the current split fails the leakage audit; model-improvement proposals are "
            "deliberately absent until the split is repaired"
        )
    if not baseline_present and not leakage_detected:
        warnings.append("no baseline run exists: nothing can be compared against chance yet")
    if expected_runs > budget.max_runs:
        warnings.append(
            f"the selected proposals total {expected_runs} runs, above max_runs="
            f"{budget.max_runs}; execute them in separate approved requests"
        )
    return outcome(
        "planner.plan",
        result={
            "target_key": target_key,
            "objective": objective,
            "dataset": frame.describe(),
            "split_strategy_audited": strategy,
            "leakage_verdict": audit_result.get("verdict"),
            "leakage_usable_for_selection": audit_result.get("usable_for_selection"),
            "coverage": coverage,
            "proposals": [item.model_dump(mode="json") for item in selected],
            "deferred_proposals": [item.model_dump(mode="json") for item in deferred],
            "pareto_size": len([item for item in front if item.pareto_optimal]),
            "candidate_count": len(front),
            "selected_count": len(selected),
            "max_experiments": cap,
            "expected_total_runs": expected_runs,
            "expected_total_minutes": expected_minutes,
            "budget": budget.describe(),
            "executes_anything": False,
            "data_provenance": ("synthetic_fixture" if frame.is_synthetic else "real_experimental"),
            "ml_operations_version": ML_OPERATIONS_VERSION,
        },
        status=OperationStatus.OK if selected else OperationStatus.PARTIAL,
        warnings=warnings,
        parameters={
            "target_key": target_key,
            "dataset_id": frame.dataset.id,
            "max_experiments": cap,
            "strategy": strategy,
            "include_simulation": include_simulation,
        },
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[frame.dataset.id],
        checksums={"dataset_checksum": str(frame.dataset_checksum or "")},
        limitations=[
            "information gain is a proxy from coverage gaps and unresolved dispersion, not a "
            "measured value of information",
            "runtime estimates come from rows x folds x family factor; real durations are "
            "recorded per run",
            "a proposal is a suggestion: training still needs an approved configuration and, "
            "above the threshold, an approval record",
        ],
        provenance={
            "dataset_checksum": frame.dataset_checksum,
            "planner_version": ML_OPERATIONS_VERSION,
        },
    )


__all__ = [
    "BASELINE_MODELS",
    "DEFAULT_SEED_POOL",
    "GROUPED_STRATEGIES",
    "MAX_PROPOSALS_PER_KIND",
    "ExperimentProposal",
    "pareto_front",
    "plan_experiments",
]
