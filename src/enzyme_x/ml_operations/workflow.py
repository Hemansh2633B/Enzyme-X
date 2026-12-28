"""The research loop, as a checklist the agent and an operator can both audit.

The loop is fixed: objective, dataset audit, split design, falsifiable question,
bounded experiment matrix, cost estimate, approval, execution, metrics, independent
inspection, comparison against a baseline, limitations and next experiments. This
module does not *enforce* the loop — it reports which steps the recorded evidence
actually supports, so "we followed the process" is a claim with citations rather than
an assertion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.ml_operations.budget import MlBudget
from enzyme_x.ml_operations.envelope import (
    ClaimClass,
    OperationOutcome,
    OperationStatus,
    outcome,
)
from enzyme_x.ml_operations.evaluation import grouped_cv_leakage_audit
from enzyme_x.ml_operations.planner import BASELINE_MODELS, plan_experiments
from enzyme_x.ml_operations.semantics import ML_OPERATIONS_VERSION, SelectionBasis
from enzyme_x.prediction.targets.registry import get_target

STEP_STATUSES = ("satisfied", "gap", "operator_input", "required")


class LoopStep(NormalizedModel):
    """One step of the research loop and what it needs."""

    step: int
    key: str
    title: str
    question: str
    operations: list[str] = Field(default_factory=list)


RESEARCH_LOOP: tuple[LoopStep, ...] = (
    LoopStep(
        step=1,
        key="objective",
        title="Inspect the objective and target definition",
        question="What exactly is being predicted, in what unit, with which exclusions?",
        operations=["dataset.eligibility_audit", "training.catalogue"],
    ),
    LoopStep(
        step=2,
        key="dataset_audit",
        title="Audit the dataset and its exclusions",
        question="Which observations are in, which are out, and why?",
        operations=["dataset.eligibility_audit", "dataset.version"],
    ),
    LoopStep(
        step=3,
        key="split_design",
        title="Inspect the split design and leakage risk",
        question="Are related proteins or publications split across folds?",
        operations=["cv.leakage_audit"],
    ),
    LoopStep(
        step=4,
        key="question",
        title="State a falsifiable question",
        question="What observation would falsify the hypothesis being tested?",
        operations=[],
    ),
    LoopStep(
        step=5,
        key="matrix",
        title="Propose a bounded experiment matrix",
        question="Which few configurations would answer the question?",
        operations=["planner.plan", "matrix.ablations"],
    ),
    LoopStep(
        step=6,
        key="cost",
        title="Estimate compute, storage and runtime",
        question="What does this cost, and is it within budget?",
        operations=["training.plan"],
    ),
    LoopStep(
        step=7,
        key="approval",
        title="Request approval when the resource policy requires it",
        question="Who approved a request above the threshold?",
        operations=["training.plan", "training.execute"],
    ),
    LoopStep(
        step=8,
        key="execute",
        title="Run through the approved training service",
        question="Did every run get a persistent id, seed and dataset checksum?",
        operations=["training.execute"],
    ),
    LoopStep(
        step=9,
        key="metrics",
        title="Collect metrics and artefacts",
        question="What are the mean, dispersion and per-fold values?",
        operations=["run.inspect"],
    ),
    LoopStep(
        step=10,
        key="inspect",
        title="Independently inspect the run and its leakage report",
        question="Does the record still support the claim, including the split?",
        operations=["run.inspect", "cv.leakage_audit"],
    ),
    LoopStep(
        step=11,
        key="baseline",
        title="Compare against a predefined baseline",
        question="Is the difference larger than seed and fold noise, on more than one metric?",
        operations=["experiment.compare"],
    ),
    LoopStep(
        step=12,
        key="limitations",
        title="Record limitations and the next experiments",
        question="What would change the conclusion, and what is worth running next?",
        operations=["report.export", "planner.plan"],
    ),
)


class LoopStepStatus(NormalizedModel):
    step: int
    key: str
    title: str
    status: str
    evidence: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    next_action: str = ""


def research_loop_status(
    service: Any,
    target_key: str,
    *,
    dataset_id: str | None = None,
    run_ids: Sequence[str] = (),
    selection_basis: SelectionBasis | Mapping[str, Any] | None = None,
    hypothesis: str = "",
    max_experiments: int | None = None,
) -> OperationOutcome:
    """Report which loop steps the recorded evidence supports, with citations."""
    settings = service.settings
    budget = MlBudget.from_settings(settings)
    target = get_target(target_key)
    datasets = service.list_datasets(target_key)
    ready = [item for item in datasets if item.get("status") == "ready"]
    audit = grouped_cv_leakage_audit(
        service, target_key, dataset_id=dataset_id or (ready[0]["id"] if ready else None)
    )
    audit_result = audit.result or {}
    plan = plan_experiments(
        service,
        target_key,
        dataset_id=dataset_id or (ready[0]["id"] if ready else None),
        max_experiments=max_experiments,
        budget=budget,
    )
    plan_result = plan.result or {}
    coverage = plan_result.get("coverage") or {}
    completed_runs = list(run_ids)
    inspected = []
    metric_evidence: list[str] = []
    for run_id in run_ids:
        try:
            detail = service.get_run(run_id)
        except Exception:  # noqa: BLE001 - reported as a gap
            continue
        inspected.append(run_id)
        if detail.get("oof_metrics"):
            metric_evidence.append(run_id)
    baseline_present = any(
        model in (coverage.get("models_tried") or []) for model in BASELINE_MODELS
    )
    basis = (
        selection_basis
        if isinstance(selection_basis, SelectionBasis)
        else SelectionBasis.model_validate(selection_basis)
        if selection_basis is not None
        else None
    )
    estimate_runs = int(plan_result.get("expected_total_runs") or 0)
    statuses: list[LoopStepStatus] = []

    def record(
        key: str,
        status: str,
        *,
        evidence: Sequence[str] = (),
        gaps: Sequence[str] = (),
        next_action: str = "",
    ) -> None:
        step = next(item for item in RESEARCH_LOOP if item.key == key)
        statuses.append(
            LoopStepStatus(
                step=step.step,
                key=step.key,
                title=step.title,
                status=status,
                evidence=[item for item in evidence if item],
                gaps=[item for item in gaps if item],
                next_action=next_action,
            )
        )

    if target is None:
        record(
            "objective",
            "gap",
            gaps=[f"target {target_key!r} is not registered"],
            next_action="register targets through the prediction service before planning",
        )
    else:
        record(
            "objective",
            "satisfied" if target.enabled else "gap",
            evidence=[
                f"target:{target.id}",
                f"unit:{target.canonical_unit}",
                f"dimension:{target.dimension}",
            ],
            gaps=[] if target.enabled else ["target is disabled in this deployment"],
        )
    if ready:
        record(
            "dataset_audit",
            "satisfied",
            evidence=[
                f"dataset:{dataset['id']} rows:{dataset['observation_count']}"
                for dataset in ready[:3]
            ],
        )
    else:
        record(
            "dataset_audit",
            "gap",
            evidence=[f"versions:{len(datasets)}"],
            gaps=["no ready dataset version exists for this target"],
            next_action="build a dataset version through the prediction service",
        )
    split_ok = bool(audit_result.get("usable_for_selection"))
    record(
        "split_design",
        "satisfied" if split_ok else "gap",
        evidence=[
            f"verdict:{audit_result.get('verdict')}",
            f"strategy:{audit_result.get('strategy')}",
            f"critical:{audit_result.get('n_critical')}",
        ],
        gaps=[] if split_ok else ["the split fails the leakage audit"],
        next_action="" if split_ok else "re-audit under a grouped strategy before training",
    )
    record(
        "question",
        "satisfied" if hypothesis.strip() else "operator_input",
        evidence=[f"hypothesis:{hypothesis.strip()}"] if hypothesis.strip() else [],
        gaps=[] if hypothesis.strip() else ["no falsifiable question was stated for this loop"],
        next_action="" if hypothesis.strip() else "state what observation would falsify the claim",
    )
    proposals = plan_result.get("proposals") or []
    record(
        "matrix",
        "satisfied" if proposals else "gap",
        evidence=[f"proposal:{item.get('proposal_id')}" for item in proposals],
        gaps=[] if proposals else ["the planner found nothing worth running"],
        next_action="" if proposals else "inspect dataset coverage and eligibility",
    )
    within_budget = estimate_runs <= budget.max_runs
    record(
        "cost",
        "satisfied" if within_budget else "gap",
        evidence=[
            f"estimated_runs:{estimate_runs}",
            f"estimated_minutes:{plan_result.get('expected_total_minutes')}",
            f"max_runs:{budget.max_runs}",
        ],
        gaps=[] if within_budget else ["the planned runs exceed the per-request budget"],
        next_action="" if within_budget else "split the plan into approved requests",
    )
    approval_needed = estimate_runs > budget.approval_above_runs
    record(
        "approval",
        "required" if approval_needed else "satisfied",
        evidence=[f"approval_threshold:{budget.approval_above_runs}"],
        gaps=["an approval record is required above the threshold"] if approval_needed else [],
        next_action="" if not approval_needed else "obtain an approval reference before executing",
    )
    record(
        "execute",
        "satisfied" if completed_runs else "gap",
        evidence=[f"run:{run_id}" for run_id in completed_runs],
        gaps=[] if completed_runs else ["no run ids were supplied for this loop"],
        next_action="" if completed_runs else "execute an approved configuration",
    )
    record(
        "metrics",
        "satisfied" if metric_evidence else "gap",
        evidence=[f"metrics:{run_id}" for run_id in metric_evidence],
        gaps=[] if metric_evidence else ["no out-of-fold metrics were found for supplied runs"],
    )
    record(
        "inspect",
        "satisfied" if inspected and split_ok else "gap",
        evidence=[f"inspected:{run_id}" for run_id in inspected],
        gaps=(
            []
            if inspected and split_ok
            else [
                item
                for item in (
                    "no run was inspected" if not inspected else "",
                    "" if split_ok else "the leakage audit does not pass",
                )
                if item
            ]
        ),
        next_action="" if inspected and split_ok else "inspect a run and its leakage report",
    )
    basis_ok = (
        basis is not None
        and len(basis.seeds) >= budget.min_seeds_for_selection
        and len(basis.normalised_metrics()) >= 2
    )
    record(
        "baseline",
        "satisfied" if baseline_present and basis_ok else "gap",
        evidence=[
            f"baseline_present:{baseline_present}",
            f"seeds:{len(basis.seeds) if basis else 0}",
            f"metrics:{len(basis.normalised_metrics()) if basis else 0}",
        ],
        gaps=(
            []
            if baseline_present and basis_ok
            else [
                item
                for item in (
                    "" if baseline_present else "no baseline run is recorded",
                    "" if basis_ok else "the comparison basis has too few seeds or metrics",
                )
                if item
            ]
        ),
        next_action="" if baseline_present and basis_ok else "run the baseline and replicate seeds",
    )
    record(
        "limitations",
        "satisfied" if plan_result.get("deferred_proposals") or proposals else "operator_input",
        evidence=[
            f"deferred:{len(plan_result.get('deferred_proposals') or [])}",
            f"dataset:{plan_result.get('dataset', {}).get('dataset_id')}",
        ],
        gaps=[],
        next_action="export a report and record what would change the conclusion",
    )
    order = {step.key: step.step for step in RESEARCH_LOOP}
    statuses.sort(key=lambda item: order[item.key])
    satisfied = [item for item in statuses if item.status == "satisfied"]
    blocked = [item for item in statuses if item.status == "gap"]
    return outcome(
        "workflow.research_loop",
        result={
            "target_key": target_key,
            "hypothesis": hypothesis,
            "steps": [item.model_dump(mode="json") for item in statuses],
            "satisfied_count": len(satisfied),
            "gap_count": len(blocked),
            "blocked_steps": [item.key for item in blocked],
            "loop_complete": not blocked,
            "budget": budget.describe(),
            "selection_basis": basis.model_dump(mode="json") if basis else None,
            "ml_operations_version": ML_OPERATIONS_VERSION,
        },
        status=OperationStatus.OK if statuses else OperationStatus.PARTIAL,
        warnings=[
            f"step {item.step} ({item.key}) is unmet: {'; '.join(item.gaps)}" for item in blocked
        ],
        parameters={
            "target_key": target_key,
            "dataset_id": dataset_id,
            "run_ids": list(run_ids),
        },
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        limitations=[
            "the loop is a checklist, not a proof: it reports which steps have recorded evidence",
            "a satisfied checklist cannot make a weak experiment strong",
        ],
        provenance={"ml_operations_version": ML_OPERATIONS_VERSION},
    )


__all__ = [
    "RESEARCH_LOOP",
    "STEP_STATUSES",
    "LoopStep",
    "LoopStepStatus",
    "research_loop_status",
]
