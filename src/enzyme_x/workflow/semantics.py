"""Vocabulary, ordering and typed refusals for the autonomous research workflow.

EGIR (the :mod:`enzyme_x.research` package) owns sessions, iterations, gaps, claims,
scorecards and decisions. This package does **not** own any of that: it is a driver that
walks one EGIR iteration through a declared pipeline, delegates the specialist work to the
Milestone 9 workforce, executes approved compute through the MCP-backed tool gateway, and
returns typed results that EGIR persists on its own rows (``step_status``, ``scorecard``,
``ResearchEvent``, ``ResearchDecision``).

The vocabulary is deliberately small and explicit:

* a :class:`WorkflowType` is a reusable research pipeline with declared stages, required
  inputs, success criteria and approvals;
* a :class:`WorkflowStage` is one step of the pipeline, in the order the dossier expects;
* a :class:`StopReason` is *why* the loop stopped — a stop is always a first-class result,
  never a silent truncation;
* a :class:`ProgressKind` keeps research progress, new data, model improvement and better
  documentation apart, because they are not interchangeable.

Nothing here can relax a scientific constraint. Eligibility, leakage, evaluation and
approval rules live in the existing services; the helpers below only *refuse* attempts to
weaken them.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError

WORKFLOW_VERSION = "10.0.0"
SCHEMA_VERSION = "1.0.0"

#: Canonical stage order. A workflow definition selects a prefix-preserving subset of this
#: order; the dossier relies on the ordering when it reports what did and did not run.
STAGE_ORDER: tuple[str, ...] = (
    "scope",
    "evidence_audit",
    "gap_identification",
    "discovery",
    "verification",
    "protein_dossier",
    "dataset_model_audit",
    "hypotheses",
    "experiment_design",
    "approval",
    "execution",
    "validation",
    "critique",
    "synthesis",
    "scorecard",
    "iteration_decision",
)


class WorkflowType(str, Enum):
    """The reusable workflows an operator may start.

    Each type exists because the *questions it can answer*, the evidence it needs and the
    approvals it requires differ. They are not aliases of each other.
    """

    PETASE_LITERATURE_LANDSCAPE = "petase_literature_landscape"
    CANDIDATE_ENZYME_EVIDENCE_AUDIT = "candidate_enzyme_evidence_audit"
    SINGLE_PROTEIN_DOSSIER = "single_protein_dossier"
    SEQUENCE_STRUCTURE_FAMILY_COMPARISON = "sequence_structure_family_comparison"
    DATASET_QUALITY_INVESTIGATION = "dataset_quality_investigation"
    REPRESENTATION_ABLATION = "representation_ablation"
    UNCERTAINTY_ROBUSTNESS_AUDIT = "uncertainty_robustness_audit"
    ACTIVE_LEARNING_COMPARISON = "active_learning_comparison"
    NEW_MEASUREMENT_PRIORITISATION = "new_measurement_prioritisation"
    REPRODUCIBILITY_REPLICATION_AUDIT = "reproducibility_replication_audit"


class WorkflowStage(str, Enum):
    """One stage of the pipeline."""

    SCOPE = "scope"
    EVIDENCE_AUDIT = "evidence_audit"
    GAP_IDENTIFICATION = "gap_identification"
    DISCOVERY = "discovery"
    VERIFICATION = "verification"
    PROTEIN_DOSSIER = "protein_dossier"
    DATASET_MODEL_AUDIT = "dataset_model_audit"
    HYPOTHESES = "hypotheses"
    EXPERIMENT_DESIGN = "experiment_design"
    APPROVAL = "approval"
    EXECUTION = "execution"
    VALIDATION = "validation"
    CRITIQUE = "critique"
    SYNTHESIS = "synthesis"
    SCORECARD = "scorecard"
    ITERATION_DECISION = "iteration_decision"


class StageStatus(str, Enum):
    """What happened in one stage.

    ``BLOCKED`` is distinct from ``FAILED`` on purpose: a stage blocked by a missing
    approval or an exhausted budget is *expected*, and the workflow reports it as a
    limitation rather than an error.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


class StopReason(str, Enum):
    """Why an iteration loop stopped. Every loop ends with exactly one of these."""

    OBJECTIVE_SATISFIED = "objective_satisfied"
    MAX_ITERATIONS = "max_iterations"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PROGRESS_PLATEAU = "progress_plateau"
    DIMINISHING_RETURNS = "diminishing_returns"
    DUPLICATED_SEARCHES = "duplicated_searches"
    REPEATED_FAILURES = "repeated_failures"
    APPROVAL_UNAVAILABLE = "approval_unavailable"
    EVIDENCE_INSUFFICIENT = "evidence_insufficient"
    SCOPE_INVALID = "scope_invalid"
    CANCELLED = "cancelled"
    OPERATOR_STOP = "operator_stop"


class IterationVerdict(str, Enum):
    """The decision a completed iteration hands back to EGIR."""

    CONTINUE = "continue"
    STOP = "stop"


class ProgressKind(str, Enum):
    """Four different things that are often conflated into "progress"."""

    RESEARCH_PROGRESS = "research_progress"
    NEW_DATA = "new_data"
    MODEL_IMPROVEMENT = "model_improvement"
    DOCUMENTATION = "documentation"
    NONE = "none"


#: Strongest first. Used when an iteration reports a single headline kind; the per-kind
#: detail is always kept so the UI never has to guess which wins.
PROGRESS_ORDER: tuple[str, ...] = (
    ProgressKind.RESEARCH_PROGRESS.value,
    ProgressKind.NEW_DATA.value,
    ProgressKind.MODEL_IMPROVEMENT.value,
    ProgressKind.DOCUMENTATION.value,
    ProgressKind.NONE.value,
)

#: A progress kind that counts as *moving the science forward* for plateau detection.
SCIENTIFIC_PROGRESS: frozenset[str] = frozenset(
    {
        ProgressKind.RESEARCH_PROGRESS.value,
        ProgressKind.NEW_DATA.value,
        ProgressKind.MODEL_IMPROVEMENT.value,
    }
)


class ClaimClass(str, Enum):
    """What a dossier statement rests on, in decreasing strength."""

    EXPERIMENTAL = "experimental"
    DATABASE = "database_annotation"
    LITERATURE = "literature_claim"
    COMPUTATIONAL = "computational"
    HYPOTHESIS = "hypothesis"


class ApprovalKind(str, Enum):
    """Approvals a workflow can require before it spends anything."""

    RUN = "run"
    HPC_SUBMISSION = "hpc_submission"
    ML_TRAINING = "ml_training"
    MEMORY = "memory"


class OperationState(str, Enum):
    """How a non-completing operation is reported in the dossier."""

    FAILED = "failed"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"
    REFUSED = "refused"


#: Constraints an operator may never relax through a workflow parameter. They live in the
#: scientific services; the workflow's job is to refuse the request rather than forward it.
PROTECTED_CONSTRAINTS: frozenset[str] = frozenset(
    {
        "eligibility",
        "eligible_for_experiment",
        "leakage",
        "locked_test",
        "test_split",
        "split_strategy",
        "evaluation",
        "evaluation_metric",
        "approval",
        "min_verified_evidence",
        "evidence_quality",
    }
)


class WorkflowError(EnzymeXError):
    """Base class for a refused workflow operation."""

    reason = "workflow_refused"


class UnknownWorkflowError(WorkflowError):
    """A workflow key that is not in the catalogue."""

    reason = "unknown_workflow"


class ScopeError(WorkflowError):
    """The objective cannot be turned into a falsifiable, bounded scope."""

    reason = "scope_invalid"


class ProtectedConstraintError(WorkflowError):
    """A request tried to relax an eligibility, leakage or evaluation constraint."""

    reason = "protected_constraint"


class BudgetRefusedError(WorkflowError):
    """The next charge would exceed a per-iteration budget."""

    reason = "budget_exhausted"


class EvidenceInsufficientError(WorkflowError):
    """There is not enough verified evidence to answer the iteration's questions."""

    reason = "evidence_insufficient"


class ApprovalUnavailableError(WorkflowError):
    """A required human approval was not supplied."""

    reason = "approval_unavailable"


class DuplicateSearchError(WorkflowError):
    """The same query has already been searched in this session."""

    reason = "duplicated_search"


class DossierIntegrityError(WorkflowError):
    """A dossier section would make a claim its records do not support."""

    reason = "dossier_integrity"


class StageFailure(WorkflowError):
    """A stage raised; the raw error is preserved as ``cause``."""

    reason = "stage_failed"

    def __init__(self, stage: str, cause: BaseException) -> None:
        self.stage = stage
        self.cause = cause
        super().__init__(f"{stage} failed: {cause}")


def stage_index(stage: WorkflowStage | str) -> int:
    """Position of a stage in the canonical order (``-1`` when unknown)."""

    key = stage.value if isinstance(stage, WorkflowStage) else str(stage)
    try:
        return STAGE_ORDER.index(key)
    except ValueError:
        return -1


def ordered(stages: tuple[WorkflowStage, ...] | list[WorkflowStage]) -> tuple[WorkflowStage, ...]:
    """Return ``stages`` in canonical order, rejecting duplicates."""

    keys = [stage.value for stage in stages]
    if len(set(keys)) != len(keys):
        raise ScopeError(f"duplicate stages in a workflow definition: {keys}")
    return tuple(sorted(stages, key=stage_index))


def headline(kinds: list[str]) -> ProgressKind:
    """The strongest progress kind present (``NONE`` when the list is empty)."""

    for candidate in PROGRESS_ORDER:
        if candidate in kinds:
            return ProgressKind(candidate)
    return ProgressKind.NONE


def refusal_payload(exc: WorkflowError) -> dict[str, Any]:
    """A JSON-safe description of a refusal (for events and CLI/API errors)."""

    return {
        "reason": exc.reason,
        "error": type(exc).__name__,
        "message": str(exc),
        "details": dict(getattr(exc, "details", {}) or {}),
    }
