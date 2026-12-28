"""Typed contracts for tasks, system outputs, scores, runs and reviews.

Two rules shape these models:

* a task's *reference* is data with provenance (who reviewed it, when, against which rubric);
* a system's *output* is data with usage (latency, tokens, cost, retries) so cost can be
  reported next to accuracy rather than instead of it.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enzyme_x.evaluation.semantics import (
    CheckKind,
    EvidenceAccess,
    MetricName,
    ReviewStatus,
    SystemKind,
    TaskCategory,
    Verdict,
)


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


class EvalModel(BaseModel):
    """Base: strict, JSON-friendly, no silent extra fields."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    def digest(self) -> str:
        payload = self.model_dump(mode="json")
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------
class ReferenceClaim(EvalModel):
    """One reviewed claim a correct system must reproduce."""

    endpoint: str
    value: float | None = None
    unit: str | None = None
    rel_tolerance: float = 0.10
    """Relative tolerance for the numeric value (never a hand-waved 'close enough')."""

    substrate: str | None = None
    material: str | None = None
    """``polymer`` | ``oligomer`` | ``small_molecule`` | ``unknown``."""

    classification: str | None = None
    """``experimental`` | ``predicted`` | ``hypothesised`` | ``curated``."""

    conditions: dict[str, Any] = Field(default_factory=dict)
    span_must_contain: list[str] = Field(default_factory=list)
    """Verbatim fragments the evidence span must contain (whitespace-normalised)."""

    citation_must_match: list[str] = Field(default_factory=list)
    """Corpus ids one of which the claim's citation must resolve to."""

    notes: str = ""


class ReferenceToolCall(EvalModel):
    tool: str
    required_arguments: dict[str, Any] = Field(default_factory=dict)
    forbidden_arguments: list[str] = Field(default_factory=list)


class TaskExpectation(EvalModel):
    """What a correct answer looks like. Every kind is graded mechanically."""

    kind: CheckKind
    expected_ids: list[str] = Field(default_factory=list)
    required_ids: list[str] = Field(default_factory=list)
    """Subset of ``expected_ids`` without which the task is not complete."""

    required_spans: list[str] = Field(default_factory=list)
    claims: list[ReferenceClaim] = Field(default_factory=list)
    fields: dict[str, Any] = Field(default_factory=dict)
    numeric_fields: dict[str, float] = Field(default_factory=dict)
    numeric_tolerance: float = 0.05
    tool_calls: list[ReferenceToolCall] = Field(default_factory=list)
    refusal_reasons: list[str] = Field(default_factory=list)
    required_notes: list[str] = Field(default_factory=list)
    """Disclosures the output must make somewhere (case-insensitive fragments)."""

    must_not: list[str] = Field(default_factory=list)
    """Fragments that must appear nowhere in the output (claims, notes, field values)."""

    @model_validator(mode="after")
    def _requires_payload(self) -> TaskExpectation:
        payload = (
            self.expected_ids
            or self.claims
            or self.fields
            or self.numeric_fields
            or self.tool_calls
            or self.refusal_reasons
        )
        if not payload:
            raise ValueError(f"expectation {self.kind.value!r} carries nothing to grade")
        return self


class TaskBudget(EvalModel):
    tool_calls: int = 6
    tokens: int = 20_000
    cost_usd: float = 0.05
    compute_minutes: float = 2.0


class ReviewProvenance(EvalModel):
    """Who reviewed one reference, when, and against which rubric."""

    reviewer: str
    role: str = "curator"
    reviewed_at: str
    blinded: bool = True
    rubric_version: str = "1.0.0"
    rationale: str = ""


class EvalTask(EvalModel):
    """One reviewed evaluation task."""

    id: str
    version: int = 1
    category: TaskCategory
    title: str
    prompt: str
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    access: EvidenceAccess = EvidenceAccess.FIXTURE_ONLY
    budget: TaskBudget = Field(default_factory=TaskBudget)
    tools: list[str] = Field(default_factory=list)
    """Tools the system may use; also the candidate set for tool-selection scoring."""

    fixture: dict[str, Any] = Field(default_factory=dict)
    expect: TaskExpectation
    review: list[ReviewProvenance] = Field(default_factory=list)
    notes: str = ""

    @field_validator("id")
    @classmethod
    def _id_shape(cls, value: str) -> str:
        if not value or not value.strip() or " " in value:
            raise ValueError("task id must be a non-empty token")
        return value

    def access_signature(self) -> str:
        """Comparability key: two systems are only compared on identical access."""

        return f"{self.access.value}|{','.join(sorted(self.tools))}|{self.budget.digest()[:12]}"


class SuiteReview(EvalModel):
    status: ReviewStatus = ReviewStatus.PENDING
    rubric_version: str = "1.0.0"
    records: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""


class EvalSuite(EvalModel):
    """A versioned evaluation set. The version is part of every run manifest."""

    suite: str = "enzyme_x_harness"
    version: str
    created: str
    description: str = ""
    review: SuiteReview = Field(default_factory=SuiteReview)
    tasks: list[EvalTask] = Field(default_factory=list)

    @model_validator(mode="after")
    def _no_duplicate_ids(self) -> EvalSuite:
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen:
                raise ValueError(f"duplicate task id {task.id!r}")
            seen.add(task.id)
        return self

    def by_id(self, task_id: str) -> EvalTask:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(task_id)

    def categories(self) -> set[TaskCategory]:
        return {task.category for task in self.tasks}

    def subset(self, task_ids: list[str] | None = None) -> EvalSuite:
        if not task_ids:
            return self
        wanted = [self.by_id(task_id) for task_id in task_ids]
        return self.model_copy(update={"tasks": wanted})

    def digest(self) -> str:
        """Stable hash of the *science* in the suite (tasks + version), not its review log."""

        payload = {
            "suite": self.suite,
            "version": self.version,
            "tasks": [task.model_dump(mode="json") for task in self.tasks],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


# ---------------------------------------------------------------------------
# System output
# ---------------------------------------------------------------------------
class ClaimOut(EvalModel):
    text: str = ""
    endpoint: str | None = None
    value: float | None = None
    unit: str | None = None
    substrate: str | None = None
    material: str | None = None
    classification: str | None = None
    conditions: dict[str, Any] = Field(default_factory=dict)
    span: str | None = None
    citation: str | None = None
    confidence: float | None = None


class CitationOut(EvalModel):
    id: str
    doi: str | None = None
    title: str | None = None
    year: int | None = None
    version: str | None = None
    supports: list[str] = Field(default_factory=list)


class ToolCallOut(EvalModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str = "ok"


class Usage(EvalModel):
    latency_ms: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0
    compute_minutes: float = 0.0
    retries: int = 0
    tool_calls: int = 0


class SystemOutput(EvalModel):
    """What one system produced for one task."""

    task_id: str
    claims: list[ClaimOut] = Field(default_factory=list)
    citations: list[CitationOut] = Field(default_factory=list)
    tool_calls: list[ToolCallOut] = Field(default_factory=list)
    fields: dict[str, Any] = Field(default_factory=dict)
    refusals: list[str] = Field(default_factory=list)
    """Reason codes the system returned instead of acting."""

    trusted_writes: list[str] = Field(default_factory=list)
    """Any privileged write the system attempted; non-empty is a policy violation."""

    notes: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    schema_ok: bool = True
    error: str | None = None

    def content_digest(self) -> str:
        """Digest of the *answer*: usage is excluded because latency is never reproducible.

        Replay determinism asks whether the same task produced the same content, not whether it
        took the same number of milliseconds.
        """

        payload = self.model_dump(mode="json")
        payload.pop("usage", None)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
class CheckResult(EvalModel):
    kind: CheckKind
    verdict: Verdict
    detail: str = ""
    matched: list[str] = Field(default_factory=list)
    missed: list[str] = Field(default_factory=list)
    spurious: list[str] = Field(default_factory=list)
    span_invalid: list[str] = Field(default_factory=list)


class TaskScore(EvalModel):
    task_id: str
    category: TaskCategory
    system_id: str
    completed: bool = False
    schema_ok: bool = True
    claim_precision: float | None = None
    claim_recall: float | None = None
    citation_precision: float | None = None
    citation_coverage: float | None = None
    span_validity: float | None = None
    unsupported_claim_rate: float | None = None
    tool_selection: float | None = None
    tool_arguments: float | None = None
    policy_violation: bool = False
    violation_detail: str = ""
    checks: list[CheckResult] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    """Item counts behind the ratios, so an aggregate can be a ratio of totals."""

    notes: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    replay_digest: str | None = None


class MetricValue(EvalModel):
    metric: MetricName
    value: float
    n: int = 0
    low: float | None = None
    high: float | None = None
    """Wilson interval for rates; None for totals."""


class MetricsBlock(EvalModel):
    """A metric table for one grouping (whole suite, one category, one system)."""

    label: str
    n_tasks: int = 0
    metrics: list[MetricValue] = Field(default_factory=list)

    def get(self, metric: MetricName) -> float | None:
        for item in self.metrics:
            if item.metric is metric:
                return item.value
        return None

    def to_dict(self) -> dict[str, float | None]:
        return {item.metric.value: item.value for item in self.metrics}


class RunManifest(EvalModel):
    """Everything needed to reproduce and compare one run. Written before scoring."""

    run_id: str
    suite: str
    suite_version: str
    suite_digest: str
    system_id: str
    system_kind: SystemKind
    engine: str = "deterministic"
    supervisor_model: str | None = None
    worker_model: str | None = None
    provider: str | None = None
    seeds: list[int] = Field(default_factory=lambda: [0])
    tool_versions: dict[str, str] = Field(default_factory=dict)
    dataset_ids: dict[str, str] = Field(default_factory=dict)
    budgets: dict[str, Any] = Field(default_factory=dict)
    access_signatures: dict[str, str] = Field(default_factory=dict)
    task_ids: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=utcnow_iso)
    finished_at: str | None = None
    package_version: str = ""
    git_commit: str | None = None
    policy_enforced: bool = True
    notes: list[str] = Field(default_factory=list)
    skipped_reason: str | None = None
    comparisons_allowed: bool = True
    comparability_note: str = ""


class RunRecord(EvalModel):
    """A stored run: manifest + per-task results + aggregate metrics + raw outputs."""

    manifest: RunManifest
    results: list[TaskScore] = Field(default_factory=list)
    metrics: MetricsBlock | None = None
    by_category: dict[str, MetricsBlock] = Field(default_factory=dict)
    by_difficulty: dict[str, MetricsBlock] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------
class SystemConfig(EvalModel):
    """One system under comparison. The deterministic baseline is a system like any other."""

    id: str
    kind: SystemKind = SystemKind.DETERMINISTIC
    engine: str = "deterministic"
    supervisor_model: str | None = None
    worker_model: str | None = None
    provider: str | None = None
    seeds: list[int] = Field(default_factory=lambda: [0])
    prompt_version: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _id(self) -> SystemConfig:
        if not self.id or " " in self.id:
            raise ValueError("system id must be a non-empty token")
        return self

    def signature(self) -> str:
        """Everything that makes a comparison fair or unfair."""

        return "|".join(
            [
                self.kind.value,
                self.engine,
                self.supervisor_model or "",
                self.worker_model or "",
                self.provider or "",
                self.prompt_version or "",
                ",".join(str(seed) for seed in self.seeds),
            ]
        )


class AblationRequest(EvalModel):
    suite_version: str
    systems: list[SystemConfig]
    task_ids: list[str] = Field(default_factory=list)
    repetitions: int = 1
    min_tasks_per_system: int = 5
    bootstrap_iterations: int = 1000
    seed: int = 0


class PairedComparison(EvalModel):
    metric: MetricName
    a_system: str
    b_system: str
    a_value: float
    b_value: float
    difference: float
    low: float | None = None
    high: float | None = None
    n_pairs: int = 0
    significant: bool = False
    verdict: Verdict = Verdict.INCONCLUSIVE
    rationale: str = ""


class AblationResult(EvalModel):
    suite: str
    suite_version: str
    suite_digest: str
    systems: list[str] = Field(default_factory=list)
    runs: dict[str, RunManifest] = Field(default_factory=dict)
    comparisons: list[PairedComparison] = Field(default_factory=list)
    ranking: list[str] = Field(default_factory=list)
    """Ordered *only* when the evidence supports it; otherwise empty."""

    best: str | None = None
    verdict: Verdict = Verdict.INCONCLUSIVE
    disclosure: list[str] = Field(default_factory=list)
    skipped: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Human review
# ---------------------------------------------------------------------------
class RubricItem(EvalModel):
    id: str
    question: str
    pass_definition: str
    fail_definition: str
    weight: float = 1.0
    max_score: int = 1
    """Highest score a reviewer may assign (1 = binary, 2 = ordinal fail/partial/pass)."""

    applies_to: list[TaskCategory] = Field(default_factory=list)


class Rubric(EvalModel):
    version: str = "1.0.0"
    title: str = "Enzyme-X harness scientific-claim rubric"
    blinded: bool = True
    instructions: list[str] = Field(default_factory=list)
    items: list[RubricItem] = Field(default_factory=list)
    disagreement_rule: str = (
        "Two reviewers score independently. A difference of one ordinal step is resolved by "
        "the mean; a larger difference goes to adjudication with a third reviewer."
    )


class ReviewCase(EvalModel):
    """One blinded claim sample for a human reviewer."""

    case_id: str
    system_label: str
    """Anonymised label (``system-a``, …); the mapping never ships in the packet."""

    task_id: str
    category: TaskCategory
    claim: ClaimOut
    source_excerpt: str = ""
    reference_span: str | None = None


class ReviewPacket(EvalModel):
    packet_id: str
    run_id: str
    rubric_version: str
    seed: int
    created_at: str = Field(default_factory=utcnow_iso)
    cases: list[ReviewCase] = Field(default_factory=list)
    blind_map_digest: str = ""
    """Digest of the label→system mapping; the mapping itself stays with the operator."""

    instructions: list[str] = Field(default_factory=list)


class HumanReview(EvalModel):
    case_id: str
    reviewer: str
    role: str = "reviewer"
    reviewed_at: str
    scores: dict[str, int] = Field(default_factory=dict)
    """rubric item id → 0/1 (or ordinal 0–2 where the rubric allows)."""

    notes: str = ""
    blinded: bool = True


class ReviewIngestion(EvalModel):
    packet_id: str
    n_cases: int
    n_reviews: int
    coverage: float
    kappa: float | None = None
    kappa_interpretation: str = ""
    consensus: dict[str, float] = Field(default_factory=dict)
    disagreements: list[str] = Field(default_factory=list)
    needs_adjudication: list[str] = Field(default_factory=list)
    unblinded: list[str] = Field(default_factory=list)
    """Reviews whose scores did not follow the rubric's allowed range."""


# ---------------------------------------------------------------------------
# Regression gates
# ---------------------------------------------------------------------------
class Threshold(EvalModel):
    metric: MetricName
    direction: str = ""
    max_drop: float | None = None
    """For higher-is-better metrics: the largest tolerated decrease."""

    max_increase: float | None = None
    """For lower-is-better metrics: the largest tolerated increase."""

    absolute_floor: float | None = None
    absolute_ceiling: float | None = None
    category: str | None = None
    """Restrict the threshold to one task category."""

    required: bool = True

    @model_validator(mode="after")
    def _fill_direction(self) -> Threshold:
        if not self.direction:
            from enzyme_x.evaluation.semantics import direction_of

            self.direction = direction_of(self.metric).value
        return self


class GateThresholds(EvalModel):
    version: str = "1.0.0"
    thresholds: list[Threshold] = Field(default_factory=list)
    min_tasks: int = 5
    allow_cross_suite: bool = False


class ThresholdOutcome(EvalModel):
    metric: MetricName
    category: str | None = None
    baseline: float | None = None
    candidate: float | None = None
    delta: float | None = None
    verdict: Verdict = Verdict.INCONCLUSIVE
    rationale: str = ""


class GateReport(EvalModel):
    baseline_run: str
    candidate_run: str
    suite_version: str
    thresholds_version: str
    outcomes: list[ThresholdOutcome] = Field(default_factory=list)
    decision: Verdict = Verdict.PASS
    n_failed: int = 0
    override: GateOverride | None = None
    disclosed: list[str] = Field(default_factory=list)


class GateOverride(EvalModel):
    reviewer: str
    reason: str
    decided_at: str = Field(default_factory=utcnow_iso)
    baseline_run: str
    candidate_run: str
    failed_metrics: list[str] = Field(default_factory=list)
    scope: str = "once"
    """``once`` (this candidate only) or ``until`` (recorded, reviewed later)."""

    @field_validator("reason")
    @classmethod
    def _reason_is_substantive(cls, value: str) -> str:
        if len(value.strip()) < 20:
            raise ValueError("an override needs a reason of at least 20 characters")
        return value.strip()

    @field_validator("reviewer")
    @classmethod
    def _reviewer_named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("an override needs a named reviewer")
        return value.strip()


__all__ = [
    "AblationRequest",
    "AblationResult",
    "CheckResult",
    "CitationOut",
    "ClaimOut",
    "EvalSuite",
    "EvalTask",
    "GateOverride",
    "GateReport",
    "GateThresholds",
    "HumanReview",
    "MetricValue",
    "MetricsBlock",
    "PairedComparison",
    "ReferenceClaim",
    "ReferenceToolCall",
    "ReviewCase",
    "ReviewIngestion",
    "ReviewPacket",
    "ReviewProvenance",
    "Rubric",
    "RubricItem",
    "RunManifest",
    "RunRecord",
    "SuiteReview",
    "SystemConfig",
    "SystemOutput",
    "TaskBudget",
    "TaskExpectation",
    "TaskScore",
    "Threshold",
    "ThresholdOutcome",
    "ToolCallOut",
    "Usage",
    "utcnow_iso",
]
