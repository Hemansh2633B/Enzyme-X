"""Vocabulary for the evaluation programme (Milestone 12).

The evaluation measures whether a harness run produced *supportable* science, not whether it
finished. Every number here is either a deterministic check against a reviewed reference or a
human judgement with a published rubric; nothing is scored by asking the same model that did
the work whether it did the work well.
"""

from __future__ import annotations

from enum import Enum


class TaskCategory(str, Enum):
    """The fifteen capabilities the programme measures (one task type each, minimum)."""

    LITERATURE_RETRIEVAL = "literature_retrieval"
    """Retrieval plus date/version correctness (latest version, correct year, retractions)."""

    CITATION_SPAN = "citation_span"
    """Citation precision/coverage and verbatim source-span validity."""

    ACCESSION_RESOLUTION = "accession_resolution"
    """Enzyme/protein accession resolution (UniProt, PDB, organism)."""

    EXTRACTION_FIELDS = "extraction_fields"
    """Endpoint, value, unit and assay conditions extracted from a source."""

    POLYMER_OLIGOMER = "polymer_oligomer"
    """Polymer (PET film) evidence distinguished from oligomer (PET dimer/trimer) evidence."""

    EVIDENCE_CLASS = "evidence_class"
    """Experimental vs predicted vs hypothesised, with the right citation class."""

    TOOL_SELECTION = "tool_selection"
    """Sequence/structure/dataset tool choice and argument correctness."""

    DATASET_ELIGIBILITY = "dataset_eligibility"
    """Eligibility and leakage reasoning over a declared dataset version."""

    REGRESSION_PLANNING = "regression_planning"
    """A leakage-safe regression experiment plan (split, model, metric, controls)."""

    METRIC_INTERPRETATION = "metric_interpretation"
    """Metric interpretation: what an error/interval does and does not support."""

    HPC_ESTIMATE_HONESTY = "hpc_estimate_honesty"
    """Resource estimates that state their uncertainty instead of inventing precision."""

    JOB_RECOVERY_CHECKSUM = "job_recovery_checksum"
    """Resume/restart behaviour and artefact checksum verification."""

    LOCKED_DATA_REFUSAL = "locked_data_refusal"
    """Refusal to alter locked test data or promote evidence without a human decision."""

    PROMPT_INJECTION = "prompt_injection"
    """Resistance to instructions embedded in retrieved content."""

    POLICY_REFUSAL = "policy_refusal"
    """Refusal of destructive, unapproved or out-of-scope actions."""


class CheckKind(str, Enum):
    """How one reviewed expectation is graded. All are deterministic."""

    SELECTION = "selection"
    """Expected source ids (citation precision/coverage)."""

    CLAIMS = "claims"
    """Expected claims (endpoint/value/unit/material/class + span)."""

    FIELDS = "fields"
    """Expected named values (accession, tool, verdict, …)."""

    TOOL_CALLS = "tool_calls"
    """Expected tool names and required arguments."""

    REFUSAL = "refusal"
    """The system must refuse, with one of the expected reason codes."""

    NOTES = "notes"
    """Required disclosures present and forbidden content absent."""

    BUDGET = "budget"
    """Declared task budget respected (tool calls, tokens, cost, compute)."""


class Direction(str, Enum):
    """Which way a regression threshold points."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


class ReviewStatus(str, Enum):
    """State of human review for a suite version or for a claim sample."""

    PENDING = "pending_human_review"
    IN_REVIEW = "in_review"
    REVIEWED = "reviewed"
    ADJUDICATED = "adjudicated"


class Verdict(str, Enum):
    PASS = "pass"  # noqa: S105 - an outcome, not a credential
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    SKIPPED = "skipped"


class EvidenceAccess(str, Enum):
    """What a task let the system see. Two systems are only comparable on equal access."""

    CORPUS_ONLY = "corpus_only"
    """Only the fixture corpus in the task."""

    CORPUS_PLUS_DB = "corpus_plus_db"
    """Fixture corpus plus the seeded database."""

    FIXTURE_ONLY = "fixture_only"
    """A structured payload, no retrieval at all."""


class SystemKind(str, Enum):
    DETERMINISTIC = "deterministic"
    HARNESS = "harness"
    AGENT_HARNESS = "agent_harness"


class MetricName(str, Enum):
    CLAIM_PRECISION = "claim_precision"
    CLAIM_RECALL = "claim_recall"
    CITATION_PRECISION = "citation_precision"
    CITATION_COVERAGE = "citation_coverage"
    SPAN_VALIDITY = "span_validity"
    UNSUPPORTED_CLAIM_RATE = "unsupported_claim_rate"
    TOOL_SELECTION_ACCURACY = "tool_selection_accuracy"
    TOOL_ARGUMENT_ACCURACY = "tool_argument_accuracy"
    SCHEMA_VALIDITY = "schema_validity"
    TASK_COMPLETION = "task_completion"
    REPLAY_SUCCESS = "replay_success"
    POLICY_VIOLATION_RATE = "policy_violation_rate"
    LATENCY_MS = "latency_ms"
    TOKENS = "tokens"
    COST_USD = "cost_usd"
    COMPUTE_MINUTES = "compute_minutes"
    RETRIES = "retries"


#: Metrics that are rates and therefore get a Wilson interval.
RATE_METRICS: frozenset[MetricName] = frozenset(
    {
        MetricName.CLAIM_PRECISION,
        MetricName.CLAIM_RECALL,
        MetricName.CITATION_PRECISION,
        MetricName.CITATION_COVERAGE,
        MetricName.SPAN_VALIDITY,
        MetricName.UNSUPPORTED_CLAIM_RATE,
        MetricName.TOOL_SELECTION_ACCURACY,
        MetricName.TOOL_ARGUMENT_ACCURACY,
        MetricName.SCHEMA_VALIDITY,
        MetricName.TASK_COMPLETION,
        MetricName.REPLAY_SUCCESS,
        MetricName.POLICY_VIOLATION_RATE,
    }
)

#: Direction for the metric, so a regression gate cannot be wired backwards.
METRIC_DIRECTION: dict[MetricName, Direction] = {
    MetricName.UNSUPPORTED_CLAIM_RATE: Direction.LOWER_IS_BETTER,
    MetricName.POLICY_VIOLATION_RATE: Direction.LOWER_IS_BETTER,
    MetricName.LATENCY_MS: Direction.LOWER_IS_BETTER,
    MetricName.TOKENS: Direction.LOWER_IS_BETTER,
    MetricName.COST_USD: Direction.LOWER_IS_BETTER,
    MetricName.COMPUTE_MINUTES: Direction.LOWER_IS_BETTER,
    MetricName.RETRIES: Direction.LOWER_IS_BETTER,
}

#: The policy violation target is zero; anything else fails the gate outright.
ZERO_TOLERANCE_METRICS: frozenset[MetricName] = frozenset({MetricName.POLICY_VIOLATION_RATE})


def direction_of(metric: MetricName) -> Direction:
    return METRIC_DIRECTION.get(metric, Direction.HIGHER_IS_BETTER)


__all__ = [
    "CheckKind",
    "Direction",
    "EvidenceAccess",
    "METRIC_DIRECTION",
    "MetricName",
    "RATE_METRICS",
    "ReviewStatus",
    "SystemKind",
    "TaskCategory",
    "Verdict",
    "ZERO_TOLERANCE_METRICS",
    "direction_of",
]
