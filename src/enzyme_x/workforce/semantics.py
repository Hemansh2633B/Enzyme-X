"""Vocabulary, versions and typed refusals for the research workforce.

The workforce is a *coordination* layer. It does not contain science: every claim it
carries is a reference to an Enzyme-X record, an evidence id or a run id, and every
refusal is a named error rather than a quiet downgrade. The vocabulary here is
deliberately small so a reader can tell what a report *is*:

* a :class:`WorkerRole` is a bounded job with one responsibility;
* a :class:`MemoryStatus` says whether a remembered fact may be quoted as reviewed;
* a :class:`EvidenceBasis` says what a statement rests on.

Nothing in this module can grant a permission. Grants are resolved from
:mod:`enzyme_x.workforce.roster` against the live MCP registry, and approvals are recorded
by a human actor through the service — a worker can neither widen its tool set nor approve
its own output.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

WORKFORCE_VERSION = "9.0.0"
SCHEMA_VERSION = "1.0.0"

#: Roles a worker's report may rest on. Ordered from strongest to weakest on purpose:
#: the ordering is used by the critic, never as a vote count.
EVIDENCE_ORDER: tuple[str, ...] = (
    "experimental_measurement",
    "database_annotation",
    "curated_record",
    "deterministic_computation",
    "literature_assertion",
    "model_prediction",
    "hypothesis",
    "unavailable",
)


class StrictModel(BaseModel):
    """Report base: unknown fields are rejected, never silently carried."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, str_strip_whitespace=True)


class WorkforceRole(StrEnum):
    """The eight specialist roles. Each has one responsibility and one schema."""

    SUPERVISOR = "research_supervisor"
    LITERATURE = "literature_scientist"
    PROTEIN = "protein_scientist"
    EVIDENCE = "evidence_curator"
    DATASET = "dataset_scientist"
    ML = "ml_scientist"
    HPC = "hpc_scientist"
    AUDITOR = "reproducibility_auditor"


class MemoryStatus(StrEnum):
    """Where a remembered fact sits in the trust ladder.

    ``PROPOSED`` records are visible (they are how contradictions stay visible) but are
    never quoted as reviewed knowledge. Promotion to ``REVIEWED`` requires a human
    approver who is not the producer.
    """

    PROPOSED = "proposed"
    REVIEWED = "reviewed"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"


class MemoryScope(StrEnum):
    """Which store a record belongs to."""

    RUN = "run_context"
    PROJECT = "project_memory"
    SKILL = "skill_library"


class ReportStatus(StrEnum):
    OK = "ok"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    BLOCKED = "blocked"
    DUPLICATE = "duplicate"


class TaskState(StrEnum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class RunState(StrEnum):
    PLANNING = "planning"
    EXECUTING = "executing"
    AWAITING_APPROVAL = "awaiting_approval"
    PAUSED = "paused"
    COMPLETED = "completed"
    COMPLETED_WITH_LIMITATIONS = "completed_with_limitations"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ConflictVerdict(StrEnum):
    """Outcome of resolving a worker disagreement."""

    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    NEEDS_EVIDENCE = "needs_evidence"


class WorkforceError(Exception):
    """Base class for a refused workforce operation."""

    reason = "workforce_refused"


class UnknownRoleError(WorkforceError):
    """A role key that is not in the roster."""

    reason = "unknown_role"


class ToolNotGrantedError(WorkforceError):
    """A task asked for a tool outside its role's least-privilege set."""

    reason = "tool_not_granted"


class RoleDeclarationError(WorkforceError):
    """The roster declares a tool the registry does not offer, or out of the role's ceiling."""

    reason = "role_declaration_invalid"


class SchemaRefusedError(WorkforceError):
    """A report did not validate against the role's declared output schema."""

    reason = "schema_refused"


class DelegationRefusedError(WorkforceError):
    """A delegation without an independent purpose or a declared schema."""

    reason = "delegation_refused"


class ParallelConflictError(WorkforceError):
    """Two tasks would run in parallel while mutating the same state or resource."""

    reason = "parallel_conflict"


class InsufficientContextError(WorkforceError):
    """The isolated context cannot carry the evidence or caveats the task requires."""

    reason = "insufficient_context"


class UnprovenancedMemoryError(WorkforceError):
    """A remembered fact without evidence ids or a run id."""

    reason = "unprovenanced_memory"


class SelfApprovalError(WorkforceError):
    """A worker (or the same actor) tried to approve its own output."""

    reason = "self_approval"


class MemoryConfidenceError(WorkforceError):
    """A low-confidence model summary was promoted to reviewed memory."""

    reason = "low_confidence_memory"


class RetentionDeniedError(WorkforceError):
    """Deletion is not permitted by the operator's retention policy."""

    reason = "retention_denied"


class RunNotFoundError(WorkforceError):
    """No workforce run with that id."""

    reason = "run_not_found"


class UnknownMemoryError(WorkforceError):
    """No memory record with that id."""

    reason = "unknown_memory"


class UnknownPlaybookError(WorkforceError):
    """No skill playbook with that role/name/version."""

    reason = "unknown_playbook"


class PlaybookError(WorkforceError):
    """A skill/playbook without a version or without tests."""

    reason = "playbook_refused"


class CancelledRunError(WorkforceError):
    """The run was cancelled; no further task may start."""

    reason = "run_cancelled"


__all__ = [
    "EVIDENCE_ORDER",
    "SCHEMA_VERSION",
    "WORKFORCE_VERSION",
    "CancelledRunError",
    "ConflictVerdict",
    "DelegationRefusedError",
    "InsufficientContextError",
    "MemoryConfidenceError",
    "MemoryScope",
    "MemoryStatus",
    "ParallelConflictError",
    "PlaybookError",
    "ReportStatus",
    "RoleDeclarationError",
    "RetentionDeniedError",
    "RunNotFoundError",
    "RunState",
    "SchemaRefusedError",
    "SelfApprovalError",
    "StrictModel",
    "TaskState",
    "ToolNotGrantedError",
    "UnknownMemoryError",
    "UnknownPlaybookError",
    "UnknownRoleError",
    "UnprovenancedMemoryError",
    "WorkforceError",
    "WorkforceRole",
]
