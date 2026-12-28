"""Specialist research workforce (Milestone 9).

Eight roles with one responsibility each, bounded tool sets, strict output schemas,
isolated context windows, three memory stores and an independent critic. The workforce is a
coordination layer on top of the existing runtime, MCP tools and scientific services; it
does not re-implement scheduling, science or approval.

See ``docs/workforce/AGENT_WORKFORCE.md`` for the role table, the delegation rules and the
memory policy.
"""

from enzyme_x.workforce.context import WorkerContext, build_context
from enzyme_x.workforce.contracts import (
    Citation,
    CritiqueFinding,
    CritiqueReport,
    Delegation,
    Disagreement,
    Resolution,
    SupervisorPlan,
    Synthesis,
    TaskNode,
    WorkerBrief,
    WorkerReport,
    WorkforceRun,
)
from enzyme_x.workforce.critique import audit, scan_untrusted
from enzyme_x.workforce.delegation import (
    DelegationPlan,
    conflicts,
    delegation,
    plan_parallel_groups,
    validate_plan,
)
from enzyme_x.workforce.execution import (
    BudgetedGateway,
    DeterministicExecutor,
    DictToolGateway,
    ToolCallResult,
)
from enzyme_x.workforce.idempotency import IdempotencyLedger, make_key
from enzyme_x.workforce.memory import (
    MemoryKeys,
    MemoryRecord,
    Playbook,
    ProjectMemoryStore,
    RetentionPolicy,
    RunContextStore,
    SkillsLibrary,
)
from enzyme_x.workforce.reconcile import EvidenceFact, find_disagreements, resolve
from enzyme_x.workforce.roster import (
    PAYLOAD_MODELS,
    ROSTER,
    RoleSpec,
    get_role,
    resolve_grants,
    roster_view,
)
from enzyme_x.workforce.semantics import (
    SCHEMA_VERSION,
    WORKFORCE_VERSION,
    MemoryStatus,
    ReportStatus,
    RunState,
    TaskState,
    WorkforceRole,
)
from enzyme_x.workforce.service import WorkforceConfig, WorkforceService
from enzyme_x.workforce.tasks import TaskDAG

__all__ = [
    "PAYLOAD_MODELS",
    "ROSTER",
    "SCHEMA_VERSION",
    "WORKFORCE_VERSION",
    "BudgetedGateway",
    "Citation",
    "CritiqueFinding",
    "CritiqueReport",
    "Delegation",
    "DelegationPlan",
    "DeterministicExecutor",
    "DictToolGateway",
    "Disagreement",
    "EvidenceFact",
    "IdempotencyLedger",
    "MemoryKeys",
    "MemoryRecord",
    "MemoryStatus",
    "Playbook",
    "ProjectMemoryStore",
    "ReportStatus",
    "Resolution",
    "RetentionPolicy",
    "RoleSpec",
    "RunContextStore",
    "RunState",
    "SkillsLibrary",
    "SupervisorPlan",
    "Synthesis",
    "TaskDAG",
    "TaskNode",
    "TaskState",
    "ToolCallResult",
    "WorkerBrief",
    "WorkerContext",
    "WorkerReport",
    "WorkforceConfig",
    "WorkforceRole",
    "WorkforceRun",
    "WorkforceService",
    "audit",
    "build_context",
    "conflicts",
    "delegation",
    "find_disagreements",
    "get_role",
    "make_key",
    "plan_parallel_groups",
    "resolve",
    "resolve_grants",
    "roster_view",
    "scan_untrusted",
    "validate_plan",
]
