"""Dynamic delegation rules: when a subagent is justified, and when work may run in parallel.

A subagent is created only when the task is independently useful *and* has a declared output
schema. Both conditions are checked; neither is assumed. A delegation that would only
"help think" is refused with :class:`DelegationRefusedError`, because an agent without a
bounded deliverable cannot be evaluated.

Parallelism is a safety question, not a performance one. Two tasks may run together only if
they do not write the same state and do not compete for a constrained resource (cluster
slots, GPU hours, fold/embedding workers). Conflicting tasks are serialised, and a
supervisor that *insists* on running a conflicting pair in parallel is refused outright —
the plan is then wrong, not merely slow.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from enzyme_x.workforce.contracts import Delegation, SupervisorPlan
from enzyme_x.workforce.roster import check_requested_tools, default_schema, get_role
from enzyme_x.workforce.semantics import (
    DelegationRefusedError,
    ParallelConflictError,
    SchemaRefusedError,
    StrictModel,
    WorkforceRole,
)

#: Resources only one task at a time may hold. These are the resources that make a
#: "run both" plan dishonest: the second job would queue behind the first anyway.
CONSTRAINED_RESOURCES: dict[WorkforceRole, frozenset[str]] = {
    WorkforceRole.HPC: frozenset({"cluster_slots", "job_queue"}),
    WorkforceRole.ML: frozenset({"gpu_hours"}),
    WorkforceRole.PROTEIN: frozenset({"structure_workers"}),
}


class DelegationConflict(StrictModel):
    left: str
    right: str
    reason: str
    shared: list[str] = Field(default_factory=list)


class DelegationPlan(StrictModel):
    groups: list[list[str]] = Field(default_factory=list)
    conflicts: list[DelegationConflict] = Field(default_factory=list)
    serialised: list[str] = Field(default_factory=list)
    max_parallel: int = 1
    required_schemas: dict[str, str] = Field(default_factory=dict)


def delegation(
    role: WorkforceRole | str,
    *,
    task_id: str,
    question: str,
    purpose: str,
    depends_on: list[str] | None = None,
    context_keys: dict[str, str] | None = None,
    produces: list[str] | None = None,
    tools: list[str] | None = None,
    max_tool_calls: int | None = None,
    parallel_safe: bool = False,
) -> Delegation:
    """Build a validated delegation with the role's declared schema and tool subset."""

    spec = get_role(role)
    if not purpose.strip():
        raise DelegationRefusedError(
            f"{task_id}: a delegation needs a stated purpose; 'helps the supervisor think' "
            "is not independently useful work"
        )
    if not question.strip():
        raise DelegationRefusedError(f"{task_id}: a delegation needs a question to answer")
    if max_tool_calls is not None and max_tool_calls > spec.max_tool_calls:
        raise DelegationRefusedError(
            f"{task_id}: asks for {max_tool_calls} tool calls but {spec.role.value} is capped at "
            f"{spec.max_tool_calls}"
        )
    granted = check_requested_tools(spec.role, tools or list(spec.tools))
    return Delegation(
        task_id=task_id,
        role=spec.role,
        question=question,
        purpose=purpose,
        output_schema=default_schema(spec.role),
        allowed_tools=granted,
        depends_on=list(depends_on or []),
        context_keys=dict(context_keys or {}),
        produces=list(produces or spec.produces),
        parallel_safe=parallel_safe,
        max_tool_calls=max_tool_calls or spec.max_tool_calls,
    )


def validate_delegation(item: Delegation) -> Delegation:
    """Check schema, grants and identity of one delegation. Raises on any violation."""

    spec = get_role(item.role)
    expected = default_schema(spec.role)
    if item.output_schema != expected:
        raise SchemaRefusedError(
            f"{item.task_id}: {spec.role.value} must return {expected}, not {item.output_schema}"
        )
    if not item.purpose.strip():
        raise DelegationRefusedError(f"{item.task_id}: no stated purpose")
    check_requested_tools(spec.role, item.allowed_tools or list(spec.tools))
    if item.max_tool_calls > spec.max_tool_calls:
        raise DelegationRefusedError(
            f"{item.task_id}: asks for {item.max_tool_calls} tool calls but "
            f"{spec.role.value} is capped at {spec.max_tool_calls}"
        )
    return item


def conflicts(left: Delegation, right: Delegation) -> list[DelegationConflict]:
    """State and resource overlap between two tasks that could otherwise run together."""

    out: list[DelegationConflict] = []
    shared_state = sorted(set(left.produces) & set(right.produces))
    if shared_state:
        out.append(
            DelegationConflict(
                left=left.task_id,
                right=right.task_id,
                reason="both tasks write the same state keys",
                shared=shared_state,
            )
        )
    shared_resources = sorted(
        CONSTRAINED_RESOURCES.get(left.role, frozenset())
        & CONSTRAINED_RESOURCES.get(right.role, frozenset())
    )
    if shared_resources:
        out.append(
            DelegationConflict(
                left=left.task_id,
                right=right.task_id,
                reason="both tasks compete for a constrained resource",
                shared=shared_resources,
            )
        )
    return out


def plan_parallel_groups(delegations: list[Delegation]) -> DelegationPlan:
    """Group delegations into ordered layers of mutually safe parallel work."""

    by_id = {item.task_id: item for item in delegations}
    depth: dict[str, int] = {}
    order = _topological(delegations)
    for task_id in order:
        item = by_id[task_id]
        depth[task_id] = 1 + max(
            (depth[dep] for dep in item.depends_on if dep in depth), default=-1
        )
    layers: dict[int, list[str]] = {}
    for task_id in order:
        layers.setdefault(depth[task_id], []).append(task_id)

    plan = DelegationPlan(
        required_schemas={item.task_id: item.output_schema for item in delegations}
    )
    for level in sorted(layers):
        groups: list[list[str]] = []
        for task_id in layers[level]:
            item = by_id[task_id]
            placed = False
            for group in groups:
                pair_conflicts: list[DelegationConflict] = []
                for other in group:
                    pair_conflicts.extend(conflicts(item, by_id[other]))
                if not pair_conflicts:
                    group.append(task_id)
                    placed = True
                    break
                for conflict in pair_conflicts:
                    plan.conflicts.append(conflict)
                    if item.parallel_safe and by_id[other].parallel_safe:
                        raise ParallelConflictError(
                            f"{item.task_id} and {other} were declared parallel-safe but "
                            f"{conflict.reason} ({', '.join(conflict.shared)}); refusing a "
                            "plan that would mutate the same state twice"
                        )
                    plan.serialised.append(
                        f"{item.task_id} after {other}: {conflict.reason} "
                        f"({', '.join(conflict.shared)})"
                    )
            if not placed:
                groups.append([task_id])
        plan.groups.extend(groups)
    plan.max_parallel = max((len(group) for group in plan.groups), default=1)
    return plan


def _topological(delegations: list[Delegation]) -> list[str]:
    by_id = {item.task_id: item for item in delegations}
    if len(by_id) != len(delegations):
        raise DelegationRefusedError("duplicate task ids in a delegation list")
    for item in delegations:
        missing = [dep for dep in item.depends_on if dep not in by_id]
        if missing:
            raise DelegationRefusedError(
                f"{item.task_id} depends on tasks that were never delegated: {missing}"
            )
    state: dict[str, int] = {}
    order: list[str] = []

    def visit(task_id: str, trail: tuple[str, ...]) -> None:
        if state.get(task_id) == 2:
            return
        if state.get(task_id) == 1:
            raise DelegationRefusedError("delegation cycle: " + " -> ".join((*trail, task_id)))
        state[task_id] = 1
        for dep in by_id[task_id].depends_on:
            visit(dep, (*trail, task_id))
        state[task_id] = 2
        order.append(task_id)

    for task_id in by_id:
        visit(task_id, ())
    return order


def validate_plan(plan: SupervisorPlan, *, require_auditor: bool = True) -> SupervisorPlan:
    """Validate a whole supervisor plan before a single worker is started."""

    if not plan.delegations:
        raise DelegationRefusedError("a plan without delegations has nothing to execute")
    seen: set[str] = set()
    for item in plan.delegations:
        if item.task_id in seen:
            raise DelegationRefusedError(f"duplicate task id {item.task_id!r}")
        seen.add(item.task_id)
        validate_delegation(item)
    roles = {item.role for item in plan.delegations}
    if require_auditor and WorkforceRole.AUDITOR not in roles:
        raise DelegationRefusedError(
            "a plan without the reproducibility auditor cannot be critiqued, and an "
            "uncriticised synthesis is not acceptable"
        )
    if WorkforceRole.SUPERVISOR in roles:
        raise DelegationRefusedError(
            "the supervisor decomposes, reconciles and synthesises; it is not a delegated "
            "task, and delegating to itself would let it grade its own work"
        )
    if not roles - {WorkforceRole.AUDITOR}:
        raise DelegationRefusedError(
            "the supervisor must delegate to at least one specialist rather than answer alone"
        )
    _topological(plan.delegations)
    return plan


def plan_summary(plan: SupervisorPlan, delegation_plan: DelegationPlan) -> dict[str, Any]:
    return {
        "run_id": plan.run_id,
        "objective": plan.objective,
        "tasks": len(plan.delegations),
        "roles": [item.role.value for item in plan.delegations],
        "groups": delegation_plan.groups,
        "max_parallel": delegation_plan.max_parallel,
        "serialised": delegation_plan.serialised,
        "conflicts": [item.model_dump() for item in delegation_plan.conflicts],
        "skipped_roles": plan.skipped_roles,
        "rationale": plan.rationale,
    }


__all__ = [
    "CONSTRAINED_RESOURCES",
    "DelegationConflict",
    "DelegationPlan",
    "conflicts",
    "delegation",
    "plan_parallel_groups",
    "plan_summary",
    "validate_delegation",
    "validate_plan",
]
