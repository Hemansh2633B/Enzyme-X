"""MCP bindings for the specialist research workforce (Milestone 9).

The workforce server exposes coordination, not science: plan a run, inspect it, read the
reports and the critique, search reviewed memory, and — in the compute tier — execute,
resume, cancel and record human approvals. Each binding delegates to
:class:`enzyme_x.workforce.service.WorkforceService`; no role logic lives here.

Two things are enforced by construction:

* **the tool gateway is the MCP executor itself**, so a worker's tool call is authorised,
  rate-limited, audited and policy-gated exactly like any other client call. The gateway
  additionally refuses any tool outside the worker's granted set, so least privilege holds
  even if a worker is steered by injected text;
* **approval is an input of a human tool call**, never an output a worker can produce. The
  run tool takes the approver's name; memory approval takes an approver who must differ from
  the record's producer; job approval is recorded before a submission is attempted.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from enzyme_x.harness.tools import ArgsModel
from enzyme_x.mcp.context import McpCallContext
from enzyme_x.workforce.contracts import MemoryRecordView
from enzyme_x.workforce.execution import ToolCallResult
from enzyme_x.workforce.memory import MemoryKeys, Playbook
from enzyme_x.workforce.service import WorkforceConfig, WorkforceService


class WorkforceEmptyArgs(ArgsModel):
    pass


class WorkforcePlanArgs(ArgsModel):
    objective: str = Field(min_length=1, max_length=2000)
    target_key: str | None = Field(default=None, max_length=120, description="Endpoint or target")
    protein: str | None = Field(default=None, max_length=120, description="Protein identifier")
    dataset_id: str | None = Field(default=None, max_length=120, description="Dataset version id")
    workload: str | None = Field(
        default=None, max_length=64, description="Registered HPC workload key (optional)"
    )
    items: int = Field(default=10, ge=1, le=1_000_000)
    run_id: str | None = Field(default=None, max_length=120)
    include_literature: bool = True
    include_ml: bool = True
    include_hpc: bool = True


class WorkforceRunArgs(WorkforcePlanArgs):
    approval: str = Field(
        min_length=1,
        max_length=160,
        description="Name of the human approving this run; execution without one is refused",
    )


class WorkforceRunIdArgs(ArgsModel):
    run_id: str = Field(min_length=1, max_length=120)


class WorkforceCancelArgs(WorkforceRunIdArgs):
    reason: str = Field(default="", max_length=500)
    actor: str = Field(default="operator", max_length=120)


class WorkforceMemorySearchArgs(ArgsModel):
    target: str | None = Field(default=None, max_length=120)
    protein: str | None = Field(default=None, max_length=120)
    accession: str | None = Field(default=None, max_length=120)
    publication: str | None = Field(default=None, max_length=200)
    substrate: str | None = Field(default=None, max_length=120)
    endpoint: str | None = Field(default=None, max_length=120)
    task: str | None = Field(default=None, max_length=120)
    fact_key: str | None = Field(default=None, max_length=120)
    text: str | None = Field(default=None, max_length=200, description="Substring of the statement")
    include_superseded: bool = True
    reviewed_only: bool = False
    limit: int = Field(default=20, ge=1, le=100)


class WorkforceApproveMemoryArgs(ArgsModel):
    record_id: str = Field(min_length=1, max_length=120)
    approver: str = Field(min_length=1, max_length=160)
    note: str = Field(default="", max_length=500)
    run_id: str | None = Field(default=None, max_length=120)


class WorkforceProposeMemoryArgs(ArgsModel):
    statement: str = Field(min_length=1, max_length=4000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=20)
    run_id: str | None = Field(default=None, max_length=120)
    claim_class: str = Field(default="literature_assertion", max_length=60)
    value: float | None = None
    unit: str | None = Field(default=None, max_length=60)
    confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    confidence_source: str = Field(default="model", pattern="^(model|mixed|deterministic)$")
    produced_by: str = Field(default="mcp_client", max_length=160)
    fact_key: str | None = Field(default=None, max_length=120)
    protein: str | None = Field(default=None, max_length=120)
    target: str | None = Field(default=None, max_length=120)


class WorkforceApproveJobArgs(ArgsModel):
    run_id: str = Field(min_length=1, max_length=120)
    workload: str = Field(min_length=1, max_length=64)
    approver: str = Field(min_length=1, max_length=160)
    note: str = Field(default="", max_length=500)


class WorkforceSkillArgs(ArgsModel):
    role: str | None = Field(default=None, max_length=80)
    name: str | None = Field(default=None, max_length=120)
    version: str | None = Field(default=None, max_length=20)


class McpToolGateway:
    """Gateway that routes a worker's tool call through the MCP executor.

    The executor applies authorisation, rate limits, timeouts and the audit sink; this
    wrapper only maps the normalised result into the workforce's tool-call record.
    """

    def __init__(self, executor: Any, access: Any) -> None:
        self.executor = executor
        self.access = access

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolCallResult:
        result = self.executor.execute_tool(tool, dict(arguments or {}), self.access)
        status = "completed" if result.ok else "failed"
        if str(getattr(result.status, "value", result.status)) in {"denied", "invalid"}:
            status = (
                "denied" if "denied" in str(getattr(result.status, "value", "")) else "unavailable"
            )
        provenance = getattr(result, "provenance", None)
        execution_id = (
            str(getattr(provenance, "execution_id", "") or "") if provenance is not None else ""
        )
        return ToolCallResult(
            tool=tool,
            status=status,
            output=dict(getattr(result, "content", {}) or {}),
            evidence_ids=[str(item) for item in (getattr(result, "source_ids", ()) or ())],
            error=getattr(result, "error", None),
            execution_id=execution_id,
        )


def _service(ctx: McpCallContext) -> WorkforceService:
    return WorkforceService(
        WorkforceConfig.from_settings(ctx.settings),
        gateway=McpToolGateway(ctx.extras["executor"], ctx.access)
        if ctx.extras.get("executor")
        else None,
        registry=ctx.extras.get("registry"),
    )


def _limitations() -> list[str]:
    return [
        "the workforce coordinates existing services; it does not add new measurements",
        "workers run deterministically unless an operator configured an LLM executor",
        "a proposal is not knowledge: reviewed memory needs a human approver",
    ]


def _run_view(service: WorkforceService, run_id: str) -> dict[str, Any]:
    record = service.view(run_id)
    return {
        "run_id": record.run_id,
        "objective": record.objective,
        "state": record.state.value,
        "target_key": record.target_key,
        "plan": record.plan.model_dump(mode="json") if record.plan else None,
        "tasks": [
            {
                "task_id": node.task_id,
                "role": node.role.value,
                "state": node.state.value,
                "attempts": node.attempts,
                "execution_ids": node.execution_ids,
                "skipped_reason": node.skipped_reason,
            }
            for node in record.nodes
        ],
        "completed_tasks": record.completed_tasks,
        "critique_verdict": record.critique.verdict if record.critique else None,
        "blocking": record.critique.blocking if record.critique else [],
        "memory_record_ids": record.memory_record_ids,
        "approvals": record.approvals,
        "limitations": record.limitations,
        "checkpoint_sequence": record.checkpoint_sequence,
    }


def workforce_roles(args: WorkforceEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _service(ctx).roster()


def workforce_plan(args: WorkforcePlanArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    plan = service.plan(
        args.objective,
        run_id=args.run_id,
        target_key=args.target_key,
        protein=args.protein,
        dataset_id=args.dataset_id,
        workload=args.workload,
        items=args.items,
        include_literature=args.include_literature,
        include_ml=args.include_ml,
        include_hpc=args.include_hpc,
    )
    from enzyme_x.workforce.delegation import plan_parallel_groups, plan_summary

    groups = plan_parallel_groups(plan.delegations)
    return plan_summary(plan, groups)


def workforce_run(args: WorkforceRunArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    record = service.run(
        args.objective,
        run_id=args.run_id,
        approval=args.approval,
        target_key=args.target_key,
        protein=args.protein,
        dataset_id=args.dataset_id,
        workload=args.workload,
        items=args.items,
        include_literature=args.include_literature,
        include_ml=args.include_ml,
        include_hpc=args.include_hpc,
    )
    return {"run": _run_view(service, record.run_id), "limitations": _limitations()}


def workforce_status(args: WorkforceRunIdArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    return {"run": _run_view(service, args.run_id), "limitations": _limitations()}


def workforce_resume(args: WorkforceRunIdArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    record = service.resume(args.run_id)
    return {"run": _run_view(service, record.run_id), "limitations": _limitations()}


def workforce_cancel(args: WorkforceCancelArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    record = service.cancel(args.run_id, reason=args.reason, actor=args.actor)
    return {"run": _run_view(service, record.run_id), "limitations": _limitations()}


def workforce_runs(args: WorkforceEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    items = service.list_runs()
    return {"count": len(items), "items": items, "limitations": _limitations()}


def workforce_reports(args: WorkforceRunIdArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    reports = service.reports(args.run_id)
    return {
        "count": len(reports),
        "items": [report.model_dump(mode="json") for report in reports],
        "limitations": _limitations(),
    }


def workforce_synthesis(args: WorkforceRunIdArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    synthesis = service.synthesis(args.run_id)
    return {
        "synthesis": synthesis.model_dump(mode="json") if synthesis else None,
        "limitations": _limitations(),
    }


def workforce_critique(args: WorkforceRunIdArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    critique = service.view(args.run_id).critique
    return {
        "critique": critique.model_dump(mode="json") if critique else None,
        "limitations": _limitations(),
    }


def workforce_memory_search(args: WorkforceMemorySearchArgs, ctx: McpCallContext) -> dict[str, Any]:
    from enzyme_x.workforce.semantics import MemoryStatus

    service = _service(ctx)
    keys = {
        name: value
        for name, value in {
            "target": args.target,
            "protein": args.protein,
            "accession": args.accession,
            "publication": args.publication,
            "substrate": args.substrate,
            "endpoint": args.endpoint,
            "task": args.task,
            "fact_key": args.fact_key,
        }.items()
        if value
    }
    statuses = {MemoryStatus.REVIEWED} if args.reviewed_only else None
    views = service.memory_search(
        keys=keys, text=args.text, include_superseded=args.include_superseded
    )
    if statuses is not None:
        views = [view for view in views if view.status in statuses]
    return {
        "count": len(views[: args.limit]),
        "records": [view.model_dump(mode="json") for view in views[: args.limit]],
        "contradictions": service.contradictions(),
        "limitations": _limitations(),
    }


def workforce_contradictions(args: WorkforceEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    groups = service.contradictions()
    return {
        "count": len(groups),
        "groups": groups,
        "limitations": ["contradictions stay visible on purpose; nothing is averaged away"],
    }


def workforce_propose_memory(
    args: WorkforceProposeMemoryArgs, ctx: McpCallContext
) -> dict[str, Any]:
    service = _service(ctx)
    keys: dict[str, Any] = {
        name: value
        for name, value in {
            "fact_key": args.fact_key,
            "protein": args.protein,
            "target": args.target,
        }.items()
        if value
    }
    from enzyme_x.workforce.memory import MemoryRecord

    view = service.propose_memory(
        MemoryRecord(
            record_id="pending",
            statement=args.statement,
            keys=MemoryKeys.model_validate(keys),
            evidence_ids=list(args.evidence_ids),
            run_id=args.run_id,
            claim_class=args.claim_class,
            value=args.value,
            unit=args.unit,
            confidence=args.confidence,
            confidence_source=args.confidence_source,
            produced_by=args.produced_by,
            origin="mcp_client",
        )
    )
    return {"record": view.model_dump(mode="json"), "limitations": _limitations()}


def workforce_approve_memory(
    args: WorkforceApproveMemoryArgs, ctx: McpCallContext
) -> dict[str, Any]:
    service = _service(ctx)
    view: MemoryRecordView = service.approve_memory(
        args.record_id, approver=args.approver, note=args.note, run_id=args.run_id
    )
    return {"record": view.model_dump(mode="json"), "limitations": _limitations()}


def workforce_approve_job(args: WorkforceApproveJobArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    approval = service.approve_job(
        args.run_id, workload=args.workload, approver=args.approver, note=args.note
    )
    return {"approval": approval.model_dump(mode="json"), "limitations": _limitations()}


def workforce_skills(args: WorkforceSkillArgs, ctx: McpCallContext) -> dict[str, Any]:
    service = _service(ctx)
    if args.name:
        playbook = service.skills.load(args.role or "", args.name, args.version)
        return {"playbook": playbook.model_dump(mode="json"), "limitations": _limitations()}
    items = service.skills.list(args.role)
    return {"count": len(items), "items": items, "limitations": _limitations()}


def register_playbook(service: WorkforceService, playbook: Playbook) -> Playbook:
    return service.skills.register(playbook)


__all__ = [
    "McpToolGateway",
    "WorkforceApproveJobArgs",
    "WorkforceApproveMemoryArgs",
    "WorkforceCancelArgs",
    "WorkforceEmptyArgs",
    "WorkforceMemorySearchArgs",
    "WorkforcePlanArgs",
    "WorkforceProposeMemoryArgs",
    "WorkforceRunArgs",
    "WorkforceRunIdArgs",
    "WorkforceSkillArgs",
    "register_playbook",
    "workforce_approve_job",
    "workforce_approve_memory",
    "workforce_cancel",
    "workforce_contradictions",
    "workforce_critique",
    "workforce_memory_search",
    "workforce_plan",
    "workforce_propose_memory",
    "workforce_reports",
    "workforce_resume",
    "workforce_roles",
    "workforce_run",
    "workforce_runs",
    "workforce_skills",
    "workforce_status",
    "workforce_synthesis",
]
