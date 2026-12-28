"""Workforce MCP server: plan, delegate, inspect, critique, approve.

Tiering matches the other servers:

``read`` (default tier)
    Roster, plan, run status, run list, worker reports, synthesis, critique, memory search,
    contradictions and skill playbooks. These cost nothing and change nothing.
``compute`` (needs ``mcp_enable_compute_tools`` or write tools)
    Execute a run, resume it, cancel it, and record the two approvals a human owns: promoting
    a proposed fact to reviewed memory, and approving one HPC submission. Proposing a memory
    record is a staged write: it lands in the proposal queue, never in reviewed memory.

The roster is part of the surface on purpose. An operator can see, per role, the
responsibility, the bounded tool set, the output schema, the context budget and the
evaluation test that role has to keep passing — and that ``may_approve`` is literally
``false`` for every role.

No tool here takes a command, a code string or a shell line, and none of them can approve
its own output: the run tool needs a named human approver, memory approval refuses the
record's producer, and job approval is recorded before a submission is attempted.
"""

from __future__ import annotations

from collections.abc import Callable

from enzyme_x.core.enums import EvidenceType
from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    McpPromptSpec,
    McpToolSpec,
    PermissionClass,
    PromptArgument,
    ProvenanceLevel,
    ResourceIntensity,
    ServerDescriptor,
)
from enzyme_x.mcp.servers.outputs import (
    WorkforceApprovalOutput,
    WorkforceContradictionsOutput,
    WorkforceCritiqueOutput,
    WorkforceMemoryOutput,
    WorkforceMemoryRecordOutput,
    WorkforcePlanOutput,
    WorkforceReportsOutput,
    WorkforceRosterOutput,
    WorkforceRunOutput,
    WorkforceRunsOutput,
    WorkforceSkillsOutput,
    WorkforceSynthesisOutput,
)
from enzyme_x.mcp.services_workforce import (
    WorkforceApproveJobArgs,
    WorkforceApproveMemoryArgs,
    WorkforceCancelArgs,
    WorkforceEmptyArgs,
    WorkforceMemorySearchArgs,
    WorkforcePlanArgs,
    WorkforceProposeMemoryArgs,
    WorkforceRunArgs,
    WorkforceRunIdArgs,
    WorkforceSkillArgs,
)

SERVICE_MODULE = "enzyme_x.mcp.services_workforce"

SERVER = ServerDescriptor(
    name="workforce",
    title="Enzyme-X specialist research workforce",
    description=(
        "Decompose a research objective, delegate bounded tasks to eight specialist roles, "
        "critique the outputs independently and synthesise a source-backed answer with the "
        "run's evidence ids, tool execution ids, contradictions and open questions."
    ),
    instructions=(
        "Start with workforce.roles to see what each specialist may do, then workforce.plan "
        "to decompose the objective before spending anything. Executing a run needs a named "
        "human approver and a compute-enabled deployment. Every worker returns its evidence, "
        "citations, tool execution ids, assumptions, limitations and confidence; the critic "
        "runs last and can block publication. Read workforce.synthesis together with "
        "workforce.critique: a claim without a resolvable evidence id is not a finding, and a "
        "proposal in memory is not knowledge until a human approves it."
    ),
    limitations=(
        "coordination only: all scientific results come from existing Enzyme-X services",
        "workers are deterministic unless an operator configured an LLM executor",
        "one supervisor per run; cross-run planning and autonomous re-planning are not built",
        "workers execute sequentially in DAG order: parallel groups describe safety, not speed",
        "no worker may approve its own output, widen its tool set or submit unapproved work",
    ),
)


def _read_tools() -> list[Callable[[], McpToolSpec]]:
    return [
        lambda: McpToolSpec(
            name="workforce.roles",
            description=(
                "The eight roles with responsibility, bounded tools, output schema, context "
                "budget and the evaluation test each one must keep passing."
            ),
            server="workforce",
            input_model=WorkforceEmptyArgs,
            output_model=WorkforceRosterOutput,
            service=f"{SERVICE_MODULE}.workforce_roles",
            evidence_class=EvidenceType.UNKNOWN,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "no role may approve anything: approval_required is a human act",
                "grants are resolved against this deployment's registry, so a missing tool "
                "is a declaration error, not a silent downgrade",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.plan",
            description=(
                "Decompose an objective into validated delegations with declared schemas, "
                "dependencies, parallel groups and skipped roles with reasons."
            ),
            server="workforce",
            input_model=WorkforcePlanArgs,
            output_model=WorkforcePlanOutput,
            service=f"{SERVICE_MODULE}.workforce_plan",
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=(
                "a plan is not a run: nothing is executed and no memory is written",
                "the plan is deterministic policy plus operator inputs; no model is consulted",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.status",
            description="State of one run: tasks, attempts, execution ids, approvals, critique.",
            server="workforce",
            input_model=WorkforceRunIdArgs,
            output_model=WorkforceRunOutput,
            service=f"{SERVICE_MODULE}.workforce_status",
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=("a read model: it does not resume or repair a run",),
        ),
        lambda: McpToolSpec(
            name="workforce.runs",
            description="Recent workforce runs with state and progress.",
            server="workforce",
            input_model=WorkforceEmptyArgs,
            output_model=WorkforceRunsOutput,
            service=f"{SERVICE_MODULE}.workforce_runs",
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=("local records only",),
        ),
        lambda: McpToolSpec(
            name="workforce.reports",
            description=(
                "Every worker report in a run: answer, evidence, citations, tool executions, "
                "assumptions, limitations, confidence and recommended next action."
            ),
            server="workforce",
            input_model=WorkforceRunIdArgs,
            output_model=WorkforceReportsOutput,
            service=f"{SERVICE_MODULE}.workforce_reports",
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=("reports are worker output, not reviewed knowledge",),
        ),
        lambda: McpToolSpec(
            name="workforce.synthesis",
            description=(
                "The supervisor's synthesis: claims with evidence ids, contradictions, "
                "resolutions, open questions and what was not done."
            ),
            server="workforce",
            input_model=WorkforceRunIdArgs,
            output_model=WorkforceSynthesisOutput,
            service=f"{SERVICE_MODULE}.workforce_synthesis",
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=(
                "read the critique first: a blocked synthesis is not publishable",
                "confidence is the mean of claim confidences, not a probability of truth",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.critique",
            description=(
                "The independent audit: citation resolution, provenance, metric validity, "
                "labelled estimates, prompt-injection findings and blocking issues."
            ),
            server="workforce",
            input_model=WorkforceRunIdArgs,
            output_model=WorkforceCritiqueOutput,
            service=f"{SERVICE_MODULE}.workforce_critique",
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=(
                "deterministic audit: it checks traceability, it cannot re-derive measurements",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.memory_search",
            description=(
                "Search project research memory by target, protein, accession, publication, "
                "substrate, endpoint, task or text; superseded records stay visible."
            ),
            server="workforce",
            input_model=WorkforceMemorySearchArgs,
            output_model=WorkforceMemoryOutput,
            service=f"{SERVICE_MODULE}.workforce_memory_search",
            evidence_class=EvidenceType.CURATED,
            needs_db=False,
            limitations=(
                "a proposed record is not reviewed knowledge",
                "stale records are returned with their supersession, never silently dropped",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.contradictions",
            description="Subject keys carrying more than one live position, with both sides.",
            server="workforce",
            input_model=WorkforceEmptyArgs,
            output_model=WorkforceContradictionsOutput,
            service=f"{SERVICE_MODULE}.workforce_contradictions",
            evidence_class=EvidenceType.CURATED,
            needs_db=False,
            limitations=("nothing is averaged or voted away",),
        ),
        lambda: McpToolSpec(
            name="workforce.skills",
            description="Versioned, tested playbooks per role.",
            server="workforce",
            input_model=WorkforceSkillArgs,
            output_model=WorkforceSkillsOutput,
            service=f"{SERVICE_MODULE}.workforce_skills",
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=("a playbook without a test is refused at registration",),
        ),
    ]


def _compute_tools() -> list[Callable[[], McpToolSpec]]:
    return [
        lambda: McpToolSpec(
            name="workforce.run",
            description=(
                "Execute a planned run: delegate, execute, critique, reconcile and synthesise. "
                "Requires a named human approver."
            ),
            server="workforce",
            input_model=WorkforceRunArgs,
            output_model=WorkforceRunOutput,
            service=f"{SERVICE_MODULE}.workforce_run",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=900.0,
            provenance=ProvenanceLevel.REFERENCE,
            approval_required=True,
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=(
                "the approver name is recorded on the run; execution without one is refused",
                "workers may only call the tools their role was granted",
                "the run stops starting new tasks when cancelled; completed work is kept",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.resume",
            description=(
                "Continue a paused, cancelled or awaiting-approval run without repeating "
                "completed tasks or duplicating scientific writes."
            ),
            server="workforce",
            input_model=WorkforceRunIdArgs,
            output_model=WorkforceRunOutput,
            service=f"{SERVICE_MODULE}.workforce_resume",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=900.0,
            provenance=ProvenanceLevel.REFERENCE,
            approval_required=True,
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=(
                "resume re-opens only unfinished tasks; side effects are guarded by the "
                "idempotency ledger",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.cancel",
            description="Stop starting new tasks in a run; the record of completed work stays.",
            server="workforce",
            input_model=WorkforceCancelArgs,
            output_model=WorkforceRunOutput,
            service=f"{SERVICE_MODULE}.workforce_cancel",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.STAGED_WRITE,
            intensity=ResourceIntensity.LIGHT,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=("a running task is not interrupted mid-call; no partial report is kept",),
        ),
        lambda: McpToolSpec(
            name="workforce.propose_memory",
            description=(
                "Stage a proposed memory record. It stays a proposal until a human approves it."
            ),
            server="workforce",
            input_model=WorkforceProposeMemoryArgs,
            output_model=WorkforceMemoryRecordOutput,
            service=f"{SERVICE_MODULE}.workforce_propose_memory",
            permission=PermissionClass.WRITE,
            harness_risk=ToolRisk.STAGED_WRITE,
            intensity=ResourceIntensity.LIGHT,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.UNKNOWN,
            needs_db=False,
            limitations=(
                "a record without evidence ids or a run id is refused",
                "a low-confidence model summary cannot be promoted later",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.approve_memory",
            description=(
                "Promote a proposed fact to reviewed memory. The approver must be a human and "
                "must not be the record's producer."
            ),
            server="workforce",
            input_model=WorkforceApproveMemoryArgs,
            output_model=WorkforceMemoryRecordOutput,
            service=f"{SERVICE_MODULE}.workforce_approve_memory",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.GOVERNANCE_GATED,
            intensity=ResourceIntensity.LIGHT,
            provenance=ProvenanceLevel.CHECKSUM,
            approval_required=True,
            evidence_class=EvidenceType.CURATED,
            needs_db=False,
            limitations=(
                "self-approval and low-confidence promotion are refused, not warned about",
            ),
        ),
        lambda: McpToolSpec(
            name="workforce.approve_job",
            description=(
                "Record a human approval for one workload submission in a run; the HPC task "
                "is re-opened and resubmitted under the existing idempotency key."
            ),
            server="workforce",
            input_model=WorkforceApproveJobArgs,
            output_model=WorkforceApprovalOutput,
            service=f"{SERVICE_MODULE}.workforce_approve_job",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.GOVERNANCE_GATED,
            intensity=ResourceIntensity.LIGHT,
            provenance=ProvenanceLevel.CHECKSUM,
            approval_required=True,
            evidence_class=EvidenceType.COMPUTATIONAL,
            needs_db=False,
            limitations=(
                "approval does not submit by itself: call workforce.resume afterwards",
                "the worker that planned the submission may not approve it",
            ),
        ),
    ]


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    for build in _read_tools():
        registry.register_tool(build())
    registry.register_prompt(
        McpPromptSpec(
            name="workforce_synthesis_review",
            description=(
                "Review a workforce synthesis against its own evidence before treating any "
                "claim as reviewed knowledge."
            ),
            server="workforce",
            template="enzyme_x.mcp.prompts.workforce_synthesis_review",
            arguments=(
                PromptArgument("run_id", "Workforce run id, e.g. wf-1a2b3c4d5e6f."),
                PromptArgument("objective", "The objective the run was planned for."),
            ),
        )
    )
    compute_allowed = registry.options.include_compute_tools or registry.options.include_write_tools
    if compute_allowed:
        for build in _compute_tools():
            registry.register_tool(build())


__all__ = ["SERVER", "SERVICE_MODULE", "register"]
