"""Human-approval gates for agent-initiated cluster work.

Approval is code, not prompt text. Two independent things are checked:

1. The **harness gate** (``HarnessPolicy.decide``) — the same gate every other tool call
   passes through. ``hpc.submit_job`` carries an expensive-compute (or, for a real
   cluster, external-submission) risk, so an unapproved call comes back as
   ``require_approval`` with the requirement ``egir_decision:<step_key>``.
2. The **submission thresholds** here — the sizes above which a run is not merely
   expensive but needs a named human, whatever the harness defaults say.

The recorded approval is an ``ApprovalRecord``: who approved, against which step key,
with what reference and rationale, and when. "The agent said it was fine" is not an
approval.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.harness.contracts import GateDecision, ToolRisk
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.harness.tools import ToolSpec
from enzyme_x.hpc.operations.estimates import GIB, ResourceEstimate

SUBMIT_TOOL_NAME = "hpc.submit_job"
STEP_KEY_PREFIX = "hpc_submit"


class GatePayload(BaseModel):
    """Minimal input model attached to the synthetic submission tool spec.

    The harness gate only needs a stable, documented schema to describe the tool; the
    real argument model lives in the MCP server and is validated there.
    """

    workload: str
    items: int = 1
    session_id: str | None = None


def submission_tool_spec(*, scheduler: str) -> ToolSpec:
    """Tool spec used only for gating; it is never registered as an MCP tool."""
    risk = ToolRisk.EXTERNAL_SUBMISSION if scheduler != "local" else ToolRisk.EXPENSIVE_COMPUTE
    return ToolSpec(
        name=SUBMIT_TOOL_NAME,
        summary="Submit a registered HPC workload after budget and policy checks.",
        risk=risk,
        input_model=GatePayload,
        service="hpc",
        service_version="8.0.0",
        tool_version="8.0.0",
        scopes=("hpc:submit",),
    )


class ApprovalRecord(NormalizedModel):
    """A human decision about one specific submission."""

    approver: str
    step_key: str
    approved_at: str
    reference: str | None = None
    rationale: str | None = None

    @classmethod
    def create(
        cls,
        approver: str,
        step_key: str,
        *,
        reference: str | None = None,
        rationale: str | None = None,
    ) -> ApprovalRecord:
        return cls(
            approver=approver.strip(),
            step_key=step_key,
            approved_at=datetime.now(UTC).isoformat(),
            reference=reference,
            rationale=rationale,
        )


class ApprovalInput(NormalizedModel):
    """What a caller may say about approval; the approver's name is required."""

    approved: bool = False
    approver: str | None = None
    reference: str | None = None
    rationale: str | None = None


class SubmissionPolicy(NormalizedModel):
    """Sizes above which a submission needs a recorded human approval."""

    require_approval: bool = True
    auto_approve_cpu_hours: float = 0.5
    auto_approve_gpu_workloads: bool = False
    approve_above_walltime_minutes: int = 240
    approve_above_storage_bytes: int = 50 * GIB
    approve_queue_submissions: bool = True
    refuse_multi_gpu: bool = True

    @classmethod
    def from_settings(cls, settings: Any) -> SubmissionPolicy:
        return cls(
            require_approval=bool(getattr(settings, "hpc_agent_require_approval", True)),
            auto_approve_cpu_hours=float(
                getattr(settings, "hpc_agent_auto_approve_cpu_hours", 0.5)
            ),
            auto_approve_gpu_workloads=bool(
                getattr(settings, "hpc_agent_auto_approve_gpu_workloads", False)
            ),
            approve_above_walltime_minutes=int(
                getattr(settings, "hpc_agent_approve_above_walltime_minutes", 240)
            ),
            approve_above_storage_bytes=int(
                getattr(settings, "hpc_agent_approve_above_storage_gb", 50)
            )
            * GIB,
            approve_queue_submissions=bool(getattr(settings, "hpc_agent_approve_queue", True)),
            refuse_multi_gpu=bool(getattr(settings, "hpc_agent_refuse_multi_gpu", True)),
        )


def submission_step_key(workload: str) -> str:
    """Stable approval key: one decision per workload class, not per invocation."""
    return f"{STEP_KEY_PREFIX}:{workload}"


def _trigger_reasons(estimate: ResourceEstimate) -> list[str]:
    reasons: list[str] = []
    cpu_hours = estimate.cpus * estimate.walltime_minutes / 60.0
    if estimate.gpu_required or estimate.gpus > 0:
        reasons.append(
            f"GPU work ({estimate.gpus} GPU(s), {estimate.estimated_serial_seconds:.0f}s estimated)"
        )
    if cpu_hours > 0:
        reasons.append(f"{cpu_hours:.2f} CPU-hours requested")
    if estimate.walltime_minutes >= 60:
        reasons.append(f"{estimate.walltime_minutes} min wall clock")
    if estimate.storage and estimate.storage.bytes_estimate >= GIB:
        reasons.append(f"{estimate.storage.human} of expected artifacts")
    return reasons


class SubmissionDecision(NormalizedModel):
    decision: str
    reasons: list[str] = Field(default_factory=list)
    approval_requirements: list[str] = Field(default_factory=list)
    step_key: str
    scheduler: str
    risk: str
    approval_record: ApprovalRecord | None = None
    engine_decision: str | None = None
    engine_reason: str | None = None
    budget_enforced: bool = True

    @property
    def allowed(self) -> bool:
        return self.decision == GateDecision.ALLOW.value

    @property
    def needs_approval(self) -> bool:
        return self.decision == GateDecision.REQUIRE_APPROVAL.value

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def decide_submission(
    estimate: ResourceEstimate,
    *,
    scheduler: str,
    policy: SubmissionPolicy,
    approval: ApprovalInput | None = None,
    harness_policy: HarnessPolicy | None = None,
) -> SubmissionDecision:
    """Decide whether this submission may proceed, needs approval, or is denied."""
    if policy.refuse_multi_gpu and estimate.gpus > 1:
        return SubmissionDecision(
            decision=GateDecision.DENY.value,
            reasons=[
                f"{estimate.gpus} GPUs requested, but one submitted task is one process on at "
                "most one GPU. Item-level fan-out across GPUs means *separate* per-GPU tasks "
                "(which the resource planner can describe), and splitting one model across "
                "GPUs is not implemented. Refused rather than silently serialised: split the "
                "work into one submission per GPU."
            ],
            step_key=submission_step_key(estimate.workload_key),
            scheduler=scheduler,
            risk=ToolRisk.EXPENSIVE_COMPUTE.value,
        )
    if not estimate.runnable:
        return SubmissionDecision(
            decision=GateDecision.DENY.value,
            reasons=[
                "the workload requires a GPU and this deployment reports none: "
                + "; ".join(estimate.limitations or ["GPU unavailable"])
            ],
            step_key=submission_step_key(estimate.workload_key),
            scheduler=scheduler,
            risk=ToolRisk.EXPENSIVE_COMPUTE.value,
        )

    spec = submission_tool_spec(scheduler=scheduler)
    engine = harness_policy or HarnessPolicy()
    step_key = submission_step_key(estimate.workload_key)
    approved_steps = frozenset({step_key}) if (approval and approval.approved) else frozenset()
    engine_decision = engine.decide(spec, step_key=step_key, approved_steps=approved_steps)
    record: ApprovalRecord | None = None
    if approval and approval.approved and approval.approver and approval.approver.strip():
        record = ApprovalRecord.create(
            approval.approver,
            step_key,
            reference=approval.reference,
            rationale=approval.rationale,
        )

    reasons = _trigger_reasons(estimate)
    below_threshold = (
        not estimate.gpu_required
        and estimate.gpus == 0
        and estimate.cpus * estimate.walltime_minutes / 60.0 <= policy.auto_approve_cpu_hours
        and estimate.walltime_minutes < policy.approve_above_walltime_minutes
        and (
            estimate.storage is None
            or estimate.storage.bytes_estimate < policy.approve_above_storage_bytes
        )
    )
    queue = scheduler != "local"
    needs_human = policy.require_approval and (
        (queue and policy.approve_queue_submissions)
        or not below_threshold
        or (estimate.gpus > 0 and not policy.auto_approve_gpu_workloads)
    )

    if engine_decision.decision is GateDecision.DENY:
        return SubmissionDecision(
            decision=GateDecision.DENY.value,
            reasons=[f"harness policy denied the submission: {engine_decision.reason}", *reasons],
            step_key=step_key,
            scheduler=scheduler,
            risk=spec.risk.value,
            engine_decision=engine_decision.decision.value,
            engine_reason=engine_decision.reason,
        )
    if needs_human and record is None:
        return SubmissionDecision(
            decision=GateDecision.REQUIRE_APPROVAL.value,
            reasons=["a human approval is required before this job may be submitted", *reasons],
            approval_requirements=list(engine_decision.requirements)
            or [f"egir_decision:{step_key}"],
            step_key=step_key,
            scheduler=scheduler,
            risk=spec.risk.value,
            engine_decision=engine_decision.decision.value,
            engine_reason=engine_decision.reason,
        )
    return SubmissionDecision(
        decision=GateDecision.ALLOW.value,
        reasons=["approved by " + (record.approver if record else "policy thresholds"), *reasons],
        step_key=step_key,
        scheduler=scheduler,
        risk=spec.risk.value,
        approval_record=record,
        engine_decision=engine_decision.decision.value,
        engine_reason=engine_decision.reason,
    )


__all__ = [
    "STEP_KEY_PREFIX",
    "SUBMIT_TOOL_NAME",
    "ApprovalInput",
    "ApprovalRecord",
    "GatePayload",
    "SubmissionDecision",
    "SubmissionPolicy",
    "decide_submission",
    "submission_step_key",
    "submission_tool_spec",
]
