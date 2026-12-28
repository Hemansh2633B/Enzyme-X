"""Canonical service bindings for the agent HPC tools (Milestone 8).

Nine of these are read-only and safe to call freely: they inspect hardware, inspect
readiness, list software, estimate resources and storage, plan a pipeline, read job
status, read logs, and inspect artifacts. Five change the world — submit, cancel, resume,
verify-a-checksum-claim and export-a-manifest — and each is registered in the compute tier
with its own risk.

Two rules match the protein and ML servers:

* the operation envelope travels intact, with tool-internal paths replaced by
  ``enzyme-x://artifact/<name>`` references;
* a refusal is explicit. A budget breach, a missing approval, a refused multi-GPU request
  or a checksum mismatch comes back as a ``failed`` outcome naming the reason — never as a
  silent success and never as an exception the client has to decode.

The submission tool takes a *workload key and parameter values*. It does not accept a
command line, a shell string, an environment map or a work directory: those are built from
the registered definition, which is the whole point of the catalogue.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.harness.tools import ArgsModel
from enzyme_x.hpc.operations.envelope import failed
from enzyme_x.hpc.operations.policy import ApprovalInput
from enzyme_x.hpc.operations.service import HpcOperationsService
from enzyme_x.hpc.operations.workloads import HpcOperationError
from enzyme_x.mcp.context import McpCallContext
from enzyme_x.mcp.services_ml_ops import _payload

# ---------------------------------------------------------------------------
# argument models
# ---------------------------------------------------------------------------


class HpcEmptyArgs(ArgsModel):
    pass


class HpcEstimateArgs(ArgsModel):
    workload: str = Field(min_length=1, max_length=64, description="Registered workload key")
    items: int = Field(default=1, ge=1, le=1_000_000, description="Number of items to process")
    sequence_length: int | None = Field(
        default=None, ge=1, le=100_000, description="Typical sequence length in residues"
    )
    model: str | None = Field(
        default=None,
        max_length=100,
        description="Model or engine name (recorded; the cost profile is the workload's)",
    )
    precision: str = Field(
        default="fp32", pattern="^(fp32|fp16|bf16|int8)$", description="Numeric precision"
    )
    batch_size: int | None = Field(default=None, ge=1, le=4096)


class HpcStorageArgs(ArgsModel):
    workload: str = Field(min_length=1, max_length=64)
    items: int = Field(default=1, ge=1, le=1_000_000)
    sequence_length: int | None = Field(default=None, ge=1, le=100_000)
    precision: str = Field(default="fp32", pattern="^(fp32|fp16|bf16|int8)$")


class HpcPlanArgs(ArgsModel):
    workloads: list[str] = Field(
        min_length=1, max_length=8, description="Ordered workload keys, e.g. embed → train"
    )
    items: int = Field(default=1, ge=1, le=1_000_000)
    sequence_length: int | None = Field(default=None, ge=1, le=100_000)
    precision: str = Field(default="fp32", pattern="^(fp32|fp16|bf16|int8)$")
    batch_size: int | None = Field(default=None, ge=1, le=4096)
    session_id: str | None = Field(default=None, max_length=64)


class HpcDeclaredInput(ArgsModel):
    name: str = Field(min_length=1, max_length=120, pattern="^[A-Za-z0-9._-]+$")
    sha256: str = Field(min_length=64, max_length=64, pattern="^[0-9a-f]{64}$")


class HpcSubmitArgs(ArgsModel):
    workload: str = Field(min_length=1, max_length=64, description="Registered workload key")
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Values for the workload's declared parameters; never a command",
    )
    items: int = Field(default=1, ge=1, le=1_000_000)
    sequence_length: int | None = Field(default=None, ge=1, le=100_000)
    precision: str = Field(default="fp32", pattern="^(fp32|fp16|bf16|int8)$")
    batch_size: int | None = Field(default=None, ge=1, le=4096)
    inputs: dict[str, str] = Field(
        default_factory=dict,
        description="Declared input name → existing local file path to mount read-only",
    )
    input_checksums: list[HpcDeclaredInput] = Field(
        default_factory=list, description="Expected sha256 per declared input name"
    )
    approval_approver: str | None = Field(
        default=None, max_length=120, description="Named human who approved this run"
    )
    approval_reference: str | None = Field(
        default=None, max_length=200, description="Where the approval is recorded"
    )
    approval_rationale: str | None = Field(default=None, max_length=500)
    session_id: str | None = Field(
        default=None, max_length=64, description="Research session this run belongs to"
    )
    scheduler: str | None = Field(
        default=None, pattern="^(auto|local|slurm|remote)$", description="Scheduler choice"
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        le=86_400,
        description="Optional shorter ceiling; it can only reduce the estimate's wall clock",
    )
    wait: bool | None = Field(
        default=None,
        description="Local runs wait by default; a queued submission never blocks",
    )


class HpcJobArgs(ArgsModel):
    job_id: str = Field(min_length=1, max_length=100, pattern="^[A-Za-z0-9_.:-]+$")


class HpcLogArgs(ArgsModel):
    job_id: str = Field(min_length=1, max_length=100, pattern="^[A-Za-z0-9_.:-]+$")
    tail_lines: int = Field(default=200, ge=1, le=2000)
    offset: int | None = Field(default=None, ge=0, description="Byte offset for a follow-up read")
    include_stderr: bool = True


class HpcResumeArgs(ArgsModel):
    job_id: str = Field(min_length=1, max_length=100, pattern="^[A-Za-z0-9_.:-]+$")
    approval_approver: str | None = Field(default=None, max_length=120)
    approval_reference: str | None = Field(default=None, max_length=200)
    approval_rationale: str | None = Field(default=None, max_length=500)
    wait: bool | None = None


class HpcArtifactArgs(ArgsModel):
    job_id: str = Field(min_length=1, max_length=100, pattern="^[A-Za-z0-9_.:-]+$")
    name: str = Field(min_length=1, max_length=200, pattern="^[A-Za-z0-9._-]+$")


class HpcVerifyArgs(HpcArtifactArgs):
    expected_sha256: str | None = Field(
        default=None, min_length=64, max_length=64, pattern="^[0-9a-f]{64}$"
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _guard(
    operation: str, call: Any, *, parameters: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Run one HPC operation, turning a typed refusal into a failed outcome with its reason."""
    try:
        result = call()
    except HpcOperationError as exc:
        reason = getattr(exc, "reason", "hpc_refused")
        return _payload(
            failed(
                operation,
                f"{reason}: {exc} (the request was refused; nothing was submitted or changed)",
                parameters=parameters or {},
            )
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as an explicit failure
        return _payload(
            failed(operation, f"{type(exc).__name__}: {exc}", parameters=parameters or {})
        )
    return _payload(result)


def _service(ctx: McpCallContext) -> HpcOperationsService:
    return HpcOperationsService(ctx.settings)


def _approval(
    approver: str | None, reference: str | None, rationale: str | None
) -> ApprovalInput | None:
    if not approver:
        return None
    return ApprovalInput(approved=True, approver=approver, reference=reference, rationale=rationale)


def _public_artifact(item: dict[str, Any]) -> dict[str, Any]:
    """Keep the verifiable reference, drop the deployment path."""
    uri = str(item.get("uri") or item.get("path") or "")
    name = Path(uri).name if uri else ""
    public = dict(item)
    if name:
        public["uri"] = f"enzyme-x://artifact/{name}"
        public["name"] = name
    public.pop("path", None)
    return public


# ---------------------------------------------------------------------------
# read-only tools
# ---------------------------------------------------------------------------


def hpc_inspect_hardware(args: HpcEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard("hpc.inspect_hardware", lambda: _service(ctx).inspect_hardware())


def hpc_inspect_readiness(args: HpcEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard("hpc.inspect_readiness", lambda: _service(ctx).inspect_readiness())


def hpc_inspect_available_tools(args: HpcEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard("hpc.inspect_available_tools", lambda: _service(ctx).inspect_available_tools())


def hpc_estimate_resources(args: HpcEstimateArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.estimate_resources",
        lambda: _service(ctx).estimate_resources(
            args.workload,
            items=args.items,
            sequence_length=args.sequence_length,
            model=args.model,
            precision=args.precision,
            batch_size=args.batch_size,
        ),
        parameters={"workload": args.workload, "items": args.items},
    )


def hpc_estimate_storage(args: HpcStorageArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.estimate_storage",
        lambda: _service(ctx).estimate_storage(
            args.workload,
            items=args.items,
            sequence_length=args.sequence_length,
            precision=args.precision,
        ),
        parameters={"workload": args.workload, "items": args.items},
    )


def hpc_plan_workflow(args: HpcPlanArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.plan_workflow",
        lambda: _service(ctx).plan_workflow(
            list(args.workloads),
            items=args.items,
            sequence_length=args.sequence_length,
            precision=args.precision,
            batch_size=args.batch_size,
            session_id=args.session_id,
        ),
        parameters={"workloads": list(args.workloads)},
    )


def hpc_job_status(args: HpcJobArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Recorded status, refreshed from the owning scheduler where that is possible."""
    return _guard(
        "hpc.job_status",
        lambda: _service(ctx).get_job_status(args.job_id),
        parameters={"job_id": args.job_id},
    )


def hpc_stream_or_retrieve_logs(args: HpcLogArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.stream_or_retrieve_logs",
        lambda: _service(ctx).stream_or_retrieve_logs(
            args.job_id,
            tail_lines=args.tail_lines,
            offset=args.offset,
            include_stderr=args.include_stderr,
        ),
        parameters={"job_id": args.job_id, "tail_lines": args.tail_lines},
    )


def hpc_list_artifacts(args: HpcJobArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.list_artifacts",
        lambda: _service(ctx).list_job_artifacts(args.job_id),
        parameters={"job_id": args.job_id},
    )


# ---------------------------------------------------------------------------
# compute tools
# ---------------------------------------------------------------------------


def hpc_submit_job(args: HpcSubmitArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Submit a registered workload, after approval and budget checks."""
    approval = _approval(args.approval_approver, args.approval_reference, args.approval_rationale)
    return _guard(
        "hpc.submit_job",
        lambda: _service(ctx).submit_job(
            args.workload,
            params=args.parameters,
            items=args.items,
            sequence_length=args.sequence_length,
            precision=args.precision,
            batch_size=args.batch_size,
            inputs=args.inputs,
            input_checksums=[item.model_dump() for item in args.input_checksums],
            approval=approval,
            session_id=args.session_id,
            scheduler=args.scheduler,
            wait=args.wait,
            timeout_seconds=args.timeout_seconds,
        ),
        parameters={
            "workload": args.workload,
            "items": args.items,
            "parameters": args.parameters,
            "approved": bool(args.approval_approver),
            "scheduler": args.scheduler,
        },
    )


def hpc_cancel_job(args: HpcJobArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.cancel_job",
        lambda: _service(ctx).cancel_job(args.job_id),
        parameters={"job_id": args.job_id},
    )


def hpc_resume_job(args: HpcResumeArgs, ctx: McpCallContext) -> dict[str, Any]:
    approval = _approval(args.approval_approver, args.approval_reference, args.approval_rationale)
    return _guard(
        "hpc.resume_job",
        lambda: _service(ctx).resume_job(args.job_id, approval=approval, wait=args.wait),
        parameters={"job_id": args.job_id, "approved": bool(args.approval_approver)},
    )


def hpc_retrieve_artifact(args: HpcArtifactArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.retrieve_artifact",
        lambda: _service(ctx).retrieve_artifact(args.job_id, args.name),
        parameters={"job_id": args.job_id, "name": args.name},
    )


def hpc_verify_artifact_checksum(args: HpcVerifyArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.verify_artifact_checksum",
        lambda: _service(ctx).verify_artifact_checksum(
            args.job_id, args.name, expected_sha256=args.expected_sha256
        ),
        parameters={"job_id": args.job_id, "name": args.name},
    )


def hpc_export_reproducibility_manifest(args: HpcJobArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guard(
        "hpc.export_reproducibility_manifest",
        lambda: _service(ctx).export_reproducibility_manifest(args.job_id),
        parameters={"job_id": args.job_id},
    )


__all__ = [
    "HpcArtifactArgs",
    "HpcDeclaredInput",
    "HpcEmptyArgs",
    "HpcEstimateArgs",
    "HpcJobArgs",
    "HpcLogArgs",
    "HpcPlanArgs",
    "HpcResumeArgs",
    "HpcStorageArgs",
    "HpcSubmitArgs",
    "HpcVerifyArgs",
    "HpcOperationError",
    "hpc_cancel_job",
    "hpc_estimate_resources",
    "hpc_estimate_storage",
    "hpc_export_reproducibility_manifest",
    "hpc_inspect_available_tools",
    "hpc_inspect_hardware",
    "hpc_inspect_readiness",
    "hpc_job_status",
    "hpc_list_artifacts",
    "hpc_plan_workflow",
    "hpc_resume_job",
    "hpc_retrieve_artifact",
    "hpc_stream_or_retrieve_logs",
    "hpc_submit_job",
    "hpc_verify_artifact_checksum",
]
