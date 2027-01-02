"""HPC MCP server: inspect, estimate, plan, submit (approved), track, retrieve.

Tiering matches the protein and ML servers:

``read`` (default tier)
    Hardware, readiness, available software, resource and storage estimates, a pipeline
    plan, job records, job status, job logs, artifact listings, artifact retrieval and
    checksum verification.
``compute`` (needs ``mcp_enable_compute_tools`` or write tools)
    Submit, cancel, resume, and the reproducibility-manifest export.

Submission is deliberately narrow. The tool takes a *registered workload key* and values
for that workload's *declared parameters*; the command is rendered by a fixed builder in
:mod:`enzyme_x.hpc.operations.workloads`. There is no field for a shell string, an
arbitrary executable, an environment map or a work directory, so an agent cannot author
the thing that runs.

Approval and budget are enforced in the operation layer, not in this description: an
expensive, GPU or queue-submitting request without a named approver comes back as a
``failed`` outcome with ``approval_required``, and a request that would exceed the
per-user or per-session budget comes back as ``budget_denied``. Both happen before a job
record exists.

One submitted task runs on at most one GPU. Using several GPUs means several submissions
(the resource planner describes per-item fan-out); splitting one model across GPUs and
distributed training are not implemented, and the tools say so.
"""

from __future__ import annotations

from collections.abc import Callable

from enzyme_x.core.enums import EvidenceType
from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    DataClassification,
    McpToolSpec,
    PermissionClass,
    ProvenanceLevel,
    ResourceIntensity,
    ServerDescriptor,
)
from enzyme_x.mcp.servers.outputs import HpcJobsOutput, OperationOutput
from enzyme_x.mcp.services import LimitArgs
from enzyme_x.mcp.services_hpc_ops import (
    HpcArtifactArgs,
    HpcEmptyArgs,
    HpcEstimateArgs,
    HpcJobArgs,
    HpcLogArgs,
    HpcPlanArgs,
    HpcResumeArgs,
    HpcStorageArgs,
    HpcSubmitArgs,
    HpcVerifyArgs,
)

SERVICE_MODULE = "enzyme_x.mcp.services_hpc_ops"

SERVER = ServerDescriptor(
    name="hpc",
    title="Enzyme-X HPC operations",
    description=(
        "Inspect this deployment's compute, estimate and plan registered workloads, submit "
        "approved jobs to the existing local or Slurm scheduler, track them, read logs, "
        "cancel or resume where supported, and retrieve checksum-verified artifacts with a "
        "reproducibility manifest."
    ),
    instructions=(
        "Start with hpc.inspect_readiness and hpc.estimate_resources: they cost nothing. Use "
        "hpc.plan_workflow to order stages before submitting any of them. Submitting a job "
        "needs a named human approver for expensive, GPU or queue-submitting work; a request "
        "without one is refused, not queued. Only registered workloads can run — pass a "
        "workload key and parameter values, never a command. A model prediction is not a "
        "measurement, and an estimate is not a runtime: quote the recorded runtime and usage "
        "once the job finishes."
    ),
    limitations=(
        "local and Slurm schedulers only; other backends need an operator-configured executor",
        "one task per GPU: fan-out means several submissions; no model-splitting or DDP",
        "GPU telemetry is absent on hosts without a visible GPU; nothing is fabricated",
        "estimates come from declared cost profiles, not from benchmarking your data",
    ),
)


def _read_tools() -> list[Callable[[], McpToolSpec]]:
    return [
        lambda: McpToolSpec(
            name="hpc.inspect_hardware",
            description="CPU, memory, GPU and scheduler inventory of the submitting host.",
            server="hpc",
            input_model=HpcEmptyArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_inspect_hardware",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "describes the host this process runs on, not the node a job will land on",
                "no GPU means no GPU metrics, never zero-valued ones",
            ),
        ),
        lambda: McpToolSpec(
            name="hpc.inspect_readiness",
            description=(
                "Which registered workloads this deployment can run right now, and why not."
            ),
            server="hpc",
            input_model=HpcEmptyArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_inspect_readiness",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.MODERATE,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=("a snapshot: a queue or node can change before submission",),
        ),
        lambda: McpToolSpec(
            name="hpc.inspect_available_tools",
            description=(
                "Per-workload software availability (executables, packages, optional extras)."
            ),
            server="hpc",
            input_model=HpcEmptyArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_inspect_available_tools",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=("checked on this host only",),
        ),
        lambda: McpToolSpec(
            name="hpc.estimate_resources",
            description=(
                "CPU/RAM/GPU/VRAM/time estimate for one registered workload, labelled as an "
                "estimate."
            ),
            server="hpc",
            input_model=HpcEstimateArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_estimate_resources",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "heuristic_estimate comes from a declared cost profile, not a benchmark",
                "measured_history is only used when the caller supplies a throughput",
            ),
        ),
        lambda: McpToolSpec(
            name="hpc.estimate_storage",
            description="Expected artifact bytes for one registered workload.",
            server="hpc",
            input_model=HpcStorageArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_estimate_storage",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=("the manifest records what was actually written",),
        ),
        lambda: McpToolSpec(
            name="hpc.plan_workflow",
            description=(
                "Ordered pipeline of registered workloads with per-stage estimates and costs."
            ),
            server="hpc",
            input_model=HpcPlanArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_plan_workflow",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "a plan is not a submission: nothing is queued",
                "totals assume the stages run one after another",
            ),
        ),
        lambda: McpToolSpec(
            name="hpc.jobs",
            description="Recent HPC job records with status and timing.",
            server="hpc",
            input_model=LimitArgs,
            output_model=HpcJobsOutput,
            service="enzyme_x.mcp.services.hpc_jobs",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("local records only",),
        ),
        lambda: McpToolSpec(
            name="hpc.job_status",
            description=(
                "One job record by id, refreshed from the scheduler that owns it where possible."
            ),
            server="hpc",
            input_model=HpcJobArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_job_status",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "unknown means the scheduler could not be asked, not that the job failed",
                "resource usage appears only when the scheduler reports it",
            ),
        ),
        lambda: McpToolSpec(
            name="hpc.stream_or_retrieve_logs",
            description="Tail a job's stdout/stderr, or continue from a byte offset.",
            server="hpc",
            input_model=HpcLogArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_stream_or_retrieve_logs",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "logs are files the scheduler wrote; there is no push stream",
                "a truncated tail is reported as truncated",
            ),
        ),
        lambda: McpToolSpec(
            name="hpc.list_artifacts",
            description=(
                "Artifacts a finished job recorded, with their checksums and verification state."
            ),
            server="hpc",
            input_model=HpcJobArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_list_artifacts",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=("an unverified artifact is not evidence until it is re-hashed",),
        ),
        lambda: McpToolSpec(
            name="hpc.retrieve_artifact",
            description=(
                "Locate one artifact of a finished job, verified against its recorded checksum."
            ),
            server="hpc",
            input_model=HpcArtifactArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_retrieve_artifact",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=("integrity is not scientific validity",),
        ),
        lambda: McpToolSpec(
            name="hpc.verify_artifact_checksum",
            description=(
                "Re-hash an artifact and compare with the manifest and any expected sha256."
            ),
            server="hpc",
            input_model=HpcVerifyArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_verify_artifact_checksum",
            permission=PermissionClass.READ,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=("a mismatch means the output is untrusted: re-run, do not reuse",),
        ),
    ]


def _compute_tools() -> list[Callable[[], McpToolSpec]]:
    return [
        lambda: McpToolSpec(
            name="hpc.submit_job",
            description=(
                "Submit a registered workload after approval and budget checks; returns the "
                "job record."
            ),
            server="hpc",
            input_model=HpcSubmitArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_submit_job",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=900.0,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            approval_required=True,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "registered workloads only: no arbitrary commands or environment maps",
                "expensive, GPU and queue-submitting runs need a named approver",
                "per-user and per-session budgets are enforced before submission",
                "one task per GPU: fan-out needs separate submissions, no model-splitting",
            ),
        ),
        lambda: McpToolSpec(
            name="hpc.cancel_job",
            description=(
                "Cancel a queued or running job; partial artifacts are not verified outputs."
            ),
            server="hpc",
            input_model=HpcJobArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_cancel_job",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.STAGED_WRITE,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.REFERENCE,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=("cancellation is immediate and does not revert partial artifacts",),
        ),
        lambda: McpToolSpec(
            name="hpc.resume_job",
            description="Resume a failed or cancelled job of a checkpointing workload.",
            server="hpc",
            input_model=HpcResumeArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_resume_job",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=900.0,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            approval_required=True,
            evidence_class=EvidenceType.COMPUTATIONAL,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "only checkpointing workloads resume; others are refused",
                "a resume is a new job record linked by resumed_from",
            ),
        ),
        lambda: McpToolSpec(
            name="hpc.export_reproducibility_manifest",
            description=(
                "Export the archival record of a run: inputs by checksum, parameters, "
                "resources, versions."
            ),
            server="hpc",
            input_model=HpcJobArgs,
            output_model=OperationOutput,
            service=f"{SERVICE_MODULE}.hpc_export_reproducibility_manifest",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.STAGED_WRITE,
            intensity=ResourceIntensity.LIGHT,
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.CHECKSUM,
            allowed_roles=frozenset(AGENT_ROLES),
            needs_db=False,
            limitations=(
                "records what ran; it does not certify the science",
                "estimates inside it stay labelled as estimates",
            ),
        ),
    ]


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    for build in _read_tools():
        registry.register_tool(build())
    compute_allowed = registry.options.include_compute_tools or registry.options.include_write_tools
    if compute_allowed:
        for build in _compute_tools():
            registry.register_tool(build())
    from enzyme_x.mcp.servers.simulation import register_hpc as _register_simulation

    _register_simulation(registry)


__all__ = ["SERVER", "SERVICE_MODULE", "register"]
