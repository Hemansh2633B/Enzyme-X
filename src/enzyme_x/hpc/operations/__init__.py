"""Agent-facing HPC operations built on the existing Enzyme-X scheduler.

The package is a *front door*, not a second system: it reuses
:mod:`enzyme_x.hpc.scheduler`, :mod:`enzyme_x.hpc.executor`,
:mod:`enzyme_x.hpc.jobs` and the job records they already write. What it adds is the
contract an autonomous agent needs:

* a closed catalogue of registered workloads with fixed-argument command builders —
  an agent chooses values, never a command line;
* estimates labelled as estimates (``heuristic_estimate`` vs ``measured_history``);
* per-user and per-session budgets checked before anything is queued;
* a recorded human approval for expensive or queue-submitting runs;
* isolated work directories, allowlisted environments and verified input checksums;
* artifacts, checksums and a reproducibility manifest exported from the job's own record.

Read-only tools (inspect, estimate, plan) are safe to call freely. One registered task runs
on at most one GPU, so fan-out across GPUs means several submissions; splitting one model
across GPUs and distributed training are not implemented and are not claimed. A deployment
without a GPU reports missing GPU metrics rather than inventing them.
"""

from __future__ import annotations

from enzyme_x.hpc.operations.artifacts import (
    ArtifactRecord,
    ChecksumVerification,
    list_artifacts,
    reproducibility_manifest,
    retrieve_artifact,
    verify_artifact,
)
from enzyme_x.hpc.operations.budget import HpcBudget, Ledger, build_ledger
from enzyme_x.hpc.operations.estimates import (
    ResourceEstimate,
    StorageEstimate,
    estimate_resources,
    estimate_storage,
)
from enzyme_x.hpc.operations.logs import LogSlice, read_logs
from enzyme_x.hpc.operations.policy import (
    ApprovalInput,
    ApprovalRecord,
    SubmissionDecision,
    SubmissionPolicy,
    decide_submission,
)
from enzyme_x.hpc.operations.readiness import (
    ReadinessReport,
    inspect_available_tools,
    inspect_hardware,
    inspect_readiness,
)
from enzyme_x.hpc.operations.remote import (
    CommandLineRemoteExecutor,
    RemoteTarget,
    load_remote_executor,
)
from enzyme_x.hpc.operations.service import (
    HPC_OPERATIONS_VERSION,
    HpcOperationsService,
    WorkflowPlan,
)
from enzyme_x.hpc.operations.workloads import (
    WORKLOAD_DEFINITION_VERSION,
    ApprovalRequired,
    ArtifactChecksumMismatch,
    ArtifactNotFound,
    BudgetDenied,
    CheckpointUnsupported,
    HpcOperationError,
    InvalidWorkloadParameters,
    RemoteNotConfigured,
    UnknownWorkloadError,
    UnsafeParameterError,
    WorkloadDefinition,
    WorkloadKind,
    catalogue,
    get_definition,
)

__all__ = [
    "HPC_OPERATIONS_VERSION",
    "WORKLOAD_DEFINITION_VERSION",
    "ApprovalInput",
    "ApprovalRecord",
    "ApprovalRequired",
    "ArtifactChecksumMismatch",
    "ArtifactNotFound",
    "ArtifactRecord",
    "BudgetDenied",
    "CheckpointUnsupported",
    "ChecksumVerification",
    "CommandLineRemoteExecutor",
    "HpcBudget",
    "HpcOperationError",
    "HpcOperationsService",
    "InvalidWorkloadParameters",
    "Ledger",
    "LogSlice",
    "ReadinessReport",
    "RemoteNotConfigured",
    "RemoteTarget",
    "ResourceEstimate",
    "StorageEstimate",
    "SubmissionDecision",
    "SubmissionPolicy",
    "UnknownWorkloadError",
    "UnsafeParameterError",
    "WorkloadDefinition",
    "WorkloadKind",
    "WorkflowPlan",
    "build_ledger",
    "catalogue",
    "decide_submission",
    "estimate_resources",
    "estimate_storage",
    "get_definition",
    "inspect_available_tools",
    "inspect_hardware",
    "inspect_readiness",
    "list_artifacts",
    "load_remote_executor",
    "read_logs",
    "reproducibility_manifest",
    "retrieve_artifact",
    "verify_artifact",
]
