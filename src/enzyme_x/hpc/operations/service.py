"""The HPC operations service: the one entry point behind every agent-facing tool.

It composes existing parts and adds no new execution machinery:

* workloads → the registered definitions and fixed-argument builders,
* estimates → the declared cost profiles, labelled ``heuristic_estimate``,
* budgets → the job records already on disk plus the research session's own budget,
* approval → the harness policy gate plus submission thresholds,
* execution → :class:`enzyme_x.hpc.scheduler.LocalScheduler` / ``SlurmScheduler``,
* records → :class:`enzyme_x.hpc.jobs.JobStore`, unchanged.

Read-only operations (inspect, estimate, plan) never touch a queue. Anything that submits
goes through approval and budget checks first and refuses with a typed error rather than a
half-submitted job.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from importlib import util as importlib_util
from pathlib import Path
from typing import Any

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.jobs import JobRecord, JobStore
from enzyme_x.hpc.operations.artifacts import (
    REPRODUCIBILITY_SCHEMA,
    ArtifactRecord,
    ChecksumVerification,
    list_artifacts,
    read_manifest,
    reproducibility_manifest,
    retrieve_artifact,
    verify_artifact,
)
from enzyme_x.hpc.operations.budget import (
    HpcBudget,
    Ledger,
    budget_violations,
    build_ledger,
    enforce_budget,
    record_session_consumption,
    session_budget_check,
)
from enzyme_x.hpc.operations.envelope import (
    ClaimClass,
    OperationOutcome,
    default_hpc_store,
    detect_software_version,
    outcome,
    unavailable,
)
from enzyme_x.hpc.operations.environment import verify_input_files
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
    ToolAvailability,
    inspect_available_tools,
    inspect_hardware,
    inspect_readiness,
)
from enzyme_x.hpc.operations.submission import (
    build_task_spec,
    declared_input_checksums,
    materialise,
    merge_declared,
)
from enzyme_x.hpc.operations.workloads import (
    WORKLOAD_DEFINITION_VERSION,
    ApprovalRequired,
    ArtifactNotFound,
    CheckpointUnsupported,
    HpcOperationError,
    InvalidWorkloadParameters,
    UnknownWorkloadError,
    WorkloadDefinition,
    build_command,
    declared_checks,
    get_definition,
    validate_params,
)
from enzyme_x.hpc.operations.workloads import catalogue as workload_catalogue
from enzyme_x.hpc.scheduler import LocalScheduler, Scheduler, SlurmScheduler
from enzyme_x.policy.semantics import PrincipalKind

HPC_OPERATIONS_VERSION = "8.0.0"
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
CLAIM_BY_EVIDENCE: dict[str, ClaimClass] = {
    "computational": ClaimClass.SEQUENCE_DERIVED,
    "sequence_derived": ClaimClass.SEQUENCE_DERIVED,
    "structure_derived": ClaimClass.STRUCTURE_DERIVED,
    "structure_predicted": ClaimClass.MODEL_PREDICTION,
    "model_prediction": ClaimClass.MODEL_PREDICTION,
    "simulation": ClaimClass.MODEL_PREDICTION,
}


def _claim(definition: WorkloadDefinition) -> ClaimClass:
    return CLAIM_BY_EVIDENCE.get(definition.evidence_class, ClaimClass.SEQUENCE_DERIVED)


class WorkflowStage(NormalizedModel):
    index: int
    workload_key: str
    title: str
    estimate: ResourceEstimate
    requires_approval: bool
    depends_on: list[str] = []
    tool_call: dict[str, Any] = {}
    notes: list[str] = []


class WorkflowPlan(NormalizedModel):
    stages: list[WorkflowStage] = []
    total_walltime_minutes: int = 0
    total_cpu_hours: float = 0.0
    total_gpu_hours: float = 0.0
    total_storage_bytes: int = 0
    total_storage_human: str | None = None
    budget_violations: list[str] = []
    ready: list[str] = []
    blocked: list[str] = []
    notes: list[str] = []

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class HpcOperationsService:
    """Typed HPC operations over the existing scheduler and job records."""

    def __init__(
        self,
        settings: Any,
        *,
        session: Any | None = None,
        scheduler: Scheduler | None = None,
        hardware: Mapping[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.session = session
        self._scheduler = scheduler
        self._hardware = dict(hardware) if hardware is not None else None
        base = Path(settings.data_dir) / "hpc"
        self.jobs_dir = base / "jobs"
        self.work_root = base / "tasks"
        self.operations_root = base / "operations"
        self.store = JobStore(self.jobs_dir)
        self.budget = HpcBudget.from_settings(settings)
        self.policy = SubmissionPolicy.from_settings(settings)
        self.artifacts = default_hpc_store(settings)

    # -- plumbing ---------------------------------------------------------------
    def hardware(self) -> dict[str, Any]:
        if self._hardware is None:
            self._hardware = inspect_hardware()
        return self._hardware

    def records(self, *, limit: int = 500) -> list[JobRecord]:
        return self.store.list(limit=limit)

    def ledger(self, *, session_id: str | None = None) -> Ledger:
        return build_ledger(
            self.records(), window_hours=self.budget.window_hours, session_id=session_id
        )

    def _guest_scheduler(self) -> Scheduler:
        return LocalScheduler(self.jobs_dir, self.work_root)

    def scheduler_for(self, name: str | None = None) -> tuple[Scheduler, str]:
        """Resolve the scheduler this deployment should use, or the one a record names."""
        requested = (name or "auto").strip().lower()
        if self._scheduler is not None and requested in {"auto", self._scheduler.name}:
            return self._scheduler, self._scheduler.name
        if requested == "local":
            return self._guest_scheduler(), "local"
        if requested == "remote":
            from enzyme_x.hpc.operations.remote import load_remote_executor

            executor = load_remote_executor(self.settings)
            return executor.scheduler(self.jobs_dir), "remote"
        slurm_ready = bool((self.hardware().get("schedulers") or {}).get("slurm"))
        if requested == "slurm":
            if not slurm_ready:
                raise HpcOperationError(
                    "slurm was requested but sbatch/squeue are not on PATH: nothing was submitted"
                )
            return (
                SlurmScheduler(
                    self.jobs_dir,
                    partition=getattr(self.settings, "hpc_slurm_partition", None),
                    account=getattr(self.settings, "hpc_slurm_account", None),
                ),
                "slurm",
            )
        if requested != "auto":
            raise HpcOperationError(
                f"unknown scheduler {name!r}; supported: auto, local, slurm, remote"
            )
        if slurm_ready:
            return (
                SlurmScheduler(
                    self.jobs_dir,
                    partition=getattr(self.settings, "hpc_slurm_partition", None),
                    account=getattr(self.settings, "hpc_slurm_account", None),
                ),
                "slurm",
            )
        return self._guest_scheduler(), "local"

    def _scheduler_named(self, name: str) -> Scheduler:
        try:
            scheduler, _ = self.scheduler_for(name)
        except HpcOperationError:
            return self._guest_scheduler()
        return scheduler

    def require_job(self, job_id: str) -> JobRecord:
        record = self.store.load(job_id)
        if record is None:
            raise ArtifactNotFound(f"no job record {job_id!r} in {self.jobs_dir}")
        return record

    # -- inspection -------------------------------------------------------------
    def inspect_hardware(self) -> OperationOutcome:
        hw = self.hardware()
        return outcome(
            "hpc.inspect_hardware",
            result={"hardware": hw, "gpu_inventory_source": (hw.get("source") or {}).get("gpu")},
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            warnings=list(hw.get("limitations") or []),
            limitations=[
                "this inventory describes the host this process runs on, not the node a job "
                "will land on",
                "no GPU means no GPU metrics: nothing is estimated in their place",
            ],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION},
        )

    def inspect_readiness(self) -> OperationOutcome:
        report: ReadinessReport = inspect_readiness(hardware=self.hardware())
        claim = ClaimClass.SEQUENCE_DERIVED
        return outcome(
            "hpc.inspect_readiness",
            result=report.describe(),
            claim_class=claim,
            warnings=list(report.warnings),
            limitations=["readiness is a snapshot; a queue or node can change before submission"],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION},
        )

    def inspect_available_tools(self) -> OperationOutcome:
        tools: list[ToolAvailability] = inspect_available_tools(hardware=self.hardware())
        payload = [item.model_dump(mode="json") for item in tools]
        return outcome(
            "hpc.inspect_available_tools",
            result={
                "tools": payload,
                "count": len(payload),
                "ready": [item.workload_key for item in tools if item.runnable],
                "blocked": [item.workload_key for item in tools if not item.runnable],
            },
            warnings=[
                f"{item.workload_key}: {', '.join(item.notes)}"
                for item in tools
                if item.notes and not item.runnable
            ],
            limitations=["availability is checked on this host only"],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION},
        )

    def catalogue(self) -> dict[str, Any]:
        return workload_catalogue()

    # -- estimation -------------------------------------------------------------
    def estimate_resources(
        self,
        workload: str,
        *,
        items: int = 1,
        sequence_length: int | None = None,
        model: str | None = None,
        precision: str = "fp32",
        batch_size: int | None = None,
    ) -> OperationOutcome:
        definition = get_definition(workload)
        estimate = estimate_resources(
            workload,
            items=items,
            sequence_length=sequence_length,
            precision=precision,
            batch_size=batch_size,
            hardware=self.hardware(),
        )
        warnings = list(estimate.limitations)
        if model:
            notes = definition.software.notes
            warnings.append(
                f"model {model!r} does not change this estimate: the cost profile describes "
                f"{definition.title.lower()} as declared ({notes or 'no model metadata'})"
            )
        if not estimate.runnable:
            return unavailable(
                "hpc.estimate_resources",
                f"{definition.key} requires a GPU and none is visible on this deployment",
                parameters={"workload": workload, "items": items},
                hints=[
                    "submit only on a host with a GPU, or choose a workload that runs on CPU",
                ],
            )
        return outcome(
            "hpc.estimate_resources",
            result={
                "workload": estimate.workload_key,
                "kind": estimate.kind,
                "estimate": estimate.describe(),
                "resource_request": estimate.as_resource_request(),
                "storage": estimate.storage.describe() if estimate.storage else None,
            },
            claim_class=_claim(definition),
            warnings=warnings,
            limitations=list(estimate.limitations)
            + [
                "estimates are planning numbers from a declared cost profile, not measurements",
                "the estimate covers one task on one GPU; fan-out across GPUs means several "
                "tasks, and model-splitting / distributed training is not implemented",
            ],
            provenance={
                "hpc_operations_version": HPC_OPERATIONS_VERSION,
                "workload_definition_version": WORKLOAD_DEFINITION_VERSION,
            },
        )

    def estimate_storage(
        self,
        workload: str,
        *,
        items: int = 1,
        sequence_length: int | None = None,
        precision: str = "fp32",
    ) -> OperationOutcome:
        definition = get_definition(workload)
        storage: StorageEstimate = estimate_storage(
            workload, items=items, sequence_length=sequence_length, precision=precision
        )
        return outcome(
            "hpc.estimate_storage",
            result={"workload": storage.workload_key, "storage": storage.describe()},
            claim_class=_claim(definition),
            warnings=list(storage.assumptions),
            limitations=["on-disk size is an expectation; the manifest records what was written"],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION},
        )

    # -- planning ---------------------------------------------------------------
    def plan_workflow(
        self,
        stages: Sequence[str],
        *,
        items: int = 1,
        sequence_length: int | None = None,
        precision: str = "fp32",
        batch_size: int | None = None,
        session_id: str | None = None,
    ) -> OperationOutcome:
        """Plan an ordered pipeline of registered workloads, without submitting anything."""
        if not stages:
            raise InvalidWorkloadParameters("a workflow plan needs at least one workload key")
        definitions = [get_definition(key) for key in stages]
        estimates = [
            estimate_resources(
                definition.key,
                items=items,
                sequence_length=sequence_length,
                precision=precision,
                batch_size=batch_size,
                hardware=self.hardware(),
            )
            for definition in definitions
        ]
        ledger = self.ledger(session_id=session_id)
        plan = WorkflowPlan()
        produced: list[str] = []
        cumulative: list[ResourceEstimate] = []
        for index, (definition, estimate) in enumerate(zip(definitions, estimates, strict=True)):
            decision = decide_submission(
                estimate, scheduler=self.scheduler_for(None)[1], policy=self.policy
            )
            stage = WorkflowStage(
                index=index,
                workload_key=definition.key,
                title=definition.title,
                estimate=estimate,
                requires_approval=decision.needs_approval or not decision.allowed,
                depends_on=list(produced),
                tool_call={
                    "tool": "hpc.submit_job",
                    "arguments": {
                        "workload": definition.key,
                        "items": items,
                        "sequence_length": sequence_length,
                        "precision": precision,
                        "batch_size": batch_size,
                    },
                },
                notes=[
                    f"produces: {', '.join(definition.output_expectations)}",
                    *estimate.limitations,
                ],
            )
            plan.stages.append(stage)
            cumulative.append(estimate)
            produced.append(definition.key)
            if estimate.runnable:
                plan.ready.append(definition.key)
            else:
                plan.blocked.append(definition.key)
        plan.total_walltime_minutes = sum(item.walltime_minutes for item in cumulative)
        plan.total_cpu_hours = round(
            sum(item.cpus * item.walltime_minutes / 60.0 for item in cumulative), 3
        )
        plan.total_gpu_hours = round(
            sum(item.gpus * item.walltime_minutes / 60.0 for item in cumulative), 3
        )
        plan.total_storage_bytes = sum(
            item.storage.bytes_estimate for item in cumulative if item.storage
        )
        if plan.total_storage_bytes:
            gib = plan.total_storage_bytes / (1024**3)
            plan.total_storage_human = f"{gib:.2f} GiB"
        hypothetical = ResourceEstimate(
            workload_key="workflow",
            kind="batch_analysis",
            n_items=sum(item.n_items for item in cumulative),
            cpus=sum(item.cpus for item in cumulative),
            ram_mb=max((item.ram_mb for item in cumulative), default=0),
            gpus=sum(item.gpus for item in cumulative),
            walltime_minutes=plan.total_walltime_minutes,
            storage=StorageEstimate(
                workload_key="workflow",
                kind="batch_analysis",
                n_items=items,
                estimate_kind="heuristic_estimate",
                bytes_estimate=plan.total_storage_bytes,
            ),
        )
        plan.budget_violations = budget_violations(
            self.budget, ledger, hypothetical, session_id=session_id
        )
        plan.notes = [
            "stages run in order; each consumes artifacts the previous stage produced, "
            "supplied by name at submission time",
            "every stage is submitted separately and is approved separately",
            "the totals assume the stages run one after another, not concurrently",
        ]
        return outcome(
            "hpc.plan_workflow",
            result=plan.describe(),
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            warnings=plan.budget_violations,
            limitations=[
                "a plan is not a submission: nothing was queued",
                "wall-clock totals do not include queue wait",
            ],
            provenance={
                "hpc_operations_version": HPC_OPERATIONS_VERSION,
                "hardware": self.hardware().get("source"),
            },
        )

    # -- central policy ---------------------------------------------------------
    def _policy_gate(self, workload: str, estimate: Any, decision: SubmissionDecision) -> None:
        """Ask the central policy layer, after the local submission gate said yes.

        A named approval makes this an approval-gated external submission; work allowed by
        the operator's own thresholds is governed as budget-controlled local compute. Either
        way the spend must fit the deployment caps, and the decision is recorded.
        """

        from enzyme_x.policy.contracts import Principal
        from enzyme_x.policy.semantics import PolicyError
        from enzyme_x.policy.services import gate_compute, gate_hpc_submission

        record: ApprovalRecord | None = decision.approval_record
        minutes = float(getattr(estimate, "walltime_minutes", 0.0) or 0.0)
        try:
            if record is not None:
                reference = record.reference or record.step_key
                principal = Principal(
                    principal_id=record.approver,
                    kind=PrincipalKind.HUMAN,
                    role="operator",
                    authenticated=True,
                    approvals=frozenset({f"hpc.submit:{reference}"}),
                )
                gate_hpc_submission(
                    principal,
                    job_key=workload,
                    approval_id=f"hpc.submit:{reference}",
                    compute_minutes=minutes,
                    payload={"workload": workload, "scheduler": decision.scheduler},
                )
            else:
                gate_compute(
                    Principal.agent("hpc", session_id=None),
                    action="compute.local",
                    minutes=minutes,
                    resource=workload,
                    payload={"workload": workload, "scheduler": decision.scheduler},
                )
        except PolicyError as exc:
            raise HpcOperationError(f"policy refused the submission: {exc.message}") from exc

    # -- submission -------------------------------------------------------------
    def submit_job(
        self,
        workload: str,
        *,
        params: Mapping[str, Any] | None = None,
        items: int = 1,
        sequence_length: int | None = None,
        precision: str = "fp32",
        batch_size: int | None = None,
        inputs: Mapping[str, str] | None = None,
        input_checksums: Sequence[Mapping[str, Any]] | None = None,
        approval: ApprovalInput | None = None,
        session_id: str | None = None,
        scheduler: str | None = None,
        wait: bool | None = None,
        timeout_seconds: float | None = None,
    ) -> OperationOutcome:
        """Validate → verify inputs → estimate → approve → budget → materialise → submit."""
        definition = get_definition(workload)
        resolved = validate_params(definition, params or {})
        supplied = dict(inputs or {})
        supplied_checksums = declared_input_checksums(supplied)
        declared = merge_declared(
            supplied_checksums, _declared_checksums(definition, input_checksums)
        )
        # Verify the bytes before asking a human to approve them: an approval should never
        # be spent on inputs that already disagree with their declared checksums.
        verify_input_files(supplied, declared)
        estimate = estimate_resources(
            definition.key,
            items=items,
            sequence_length=sequence_length,
            precision=precision,
            batch_size=batch_size,
            hardware=self.hardware(),
        )
        scheduler_obj, scheduler_name = self.scheduler_for(scheduler)
        decision: SubmissionDecision = decide_submission(
            estimate, scheduler=scheduler_name, policy=self.policy, approval=approval
        )
        if decision.needs_approval:
            raise ApprovalRequired(
                "this submission needs a human approval first: "
                + "; ".join(decision.reasons)
                + f". Re-submit with approval.approver set; step key {decision.step_key}."
            )
        if not decision.allowed:
            raise HpcOperationError("this submission was denied: " + "; ".join(decision.reasons))
        self._policy_gate(definition.key, estimate, decision)
        ledger = self.ledger(session_id=session_id)
        session_check = session_budget_check(self.session, session_id)
        enforce_budget(
            self.budget,
            ledger,
            estimate,
            session_id=session_id,
            session_violations=list(session_check.get("violations") or []),
        )
        software_note = self._software_preflight(definition, scheduler_name)
        task = build_task_spec(
            definition,
            resolved,
            estimate,
            input_checksums=declared,
            workflow_id=session_id,
        )
        task, materialised = materialise(
            definition,
            task,
            resolved,
            estimate,
            work_root=self.work_root,
            inputs=supplied,
            input_checksums=declared,
            operator_allowlist=getattr(self.settings, "hpc_env_allowlist", None),
        )
        if timeout_seconds is not None:
            # A caller may only *shorten* the ceiling the estimate already implies.
            ceiling = float(timeout_seconds)
            if ceiling <= 0:
                raise InvalidWorkloadParameters("timeout_seconds must be positive")
            task.timeout_seconds = min(task.timeout_seconds or ceiling, ceiling)
            materialised.timeout_seconds = task.timeout_seconds
        run_synchronously = wait if wait is not None else scheduler_name == "local"
        metadata = {
            "workload_key": definition.key,
            "resource_request": estimate.as_resource_request(),
            "approval": decision.approval_record.model_dump(mode="json")
            if isinstance(decision.approval_record, ApprovalRecord)
            else None,
            "session_id": session_id,
            "checkpoint_supported": definition.supports_checkpoint,
            "timeout_seconds": task.timeout_seconds,
            "task_summary": {
                "m8": {
                    "definition_version": WORKLOAD_DEFINITION_VERSION,
                    "workload_key": definition.key,
                    "kind": definition.kind.value,
                    "evidence_class": definition.evidence_class,
                    "params": dict(resolved),
                    "substituted_params": materialised.substituted_params,
                    "command": materialised.command,
                    "estimate": estimate.describe(),
                    "inputs": materialised.inputs,
                    "env_keys": materialised.env_keys,
                    "withheld_env_keys": materialised.withheld_env_keys,
                    "step_key": decision.step_key,
                    "policy": decision.describe(),
                    "notes": materialised.notes,
                }
            },
        }
        record = scheduler_obj.submit(task, runner=None, wait=run_synchronously, metadata=metadata)
        record_session_consumption(self.session, session_id)
        refreshed = self.store.load(record.job_id) or record
        return outcome(
            "hpc.submit_job",
            result={
                "job_id": refreshed.job_id,
                "status": refreshed.status,
                "scheduler": refreshed.scheduler,
                "scheduler_job_id": refreshed.scheduler_job_id,
                "task_id": refreshed.task_id,
                "work_dir": refreshed.work_dir or materialised.work_dir,
                "command": materialised.command,
                "estimate": estimate.describe(),
                "approval": refreshed.approval,
                "budget": {
                    "enforced": self.budget.enforce,
                    "session_enforced": bool(session_check.get("enforced")),
                    "ledger": ledger.describe(),
                },
                "wait": run_synchronously,
                "resumed_from": refreshed.resumed_from,
            },
            claim_class=_claim(definition),
            checksums=dict(declared),
            parameters={
                "workload": definition.key,
                "params": dict(resolved),
                "items": items,
                "sequence_length": sequence_length,
                "precision": precision,
                "batch_size": batch_size,
            },
            software={
                "enzyme_x": detect_software_version("enzyme_x"),
                "hpc_operations": HPC_OPERATIONS_VERSION,
            },
            warnings=[
                *(
                    [f"env keys withheld: {', '.join(materialised.withheld_env_keys)}"]
                    if materialised.withheld_env_keys
                    else []
                ),
                *([software_note] if software_note else []),
                *materialised.notes,
            ],
            limitations=[
                *definition.limitations,
                "a submitted job's runtime and usage are evidence only once the scheduler "
                "records them",
                *([f"job is {refreshed.status}"] if refreshed.status != "completed" else []),
            ],
            provenance={
                "hpc_operations_version": HPC_OPERATIONS_VERSION,
                "workload_definition_version": WORKLOAD_DEFINITION_VERSION,
                "policy_step_key": decision.step_key,
            },
        )

    def _software_preflight(
        self, definition: WorkloadDefinition, scheduler_name: str
    ) -> str | None:
        """Refuse a local run whose required software is absent; warn for a queued one.

        On this host a missing executable is a guaranteed failure, so it is refused before a
        job record exists. On a cluster the login node's software says nothing about the
        compute node's, so the check becomes a recorded warning instead of a false verdict.
        """
        checks = declared_checks(
            definition, {name: shutil.which(name) for name in definition.software.executables}
        )
        for package in definition.software.python_packages:
            checks["python_packages"][package] = (
                importlib_util.find_spec(package.replace("-", "_")) is not None
            )
        missing = sorted(
            [name for name, ok in checks["executables"].items() if not ok]
            + [name for name, ok in checks["python_packages"].items() if not ok]
        )
        if not missing:
            return None
        if scheduler_name == "local":
            raise HpcOperationError(
                f"{definition.key} needs {', '.join(missing)} on this host, and it is not "
                "installed: nothing was submitted"
            )
        return (
            f"required software {', '.join(missing)} was not found on the submitting node; "
            "the compute node is not inspected, so this is a warning, not a verdict"
        )

    # -- tracking ---------------------------------------------------------------
    def get_job_status(self, job_id: str, *, refresh: bool = True) -> OperationOutcome:
        record = self.require_job(job_id)
        refreshed = record
        warnings: list[str] = []
        if refresh and record.scheduler_job_id or (refresh and record.scheduler == "local"):
            try:
                candidate = self._scheduler_named(record.scheduler).status(job_id)
            except Exception as exc:  # noqa: BLE001 - stale records must still be readable
                candidate = None
                warnings.append(
                    f"could not refresh from the scheduler: {type(exc).__name__}: {exc}"
                )
            if candidate is not None:
                refreshed = candidate
        payload = _record_payload(refreshed)
        manifest_note = None
        try:
            manifest = read_manifest(refreshed, work_root=self.work_root)
            payload["manifest"] = {
                "execution_status": manifest.get("execution_status"),
                "runtime_seconds": manifest.get("runtime_seconds"),
                "artifact_count": len(manifest.get("artifacts") or []),
            }
        except ArtifactNotFound as exc:
            manifest_note = str(exc)
        if manifest_note:
            warnings.append(manifest_note)
        if refreshed.status == "failed" and refreshed.error:
            warnings.append(f"failure: {refreshed.error}")
        return outcome(
            "hpc.get_job_status",
            result=payload,
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            warnings=warnings,
            limitations=[
                "status comes from the scheduler that owns the job; 'unknown' means it could "
                "not be determined, not that the job failed",
                "resource usage is only present when the scheduler reports it",
            ],
            provenance={
                "hpc_operations_version": HPC_OPERATIONS_VERSION,
                "job_id": refreshed.job_id,
            },
        )

    def jobs(self, *, limit: int = 50, status: str | None = None) -> OperationOutcome:
        records = self.store.list(limit=limit)
        if status:
            records = [item for item in records if item.status == status]
        payload = [_record_payload(item, brief=True) for item in records]
        return outcome(
            "hpc.jobs",
            result={"jobs": payload, "count": len(payload), "status_filter": status},
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            limitations=["records are this deployment's own; other users' jobs are not visible"],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION},
        )

    def stream_or_retrieve_logs(
        self,
        job_id: str,
        *,
        tail_lines: int = 200,
        offset: int | None = None,
        include_stderr: bool = True,
    ) -> OperationOutcome:
        record = self.require_job(job_id)
        slice_: LogSlice = read_logs(
            record,
            work_root=self.work_root,
            tail_lines=tail_lines,
            offset=offset,
            include_stderr=include_stderr,
        )
        return outcome(
            "hpc.stream_or_retrieve_logs",
            result=slice_.describe(),
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            warnings=list(slice_.notes) if not slice_.available else [],
            limitations=[
                "logs are read from files the scheduler wrote; there is no push stream",
                "a truncated tail is marked truncated: read again with offset for more",
            ],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION, "job_id": job_id},
        )

    def cancel_job(self, job_id: str) -> OperationOutcome:
        record = self.require_job(job_id)
        if record.status in TERMINAL_STATUSES:
            return outcome(
                "hpc.cancel_job",
                result={
                    "job_id": job_id,
                    "status": record.status,
                    "cancelled": False,
                    "reason": f"job is already {record.status}; nothing to cancel",
                },
                claim_class=ClaimClass.SEQUENCE_DERIVED,
                limitations=["a terminal job cannot be cancelled after the fact"],
                provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION},
            )
        scheduler = self._scheduler_named(record.scheduler)
        cancelled = scheduler.cancel(job_id)
        return outcome(
            "hpc.cancel_job",
            result={
                "job_id": job_id,
                "status": cancelled.status,
                "cancelled": cancelled.status == "cancelled",
                "cancel_requested": cancelled.cancel_requested,
                "scheduler": record.scheduler,
            },
            warnings=[]
            if cancelled.status == "cancelled"
            else [f"cancellation requested but the job reports {cancelled.status}"],
            limitations=[
                "a cancelled job's partial artifacts exist but are not verified outputs; "
                "re-run rather than promoting them",
            ],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION},
        )

    def resume_job(
        self,
        job_id: str,
        *,
        approval: ApprovalInput | None = None,
        session_id: str | None = None,
        wait: bool | None = None,
    ) -> OperationOutcome:
        """Resume a checkpointing workload from where it stopped."""
        record = self.require_job(job_id)
        meta = (record.task_summary or {}).get("m8") or {}
        workload_key = record.workload_key or meta.get("workload_key")
        if not workload_key:
            raise CheckpointUnsupported(
                f"job {job_id} has no registered workload key, so it cannot be rebuilt for resume"
            )
        definition = get_definition(str(workload_key))
        if not (definition.supports_checkpoint or record.checkpoint_supported):
            raise CheckpointUnsupported(
                f"{definition.key} does not checkpoint, so a resume would silently restart the "
                "computation from zero with the same inputs. Resubmit it as a new job instead."
            )
        if record.status not in {"failed", "cancelled"}:
            raise HpcOperationError(
                f"job {job_id} is {record.status}: only failed or cancelled jobs are resumable"
            )
        if not record.work_dir or not Path(record.work_dir).is_dir():
            raise CheckpointUnsupported(
                f"job {job_id} has no work directory to resume from ({record.work_dir})"
            )
        estimate = (
            ResourceEstimate.model_validate(meta["estimate"])
            if meta.get("estimate")
            else estimate_resources(str(workload_key), hardware=self.hardware())
        )
        scheduler_obj, scheduler_name = self.scheduler_for(record.scheduler or None)
        decision = decide_submission(
            estimate, scheduler=scheduler_name, policy=self.policy, approval=approval
        )
        if decision.needs_approval:
            raise ApprovalRequired(
                "resuming this job is a new submission and needs an approval: "
                + "; ".join(decision.reasons)
                + f". Step key {decision.step_key}."
            )
        if not decision.allowed:
            raise HpcOperationError("resume denied: " + "; ".join(decision.reasons))
        params = dict(meta.get("params") or {})
        task = build_task_spec(
            definition,
            params or _params_from_command(meta),
            estimate,
            input_checksums={
                str(item["name"]): str(item.get("declared_sha256") or item.get("sha256") or "")
                for item in (meta.get("inputs") or [])
                if isinstance(item, dict) and item.get("name")
            },
            workflow_id=record.workflow_id,
        )
        command = list(meta.get("command") or task.command or [])
        if not command:
            command = build_command(definition, dict(meta.get("substituted_params") or params))
        task.command = command
        task.timeout_seconds = record.timeout_seconds or task.timeout_seconds
        prepared_dir = Path(record.work_dir)
        from enzyme_x.hpc.operations.environment import PreparedWorkDir, build_environment

        env = build_environment(
            definition,
            PreparedWorkDir(
                job_id=prepared_dir.name,
                root=str(prepared_dir),
                inputs_dir=str(prepared_dir / "inputs"),
                outputs_dir=str(prepared_dir / "outputs"),
                logs_dir=str(prepared_dir / "logs"),
                tmp_dir=str(prepared_dir / "tmp"),
            ),
            operator_allowlist=getattr(self.settings, "hpc_env_allowlist", None),
        )
        task.env = env
        metadata = {
            "workload_key": definition.key,
            "resource_request": estimate.as_resource_request(),
            "approval": decision.approval_record.model_dump(mode="json")
            if isinstance(decision.approval_record, ApprovalRecord)
            else record.approval,
            "session_id": session_id or record.session_id,
            "checkpoint_supported": True,
            "resumed_from": job_id,
            "timeout_seconds": task.timeout_seconds,
            "task_summary": {"m8": {**meta, "resumed_from": job_id, "resume": True}},
        }
        run_synchronously = wait if wait is not None else scheduler_name == "local"
        new_record = scheduler_obj.submit(
            task, runner=None, wait=run_synchronously, metadata=metadata
        )
        refreshed = self.store.load(new_record.job_id) or new_record
        return outcome(
            "hpc.resume_job",
            result={
                "job_id": refreshed.job_id,
                "resumed_from": job_id,
                "status": refreshed.status,
                "scheduler": refreshed.scheduler,
                "work_dir": refreshed.work_dir or str(prepared_dir),
                "resume_policy": "same task identity, same work directory, same inputs",
            },
            claim_class=_claim(definition),
            parameters={"workload": definition.key, "params": params},
            warnings=[
                "only completed per-item work is reused; anything the workload cannot "
                "checkpoint is recomputed",
                "environment values are not persisted with a job, so the resume uses this "
                "process's allowlisted environment",
            ],
            limitations=[
                *definition.limitations,
                "a resume is a new job record referencing the original via resumed_from",
            ],
            provenance={
                "hpc_operations_version": HPC_OPERATIONS_VERSION,
                "resumed_from": job_id,
            },
        )

    # -- artifacts --------------------------------------------------------------
    def list_job_artifacts(self, job_id: str) -> OperationOutcome:
        record = self.require_job(job_id)
        artifacts = list_artifacts(record, work_root=self.work_root)
        payload = [item.describe() for item in artifacts]
        unverified = [item.name for item in artifacts if not item.verified]
        return outcome(
            "hpc.list_artifacts",
            result={
                "job_id": job_id,
                "artifacts": payload,
                "count": len(payload),
                "verified": [item.name for item in artifacts if item.verified],
                "unverified": unverified,
            },
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            warnings=[f"{name} does not match its recorded checksum" for name in unverified],
            limitations=["an unverified artifact is not evidence until it is re-hashed"],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION, "job_id": job_id},
        )

    def retrieve_artifact(
        self, job_id: str, name: str, *, destination: str | None = None
    ) -> OperationOutcome:
        record = self.require_job(job_id)
        artifact: ArtifactRecord = retrieve_artifact(
            record, name, work_root=self.work_root, destination=destination
        )
        return outcome(
            "hpc.retrieve_artifact",
            result={"job_id": job_id, "artifact": artifact.describe()},
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            checksums={artifact.name: artifact.sha256} if artifact.sha256 else None,
            limitations=[
                "an artifact is a job output, not a scientific claim: its evidence class comes "
                "from the workload that produced it",
            ],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION, "job_id": job_id},
        )

    def verify_artifact_checksum(
        self, job_id: str, name: str, *, expected_sha256: str | None = None
    ) -> OperationOutcome:
        record = self.require_job(job_id)
        verification: ChecksumVerification = verify_artifact(
            record, name, work_root=self.work_root, expected_sha256=expected_sha256
        )
        if not verification.match:
            raise HpcOperationError(
                "; ".join(verification.notes)
                or f"artifact {name!r} did not verify against its recorded checksum"
            )
        return outcome(
            "hpc.verify_artifact_checksum",
            result={"job_id": job_id, "verification": verification.describe(), "match": True},
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            checksums={verification.name: verification.actual_sha256 or ""},
            limitations=["a matching checksum proves integrity, not scientific validity"],
            provenance={"hpc_operations_version": HPC_OPERATIONS_VERSION, "job_id": job_id},
        )

    def export_reproducibility_manifest(self, job_id: str) -> OperationOutcome:
        record = self.require_job(job_id)
        meta = (record.task_summary or {}).get("m8") or {}
        workload_key = record.workload_key or meta.get("workload_key")
        if not workload_key:
            raise UnknownWorkloadError(
                f"job {job_id} was not submitted through the registered workload catalogue, so "
                "no reproducibility record can be exported for it"
            )
        definition = get_definition(str(workload_key))
        estimate = (
            ResourceEstimate.model_validate(meta["estimate"]) if meta.get("estimate") else None
        )
        inputs = {
            str(item.get("name")): str(item.get("path"))
            for item in (meta.get("inputs") or [])
            if isinstance(item, dict) and item.get("name")
        }
        payload = reproducibility_manifest(
            record,
            definition,
            estimate=estimate,
            params=meta.get("params") or {},
            command=meta.get("command"),
            work_root=self.work_root,
            hardware=self.hardware().get("source"),
            inputs=inputs,
        )
        handle = self.artifacts.write_json(
            payload,
            kind="hpc",
            name=f"{record.job_id}-reproducibility",
            description=f"Reproducibility manifest for {record.job_id}",
        )
        return outcome(
            "hpc.export_reproducibility_manifest",
            result={
                "job_id": job_id,
                "schema": REPRODUCIBILITY_SCHEMA,
                "manifest": payload,
                "artifact": handle.to_dict(),
            },
            claim_class=_claim(definition),
            artifacts=[handle],
            checksums={handle.uri.rsplit("/", 1)[-1]: handle.checksum},
            warnings=[
                "resource usage and software versions are only as good as what the scheduler "
                "and this deployment recorded"
            ]
            if not record.resource_usage
            else [],
            limitations=[
                "the manifest records what was run and against which inputs; it does not "
                "certify the science",
                "estimates inside it are labelled as estimates",
            ],
            provenance={
                "hpc_operations_version": HPC_OPERATIONS_VERSION,
                "workload_definition_version": WORKLOAD_DEFINITION_VERSION,
            },
        )


def _declared_checksums(
    definition: WorkloadDefinition, declared: Sequence[Mapping[str, Any]] | None
) -> dict[str, str]:
    if not declared:
        return {}
    from enzyme_x.hpc.operations.workloads import merge_input_checksums

    return merge_input_checksums(declared)


def _params_from_command(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Recorded parameters for a job whose summary predates a full m8 block."""
    return dict(meta.get("params") or {})


def _record_payload(record: JobRecord, *, brief: bool = False) -> dict[str, Any]:
    base: dict[str, Any] = {
        "job_id": record.job_id,
        "status": record.status,
        "scheduler": record.scheduler,
        "scheduler_job_id": record.scheduler_job_id,
        "workload_key": record.workload_key,
        "task_type": record.task_type,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "ended_at": record.ended_at,
        "runtime_seconds": record.runtime_seconds,
        "attempts": record.attempts,
        "terminal": record.status in TERMINAL_STATUSES,
        "cancel_requested": record.cancel_requested,
        "resumed_from": record.resumed_from,
        "checkpoint_supported": record.checkpoint_supported,
        "session_id": record.session_id,
    }
    if brief:
        return base
    base.update(
        {
            "task_id": record.task_id,
            "work_dir": record.work_dir,
            "error": record.error,
            "resource_request": record.resource_request
            or (record.task_summary or {}).get("resources"),
            "resource_usage": record.resource_usage,
            "software_versions": record.software_versions,
            "approval": record.approval,
            "timeout_seconds": record.timeout_seconds,
            "log_path": record.log_path,
            "manifest_path": record.manifest_path,
            "task_summary": {
                key: value
                for key, value in (record.task_summary or {}).items()
                if key in {"task_type", "resources", "env_keys", "command", "sbatch_path"}
            },
        }
    )
    return base


__all__ = [
    "HPC_OPERATIONS_VERSION",
    "TERMINAL_STATUSES",
    "HpcOperationsService",
    "WorkflowPlan",
    "WorkflowStage",
]
