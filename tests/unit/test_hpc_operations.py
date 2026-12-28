"""Milestone 8 tests: agent HPC operations over the existing scheduler.

Every test here runs without a cluster. Slurm is a fake command runner that records the
argv it was given; the local scheduler runs real (tiny) subprocesses that write one small
file. GPU hardware is a fake inventory, because the point is to prove that a deployment
*without* a GPU reports missing GPU metrics rather than inventing them.

These are plumbing tests: a refusal is refused, a budget is enforced, a checksum mismatch
stops a submission, a checkpointing workload resumes and a non-checkpointing one does not.
None of them is a scientific claim.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from enzyme_x.config import Settings
from enzyme_x.hpc import operations as ops
from enzyme_x.hpc.operations import workloads as workload_registry
from enzyme_x.hpc.operations.budget import HpcBudget, build_ledger
from enzyme_x.hpc.operations.estimates import PRECISION_MEMORY_FACTOR, estimate_resources
from enzyme_x.hpc.operations.policy import ApprovalInput, SubmissionPolicy
from enzyme_x.hpc.operations.remote import (
    CommandLineRemoteExecutor,
    RemoteTarget,
    load_remote_executor,
)
from enzyme_x.hpc.operations.service import HpcOperationsService
from enzyme_x.hpc.operations.workloads import (
    DEFINITIONS,
    ApprovalRequired,
    ArtifactChecksumMismatch,
    BudgetDenied,
    CheckpointUnsupported,
    EstimateProfile,
    InvalidWorkloadParameters,
    ParamKind,
    RemoteNotConfigured,
    UnsafeParameterError,
    WorkloadDefinition,
    WorkloadKind,
    WorkloadParam,
    build_command,
    get_definition,
)
from enzyme_x.hpc.scheduler import SlurmScheduler
from enzyme_x.hpc.tasks import ResourceRequest

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

NO_GPU: dict[str, Any] = {
    "cpu_count": 4,
    "cpu_affinity": 4,
    "gpus": [],
    "gpu_count": 0,
    "memory": {"total_bytes": 8_000_000_000, "available_bytes": 6_000_000_000},
    "schedulers": {"local": True, "slurm": False},
    "recommended_profile": "cpu_local",
    "source": {"cpu": "psutil", "gpu": "unavailable", "schedulers": "PATH"},
    "limitations": ["no GPU is visible to this deployment"],
    "notes": [],
}

ONE_GPU: dict[str, Any] = {
    **NO_GPU,
    "gpus": [{"name": "Fake A100", "memory_mib": 40960}],
    "gpu_count": 1,
    "gpu_memory_mib": 40960,
    "schedulers": {"local": True, "slurm": True},
    "recommended_profile": "single_gpu",
    "source": {"cpu": "psutil", "gpu": "nvidia-smi", "schedulers": "PATH"},
    "limitations": [],
}


def _definition(
    key: str,
    *,
    kind: WorkloadKind = WorkloadKind.BATCH_ANALYSIS,
    body: str = "open('out.txt','w').write('ok')",
    params: tuple[WorkloadParam, ...] = (),
    checkpoint: bool = False,
    gpu: bool = False,
    gpus: int = 0,
    software: workload_registry.SoftwareEnvironment | None = None,
) -> WorkloadDefinition:
    def _builder(values: dict[str, Any]) -> list[str]:
        script = body.replace("__VALUE__", str(values.get("items", "")))
        return [sys.executable, "-c", script]

    return WorkloadDefinition(
        key=key,
        kind=kind,
        task_type="evaluation",
        title=f"Test workload {key}",
        description="Test-only registered workload; writes one small file.",
        builder=_builder,
        params=params,
        default_resources=ResourceRequest(cpus=1, mem_mb=256, gpus=gpus, walltime_minutes=5),
        estimate_profile=EstimateProfile(
            base_seconds=1.0,
            seconds_per_item=0.05,
            base_ram_mb=128,
            ram_mb_per_item=4,
            storage_base_bytes=512,
            storage_bytes_per_item=64,
            gpu_scaled=gpu,
        ),
        software=software or workload_registry.SoftwareEnvironment(),
        input_kinds=("none",),
        output_expectations=("out.txt",),
        supports_checkpoint=checkpoint,
        gpu_required=gpu,
    )


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture()
def demo(monkeypatch: pytest.MonkeyPatch) -> str:
    """Register a workload that really runs, and one that really fails."""
    ok = _definition("test_ok")
    failing = _definition("test_fail", body="raise SystemExit(3)")
    slow = _definition("test_slow", body="import time; time.sleep(30)")
    checkpoint = _definition("test_checkpoint", body="raise SystemExit(4)", checkpoint=True)
    monkeypatch.setitem(workload_registry.DEFINITIONS_BY_KEY, ok.key, ok)
    monkeypatch.setitem(workload_registry.DEFINITIONS_BY_KEY, failing.key, failing)
    monkeypatch.setitem(workload_registry.DEFINITIONS_BY_KEY, slow.key, slow)
    monkeypatch.setitem(workload_registry.DEFINITIONS_BY_KEY, checkpoint.key, checkpoint)
    return ok.key


@pytest.fixture()
def service(settings: Settings) -> HpcOperationsService:
    return HpcOperationsService(settings, hardware=NO_GPU)


class FakeSlurm:
    """Fake sbatch/squeue/sacct/scancel with a switchable queue state."""

    def __init__(self, *, state: str = "PENDING", sacct_state: str | None = None) -> None:
        self.state = state
        self.sacct_state = sacct_state
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        command = argv[0]
        if command == "sbatch":
            return subprocess.CompletedProcess(argv, 0, "424242\n", "")
        if command == "squeue":
            return subprocess.CompletedProcess(argv, 0, f"{self.state}\n", "")
        if command == "sacct":
            assert any("--format=State,Elapsed,MaxRSS" in part for part in argv), argv
            state = self.sacct_state or self.state
            return subprocess.CompletedProcess(argv, 0, f"{state}|00:07:30|2048K\n", "")
        if command == "scancel":
            self.state = "CANCELLED"
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 1, "", f"unknown command {command}")


# ---------------------------------------------------------------------------
# the catalogue: registered workloads only, fixed argv, no shell strings
# ---------------------------------------------------------------------------


def test_catalogue_covers_all_eight_declared_workload_classes() -> None:
    kinds = {item.kind for item in DEFINITIONS}
    assert kinds == set(WorkloadKind)
    assert len(kinds) == 8
    for item in DEFINITIONS:
        assert item.multi_gpu is False, f"{item.key} must not claim multi-GPU support"
        assert item.output_expectations, f"{item.key} must declare what it produces"


def test_builders_emit_argv_not_shell_strings() -> None:
    definition = get_definition("embedding_generation")
    argv = build_command(definition, {"input": "records.jsonl", "workers": 2})
    assert isinstance(argv, list) and all(isinstance(part, str) for part in argv)
    assert argv[:3] == ["python3", "-m", "enzyme_x.hpc.worker"]
    assert "records.jsonl" in argv


@pytest.mark.parametrize(
    "value",
    ["-rf", "--output=/tmp/x", "line\nbreak", "nul\x00byte"],
)
def test_unsafe_string_parameters_are_refused(value: str) -> None:
    definition = get_definition("embedding_generation")
    with pytest.raises(UnsafeParameterError):
        build_command(definition, {"input": value})


def test_unknown_and_out_of_bounds_parameters_are_refused() -> None:
    definition = get_definition("sequence_search_mmseqs")
    with pytest.raises(InvalidWorkloadParameters):
        build_command(definition, {"identifier": "P12345", "shell": "rm -rf /"})
    with pytest.raises(InvalidWorkloadParameters):
        build_command(definition, {"identifier": "P12345", "limit": 5000})


def test_unknown_workload_is_refused_by_every_entry_point(service: HpcOperationsService) -> None:
    for call in (
        lambda: service.estimate_resources("not_a_workload"),
        lambda: service.estimate_storage("not_a_workload"),
        lambda: service.submit_job("not_a_workload", params={}),
        lambda: service.plan_workflow(["not_a_workload"]),
    ):
        with pytest.raises(ops.UnknownWorkloadError):
            call()


def test_submission_tool_has_no_command_or_environment_surface() -> None:
    from enzyme_x.mcp.services_hpc_ops import HpcSubmitArgs

    fields = set(HpcSubmitArgs.model_fields)
    assert not fields & {"command", "argv", "shell", "env", "environment", "work_dir", "script"}
    assert "workload" in fields and "parameters" in fields


# ---------------------------------------------------------------------------
# estimates: labelled, GPU-honest, scaled
# ---------------------------------------------------------------------------


def test_estimate_is_labelled_heuristic_and_scales_with_items() -> None:
    # Hardware is pinned: wall clock depends on the visible CPU count, serial work does not.
    small = estimate_resources(
        "embedding_generation", items=10, sequence_length=200, hardware=NO_GPU
    )
    large = estimate_resources(
        "embedding_generation", items=400, sequence_length=200, hardware=NO_GPU
    )
    assert small.estimate_kind == "heuristic_estimate"
    assert large.estimated_serial_seconds > small.estimated_serial_seconds
    assert large.storage.bytes_estimate > small.storage.bytes_estimate
    assert large.ram_mb > small.ram_mb
    # wall clock is rounded up to scheduler minutes, so it is a ceiling, not a ratio
    assert large.walltime_minutes >= small.walltime_minutes >= 5


def test_precision_scales_storage_not_claims() -> None:
    fp32 = estimate_resources("embedding_generation", items=50, precision="fp32", hardware=NO_GPU)
    fp16 = estimate_resources("embedding_generation", items=50, precision="fp16", hardware=NO_GPU)
    assert fp16.storage.bytes_estimate < fp32.storage.bytes_estimate
    ratio = fp16.storage.bytes_estimate / fp32.storage.bytes_estimate
    assert ratio == pytest.approx(PRECISION_MEMORY_FACTOR["fp16"], abs=0.02)


def test_measured_history_is_labelled_measured_history() -> None:
    estimate = estimate_resources(
        "embedding_generation",
        items=100,
        hardware=NO_GPU,
        history={"embedding_generation_seconds_per_item": 2.0},
    )
    assert estimate.estimate_kind == "measured_history"
    assert estimate.estimated_serial_seconds == pytest.approx(200.0)


def test_gpu_workload_without_a_gpu_is_unavailable_not_estimated(
    service: HpcOperationsService,
) -> None:
    outcome = service.estimate_resources("structure_prediction", items=3)
    assert outcome.status.value == "unavailable"
    assert outcome.result["available"] is False
    assert "GPU" in outcome.result["reason"]
    # and the estimate itself refuses to invent a CPU runtime for it
    estimate = estimate_resources("structure_prediction", items=3, hardware=NO_GPU)
    assert estimate.runnable is False
    assert estimate.gpus == 0
    assert estimate.estimated_serial_seconds == 0.0


def test_fake_gpu_inventory_produces_gpu_request_and_vram() -> None:
    estimate = estimate_resources(
        "structure_prediction", items=2, sequence_length=300, hardware=ONE_GPU
    )
    assert estimate.gpu_available is True
    assert estimate.gpus == 1
    assert estimate.vram_mb and estimate.vram_mb > 0
    assert estimate.runnable is True
    assert estimate.hardware_summary["gpu_source"] == "nvidia-smi"


def test_readiness_reports_blocked_workloads_and_no_fake_metrics() -> None:
    report = ops.inspect_readiness(hardware=NO_GPU)
    assert report.gpu["count"] == 0
    assert report.gpu["multi_gpu_supported"] is False
    assert "structure_prediction" in report.blocked_workloads
    assert any("no GPU" in warning for warning in report.warnings)
    slurm_ready = ops.inspect_readiness(hardware=ONE_GPU)
    assert slurm_ready.default_scheduler == "slurm"


def test_inspect_hardware_without_probing_invents_nothing() -> None:
    inventory = ops.inspect_hardware(probe=False)
    assert inventory["gpus"] == []
    assert inventory["gpu_count"] == 0
    assert inventory["cpu_count"] is None
    assert inventory["limitations"]


# ---------------------------------------------------------------------------
# approval
# ---------------------------------------------------------------------------


def test_expensive_submission_without_approval_is_refused(
    service: HpcOperationsService, demo: str
) -> None:
    service.policy = SubmissionPolicy(require_approval=True, auto_approve_cpu_hours=0.0)
    with pytest.raises(ApprovalRequired) as excinfo:
        service.submit_job(demo, params={})
    assert f"hpc_submit:{demo}" in str(excinfo.value)
    # nothing was written
    assert service.records() == []


def test_approval_is_recorded_on_the_job(service: HpcOperationsService, demo: str) -> None:
    service.policy = SubmissionPolicy(require_approval=True, auto_approve_cpu_hours=0.0)
    outcome = service.submit_job(
        demo,
        params={},
        approval=ApprovalInput(approved=True, approver="Dr. Reviewer", reference="lab-notebook-17"),
    )
    assert outcome.result["status"] == "completed"
    record = service.require_job(outcome.result["job_id"])
    assert record.approval
    assert record.approval["approver"] == "Dr. Reviewer"
    assert record.approval["step_key"] == f"hpc_submit:{demo}"
    assert record.approval["reference"] == "lab-notebook-17"


def test_multi_gpu_request_is_denied_rather_than_serialised(
    service: HpcOperationsService,
) -> None:
    estimate = estimate_resources("structure_prediction", items=1, hardware=ONE_GPU)
    multi = estimate.model_copy(update={"gpus": 2, "gpu_available": True, "runnable": True})
    decision = ops.decide_submission(
        multi, scheduler="slurm", policy=SubmissionPolicy(), approval=None
    )
    assert decision.decision == "deny"
    assert "one process on at most one GPU" in decision.reasons[0]


def test_queued_submission_needs_approval_even_when_small(settings: Settings, demo: str) -> None:
    slurm = SlurmScheduler(settings.data_dir / "hpc" / "jobs", command_runner=FakeSlurm())
    service = HpcOperationsService(settings, scheduler=slurm, hardware=ONE_GPU)
    with pytest.raises(ApprovalRequired):
        service.submit_job(demo, params={})


# ---------------------------------------------------------------------------
# budgets
# ---------------------------------------------------------------------------


def test_budget_denial_leaves_no_job_record(service: HpcOperationsService, demo: str) -> None:
    service.budget = HpcBudget(max_concurrent=0)
    with pytest.raises(BudgetDenied) as excinfo:
        service.submit_job(demo, params={})
    assert "concurrency" in str(excinfo.value)
    assert service.records() == []


def test_cpu_hour_budget_is_enforced(service: HpcOperationsService, demo: str) -> None:
    service.budget = HpcBudget(max_cpu_hours=0.0)
    with pytest.raises(BudgetDenied) as excinfo:
        service.submit_job(demo, params={})
    assert "CPU-hour budget" in str(excinfo.value)


def test_ledger_derives_hours_from_existing_records(
    service: HpcOperationsService, demo: str
) -> None:
    service.submit_job(demo, params={})
    ledger = build_ledger(service.records(), window_hours=24)
    assert ledger.n_jobs_in_window == 1
    assert ledger.entries[0].walltime_minutes >= 1
    assert ledger.cpu_hours > 0


def test_plan_reports_budget_violations_without_submitting(
    service: HpcOperationsService,
) -> None:
    service.budget = HpcBudget(max_walltime_minutes=1)
    outcome = service.plan_workflow(["embedding_generation", "regression_training"], items=10)
    assert outcome.result["budget_violations"]
    assert service.records() == []


# ---------------------------------------------------------------------------
# submission, isolation, logs, artifacts
# ---------------------------------------------------------------------------


def test_local_submission_records_everything_required(
    service: HpcOperationsService, demo: str
) -> None:
    outcome = service.submit_job(demo, params={}, session_id="session-8")
    job_id = outcome.result["job_id"]
    record = service.require_job(job_id)
    assert record.status == "completed"
    assert record.workload_key == demo
    assert record.resource_request and record.resource_request["cpus"] >= 1
    assert record.resource_usage and record.resource_usage["source"] == "local_executor"
    assert record.timeout_seconds and record.timeout_seconds > 0
    assert record.session_id == "session-8"
    assert record.created_at and record.started_at and record.ended_at
    assert record.checkpoint_supported is False
    assert Path(record.work_dir).is_dir()


def test_job_environment_is_an_allowlist_without_secrets(
    service: HpcOperationsService, monkeypatch: pytest.MonkeyPatch
) -> None:
    from enzyme_x.hpc.operations.environment import build_environment, prepare_work_dir

    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "do-not-copy")
    monkeypatch.setenv("PATH", "/usr/bin")
    definition = get_definition("embedding_generation")
    prepared = prepare_work_dir(service.work_root, "envtest", inputs=None, checksums=None)
    env = build_environment(definition, prepared)
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert env["ENZYME_X_HPC_JOB_ID"] == "envtest"
    assert env["TMPDIR"] == prepared.tmp_dir
    assert env["PATH"] == "/usr/bin"


def test_inputs_are_copied_into_the_job_directory(tmp_path: Path) -> None:
    from enzyme_x.hpc.operations.environment import prepare_work_dir

    source = tmp_path / "records.jsonl"
    source.write_text('{"id": "a", "sequence": "MKV"}\n', encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    prepared = prepare_work_dir(
        tmp_path / "work",
        "job-1",
        inputs={"records.jsonl": source},
        checksums={"records.jsonl": digest},
    )
    assert prepared.inputs[0].verified is True
    assert prepared.inputs[0].path != str(source)
    assert Path(prepared.inputs[0].path).read_text() == source.read_text()


def test_input_checksum_mismatch_stops_the_submission(
    service: HpcOperationsService, demo: str, tmp_path: Path
) -> None:
    source = tmp_path / "records.jsonl"
    source.write_text('{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(ArtifactChecksumMismatch):
        service.submit_job(
            demo,
            params={},
            inputs={"records.jsonl": str(source)},
            input_checksums=[{"name": "records.jsonl", "sha256": "0" * 64}],
        )
    assert service.records() == []


def test_failed_and_timeout_jobs_are_recorded_not_hidden(
    service: HpcOperationsService, demo: str
) -> None:
    failed = service.submit_job("test_fail", params={})
    assert failed.result["status"] == "failed"
    record = service.require_job(failed.result["job_id"])
    assert record.error

    timed_out = service.submit_job("test_slow", params={}, timeout_seconds=1)
    assert timed_out.result["status"] == "failed"
    record = service.require_job(timed_out.result["job_id"])
    assert record.timeout_seconds == 1.0
    assert "Timeout" in (record.error or "") or "timed out" in (record.error or "")


def test_logs_are_read_from_the_job_directory(service: HpcOperationsService, demo: str) -> None:
    job_id = service.submit_job(demo, params={}).result["job_id"]
    outcome = service.stream_or_retrieve_logs(job_id, tail_lines=10)
    assert outcome.result["available"] is True
    assert outcome.result["sources"]
    assert any(source["kind"] == "stdout" for source in outcome.result["sources"])


def test_artifacts_verify_and_tampering_is_detected(
    service: HpcOperationsService, demo: str
) -> None:
    job_id = service.submit_job(demo, params={}).result["job_id"]
    listing = service.list_job_artifacts(job_id)
    assert listing.result["verified"] == ["out.txt"]
    verified = service.verify_artifact_checksum(job_id, "out.txt")
    assert verified.result["match"] is True

    record = service.require_job(job_id)
    (Path(record.work_dir) / "outputs" / "out.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ops.HpcOperationError):
        service.verify_artifact_checksum(job_id, "out.txt")


def test_retrieve_refuses_names_outside_the_job(service: HpcOperationsService, demo: str) -> None:
    job_id = service.submit_job(demo, params={}).result["job_id"]
    for name in ("../secrets.txt", "/etc/passwd", "missing.txt"):
        with pytest.raises((ops.ArtifactNotFound,)):
            service.retrieve_artifact(job_id, name)


def test_unknown_job_id_is_an_explicit_not_found(service: HpcOperationsService) -> None:
    with pytest.raises(ops.ArtifactNotFound):
        service.get_job_status("local-doesnotexist")
    with pytest.raises(ops.ArtifactNotFound):
        service.stream_or_retrieve_logs("local-doesnotexist")


# ---------------------------------------------------------------------------
# cancel / resume with a fake Slurm
# ---------------------------------------------------------------------------


def test_slurm_submission_cancel_and_accounting(settings: Settings, demo: str) -> None:
    fake = FakeSlurm(state="PENDING")
    slurm = SlurmScheduler(settings.data_dir / "hpc" / "jobs", command_runner=fake)
    service = HpcOperationsService(settings, scheduler=slurm, hardware=ONE_GPU)
    approved = ApprovalInput(approved=True, approver="Dr. Reviewer")

    outcome = service.submit_job(demo, params={}, approval=approved)
    job_id = outcome.result["job_id"]
    assert outcome.result["status"] == "queued"
    assert outcome.result["scheduler_job_id"] == "424242"

    status = service.get_job_status(job_id)
    assert status.result["status"] == "queued"
    assert status.result["resource_usage"]["source"] == "squeue"

    cancelled = service.cancel_job(job_id)
    assert cancelled.result["cancelled"] is True
    assert cancelled.result["status"] == "cancelled"

    fake.state = "COMPLETED"
    fake.sacct_state = "COMPLETED"
    final = service.get_job_status(job_id)
    assert final.result["status"] == "completed"
    assert final.result["resource_usage"]["source"] == "sacct"
    assert final.result["resource_usage"]["elapsed"] == "00:07:30"
    assert final.result["resource_usage"]["max_rss"] == "2048K"
    assert [call[0] for call in fake.calls][0] == "sbatch"


def test_cancelling_a_finished_job_is_a_no_op(service: HpcOperationsService, demo: str) -> None:
    job_id = service.submit_job(demo, params={}).result["job_id"]
    outcome = service.cancel_job(job_id)
    assert outcome.result["cancelled"] is False
    assert "already" in outcome.result["reason"]


def test_resume_requires_a_checkpointing_workload(service: HpcOperationsService, demo: str) -> None:
    job_id = service.submit_job("test_fail", params={}).result["job_id"]
    with pytest.raises(CheckpointUnsupported):
        service.resume_job(job_id)
    # the checkpointing definition with the same failure can resume
    resumed = service.resume_job(service.submit_job("test_checkpoint", params={}).result["job_id"])
    assert resumed.result["resumed_from"]
    assert resumed.result["resume_policy"].startswith("same task identity")


def test_resume_of_a_completed_job_is_refused(service: HpcOperationsService, demo: str) -> None:
    job_id = service.submit_job(demo, params={}).result["job_id"]
    with pytest.raises(ops.HpcOperationError):
        service.resume_job(job_id)


def test_resume_needs_its_own_approval(service: HpcOperationsService, demo: str) -> None:
    service.policy = SubmissionPolicy(require_approval=True, auto_approve_cpu_hours=0.0)
    job_id = service.submit_job(
        "test_checkpoint", params={}, approval=ApprovalInput(approved=True, approver="A")
    ).result["job_id"]
    with pytest.raises(ApprovalRequired):
        service.resume_job(job_id)


# ---------------------------------------------------------------------------
# reproducibility
# ---------------------------------------------------------------------------


def test_reproducibility_manifest_records_the_run(service: HpcOperationsService, demo: str) -> None:
    job_id = service.submit_job(demo, params={}).result["job_id"]
    outcome = service.export_reproducibility_manifest(job_id)
    manifest = outcome.result["manifest"]
    assert manifest["schema"] == "enzyme_x.hpc.reproducibility/1"
    assert manifest["job"]["job_id"] == job_id
    assert manifest["workload"]["key"] == demo
    assert manifest["workload"]["multi_gpu"] is False
    assert manifest["resources"]["used"]["source"] == "local_executor"
    assert manifest["honesty"]["measured_usage"] is True
    assert manifest["artifacts"]
    assert outcome.artifacts and outcome.artifacts[0]["checksum"]


def test_manifest_for_an_unregistered_job_is_refused(service: HpcOperationsService) -> None:
    from enzyme_x.hpc.jobs import JobRecord, new_job_id

    record = JobRecord(
        job_id=new_job_id("local"),
        scheduler="local",
        task_id="abc",
        task_type="generic_command",
        status="completed",
    )
    service.store.save(record)
    with pytest.raises(ops.UnknownWorkloadError):
        service.export_reproducibility_manifest(record.job_id)


# ---------------------------------------------------------------------------
# remote compute: an interface, never credentials
# ---------------------------------------------------------------------------


def test_remote_executor_absent_is_explicit(settings: Settings) -> None:
    with pytest.raises(RemoteNotConfigured) as excinfo:
        load_remote_executor(settings)
    assert "ENZYME_X_HPC_REMOTE_EXECUTOR" in str(excinfo.value)


def test_remote_executor_rejects_embedded_secrets() -> None:
    target = RemoteTarget(name="lab", host="gpu01.lab.example", work_root="/scratch/enzyme")
    good = CommandLineRemoteExecutor(
        target, lambda argv: subprocess.CompletedProcess(argv, 0, "", "")
    )
    assert good.describe()["auth"].startswith("held by the operator")
    bad = CommandLineRemoteExecutor(
        target,
        lambda argv: subprocess.CompletedProcess(argv, 0, "", ""),
        description={"api_token": "abc123"},
    )
    with pytest.raises(RemoteNotConfigured):
        bad.describe()
    with pytest.raises(RemoteNotConfigured):
        RemoteTarget(name="lab", host="user@host").validate_for_use()


def test_remote_executor_is_loaded_from_an_operator_factory(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = types.ModuleType("fake_remote_module")
    target = RemoteTarget(name="lab", host="gpu01.lab.example", work_root="/scratch/enzyme")

    def factory(config: Any) -> CommandLineRemoteExecutor:
        return CommandLineRemoteExecutor(
            target, lambda argv: subprocess.CompletedProcess(argv, 0, "", "")
        )

    module.build = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_remote_module", module)
    configured = settings.model_copy(update={"hpc_remote_executor": "fake_remote_module:build"})
    executor = load_remote_executor(configured)
    assert executor.describe()["host"] == "gpu01.lab.example"
    scheduler = executor.scheduler(Path(configured.data_dir) / "hpc" / "jobs")
    assert scheduler.name == "slurm"


# ---------------------------------------------------------------------------
# the job store stays the source of truth
# ---------------------------------------------------------------------------


def test_no_second_job_database_is_used(service: HpcOperationsService, demo: str) -> None:
    job_id = service.submit_job(demo, params={}).result["job_id"]
    record_file = service.jobs_dir / f"{job_id}.json"
    assert record_file.is_file()
    assert service.require_job(job_id).job_id == job_id


def test_parameter_kinds_round_trip_through_validation() -> None:
    definition = get_definition("hyperparameter_optimisation")
    optimised = [param for param in definition.params if param.kind is ParamKind.INTEGER]
    assert optimised, "expected at least one integer parameter"
    argv = build_command(definition, {"target": "tpa_release", "model": "ridge", "trials": 5})
    assert "--trials" in argv and "5" in argv
