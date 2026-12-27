"""Sprint 4 HPC engine tests: discovery, tasks, executor, schedulers,
workflow, planner, parallelism, monitoring, benchmarks, CLI + API.

No GPU/Slurm/cluster is required: Slurm is exercised through an injected
fake command runner implementing the documented sbatch/squeue/scancel
contract, and GPU absence is asserted honestly on GPU-less hosts.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from enzyme_x.hpc.benchmarks import benchmark_cpu_scaling, benchmark_gpu_status
from enzyme_x.hpc.executor import RetryPolicy, TaskExecutor
from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.jobs import JobStore
from enzyme_x.hpc.monitoring import execution_report
from enzyme_x.hpc.parallel import native_thread_env, parallel_map, thread_budget
from enzyme_x.hpc.resource_planner import plan_gpu_assignment, plan_workload
from enzyme_x.hpc.scheduler import LocalScheduler, SlurmScheduler, render_sbatch
from enzyme_x.hpc.tasks import (
    PermanentTaskError,
    ResourceRequest,
    TaskSpec,
    build_artifact_manifest,
    validate_manifest,
)
from enzyme_x.hpc.workflow import (
    Stage,
    WorkflowRunner,
    WorkflowSpec,
    build_demo_workflow,
)


def _writer(filename: str, text: str):
    def run(task: TaskSpec, out_dir: Path) -> list[Path]:
        path = out_dir / filename
        path.write_text(text, encoding="utf-8")
        return [path]

    return run


# -- discovery ---------------------------------------------------------------


def test_hardware_discovery_extended_keys() -> None:
    hw = discover_hardware()
    assert hw["cpu"]["logical_cores"] >= 1
    assert hw["cpu"]["architecture"]
    assert "affinity_count" in hw["cpu"]
    assert hw["memory"]["total_bytes"]
    assert hw["recommended_profile"] in {
        "cpu_local",
        "single_gpu",
        "multi_gpu",
        "slurm_multi_node_capable",
    }
    assert "in_slurm_job" in hw["slurm"]


# -- task identity + manifests -----------------------------------------------


def test_task_identity_deterministic_and_resource_independent() -> None:
    a = TaskSpec(task_type="training", config={"model": "ridge"}, inputs={"data": "abc"})
    b = TaskSpec(
        task_type="training",
        config={"model": "ridge"},
        inputs={"data": "abc"},
        resources=ResourceRequest(cpus=99),
    )
    assert a.task_id() == b.task_id()
    c = TaskSpec(task_type="training", config={"model": "ridge"}, inputs={"data": "xyz"})
    assert a.task_id() != c.task_id()


def test_artifact_manifest_validation_detects_tampering(tmp_path) -> None:
    task = TaskSpec(task_type="generic_command", config={"v": 1})
    out = tmp_path / "out.txt"
    out.write_text("hello", encoding="utf-8")
    manifest = build_artifact_manifest(
        task, artifacts=[out], status="completed", runtime_seconds=1.0
    )
    assert validate_manifest(manifest)["valid"] is True
    out.write_text("tampered", encoding="utf-8")
    result = validate_manifest(manifest)
    assert result["valid"] is False
    assert any("checksum mismatch" in p for p in result["problems"])


# -- executor ------------------------------------------------------------------


def test_executor_success_and_resume_reuse(tmp_path) -> None:
    executor = TaskExecutor(tmp_path / "work")
    task = TaskSpec(task_type="generic_command", config={"v": 1})
    first = executor.execute(task, _writer("a.txt", "one"))
    assert first.status == "completed" and first.attempts == 1
    second = executor.execute(task, _writer("a.txt", "SHOULD NOT RUN"))
    assert second.status == "reused"
    artifact = (second.work_dir / "outputs" / "a.txt").read_text(encoding="utf-8")
    assert artifact == "one"


def test_executor_transient_retry_then_success(tmp_path) -> None:
    calls = {"n": 0}

    def flaky(task: TaskSpec, out_dir: Path) -> list[Path]:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("simulated transient node failure")
        path = out_dir / "ok.txt"
        path.write_text("ok", encoding="utf-8")
        return [path]

    executor = TaskExecutor(tmp_path / "work", retry=RetryPolicy(max_attempts=3))
    outcome = executor.execute(TaskSpec(task_type="generic_command"), flaky)
    assert outcome.status == "completed" and outcome.attempts == 3


def test_executor_permanent_failure_not_retried(tmp_path) -> None:
    def bad(task: TaskSpec, out_dir: Path) -> list[Path]:
        raise PermanentTaskError("bad configuration")

    executor = TaskExecutor(tmp_path / "work", retry=RetryPolicy(max_attempts=5))
    outcome = executor.execute(TaskSpec(task_type="generic_command"), bad)
    assert outcome.status == "failed" and outcome.attempts == 1


def test_executor_recovers_interrupted_run(tmp_path) -> None:
    task = TaskSpec(task_type="generic_command", config={"v": 9})
    executor = TaskExecutor(tmp_path / "work")
    task_dir = executor.task_dir(task)
    (task_dir / "outputs").mkdir(parents=True)
    # Simulate a crashed worker: state says running, output is garbage.
    (task_dir / "outputs" / "a.txt").write_text("partial", encoding="utf-8")
    (task_dir / "state.json").write_text(
        json.dumps({"task_id": task.task_id(), "status": "running"}), encoding="utf-8"
    )
    outcome = executor.execute(task, _writer("a.txt", "complete"))
    assert outcome.status == "completed"
    assert (task_dir / "outputs" / "a.txt").read_text(encoding="utf-8") == "complete"


# -- local scheduler ------------------------------------------------------------


def test_local_scheduler_records_jobs(tmp_path) -> None:
    scheduler = LocalScheduler(tmp_path / "jobs", tmp_path / "tasks")
    record = scheduler.submit(
        TaskSpec(task_type="generic_command", config={"v": 1}), _writer("x.txt", "x")
    )
    assert record.status == "completed"
    assert JobStore(tmp_path / "jobs").load(record.job_id) is not None
    with pytest.raises(Exception):  # noqa: B017 - completed jobs cannot cancel
        scheduler.cancel(record.job_id)


def test_local_scheduler_refuses_gpu_without_hardware(tmp_path) -> None:
    if discover_hardware().get("gpus"):
        pytest.skip("GPU visible on this host")
    scheduler = LocalScheduler(tmp_path / "jobs", tmp_path / "tasks")
    task = TaskSpec(task_type="embedding", resources=ResourceRequest(gpus=1), command=["true"])
    with pytest.raises(PermanentTaskError):
        scheduler.submit(task)


# -- slurm ----------------------------------------------------------------------


class _FakeSlurm:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.state = "PENDING"

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        if argv[0] == "sbatch":
            return subprocess.CompletedProcess(argv, 0, stdout="424242\n", stderr="")
        if argv[0] == "squeue":
            return subprocess.CompletedProcess(argv, 0, stdout=self.state + "\n", stderr="")
        if argv[0] == "sacct":
            return subprocess.CompletedProcess(argv, 0, stdout="COMPLETED\n", stderr="")
        if argv[0] == "scancel":
            self.state = "CANCELLED"
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="unknown")


def test_render_sbatch_directives(tmp_path) -> None:
    task = TaskSpec(
        task_type="embedding",
        command=["python3", "-m", "enzyme_x.hpc.worker"],
        resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=2, walltime_minutes=150),
    )
    script = render_sbatch(task, job_name="t", partition="gpu", account="acct")
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --account=acct" in script
    assert "#SBATCH --gres=gpu:2" in script
    assert "#SBATCH --time=02:30:00" in script
    assert "#SBATCH --mem=8192M" in script


def test_slurm_scheduler_fake_lifecycle(tmp_path) -> None:
    fake = _FakeSlurm()
    scheduler = SlurmScheduler(tmp_path / "jobs", partition="gpu", command_runner=fake)
    task = TaskSpec(task_type="generic_command", command=["echo", "hi"])
    record = scheduler.submit(task)
    assert record.scheduler_job_id == "424242"
    assert record.status == "queued"
    fake.state = "RUNNING"
    assert scheduler.status(record.job_id).status == "running"  # type: ignore[union-attr]
    cancelled = scheduler.cancel(record.job_id)
    assert cancelled.status == "cancelled"
    assert any(call[0] == "scancel" for call in fake.calls)


def test_slurm_array_submission(tmp_path) -> None:
    fake = _FakeSlurm()
    scheduler = SlurmScheduler(tmp_path / "jobs", command_runner=fake)
    tasks = [
        TaskSpec(task_type="generic_command", command=["echo", str(i)], config={"i": i})
        for i in range(3)
    ]
    records = scheduler.submit_array(tasks)
    assert [r.array_index for r in records] == [0, 1, 2]
    assert all(r.scheduler_job_id == "424242" for r in records)


# -- workflow -------------------------------------------------------------------


def test_workflow_demo_and_resume(tmp_path) -> None:
    scheduler = LocalScheduler(tmp_path / "jobs", tmp_path / "tasks")
    runner = WorkflowRunner(scheduler, run_dir=tmp_path / "runs")
    first = runner.run(build_demo_workflow())
    assert first["status"] == "completed"
    assert all(s["status"] == "completed" for s in first["stages"].values())
    second = runner.run(build_demo_workflow())
    assert all(s["reused"] for s in second["stages"].values())


def test_workflow_failure_blocks_downstream(tmp_path) -> None:
    scheduler = LocalScheduler(tmp_path / "jobs", tmp_path / "tasks")
    runner = WorkflowRunner(scheduler, run_dir=tmp_path / "runs")
    spec = WorkflowSpec(
        workflow_id="will-fail",
        stages=[
            Stage(
                name="bad",
                task_type="generic_command",
                command=["python3", "-c", "raise SystemExit(3)"],
            ),
            Stage(name="after", task_type="generic_command", depends_on=["bad"], command=["true"]),
        ],
    )
    manifest = runner.run(spec)
    assert manifest["status"] == "failed"
    assert manifest["stages"]["after"]["status"] == "blocked"


def test_workflow_cycle_rejected() -> None:
    spec = WorkflowSpec(
        workflow_id="cycle",
        stages=[
            Stage(name="a", task_type="generic_command", depends_on=["b"]),
            Stage(name="b", task_type="generic_command", depends_on=["a"]),
        ],
    )
    with pytest.raises(Exception):
        spec.topological_levels()


# -- planner / parallel / monitoring / benchmarks -------------------------------


def test_planner_cpu_and_gpu_fake_hardware() -> None:
    cpu_hw = {
        "gpus": [],
        "cpu_count": 8,
        "cpu": {"affinity_count": 8},
        "memory": {},
        "ram_bytes": 1 << 35,
    }
    plan = plan_workload("embedding", n_items=100, hardware=cpu_hw)
    assert plan["execution_mode"] == "local_cpu"
    assert plan["limitations"], "CPU fallback must be explained"
    gpu_hw = {
        "gpus": [{"name": "FakeGPU", "memory_mib": 81920}] * 2,
        "cpu_count": 16,
        "cpu": {"affinity_count": 16},
        "ram_bytes": 1 << 36,
        "memory": {},
    }
    plan_gpu = plan_workload("embedding", n_items=100, hardware=gpu_hw)
    assert plan_gpu["execution_mode"] == "multi_gpu"
    assert plan_gpu["gpu_assignment"] == [0, 1]
    assignment = plan_gpu_assignment(5, gpu_hw, tasks_per_gpu=1)
    assert assignment["mode"] == "multi_gpu"
    assert assignment["assignments"][0] == [0, 2, 4]


def test_parallel_budget_and_env_restore() -> None:
    budget = thread_budget(outer_workers=2, hardware={"cpu_count": 8, "cpu": {"affinity_count": 8}})
    assert budget["total_threads"] <= budget["affinity_cpus"]
    import os

    before = os.environ.get("OMP_NUM_THREADS")
    with native_thread_env(3) as env:
        assert env["OMP_NUM_THREADS"] == "3"
        assert os.environ["OMP_NUM_THREADS"] == "3"
    assert os.environ.get("OMP_NUM_THREADS") == before
    results = parallel_map(lambda x: x * x, list(range(10)), n_jobs=2)
    assert results == [x * x for x in range(10)]


def test_monitoring_report(tmp_path) -> None:
    scheduler = LocalScheduler(tmp_path / "jobs", tmp_path / "tasks")
    scheduler.submit(TaskSpec(task_type="generic_command", config={"v": 1}), _writer("a.txt", "a"))
    report = execution_report(tmp_path / "jobs")
    assert report["n_jobs"] == 1
    assert report["by_status"].get("completed") == 1
    assert report["telemetry"]["disk"]["total_bytes"] > 0


def test_benchmarks_measured_or_honest_unavailable() -> None:
    cpu = benchmark_cpu_scaling(chunks=8, workers=(1, 2))
    assert cpu["results"]["1"]["runtime_seconds"] > 0
    assert cpu["results"]["2"]["speedup_vs_1"] is not None
    gpu = benchmark_gpu_status()
    if not discover_hardware().get("gpus"):
        assert gpu["status"] == "unavailable"
        assert gpu["evidence_class"] == "not_measured"


# -- CLI + API --------------------------------------------------------------------


def test_hpc_cli_surface(settings, tmp_path) -> None:
    from typer.testing import CliRunner

    from enzyme_x.cli.main import app

    runner = CliRunner()
    for argv in (
        ["hpc", "hardware", "--json"],
        ["hpc", "doctor"],
        ["hpc", "resources", "--workload", "training", "--items", "10"],
        ["hpc", "jobs", "list"],
    ):
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output[-1000:])
    result = runner.invoke(app, ["hpc", "workflow", "run", "demo"])
    assert result.exit_code == 0, result.output[-1000:]
    result = runner.invoke(app, ["hpc", "jobs", "list"])
    assert result.exit_code == 0
    assert "completed" in result.output


def test_hpc_api_endpoints(session_factory, settings) -> None:
    from fastapi.testclient import TestClient

    from enzyme_x.api.main import create_app

    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    r = client.get("/api/v1/hpc/hardware")
    assert r.status_code == 200 and "recommended_profile" in r.json()
    r = client.get("/api/v1/hpc/resources?workload=embedding&n_items=5")
    assert r.status_code == 200 and r.json()["workload_type"] == "embedding"
    r = client.get("/api/v1/hpc/resources?workload=bogus")
    assert r.status_code == 422
    r = client.get("/api/v1/hpc/jobs")
    assert r.status_code == 200 and r.json()["count"] == 0
    r = client.get("/api/v1/hpc/benchmarks")
    assert r.status_code == 200 and r.json()["report"] is None
    r = client.get("/api/v1/hpc/jobs/missing")
    assert r.status_code == 404
