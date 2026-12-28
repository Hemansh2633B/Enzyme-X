"""Scheduler abstraction: local executor + Slurm (Sprint 4A/4B).

One interface, two backends:

- :class:`LocalScheduler` runs tasks through :class:`TaskExecutor` in this
  process (synchronously, or on a single background worker when
  ``wait=False``). This is the always-available path: no cluster required.
- :class:`SlurmScheduler` renders ``.sbatch`` scripts from task resource
  requests and drives ``sbatch``/``squeue``/``scancel`` through an
  injectable command runner, so command generation is unit-testable with
  fake executables and no cluster. Partitions/accounts/GPU types are
  configuration, never hardcoded.

Scheduling invariants enforced here:

- A task requesting GPUs gets an explicit ``--gres=gpu:N`` request; the
  local scheduler refuses GPU tasks when no GPU is visible in discovery
  (it never pretends to have run on hardware that is not there).
- Slurm submission requires a concrete ``command`` (closures cannot be
  shipped to compute nodes); callable-only tasks fail fast with guidance.
- Every submission persists a :class:`JobRecord`, including failures.
"""

from __future__ import annotations

import abc
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.hpc.executor import RetryPolicy, TaskExecutor
from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.jobs import JobRecord, JobStore, apply_metadata, new_job_id
from enzyme_x.hpc.tasks import PermanentTaskError, ResourceRequest, TaskSpec

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]
TaskRunner = Callable[[TaskSpec, Path], list[str | Path]]


def _real_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)


class Scheduler(abc.ABC):
    name: str = "base"
    store: JobStore

    @abc.abstractmethod
    def submit(
        self,
        task: TaskSpec,
        runner: TaskRunner | None = None,
        *,
        wait: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> JobRecord: ...

    @abc.abstractmethod
    def status(self, job_id: str) -> JobRecord | None: ...

    @abc.abstractmethod
    def cancel(self, job_id: str) -> JobRecord: ...

    def logs(self, job_id: str) -> str:
        record = self.store.load(job_id)
        if record is None:
            return f"unknown job {job_id}"
        parts: list[str] = [f"job {job_id} status={record.status} scheduler={record.scheduler}"]
        if record.error:
            parts.append(f"error: {record.error}")
        if record.log_path and Path(record.log_path).is_file():
            parts.append(Path(record.log_path).read_text(encoding="utf-8", errors="replace"))
        return "\n".join(parts)


class LocalScheduler(Scheduler):
    name = "local"

    def __init__(
        self,
        store_dir: str | Path,
        work_root: str | Path,
        *,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.store = JobStore(store_dir)
        self.executor = TaskExecutor(work_root, retry=retry)
        self._pool: ThreadPoolExecutor | None = None

    def _require_hardware(self, task: TaskSpec) -> None:
        if task.resources.gpus > 0:
            hw = discover_hardware()
            visible = len(hw.get("gpus") or [])
            if visible == 0:
                raise PermanentTaskError(
                    "task requests GPUs but none are visible on this host "
                    "(nvidia-smi not found or no devices); refusing to fake GPU execution"
                )

    def submit(
        self,
        task: TaskSpec,
        runner: TaskRunner | None = None,
        *,
        wait: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> JobRecord:
        self._require_hardware(task)
        record = JobRecord(
            job_id=new_job_id("local"),
            scheduler=self.name,
            task_id=task.task_id(),
            task_type=task.task_type,
            status="queued",
            task_summary=task.summary(),
            workflow_id=task.workflow_id,
        )
        apply_metadata(record, metadata)
        self.store.save(record)
        if wait:
            self._execute(record, task, runner)
            return self.store.load(record.job_id) or record
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="enzyme-x-local")
        self._pool.submit(self._execute, record, task, runner)
        return self.store.load(record.job_id) or record

    def _execute(self, record: JobRecord, task: TaskSpec, runner: TaskRunner | None) -> None:
        fresh = self.store.load(record.job_id) or record
        record.__dict__.update(fresh.__dict__)
        if fresh.cancel_requested or fresh.status == "cancelled":
            fresh.status = "cancelled"
            fresh.ended_at = fresh.ended_at or _now()
            self.store.save(fresh)
            return
        fresh.status = "running"
        fresh.started_at = _now()
        if fresh.timeout_seconds is None:
            fresh.timeout_seconds = task.timeout_seconds
        self.store.save(fresh)
        try:
            outcome = self.executor.execute(task, runner)
        except PermanentTaskError as exc:
            fresh.status = "failed"
            fresh.error = str(exc)
            fresh.ended_at = _now()
            self.store.save(fresh)
            return
        fresh.work_dir = str(outcome.work_dir)
        fresh.runtime_seconds = outcome.runtime_seconds
        fresh.attempts = outcome.attempts
        fresh.manifest_path = str(outcome.work_dir / "manifest.json") if outcome.manifest else None
        fresh.status = "completed" if outcome.status in {"completed", "reused"} else "failed"
        fresh.error = outcome.error
        fresh.ended_at = _now()
        fresh.resource_usage = _usage_from_state(outcome.work_dir, fresh.runtime_seconds)
        if outcome.manifest:
            fresh.software_versions = (outcome.manifest or {}).get("software_versions")
        self.store.save(fresh)

    def status(self, job_id: str) -> JobRecord | None:
        return self.store.load(job_id)

    def cancel(self, job_id: str) -> JobRecord:
        record = self.store.load(job_id)
        if record is None:
            raise EnzymeXError(f"unknown job {job_id!r}")
        if record.status in {"completed", "failed", "cancelled"}:
            raise EnzymeXError(f"job {job_id} is already {record.status}; nothing to cancel")
        record.cancel_requested = True
        if record.status == "queued":
            record.status = "cancelled"
            record.ended_at = _now()
        self.store.save(record)
        return record


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


def _usage_from_state(work_dir: Path, runtime_seconds: float | None) -> dict[str, object] | None:
    """Measured usage for a finished local job (never an estimate)."""
    usage: dict[str, object] = {"source": "local_executor"}
    if runtime_seconds is not None:
        usage["runtime_seconds"] = round(float(runtime_seconds), 4)
    state_path = Path(work_dir) / "state.json"
    try:
        import json

        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return usage
    if state.get("peak_rss_bytes") is not None:
        usage["peak_rss_bytes"] = state["peak_rss_bytes"]
    usage["attempts"] = len(state.get("attempts") or [])
    return usage


def render_sbatch(
    task: TaskSpec,
    *,
    job_name: str,
    partition: str | None = None,
    account: str | None = None,
    nodes: int = 1,
    extra_directives: list[str] | None = None,
) -> str:
    """Render a .sbatch script for one task. No cluster specifics hardcoded."""
    if task.command is None:
        raise PermanentTaskError(
            "Slurm submission requires task.command (callables cannot be shipped to nodes)"
        )
    res = task.resources
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job_name}"]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if account:
        lines.append(f"#SBATCH --account={account}")
    lines.append(f"#SBATCH --nodes={nodes}")
    lines.append("#SBATCH --ntasks=1")
    lines.append(f"#SBATCH --cpus-per-task={res.cpus}")
    lines.append(f"#SBATCH --mem={res.mem_mb}M")
    if res.gpus > 0:
        lines.append(f"#SBATCH --gres=gpu:{res.gpus}")
    minutes = res.walltime_minutes
    lines.append(f"#SBATCH --time={minutes // 60:02d}:{minutes % 60:02d}:00")
    for directive in extra_directives or []:
        lines.append(directive)
    lines.append("set -euo pipefail")
    lines.append(f'echo "enzyme-x task {task.task_id()} stage={task.stage or ""}"')
    lines.append(shlex.join(task.command))
    lines.append(f'echo "enzyme-x task {task.task_id()} done"')
    return "\n".join(lines) + "\n"


_SLURM_STATE_MAP = {
    "PENDING": "queued",
    "CONFIGURING": "queued",
    "QUEUED": "queued",
    "RUNNING": "running",
    "COMPLETING": "running",
    "COMPLETED": "completed",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
    "TIMEOUT": "failed",
    "NODE_FAIL": "failed",
    "PREEMPTED": "failed",
    "OUT_OF_MEMORY": "failed",
}


class SlurmScheduler(Scheduler):
    name = "slurm"

    def __init__(
        self,
        store_dir: str | Path,
        *,
        partition: str | None = None,
        account: str | None = None,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self.store = JobStore(store_dir)
        self.partition = partition
        self.account = account
        self._run = command_runner or _real_runner
        self.script_dir = Path(store_dir) / "slurm-scripts"
        self.script_dir.mkdir(parents=True, exist_ok=True)

    def _record(self, task: TaskSpec) -> JobRecord:
        return JobRecord(
            job_id=new_job_id("slurm"),
            scheduler=self.name,
            task_id=task.task_id(),
            task_type=task.task_type,
            status="queued",
            task_summary=task.summary(),
            workflow_id=task.workflow_id,
            timeout_seconds=task.timeout_seconds,
        )

    def submit(
        self,
        task: TaskSpec,
        runner: TaskRunner | None = None,
        *,
        wait: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> JobRecord:
        _ = runner, wait  # Slurm is asynchronous by nature; records track progress
        record = self._record(task)
        script = render_sbatch(
            task,
            job_name=f"enzyme-x-{task.task_type}",
            partition=self.partition,
            account=self.account,
        )
        script_path = self.script_dir / f"{record.job_id}.sbatch"
        script_path.write_text(script, encoding="utf-8")
        record.task_summary["sbatch_path"] = str(script_path)
        apply_metadata(record, metadata)
        completed = self._run(["sbatch", "--parsable", str(script_path)])
        if completed.returncode != 0:
            record.status = "failed"
            record.error = (
                f"sbatch failed ({completed.returncode}): {completed.stderr.strip()[:500]}"
            )
            self.store.save(record)
            return record
        record.scheduler_job_id = completed.stdout.strip().splitlines()[0].strip()
        self.store.save(record)
        return record

    def submit_array(
        self, tasks: list[TaskSpec], *, metadata: Mapping[str, Any] | None = None
    ) -> list[JobRecord]:
        """Submit one Slurm job array; commands are read per array index."""
        if not tasks:
            return []
        first = tasks[0]
        res = first.resources
        commands_path = self.script_dir / f"array-{first.task_id()[:12]}-commands.sh"
        lines: list[str] = []
        for task in tasks:
            if task.command is None:
                raise PermanentTaskError("array tasks require concrete commands")
            lines.append(shlex.join(task.command))
        commands_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        script_lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name=enzyme-x-{first.task_type}-array",
        ]
        if self.partition:
            script_lines.append(f"#SBATCH --partition={self.partition}")
        if self.account:
            script_lines.append(f"#SBATCH --account={self.account}")
        script_lines.append("#SBATCH --nodes=1")
        script_lines.append("#SBATCH --ntasks=1")
        script_lines.append(f"#SBATCH --cpus-per-task={res.cpus}")
        script_lines.append(f"#SBATCH --mem={res.mem_mb}M")
        if res.gpus > 0:
            script_lines.append(f"#SBATCH --gres=gpu:{res.gpus}")
        script_lines.append(f"#SBATCH --array=0-{len(tasks) - 1}")
        script_lines.append("set -euo pipefail")
        script_lines.append(
            f'awk "NR==$((SLURM_ARRAY_TASK_ID+1))" {shlex.quote(str(commands_path))} | bash'
        )
        script_path = self.script_dir / f"array-{first.task_id()[:12]}.sbatch"
        script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
        completed = self._run(["sbatch", "--parsable", str(script_path)])
        if completed.returncode != 0:
            raise EnzymeXError(
                f"sbatch array submission failed ({completed.returncode}): "
                f"{completed.stderr.strip()[:500]}"
            )
        master_id = completed.stdout.strip().splitlines()[0].strip()
        records: list[JobRecord] = []
        for index, task in enumerate(tasks):
            record = self._record(task)
            record.scheduler_job_id = master_id
            record.array_index = index
            record.task_summary["sbatch_path"] = str(script_path)
            record.task_summary["array_commands_path"] = str(commands_path)
            apply_metadata(record, metadata)
            self.store.save(record)
            records.append(record)
        return records

    def status(self, job_id: str) -> JobRecord | None:
        record = self.store.load(job_id)
        if record is None:
            return None
        if not record.scheduler_job_id:
            return record
        query_target = record.scheduler_job_id
        completed = self._run(["squeue", "--job", query_target, "--noheader", "--format=%T"])
        state = completed.stdout.strip().splitlines()[0].strip() if completed.stdout.strip() else ""
        usage: dict[str, object] = {"source": "squeue"}
        terminal_state = state.upper().split()[0] if state else ""
        if not state or terminal_state in {
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
        }:
            # Job left the queue (or is finishing): ask accounting for the final state and,
            # when the accounting database provides them, the measured elapsed time and RSS.
            acct = self._run(
                [
                    "sacct",
                    "--job",
                    query_target,
                    "--noheader",
                    "--format=State,Elapsed,MaxRSS",
                    "--parsable2",
                ]
            )
            acct_line = acct.stdout.strip().splitlines()[0].strip() if acct.stdout.strip() else ""
            fields = [part.strip() for part in acct_line.split("|")]
            if fields and fields[0]:
                state = fields[0]
                usage = {"source": "sacct"}
                if len(fields) > 1 and fields[1]:
                    usage["elapsed"] = fields[1]
                if len(fields) > 2 and fields[2]:
                    usage["max_rss"] = fields[2]
        if record.array_index is not None and "_" in state:
            state = state.split("_")[0]
        mapped = _SLURM_STATE_MAP.get(state.upper().split()[0] if state else "", "unknown")
        record.status = mapped
        record.resource_usage = usage
        if mapped in {"completed", "failed", "cancelled"}:
            record.ended_at = record.ended_at or _now()
        self.store.save(record)
        return record

    def cancel(self, job_id: str) -> JobRecord:
        record = self.store.load(job_id)
        if record is None:
            raise EnzymeXError(f"unknown job {job_id!r}")
        if not record.scheduler_job_id:
            raise EnzymeXError(f"job {job_id} was never submitted to Slurm")
        completed = self._run(["scancel", record.scheduler_job_id])
        if completed.returncode != 0:
            raise EnzymeXError(
                f"scancel failed ({completed.returncode}): {completed.stderr.strip()[:500]}"
            )
        record.status = "cancelled"
        record.cancel_requested = True
        record.ended_at = _now()
        self.store.save(record)
        return record


def build_sbatch_templates(job_store_dir: str | Path) -> dict[str, Path]:
    """Write ready-to-edit .sbatch templates for the standard workloads.

    Templates contain placeholders (``__PARTITION__`` etc.) — facility
    specifics stay in operator config, never in version control.
    """
    out_dir = Path(job_store_dir) / "templates"
    out_dir.mkdir(parents=True, exist_ok=True)
    templates = {
        "embedding": TaskSpec(
            task_type="embedding",
            command=["python", "-m", "enzyme_x.hpc.worker", "--help"],
            resources=ResourceRequest(cpus=4, mem_mb=16384, gpus=1, walltime_minutes=240),
        ),
        "structure_prediction": TaskSpec(
            task_type="structure_prediction",
            command=[
                "enzyme-x",
                "structures",
                "predict",
                "__PROTEIN_ID__",
                "--engine",
                "__ENGINE__",
            ],
            resources=ResourceRequest(cpus=4, mem_mb=32768, gpus=1, walltime_minutes=480),
        ),
        "training": TaskSpec(
            task_type="training",
            command=["enzyme-x", "prediction", "train", "--help"],
            resources=ResourceRequest(cpus=8, mem_mb=16384, gpus=0, walltime_minutes=240),
        ),
        "hyperparameter_trial": TaskSpec(
            task_type="hyperparameter_trial",
            command=["enzyme-x", "prediction", "optimize", "--help"],
            resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=0, walltime_minutes=180),
        ),
        "evaluation": TaskSpec(
            task_type="evaluation",
            command=["enzyme-x", "prediction", "ablation", "--help"],
            resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=0, walltime_minutes=120),
        ),
        "benchmark": TaskSpec(
            task_type="benchmark",
            command=["enzyme-x", "hpc", "benchmark", "--quick"],
            resources=ResourceRequest(cpus=4, mem_mb=4096, gpus=0, walltime_minutes=60),
        ),
    }
    paths: dict[str, Path] = {}
    for name, spec in templates.items():
        path = out_dir / f"{name}.sbatch"
        path.write_text(
            render_sbatch(
                spec, job_name=f"enzyme-x-{name}", partition="__PARTITION__", account="__ACCOUNT__"
            ),
            encoding="utf-8",
        )
        paths[name] = path
    return paths


def elapsed_since(iso_start: str) -> float:
    from datetime import datetime

    try:
        start = datetime.fromisoformat(iso_start)
    except ValueError:
        return 0.0
    return max(0.0, time.time() - start.timestamp())
