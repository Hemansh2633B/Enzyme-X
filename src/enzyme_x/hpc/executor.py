"""Local task executor with checkpointing, retry and resume (Sprint 4C).

Execution model
---------------
Each task runs in its own directory::

    <work_dir>/<task_id>/
        state.json       lifecycle state (atomic writes, crash-safe)
        outputs/         immutable artifacts produced by the task
        manifest.json    sealed artifact manifest (when completed)
        logs/            captured stdout/stderr

Resume semantics: a task whose ``manifest.json`` exists, whose status is
``completed`` and whose artifact checksums re-validate is *reused* without
re-running. Anything else (missing state, running-but-interrupted,
failed, corrupt outputs) re-runs from scratch — partial outputs are never
trusted. Successfully completed sibling tasks are untouched.

Retry policy: transient failures (timeouts, OOM-class errors, OS errors,
non-zero exits other than usage errors) retry up to ``max_attempts``;
permanent failures (bad configuration, validation errors) fail fast.
Every attempt is recorded in state with its error and timing.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.tasks import (
    PermanentTaskError,
    TaskSpec,
    build_artifact_manifest,
    read_manifest,
    sha256_file,
    validate_manifest,
    write_manifest_atomic,
)

# Exceptions that retrying cannot fix.
PERMANENT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    PermanentTaskError,
    ValueError,
    TypeError,
    KeyError,
    FileNotFoundError,
)


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_seconds: float = 0.0  # tests/cluster policies set this explicitly

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")


@dataclass
class TaskOutcome:
    task_id: str
    status: str  # completed | reused | failed
    work_dir: Path
    manifest: dict[str, Any] | None
    attempts: int
    runtime_seconds: float
    error: str | None = None
    attempt_log: list[dict[str, Any]] = field(default_factory=list)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _peak_rss_bytes() -> int | None:
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        return int(rss_kb) * (1 if rss_kb > 1 << 40 else 1024)
    except (ImportError, OSError, AttributeError):
        return None


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


class TaskExecutor:
    """Execute TaskSpecs locally with checkpoint/resume semantics."""

    def __init__(self, work_root: str | Path, *, retry: RetryPolicy | None = None) -> None:
        self.work_root = Path(work_root)
        self.retry = retry or RetryPolicy()
        self.work_root.mkdir(parents=True, exist_ok=True)

    def task_dir(self, task: TaskSpec) -> Path:
        return self.work_root / task.task_id()

    def _state_path(self, task_dir: Path) -> Path:
        return task_dir / "state.json"

    def _write_state(self, task_dir: Path, state: dict[str, Any]) -> None:
        _atomic_json(state, self._state_path(task_dir))

    def existing_outcome(self, task: TaskSpec) -> TaskOutcome | None:
        """Return a reusable outcome if a validated completion exists."""
        task_dir = self.task_dir(task)
        manifest = read_manifest(task_dir / "manifest.json")
        if manifest is None or manifest.get("execution_status") != "completed":
            return None
        validation = validate_manifest(manifest, base_dir=task_dir)
        if not validation["valid"]:
            return None
        return TaskOutcome(
            task_id=task.task_id(),
            status="reused",
            work_dir=task_dir,
            manifest=manifest,
            attempts=0,
            runtime_seconds=float(manifest.get("runtime_seconds") or 0.0),
        )

    def execute(
        self,
        task: TaskSpec,
        runner: Callable[[TaskSpec, Path], list[str | Path]] | None = None,
        *,
        force: bool = False,
        timeout_seconds: float | None = None,
    ) -> TaskOutcome:
        """Run ``runner(task, output_dir)`` (or task.command) with retries.

        The runner must write outputs into the provided directory and
        return their paths. Returns a TaskOutcome; failures are recorded
        in state.json, never raised (except programming errors in the
        executor itself), so schedulers/workflows can propagate them.
        """
        task_dir = self.task_dir(task)
        output_dir = task_dir / "outputs"
        log_dir = task_dir / "logs"
        output_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        if not force:
            reused = self.existing_outcome(task)
            if reused is not None:
                return reused

        if runner is None and task.command is None:
            raise PermanentTaskError(
                "task has neither a command nor a runner callable; "
                "pass runner=... to TaskExecutor.execute"
            )

        attempt_log: list[dict[str, Any]] = []
        started_at = _utcnow()
        start = time.perf_counter()
        state: dict[str, Any] = {
            "task_id": task.task_id(),
            "stage": task.stage,
            "status": "running",
            "started_at": started_at,
            "attempts": [],
            "task_summary": task.summary(),
        }
        self._write_state(task_dir, state)

        last_error: str | None = None
        for attempt in range(1, self.retry.max_attempts + 1):
            attempt_start = time.perf_counter()
            attempt_record: dict[str, Any] = {
                "attempt": attempt,
                "started_at": _utcnow(),
                "status": "running",
            }
            state["attempts"] = attempt_log + [attempt_record]
            self._write_state(task_dir, state)
            try:
                if runner is not None:
                    artifacts = runner(task, output_dir)
                else:
                    artifacts = self._run_command(
                        task, output_dir, log_dir, attempt, timeout_seconds or task.timeout_seconds
                    )
                runtime = time.perf_counter() - start
                manifest = build_artifact_manifest(
                    task, artifacts=artifacts, status="completed", runtime_seconds=runtime
                )
                write_manifest_atomic(manifest, task_dir / "manifest.json")
                attempt_record.update(
                    status="completed",
                    ended_at=_utcnow(),
                    runtime_seconds=round(time.perf_counter() - attempt_start, 4),
                )
                attempt_log.append(attempt_record)
                state.update(
                    status="completed",
                    attempts=attempt_log,
                    ended_at=_utcnow(),
                    runtime_seconds=round(runtime, 4),
                    peak_rss_bytes=_peak_rss_bytes(),
                )
                self._write_state(task_dir, state)
                return TaskOutcome(
                    task_id=task.task_id(),
                    status="completed",
                    work_dir=task_dir,
                    manifest=manifest,
                    attempts=attempt,
                    runtime_seconds=runtime,
                    attempt_log=attempt_log,
                )
            except PermanentTaskError as exc:
                last_error = str(exc)
                attempt_record.update(status="failed_permanent", error=last_error)
                attempt_log.append(attempt_record)
                break
            except PERMANENT_EXCEPTIONS as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                attempt_record.update(status="failed_permanent", error=last_error)
                attempt_log.append(attempt_record)
                break
            except Exception as exc:  # noqa: BLE001 - retry policy decides
                last_error = f"{type(exc).__name__}: {exc}"
                attempt_record.update(status="failed_transient", error=last_error)
                attempt_log.append(attempt_record)
                if attempt < self.retry.max_attempts and self.retry.base_delay_seconds > 0:
                    time.sleep(self.retry.base_delay_seconds * attempt)
                continue

        state.update(
            status="failed",
            attempts=attempt_log,
            ended_at=_utcnow(),
            runtime_seconds=round(time.perf_counter() - start, 4),
            error=last_error,
            peak_rss_bytes=_peak_rss_bytes(),
        )
        self._write_state(task_dir, state)
        return TaskOutcome(
            task_id=task.task_id(),
            status="failed",
            work_dir=task_dir,
            manifest=None,
            attempts=len(attempt_log),
            runtime_seconds=time.perf_counter() - start,
            error=last_error,
            attempt_log=attempt_log,
        )

    def _run_command(
        self,
        task: TaskSpec,
        output_dir: Path,
        log_dir: Path,
        attempt: int,
        timeout_seconds: float | None,
    ) -> list[str | Path]:
        assert task.command is not None
        stdout_path = log_dir / f"attempt{attempt}.stdout.log"
        stderr_path = log_dir / f"attempt{attempt}.stderr.log"
        completed = subprocess.run(
            task.command,
            cwd=output_dir,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            # ``None`` keeps today's behaviour (inherit); a dict is a complete
            # environment built from an allowlist by the caller.
            env=task.env,
        )
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        if completed.returncode == 2:
            raise PermanentTaskError(
                f"command exited 2 (usage/config error): {' '.join(task.command)}; "
                f"see {stderr_path}"
            )
        if completed.returncode != 0:
            raise RuntimeError(
                f"command exited {completed.returncode}: "
                f"{' '.join(task.command)}; see {stderr_path}"
            )
        return sorted(p for p in output_dir.iterdir() if p.is_file())


def read_task_state(work_root: str | Path, task_id: str) -> dict[str, Any] | None:
    path = Path(work_root) / task_id / "state.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def hardware_snapshot() -> dict[str, Any]:
    return discover_hardware()


def artifact_checksums(work_dir: str | Path) -> dict[str, str]:
    base = Path(work_dir) / "outputs"
    if not base.is_dir():
        return {}
    return {p.name: sha256_file(p) for p in sorted(base.iterdir()) if p.is_file()}
