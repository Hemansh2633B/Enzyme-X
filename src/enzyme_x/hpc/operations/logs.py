"""Job stdout/stderr retrieval.

The executor already writes each attempt to ``logs/attemptN.stdout.log`` and
``logs/attemptN.stderr.log``, and the job record's ``log_path`` points at whatever the
scheduler captured. This module reads those files — tail N lines, or continue from a byte
offset — and says plainly which files it read. It does not pretend to be a live stream: for
the local scheduler "streaming" is polling these files, and for Slurm it is whatever the
scheduler wrote.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.jobs import JobRecord

MAX_TAIL_LINES = 2000
MAX_LOG_BYTES = 64 * 1024 * 1024


class LogSource(NormalizedModel):
    path: str
    kind: str  # stdout | stderr | scheduler
    bytes: int = 0
    lines: int = 0


class LogSlice(NormalizedModel):
    job_id: str
    status: str
    available: bool
    sources: list[LogSource] = Field(default_factory=list)
    lines: list[str] = Field(default_factory=list)
    truncated: bool = False
    tail_lines: int = 0
    next_offset: int | None = None
    notes: list[str] = Field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _log_dir(record: JobRecord, work_root: Path | str | None) -> Path | None:
    if record.work_dir:
        return Path(record.work_dir) / "logs"
    if work_root is not None:
        return Path(work_root) / record.task_id / "logs"
    return None


def _collect(record: JobRecord, work_root: Path | str | None) -> list[LogSource]:
    sources: list[LogSource] = []
    directory = _log_dir(record, work_root)
    if directory and directory.is_dir():
        for path in sorted(directory.glob("*.log")):
            kind = (
                "stderr"
                if ".stderr." in path.name or path.name.endswith("stderr.log")
                else "stdout"
            )
            sources.append(LogSource(path=str(path), kind=kind, bytes=path.stat().st_size))
    if record.log_path and Path(record.log_path).is_file():
        path = Path(record.log_path)
        sources.append(LogSource(path=str(path), kind="scheduler", bytes=path.stat().st_size))
    return sources


def read_logs(
    record: JobRecord,
    *,
    work_root: Path | str | None = None,
    tail_lines: int = 200,
    offset: int | None = None,
    include_stderr: bool = True,
) -> LogSlice:
    """Read the tail of a job's logs, or everything after ``offset`` bytes."""
    tail = max(1, min(int(tail_lines), MAX_TAIL_LINES))
    sources = [
        item for item in _collect(record, work_root) if include_stderr or item.kind != "stderr"
    ]
    slice_ = LogSlice(job_id=record.job_id, status=record.status, available=bool(sources))
    if not sources:
        slice_.notes.append(
            "no log file exists for this job yet: the scheduler may not have started it, or "
            "logs were cleaned up. Nothing is being streamed."
        )
        return slice_
    collected: list[str] = []
    total_bytes = 0
    position = int(offset or 0)
    for source in sources:
        path = Path(source.path)
        size = path.stat().st_size
        if size > MAX_LOG_BYTES:
            slice_.notes.append(
                f"{path.name} is {size} bytes; only the tail is read (no full download)"
            )
            size = MAX_LOG_BYTES
        total_bytes += size
        with path.open("rb") as handle:
            if offset is None:
                handle.seek(max(0, path.stat().st_size - 256 * 1024))
                text = handle.read().decode("utf-8", errors="replace")
                rows = text.splitlines()[-tail:]
                if len(rows) == tail and path.stat().st_size > 256 * 1024:
                    slice_.truncated = True
            else:
                handle.seek(min(position, path.stat().st_size))
                rows = handle.read().decode("utf-8", errors="replace").splitlines()[-tail:]
        if len(sources) > 1 and rows:
            collected.extend(f"[{source.kind}:{path.name}] {row}" for row in rows)
        else:
            collected.extend(rows)
        source.lines = len(rows)
    slice_.sources = sources
    slice_.lines = collected
    slice_.tail_lines = tail
    if offset is not None:
        slice_.next_offset = total_bytes
    if total_bytes == 0:
        slice_.notes.append("log files exist but are empty: the job produced no output yet")
    if record.status in {"queued", "running"}:
        slice_.notes.append(
            "the job is still active: read again with the same offset to follow it; "
            "there is no push stream"
        )
    return slice_


__all__ = ["MAX_LOG_BYTES", "MAX_TAIL_LINES", "LogSlice", "LogSource", "read_logs"]
