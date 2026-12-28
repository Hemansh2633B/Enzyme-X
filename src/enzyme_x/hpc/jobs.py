"""Job store: persisted scheduler job records (Sprint 4A).

Job records are small JSON files (one per job) written atomically, so the
CLI, API and dashboard share one honest view of what was submitted and
what happened — including failures, which are never deleted. The store is
deliberately boring: no database locks, no shared SQLite writes from
workers. Distributed workers produce artifacts; schedulers/coordinators
own job records.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class JobRecord:
    job_id: str
    scheduler: str
    task_id: str
    task_type: str
    status: str  # queued | running | completed | failed | cancelled | unknown
    created_at: str = field(default_factory=_utcnow)
    started_at: str | None = None
    ended_at: str | None = None
    task_summary: dict[str, Any] = field(default_factory=dict)
    scheduler_job_id: str | None = None
    array_index: int | None = None
    workflow_id: str | None = None
    work_dir: str | None = None
    manifest_path: str | None = None
    runtime_seconds: float | None = None
    attempts: int | None = None
    error: str | None = None
    log_path: str | None = None
    cancel_requested: bool = False
    # Agent-operations metadata (Milestone 8). Optional with defaults so job
    # records written by earlier milestones still load unchanged.
    workload_key: str | None = None
    approval: dict[str, Any] | None = None
    resource_request: dict[str, Any] | None = None
    resource_usage: dict[str, Any] | None = None
    software_versions: dict[str, str] | None = None
    checkpoint_supported: bool = False
    resumed_from: str | None = None
    timeout_seconds: float | None = None
    session_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> JobRecord:
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in payload.items() if k in known})


def apply_metadata(record: JobRecord, metadata: Mapping[str, Any] | None) -> JobRecord:
    """Attach agent-operations metadata to a record before it is stored.

    Only known record fields are set, and the special key ``task_summary`` is merged into
    the summary rather than replacing it. Unknown keys are ignored so a caller cannot
    invent columns in the job store.
    """
    for key, value in (metadata or {}).items():
        if key == "task_summary" and isinstance(value, Mapping):
            record.task_summary.update(dict(value))
        elif key in JobRecord.__dataclass_fields__ and key not in {"job_id", "created_at"}:
            setattr(record, key, value)
    return record


def new_job_id(prefix: str = "job") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


class JobStore:
    """Directory of ``<job_id>.json`` records with atomic updates."""

    def __init__(self, store_dir: str | Path) -> None:
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id: str) -> Path:
        safe = job_id.replace("/", "_").replace("\\", "_")
        return self.dir / f"{safe}.json"

    def save(self, record: JobRecord) -> JobRecord:
        path = self._path(record.job_id)
        tmp = path.with_suffix(".tmp.json")
        tmp.write_text(
            json.dumps(record.to_dict(), indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        tmp.replace(path)
        return record

    def load(self, job_id: str) -> JobRecord | None:
        path = self._path(job_id)
        if not path.is_file():
            return None
        try:
            return JobRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return None

    def list(self, *, limit: int = 100) -> list[JobRecord]:
        records: list[JobRecord] = []
        for path in sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                records.append(JobRecord.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError):
                continue
            if len(records) >= limit:
                break
        return records

    def count_by_status(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.list(limit=10000):
            counts[record.status] = counts.get(record.status, 0) + 1
        return counts
