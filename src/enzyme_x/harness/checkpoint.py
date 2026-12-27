"""Run-level checkpoints for crash-safe, resumable harness execution.

Checkpoints hold *execution* state only (which steps completed, budget usage,
pending approval, engine bookkeeping). They never hold proteins, experiments,
claims or model state — EGIR/the database remain the scientific record.

Records are JSON files under ``<checkpoint_dir>/<run_id>/<sequence>.json``,
written atomically and path-confined, with a SHA-256 integrity field so a
corrupted or hand-edited checkpoint is rejected instead of silently resumed.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from enzyme_x.core.security import confined_path
from enzyme_x.harness.contracts import (
    BudgetUsage,
    CheckpointRecord,
    HarnessEngine,
    HarnessRunState,
)
from enzyme_x.harness.errors import HarnessCheckpointError
from enzyme_x.harness.serialization import canonical_json, sha256_hex

_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def checkpoint_checksum(record: CheckpointRecord) -> str:
    payload = record.model_dump(mode="json")
    payload.pop("payload_checksum", None)
    return sha256_hex(payload)


def _validate_run_id(run_id: str) -> str:
    if not _RUN_ID_PATTERN.match(run_id):
        raise HarnessCheckpointError(f"invalid run id for checkpoint path: {run_id!r}")
    return run_id


class FileCheckpointStore:
    """Filesystem checkpoint store rooted at ``root`` (default data dir)."""

    kind = "filesystem"

    def __init__(self, root: Path, *, max_records: int = 100) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_records = max(1, int(max_records))

    # -- internal ------------------------------------------------------------
    def _run_dir(self, run_id: str) -> Path:
        return confined_path(self.root, _validate_run_id(run_id))

    def _files(self, run_id: str) -> list[Path]:
        directory = self._run_dir(run_id)
        if not directory.exists():
            return []
        files = [p for p in directory.glob("*.json") if p.is_file()]
        return sorted(files, key=lambda p: int(p.stem) if p.stem.isdigit() else -1)

    # -- protocol ------------------------------------------------------------
    def save(self, record: CheckpointRecord) -> CheckpointRecord:
        stored = record.model_copy(update={"payload_checksum": checkpoint_checksum(record)})
        directory = self._run_dir(record.run_id)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{stored.sequence:06d}.json"
        data = json.dumps(stored.model_dump(mode="json"), indent=2, sort_keys=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=directory, prefix=".tmp-", suffix=".json", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, target)
        self._prune(record.run_id)
        return stored

    def latest(self, run_id: str) -> CheckpointRecord | None:
        files = self._files(run_id)
        if not files:
            return None
        return self._load(files[-1])

    def history(self, run_id: str) -> list[CheckpointRecord]:
        return [self._load(path) for path in self._files(run_id)]

    def clear(self, run_id: str) -> int:
        directory = self._run_dir(run_id)
        if not directory.exists():
            return 0
        removed = 0
        for path in self._files(run_id):
            path.unlink(missing_ok=True)
            removed += 1
        try:
            directory.rmdir()
        except OSError:
            pass
        return removed

    # -- helpers -------------------------------------------------------------
    def _load(self, path: Path) -> CheckpointRecord:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            record = CheckpointRecord.model_validate(payload)
        except (OSError, ValueError, TypeError) as exc:
            raise HarnessCheckpointError(
                f"checkpoint {path.name} could not be read: {exc}"
            ) from exc
        expected = checkpoint_checksum(record)
        if record.payload_checksum != expected:
            raise HarnessCheckpointError(
                f"checkpoint {path.name} failed its integrity check "
                f"(expected {expected[:12]}, found {record.payload_checksum[:12]})"
            )
        return record

    def _prune(self, run_id: str) -> None:
        files = self._files(run_id)
        for path in files[: max(0, len(files) - self.max_records)]:
            path.unlink(missing_ok=True)


class MemoryCheckpointStore:
    """In-memory checkpoint store for tests and ephemeral runs."""

    kind = "memory"

    def __init__(self) -> None:
        self._records: dict[str, list[CheckpointRecord]] = {}

    def save(self, record: CheckpointRecord) -> CheckpointRecord:
        stored = record.model_copy(update={"payload_checksum": checkpoint_checksum(record)})
        self._records.setdefault(record.run_id, []).append(stored)
        return stored

    def latest(self, run_id: str) -> CheckpointRecord | None:
        records = self._records.get(run_id) or []
        return records[-1] if records else None

    def history(self, run_id: str) -> list[CheckpointRecord]:
        return list(self._records.get(run_id) or [])

    def clear(self, run_id: str) -> int:
        return len(self._records.pop(run_id, []))


@runtime_checkable
class CheckpointStore(Protocol):
    kind: str

    def save(self, record: CheckpointRecord) -> CheckpointRecord: ...

    def latest(self, run_id: str) -> CheckpointRecord | None: ...

    def history(self, run_id: str) -> list[CheckpointRecord]: ...

    def clear(self, run_id: str) -> int: ...


def build_checkpoint(  # noqa: PLR0913 - explicit by design for auditability
    *,
    run_id: str,
    sequence: int,
    engine: HarnessEngine,
    state: HarnessRunState,
    step_index: int,
    completed_steps: list[str],
    budget_usage: BudgetUsage,
    pending_step: str | None = None,
    engine_state: dict | None = None,
) -> CheckpointRecord:
    record = CheckpointRecord(
        run_id=run_id,
        sequence=sequence,
        engine=engine,
        state=state,
        step_index=step_index,
        completed_steps=list(completed_steps),
        budget_usage=budget_usage,
        pending_step=pending_step,
        payload_checksum="",
        created_at=datetime.now(UTC),
        engine_state=dict(engine_state or {}),
    )
    return record.model_copy(update={"payload_checksum": checkpoint_checksum(record)})


__all__ = [
    "CheckpointStore",
    "FileCheckpointStore",
    "MemoryCheckpointStore",
    "build_checkpoint",
    "canonical_json",
]
