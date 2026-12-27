"""Checkpoint adapters: thread identity, durable ledgers, LangGraph savers.

Two layers, deliberately separated:

* **Ledger** (this module's ``LedgerCheckpointStore`` / ``MemoryCheckpointStore``)
  records harness execution state — status, usage, adapter state — and is what
  makes resume work for *any* adapter, including the offline fakes. It is
  checksummed, path-confined and never holds scientific records.
* **LangGraph saver** (``LangGraphCheckpointer``) is the SDK's own checkpoint
  store used by the Deep Agents adapter. It is durable SQLite when
  ``langgraph-checkpoint-sqlite`` is installed, in-memory otherwise.

Thread ids encode the EGIR identity, so a checkpoint can always be traced back
to its session/iteration/task and vice versa.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from enzyme_x.agent_harness.config import HarnessConfig
from enzyme_x.agent_harness.exceptions import CheckpointError, HarnessDependencyMissing
from enzyme_x.agent_harness.schemas import CheckpointIdentity, StrictModel
from enzyme_x.core.security import confined_path

THREAD_PREFIX = "egir"


class CheckpointRecord(StrictModel):
    thread_id: str
    checkpoint_id: str
    sequence: int
    state: dict[str, Any]
    metadata: dict[str, Any]
    checksum: str
    created_at: datetime


def encode_thread_id(identity: CheckpointIdentity) -> str:
    return identity.thread_id()


def decode_thread_id(thread_id: str) -> CheckpointIdentity:
    """Parse ``egir:<session>:<iteration|->:<task>`` back into EGIR identity."""
    parts = thread_id.split(":")
    if len(parts) != 4 or parts[0] != THREAD_PREFIX:
        raise CheckpointError(
            f"thread id {thread_id!r} does not match 'egir:<session>:<iteration|->:<task>'"
        )
    session_id, iteration, task_id = parts[1], parts[2], parts[3]
    if not session_id or not task_id:
        raise CheckpointError(f"thread id {thread_id!r} is missing session or task id")
    return CheckpointIdentity(
        session_id=session_id,
        task_id=task_id,
        iteration_id=None if iteration == "-" else iteration,
    )


def _checksum(
    *,
    thread_id: str,
    checkpoint_id: str,
    sequence: int,
    state: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    """Checksum over the *content* of a checkpoint (timestamps excluded)."""
    encoded = json.dumps(
        {
            "thread_id": thread_id,
            "checkpoint_id": checkpoint_id,
            "sequence": sequence,
            "state": state,
            "metadata": metadata,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _bounded_state(state: dict[str, Any], max_bytes: int) -> tuple[dict[str, Any], bool]:
    encoded = json.dumps(state, default=str, sort_keys=True)
    if len(encoded.encode("utf-8")) <= max_bytes:
        return state, False
    return (
        {"truncated": True, "original_bytes": len(encoded.encode("utf-8"))},
        True,
    )


@runtime_checkable
class CheckpointStore(Protocol):
    """Ledger interface used by the runtime."""

    backend: str

    def save(
        self,
        thread_id: str,
        state: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointRecord: ...

    def latest(self, thread_id: str) -> CheckpointRecord | None: ...

    def versions(self, thread_id: str) -> list[CheckpointRecord]: ...

    def close(self) -> None: ...


class MemoryCheckpointStore:
    """In-process ledger. Lost on restart by design (backend ``memory``)."""

    backend = "memory"

    def __init__(self, *, max_versions: int = 50, max_state_bytes: int = 200_000) -> None:
        self.max_versions = max(1, max_versions)
        self.max_state_bytes = max_state_bytes
        self._records: dict[str, list[CheckpointRecord]] = {}
        self._lock = threading.Lock()

    def save(
        self,
        thread_id: str,
        state: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointRecord:
        with self._lock:
            records = self._records.setdefault(thread_id, [])
            sequence = (records[-1].sequence + 1) if records else 1
            bounded, _truncated = _bounded_state(state, self.max_state_bytes)
            record = CheckpointRecord(
                thread_id=thread_id,
                checkpoint_id=f"mem-{sequence:06d}",
                sequence=sequence,
                state=bounded,
                metadata=dict(metadata or {}),
                checksum=_checksum(
                    thread_id=thread_id,
                    checkpoint_id=f"mem-{sequence:06d}",
                    sequence=sequence,
                    state=bounded,
                    metadata=dict(metadata or {}),
                ),
                created_at=datetime.now(UTC),
            )
            records.append(record)
            if len(records) > self.max_versions:
                del records[: len(records) - self.max_versions]
            return record

    def versions(self, thread_id: str) -> list[CheckpointRecord]:
        with self._lock:
            return list(self._records.get(thread_id, []))

    def latest(self, thread_id: str) -> CheckpointRecord | None:
        versions = self.versions(thread_id)
        return versions[-1] if versions else None

    def close(self) -> None:
        return None


class LedgerCheckpointStore:
    """Durable JSON ledger: one directory per thread, checksummed records.

    Layout: ``<root>/<sha256(thread_id)[:16]>/000001.json``. The thread id is
    stored *inside* each record, so a renamed directory cannot forge identity.
    """

    backend = "filesystem"

    def __init__(
        self,
        root: Path,
        *,
        max_versions: int = 50,
        max_state_bytes: int = 200_000,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_versions = max(1, max_versions)
        self.max_state_bytes = max_state_bytes
        self._lock = threading.Lock()

    # -- helpers ------------------------------------------------------------
    def _dir_for(self, thread_id: str) -> Path:
        digest = hashlib.sha256(thread_id.encode("utf-8")).hexdigest()[:16]
        path = confined_path(self.root, digest)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _read(self, path: Path) -> CheckpointRecord:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointError(f"unreadable checkpoint {path.name}: {exc}") from exc
        record = CheckpointRecord.model_validate(payload)
        expected = _checksum(
            thread_id=record.thread_id,
            checkpoint_id=record.checkpoint_id,
            sequence=record.sequence,
            state=record.state,
            metadata=record.metadata,
        )
        if record.checksum != expected:
            raise CheckpointError(
                f"checkpoint {record.checkpoint_id} for thread {record.thread_id} "
                "failed its integrity check"
            )
        return record

    # -- protocol -----------------------------------------------------------
    def save(
        self,
        thread_id: str,
        state: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointRecord:
        with self._lock:
            directory = self._dir_for(thread_id)
            existing = sorted(directory.glob("*.json"))
            sequence = len(existing) + 1
            bounded, truncated = _bounded_state(state, self.max_state_bytes)
            meta: dict[str, Any] = dict(metadata or {})
            body = {
                "thread_id": thread_id,
                "checkpoint_id": f"fs-{sequence:06d}",
                "sequence": sequence,
                "state": bounded,
                "metadata": meta,
                "created_at": datetime.now(UTC).isoformat(),
            }
            payload = {
                **body,
                "checksum": _checksum(
                    thread_id=thread_id,
                    checkpoint_id=str(body["checkpoint_id"]),
                    sequence=sequence,
                    state=bounded,
                    metadata=meta,
                ),
            }
            path = directory / f"{sequence:06d}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            tmp.replace(path)
            if len(existing) + 1 > self.max_versions:
                for stale in existing[: len(existing) + 1 - self.max_versions]:
                    stale.unlink(missing_ok=True)
            record = CheckpointRecord.model_validate(payload)
            if truncated:
                record.metadata.setdefault("state_truncated", True)
            return record

    def versions(self, thread_id: str) -> list[CheckpointRecord]:
        directory = self._dir_for(thread_id)
        records = [self._read(path) for path in sorted(directory.glob("*.json"))]
        for record in records:
            if record.thread_id != thread_id:
                raise CheckpointError(
                    f"checkpoint directory holds thread {record.thread_id!r}, "
                    f"expected {thread_id!r}"
                )
        return records

    def latest(self, thread_id: str) -> CheckpointRecord | None:
        versions = self.versions(thread_id)
        return versions[-1] if versions else None

    def close(self) -> None:
        return None


class LangGraphCheckpointer:
    """Adapter over LangGraph's checkpoint savers (durable SQLite by default).

    Construction is lazy: without the optional extras this raises
    :class:`HarnessDependencyMissing` only when a saver is actually requested.
    """

    def __init__(self, path: Path, *, backend: str = "auto") -> None:
        self.path = Path(path)
        self.requested_backend = backend
        self._saver: Any | None = None
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    @property
    def backend(self) -> str:
        if self._saver is None:
            return "uninitialised"
        return "sqlite" if self._conn is not None else "memory"

    def saver(self) -> Any:
        with self._lock:
            if self._saver is not None:
                return self._saver
            if self.requested_backend == "memory":
                self._saver = self._memory_saver()
                return self._saver
            try:
                from langgraph.checkpoint.sqlite import SqliteSaver
            except ModuleNotFoundError:
                self._saver = self._memory_saver()
                return self._saver
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._saver = SqliteSaver(self._conn)
            return self._saver

    def _memory_saver(self) -> Any:
        try:
            from langgraph.checkpoint.memory import InMemorySaver
        except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
            raise HarnessDependencyMissing(
                "langgraph", detail="install the 'agents' extra for durable checkpoints"
            ) from exc
        return InMemorySaver()

    def checkpoint_ids(self, thread_id: str) -> Iterator[tuple[str, str]]:
        """Yield ``(checkpoint_id, thread_id)`` pairs known to the saver."""
        saver = self.saver()
        config = {"configurable": {"thread_id": thread_id}}
        try:
            for item in saver.list(config):
                checkpoint = getattr(item, "checkpoint", {}) or {}
                identifier = getattr(item, "config", {}).get("configurable", {}).get(
                    "checkpoint_id"
                ) or checkpoint.get("id")
                if identifier:
                    yield (str(identifier), thread_id)
        except Exception as exc:  # pragma: no cover - saver-specific
            raise CheckpointError(f"cannot list checkpoints: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._saver = None

    def describe(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "requested_backend": self.requested_backend,
            "backend": self.backend if self._saver is not None else "lazy",
        }


def resolve_checkpoint_store(
    config: HarnessConfig, *, default_dir: Path
) -> tuple[CheckpointStore, LangGraphCheckpointer]:
    """Build the ledger + LangGraph saver for this deployment."""
    base = Path(config.checkpoint_dir) if config.checkpoint_dir else default_dir
    ledger_dir = base / "ledger"
    langgraph_path = base / "langgraph.sqlite"
    memory_only = config.checkpoint_backend == "memory"
    store: CheckpointStore
    if memory_only:
        store = MemoryCheckpointStore()
    else:
        store = LedgerCheckpointStore(ledger_dir)
    saver = LangGraphCheckpointer(langgraph_path, backend="memory" if memory_only else "auto")
    return store, saver


__all__ = [
    "CheckpointRecord",
    "CheckpointStore",
    "LangGraphCheckpointer",
    "LedgerCheckpointStore",
    "MemoryCheckpointStore",
    "decode_thread_id",
    "encode_thread_id",
    "resolve_checkpoint_store",
]
