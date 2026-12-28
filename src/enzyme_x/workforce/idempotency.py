"""Idempotency keys for delegation, ingestion and job submission.

A resumed run must not repeat a scientific write. Every side-effecting workforce action
takes a key derived from *what the action is* (kind, role, task, normalised inputs and the
schema version), not from when it ran. The ledger then answers one of three things:

``new``      the key is unused → the caller may proceed and must call :meth:`complete`;
``in_flight`` another pass claimed it → the caller waits or resumes, it does not duplicate;
``completed`` the work is done → the caller reuses the recorded result reference.

A same-key/different-payload claim is a hard conflict: silently treating it as a repeat
would let a changed request inherit an old result.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.workforce.semantics import StrictModel, WorkforceError
from enzyme_x.workforce.storage import JsonDirectory, JsonDocument


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


def stable_digest(payload: Any) -> str:
    body = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def make_key(
    kind: str,
    *,
    role: str = "",
    task_id: str = "",
    inputs: dict[str, Any] | None = None,
    version: str = "",
) -> str:
    """Deterministic key for one unit of side-effecting work."""

    digest = stable_digest(
        {
            "kind": kind,
            "role": role,
            "task": task_id,
            "inputs": inputs or {},
            "version": version,
        }
    )
    return f"idem-{digest[:32]}"


class LedgerEntry(StrictModel):
    key: str
    kind: str
    state: str = Field(default="claimed", pattern="^(claimed|completed|released)$")
    payload_checksum: str = ""
    run_id: str | None = None
    task_id: str | None = None
    result_ref: str | None = None
    attempts: int = 0
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)


class ClaimResult(StrictModel):
    key: str
    status: str = Field(description="new | in_flight | completed")
    entry: LedgerEntry

    @property
    def duplicate(self) -> bool:
        return self.status != "new"


class IdempotencyLedger:
    """File-backed ledger of claimed and completed units of work."""

    def __init__(self, root: Path | None = None, *, max_entries: int = 20_000) -> None:
        self._doc: JsonDocument | None = None
        if root is not None:
            self._doc = JsonDirectory(Path(root)).document("idempotency-ledger", default={})
        self._entries: dict[str, LedgerEntry] = {}
        self._max_entries = max_entries
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        raw: dict[str, Any] = {}
        if self._doc is not None:
            raw = self._doc.read() or {}
        self._entries = {key: LedgerEntry.model_validate(item) for key, item in raw.items()}
        self._loaded = True

    def _save(self) -> None:
        if len(self._entries) > self._max_entries:
            ordered = sorted(self._entries.values(), key=lambda item: item.updated_at)
            for entry in ordered[: len(self._entries) - self._max_entries]:
                if entry.state == "completed":
                    self._entries.pop(entry.key, None)
        if self._doc is not None:
            self._doc.write(
                {key: entry.model_dump(mode="json") for key, entry in self._entries.items()}
            )

    def claim(
        self,
        key: str,
        *,
        kind: str,
        payload: Any | None = None,
        run_id: str | None = None,
        task_id: str | None = None,
    ) -> ClaimResult:
        self._load()
        checksum = stable_digest(payload) if payload is not None else ""
        entry = self._entries.get(key)
        if entry is None:
            entry = LedgerEntry(
                key=key,
                kind=kind,
                state="claimed",
                payload_checksum=checksum,
                run_id=run_id,
                task_id=task_id,
                attempts=1,
            )
            self._entries[key] = entry
            self._save()
            return ClaimResult(key=key, status="new", entry=entry)
        if checksum and entry.payload_checksum and checksum != entry.payload_checksum:
            raise WorkforceError(
                f"idempotency key {key} was claimed with a different payload; refusing to "
                "reuse an unrelated result"
            )
        if entry.state == "completed":
            return ClaimResult(key=key, status="completed", entry=entry)
        if entry.state == "released":
            entry.state = "claimed"
            entry.attempts += 1
            entry.updated_at = _now()
            self._save()
            return ClaimResult(key=key, status="new", entry=entry)
        return ClaimResult(key=key, status="in_flight", entry=entry)

    def complete(self, key: str, *, result_ref: str) -> LedgerEntry:
        self._load()
        entry = self._entries.get(key)
        if entry is None:
            raise WorkforceError(f"cannot complete unknown idempotency key {key!r}")
        entry.state = "completed"
        entry.result_ref = result_ref
        entry.updated_at = _now()
        self._save()
        return entry

    def release(self, key: str) -> LedgerEntry:
        """Release a claim after a failure so a later attempt may retry it."""

        self._load()
        entry = self._entries.get(key)
        if entry is None:
            raise WorkforceError(f"cannot release unknown idempotency key {key!r}")
        if entry.state != "completed":
            entry.state = "released"
            entry.updated_at = _now()
            self._save()
        return entry

    def reopen(self, key: str) -> LedgerEntry:
        """Re-open a completed key because an approval changed the task's inputs.

        Used when a human approves something a worker previously refused: the task must run
        again with the new input, and the old result must not be reused.
        """

        self._load()
        entry = self._entries.get(key)
        if entry is None:
            raise WorkforceError(f"cannot reopen unknown idempotency key {key!r}")
        entry.state = "released"
        entry.updated_at = _now()
        self._save()
        return entry

    def get(self, key: str) -> LedgerEntry | None:
        self._load()
        return self._entries.get(key)

    def completed_for_run(self, run_id: str) -> list[LedgerEntry]:
        self._load()
        return [
            entry
            for entry in self._entries.values()
            if entry.run_id == run_id and entry.state == "completed"
        ]

    def stats(self) -> dict[str, int]:
        self._load()
        counts: dict[str, int] = {}
        for entry in self._entries.values():
            counts[entry.state] = counts.get(entry.state, 0) + 1
        return counts


__all__ = [
    "ClaimResult",
    "IdempotencyLedger",
    "LedgerEntry",
    "make_key",
    "stable_digest",
]
