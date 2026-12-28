"""Append-only policy decision log.

Every decision — allowed, denied or awaiting approval — is written once, in order, with a
hash that covers the previous entry. Rewriting history therefore breaks :meth:`verify`:

* records are never updated or deleted through this module;
* free text is redacted before it is stored;
* payloads are reduced to a digest, so the log never becomes a copy of private data.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol

from enzyme_x.core.security import redact_secrets
from enzyme_x.policy.contracts import (
    PolicyRecord,
    PolicyVerdict,
    Principal,
    utcnow_iso,
)
from enzyme_x.policy.semantics import Capability, Sensitivity

# Key shapes that are not ``key=value`` assignments. Kept here (not imported from a
# higher layer) so the policy package has no dependency on the runtime it guards.
_KEY_SHAPES = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),
)


def redact(text: str) -> str:
    """Redact assignments and bare credential shapes from anything we store."""

    if not text:
        return ""
    redacted = redact_secrets(text)
    for pattern in _KEY_SHAPES:
        redacted = pattern.sub("***", redacted)
    return redacted


def digest(payload: Any) -> str:
    """A stable digest of a payload: stored instead of the payload itself."""

    try:
        text = json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        text = repr(payload)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PolicyAuditSink(Protocol):
    """Anything that can persist policy decisions."""

    def record(self, record: PolicyRecord) -> None: ...

    def records(self) -> Iterable[PolicyRecord]: ...

    def verify(self) -> dict[str, Any]: ...


class MemoryPolicyAuditSink:
    """In-process sink for tests and short-lived CLI commands."""

    def __init__(self) -> None:
        self._records: list[PolicyRecord] = []
        self._lock = threading.Lock()

    def record(self, record: PolicyRecord) -> None:
        with self._lock:
            prev = self._records[-1].hash if self._records else ""
            entry = record.with_hash() if not record.hash else record
            if entry.prev_hash != prev:
                entry = PolicyRecord(**{**entry.__dict__, "prev_hash": prev}).with_hash()
            self._records.append(entry)

    def records(self) -> Iterable[PolicyRecord]:
        return tuple(self._records)

    def verify(self) -> dict[str, Any]:
        previous = ""
        for index, record in enumerate(self._records):
            if record.prev_hash != previous or not record.verify():
                return {"ok": False, "broken_at": index, "count": len(self._records)}
            previous = record.hash
        return {"ok": True, "count": len(self._records)}


class JsonlPolicyAuditSink:
    """Append-only JSONL file, one record per line, hash-chained to its predecessor."""

    def __init__(self, path: Path | str, *, fsync: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fsync = fsync

    # -- writes -----------------------------------------------------------
    def record(self, record: PolicyRecord) -> None:
        with self._lock:
            previous = self._last_hash()
            entry = PolicyRecord(**{**record.__dict__, "prev_hash": previous})
            entry = entry.with_hash()
            line = json.dumps(entry.to_dict(), sort_keys=True, default=str) + "\n"
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                if self._fsync:
                    handle.flush()
                    os.fsync(handle.fileno())

    def _last_hash(self) -> str:
        last = ""
        if not self.path.exists():
            return last
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = line
        if not last:
            return ""
        try:
            return str(json.loads(last).get("hash") or "")
        except json.JSONDecodeError:  # pragma: no cover - a corrupt tail is reported by verify
            return ""

    # -- reads ------------------------------------------------------------
    def records(self) -> Iterable[PolicyRecord]:
        if not self.path.exists():
            return ()
        entries: list[PolicyRecord] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                payload["requirements"] = tuple(payload.get("requirements") or ())
                entries.append(PolicyRecord(**payload))
        return tuple(entries)

    def verify(self) -> dict[str, Any]:
        previous = ""
        count = 0
        for index, record in enumerate(self.records()):
            count += 1
            if record.prev_hash != previous:
                return {"ok": False, "broken_at": index, "reason": "prev_hash", "count": count}
            if not record.verify():
                return {"ok": False, "broken_at": index, "reason": "hash", "count": count}
            previous = record.hash
        return {"ok": True, "count": count}


class NullPolicyAuditSink:
    """Explicit no-op. Only for unit tests that assert on verdicts alone."""

    def record(self, record: PolicyRecord) -> None:  # noqa: ARG002 - interface
        return None

    def records(self) -> Iterable[PolicyRecord]:
        return ()

    def verify(self) -> dict[str, Any]:
        return {"ok": True, "count": 0}


def iter_decisions(
    records: Iterable[PolicyRecord], *, limit: int = 100, decision: str | None = None
) -> Iterator[dict[str, Any]]:
    """Newest-first view for the CLI/API, without leaking anything unredacted."""

    items = [record.to_dict() for record in records]
    if decision:
        items = [item for item in items if item.get("decision") == decision]
    return iter(list(reversed(items))[: max(0, int(limit))])


def build_record(
    *,
    principal: Principal,
    action: str,
    verdict: PolicyVerdict,
    tool: str = "",
    tool_version: str = "",
    capability: Capability = Capability.READ,
    sensitivity: Sensitivity = Sensitivity.INTERNAL,
    destination: str = "",
    session_id: str | None = None,
    task_id: str | None = None,
    approval_id: str | None = None,
    execution_id: str | None = None,
    arguments: Any = None,
    project: str = "",
    decision_id: str | None = None,
) -> PolicyRecord:
    """Assemble the audit record for one decision (redacted, digest-only)."""

    if decision_id is None:
        seed = f"{utcnow_iso()}{action}".encode()
        decision_id = f"pd-{hashlib.sha256(seed).hexdigest()[:16]}"
    return PolicyRecord(
        decision_id=decision_id,
        timestamp=utcnow_iso(),
        principal_id=redact(principal.principal_id)[:120],
        principal_kind=principal.kind.value,
        role=redact(principal.role)[:80],
        action=redact(action)[:120],
        tool=redact(tool)[:160],
        tool_version=redact(tool_version)[:40],
        capability=capability.value,
        sensitivity=sensitivity.name.lower(),
        destination=redact(destination)[:300],
        project=redact(project or principal.project or "")[:120],
        session_id=redact(principal.session_id or session_id or "")[:120],
        task_id=redact(principal.task_id or task_id or "")[:120],
        decision=verdict.decision.value,
        reason=verdict.reason.value,
        explanation=redact(verdict.explanation)[:600],
        requirements=tuple(redact(item)[:200] for item in verdict.requirements),
        approval_id=approval_id,
        execution_id=execution_id,
        arguments_digest=digest(arguments) if arguments is not None else None,
    )


__all__ = [
    "JsonlPolicyAuditSink",
    "MemoryPolicyAuditSink",
    "NullPolicyAuditSink",
    "PolicyAuditSink",
    "build_record",
    "digest",
    "iter_decisions",
    "redact",
]
