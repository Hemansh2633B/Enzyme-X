"""Audit trail for MCP calls.

Every call — allowed, denied, invalid, timed out — produces one record with the
tool name and version, a redacted argument summary, the permission decision and
its reason, the execution id, the status, the timing and the output checksum.
Records never contain secrets: arguments pass through
:func:`enzyme_x.mcp.security.safe_arguments` and free text is redacted.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from enzyme_x.mcp.security import redact_text


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class AuditRecord:
    """One audited MCP interaction."""

    execution_id: str
    tool: str
    tool_version: str
    server: str
    transport: str
    actor: str
    role: str
    permission: str
    decision: str
    decision_reason: str
    status: str
    duration_ms: int
    arguments_summary: str = ""
    output_checksum: str | None = None
    error_class: str | None = None
    trust: str = "first_party"
    requirements: tuple[str, ...] = ()
    timestamp: str = field(default_factory=_utcnow_iso)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["requirements"] = list(self.requirements)
        payload["decision_reason"] = redact_text(str(payload["decision_reason"]))
        payload["arguments_summary"] = redact_text(str(payload["arguments_summary"]))
        if payload["error_class"]:
            payload["error_class"] = redact_text(str(payload["error_class"]))
        return payload


class AuditSink(Protocol):
    """Anything that can persist an :class:`AuditRecord`."""

    def record(self, record: AuditRecord) -> None: ...

    def records(self) -> Iterable[AuditRecord]: ...


class NullAuditSink:
    """Explicit no-op (tests, one-off scripts). Never the production default."""

    def record(self, record: AuditRecord) -> None:  # noqa: ARG002 - interface
        return None

    def records(self) -> Iterable[AuditRecord]:
        return ()


class MemoryAuditSink:
    """In-process audit buffer for tests and CLI inspection."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []
        self._lock = threading.Lock()

    def record(self, record: AuditRecord) -> None:
        with self._lock:
            self._records.append(record)

    def records(self) -> Iterable[AuditRecord]:
        with self._lock:
            return tuple(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


class JsonlAuditLog:
    """Append-only JSON Lines audit log (one record per line)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, record: AuditRecord) -> None:
        line = json.dumps(record.to_dict(), sort_keys=True, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def records(self, *, limit: int = 100) -> list[AuditRecord]:
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
        parsed: list[AuditRecord] = []
        for line in lines:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            parsed.append(_record_from_dict(payload))
        return parsed

    def tail(self, *, limit: int = 20) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self.records(limit=limit)]


def _record_from_dict(payload: Mapping[str, Any]) -> AuditRecord:
    known = {
        "execution_id",
        "tool",
        "tool_version",
        "server",
        "transport",
        "actor",
        "role",
        "permission",
        "decision",
        "decision_reason",
        "status",
        "duration_ms",
        "arguments_summary",
        "output_checksum",
        "error_class",
        "trust",
        "timestamp",
    }
    kwargs = {key: payload[key] for key in known if key in payload}
    kwargs["requirements"] = tuple(payload.get("requirements") or ())
    return AuditRecord(**kwargs)


__all__ = ["AuditRecord", "AuditSink", "JsonlAuditLog", "MemoryAuditSink", "NullAuditSink"]
