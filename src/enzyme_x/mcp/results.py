"""Normalised tool results: content, artifacts, sources, warnings, provenance.

Services return plain dictionaries. That dictionary is not what an agent sees:
before anything leaves the process it is split into the parts an MCP client can
reason about — typed content blocks, artifact references, source identifiers,
warnings, truncation metadata and a provenance record — and every part is
bounded.

The same :class:`NormalizedToolResult` is returned by the native Python wrapper
and by the MCP tool handler, which is what makes "one implementation, two
exposures" checkable rather than aspirational.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from enzyme_x.harness.serialization import canonical_json, sha256_hex, to_jsonable

DEFAULT_MAX_OUTPUT_BYTES = 128_000
DEFAULT_MAX_ITEMS = 100
DEFAULT_MAX_WARNINGS = 20

_ARTIFACT_KEYS = ("artifact", "artifacts")
_SOURCE_KEYS = ("source_ids", "sources", "source_id")
_WARNING_KEYS = ("warnings", "warning")
_LIST_KEYS = ("items", "records", "results", "rows", "publications", "proteins")


class ResultStatus(str, Enum):
    """Outcome of one tool/resource call."""

    OK = "ok"
    ERROR = "error"
    INVALID = "invalid"
    DENIED = "denied"
    APPROVAL_REQUIRED = "approval_required"
    RATE_LIMITED = "rate_limited"
    CONCURRENCY_LIMITED = "concurrency_limited"
    CIRCUIT_OPEN = "circuit_open"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ArtifactReference:
    """A pointer to a file or object, never the bytes themselves."""

    uri: str
    media_type: str = "application/octet-stream"
    checksum: str | None = None
    size_bytes: int | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "media_type": self.media_type,
            "checksum": self.checksum,
            "size_bytes": self.size_bytes,
            "description": self.description,
        }


@dataclass(frozen=True)
class TruncationInfo:
    """What was cut, and why — always reported, never silent."""

    truncated: bool = False
    reason: str = ""
    original_bytes: int = 0
    returned_bytes: int = 0
    dropped_items: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "truncated": self.truncated,
            "reason": self.reason,
            "original_bytes": self.original_bytes,
            "returned_bytes": self.returned_bytes,
            "dropped_items": self.dropped_items,
        }

    @classmethod
    def from_value(cls, value: Any) -> TruncationInfo:
        if isinstance(value, TruncationInfo):
            return value
        if isinstance(value, dict):
            return cls(
                truncated=bool(value.get("truncated")),
                reason=str(value.get("reason") or ""),
                original_bytes=int(value.get("original_bytes") or 0),
                returned_bytes=int(value.get("returned_bytes") or 0),
                dropped_items=int(value.get("dropped_items") or 0),
            )
        return cls()


@dataclass(frozen=True)
class ProvenanceRecord:
    """Who called what, through which surface, with what result."""

    tool: str
    tool_version: str
    server: str
    service: str
    permission: str
    data_classification: str
    execution_id: str
    actor: str
    role: str
    transport: str
    started_at: str
    duration_ms: int
    input_checksum: str
    output_checksum: str | None = None
    trust: str = "first_party"
    approval_required: bool = False
    requirements: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "tool_version": self.tool_version,
            "server": self.server,
            "service": self.service,
            "permission": self.permission,
            "data_classification": self.data_classification,
            "execution_id": self.execution_id,
            "actor": self.actor,
            "role": self.role,
            "transport": self.transport,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "input_checksum": self.input_checksum,
            "output_checksum": self.output_checksum,
            "trust": self.trust,
            "approval_required": self.approval_required,
            "requirements": list(self.requirements),
        }


@dataclass(frozen=True)
class NormalizedToolResult:
    """The one result shape every exposure returns."""

    tool: str
    status: ResultStatus
    content: dict[str, Any] = field(default_factory=dict)
    artifacts: tuple[ArtifactReference, ...] = ()
    source_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    truncation: TruncationInfo = field(default_factory=TruncationInfo)
    provenance: ProvenanceRecord | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is ResultStatus.OK

    def to_payload(self) -> dict[str, Any]:
        """Full JSON-safe envelope (what a native caller or audit sees)."""
        return {
            "tool": self.tool,
            "status": self.status.value,
            "content": self.content,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "source_ids": list(self.source_ids),
            "warnings": list(self.warnings),
            "truncation": self.truncation.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
            "error": self.error,
        }

    def stable_view(self) -> dict[str, Any]:
        """Deterministic projection used to compare native and MCP results."""
        provenance = self.provenance
        return {
            "tool": self.tool,
            "status": self.status.value,
            "content": self.content,
            "artifacts": sorted(
                (artifact.to_dict() for artifact in self.artifacts),
                key=lambda item: item["uri"],
            ),
            "source_ids": list(self.source_ids),
            "warnings": list(self.warnings),
            "truncation": self.truncation.to_dict(),
            "error": self.error,
            "provenance": {
                "service": provenance.service if provenance else None,
                "tool_version": provenance.tool_version if provenance else None,
                "permission": provenance.permission if provenance else None,
                "trust": provenance.trust if provenance else None,
            },
            "output_checksum": provenance.output_checksum if provenance else None,
        }


def _as_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [json.dumps(to_jsonable(value), sort_keys=True)]
    return [str(item) for item in to_jsonable(value)]


def _collect_artifacts(value: Any) -> list[ArtifactReference]:
    artifacts: list[ArtifactReference] = []
    for item in _as_artifact_dicts(value):
        uri = str(item.get("uri") or item.get("path") or "").strip()
        if not uri:
            continue
        artifacts.append(
            ArtifactReference(
                uri=uri,
                media_type=str(item.get("media_type") or "application/octet-stream"),
                checksum=item.get("checksum"),
                size_bytes=item.get("size_bytes"),
                description=str(item.get("description") or ""),
            )
        )
    return artifacts


def _as_artifact_dicts(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, dict)]
    return []


def normalize_service_output(
    payload: Any,
    *,
    max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_items: int = DEFAULT_MAX_ITEMS,
    max_warnings: int = DEFAULT_MAX_WARNINGS,
) -> tuple[
    dict[str, Any],
    tuple[ArtifactReference, ...],
    tuple[str, ...],
    tuple[str, ...],
    TruncationInfo,
]:
    """Split a service payload into content/artifacts/sources/warnings/truncation."""
    data = to_jsonable(payload)
    if not isinstance(data, dict):
        data = {"value": data}
    data = dict(data)

    artifacts: list[ArtifactReference] = []
    for key in _ARTIFACT_KEYS:
        if key in data:
            artifacts.extend(_collect_artifacts(data.pop(key)))

    source_ids: list[str] = []
    for key in _SOURCE_KEYS:
        if key in data:
            value = data.pop(key)
            if isinstance(value, (list, tuple)):
                source_ids.extend(str(item) for item in value if item is not None)
            elif value is not None:
                source_ids.append(str(value))

    warnings: list[str] = []
    for key in _WARNING_KEYS:
        if key in data:
            warnings.extend(_as_text_list(data.pop(key)))

    dropped_items = 0
    for key in _LIST_KEYS:
        value = data.get(key)
        if isinstance(value, list) and len(value) > max_items:
            dropped_items += len(value) - max_items
            data[key] = value[:max_items]
    if len(warnings) > max_warnings:
        warnings = warnings[:max_warnings] + [f"<{len(warnings) - max_warnings} more warnings>"]

    encoded = canonical_json(data)
    original_bytes = len(encoded.encode("utf-8"))
    truncation = TruncationInfo(
        truncated=False,
        original_bytes=original_bytes,
        returned_bytes=original_bytes,
        dropped_items=dropped_items,
    )
    if dropped_items:
        truncation = TruncationInfo(
            truncated=True,
            reason="item_limit",
            original_bytes=original_bytes,
            returned_bytes=original_bytes,
            dropped_items=dropped_items,
        )
    if original_bytes > max_bytes:
        preview = encoded[:max_bytes]
        data = {
            "truncated_preview": preview,
            "note": "output exceeded the configured cap; preview only",
        }
        returned = len(canonical_json(data).encode("utf-8"))
        truncation = TruncationInfo(
            truncated=True,
            reason="output_cap",
            original_bytes=original_bytes,
            returned_bytes=returned,
            dropped_items=dropped_items,
        )
    return data, tuple(artifacts), tuple(source_ids), tuple(warnings), truncation


__all__ = [
    "DEFAULT_MAX_ITEMS",
    "DEFAULT_MAX_OUTPUT_BYTES",
    "ArtifactReference",
    "NormalizedToolResult",
    "ProvenanceRecord",
    "ResultStatus",
    "TruncationInfo",
    "normalize_service_output",
    "sha256_hex",
]
