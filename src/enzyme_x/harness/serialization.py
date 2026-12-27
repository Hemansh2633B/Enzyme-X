"""Serialisation, checksums and redaction helpers for the execution harness.

The harness records provenance for every tool call, so it needs one canonical
way to (a) turn arbitrary service output into JSON-safe data, (b) hash what was
asked for and what came back, and (c) make sure no secret value ever reaches a
database row, log line or artifact.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from enzyme_x.core.security import redact_secrets

_SECRET_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "private_key",
)


def _is_secret_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in _SECRET_KEY_PARTS)


def to_jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Recursively convert a value into JSON-serialisable primitives.

    Handles Pydantic models, enums, datetimes, paths, mappings, sequences and
    SQLAlchemy rows (via their mapped columns) without importing SQLAlchemy
    here. Unknown objects fall back to their string form, never to ``repr`` of
    an arbitrary object with hidden state.
    """
    if _depth > 12:  # guard against pathological/cyclic structures
        return "<max-depth>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return to_jsonable(value.value, _depth=_depth + 1)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if hasattr(value, "model_dump"):
        try:
            return to_jsonable(value.model_dump(mode="json"), _depth=_depth + 1)
        except Exception:  # noqa: BLE001 - fall through to generic handling
            pass
    if isinstance(value, dict):
        return {str(key): to_jsonable(item, _depth=_depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(item, _depth=_depth + 1) for item in value]
    columns = getattr(type(value), "__table__", None)
    if columns is not None and hasattr(columns, "columns"):
        try:
            return {
                str(column.name): to_jsonable(getattr(value, column.key, None), _depth=_depth + 1)
                for column in columns.columns
            }
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def sanitize_payload(value: Any) -> Any:
    """Redact secret-looking keys/values from a JSON-safe payload."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if _is_secret_key(str(key)):
                cleaned[str(key)] = "***"
            else:
                cleaned[str(key)] = sanitize_payload(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_payload(item) for item in value]
    if isinstance(value, str):
        return redact_secrets(value)
    return value


def canonical_json(payload: Any) -> str:
    """Deterministic JSON encoding used for checksums."""
    return json.dumps(
        sanitize_payload(to_jsonable(payload)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def sha256_hex(payload: Any) -> str:
    """SHA-256 over the canonical JSON encoding of ``payload``."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def checksum_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bounded_text(value: Any, limit: int = 500) -> str:
    """Redacted, length-bounded text suitable for error columns."""
    text = str(value) if value is not None else ""
    return redact_secrets(text)[:limit]
