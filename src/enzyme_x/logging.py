"""Structured logging configuration for Enzyme-X.

Provides a single ``get_logger`` entrypoint and a ``configure_logging``
function that is idempotent and safe to call from CLI, API, and tests.

Phase 7 additions:

- optional JSON formatting (``ENZYME_X_LOG_FORMAT=json``) with
  timestamp/level/logger/message/request_id fields;
- a ``request_id_var`` context variable the API middleware sets per request;
- a secret-redaction filter so credentials never reach log sinks.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime

from .config import get_settings
from .core.security import redact_secrets

_CONFIGURED = False

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

#: Per-request correlation id (set by API middleware; empty outside requests).
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "enzyme_x_request_id", default=""
)


class JsonFormatter(logging.Formatter):
    """One JSON object per log record (machine-parseable, low cardinality)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return redact_secrets(json.dumps(payload, default=str))


class SecretRedactionFilter(logging.Filter):
    """Redact credential-looking substrings from rendered log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - logging must never crash the app
            return True
        cleaned = redact_secrets(message)
        if cleaned != message:
            record.msg = cleaned
            record.args = ()
        return True


def configure_logging(level: str | None = None, *, force: bool = False) -> None:
    """Configure root logging for Enzyme-X.

    Parameters
    ----------
    level:
        Optional level name override (e.g. ``"DEBUG"``). Falls back to the
        configured ``log_level``.
    force:
        Reconfigure even if already configured.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    settings = get_settings()
    effective = (level or settings.log_level or "INFO").upper()

    handler = logging.StreamHandler(stream=sys.stderr)
    if settings.log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
    handler.addFilter(SecretRedactionFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(effective)

    # Quiet down noisy third-party loggers.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("alembic").setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for ``name``."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
