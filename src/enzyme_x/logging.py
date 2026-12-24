"""Structured logging configuration for Enzyme-X.

Provides a single ``get_logger`` entrypoint and a ``configure_logging`` function
that is idempotent and safe to call from CLI, API, and tests.
"""

from __future__ import annotations

import logging
import sys

from .config import get_settings

_CONFIGURED = False

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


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
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))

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
