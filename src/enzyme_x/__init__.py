"""Enzyme-X: an evidence-driven computational research platform for plastic-degrading enzymes.

Phase 1 establishes the research engine, scientific literature retrieval, and an
evidence database. It is intentionally CPU-only and does not require a GPU.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__", "get_version"]


def get_version() -> str:
    """Return the installed Enzyme-X version."""
    return __version__
