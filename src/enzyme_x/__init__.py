"""Enzyme-X: an evidence-driven computational research platform for plastic-degrading enzymes.

Phases 1-7 provide the research engine, protein intelligence, leakage-safe
regression, autonomous evidence-guided research, knowledge-graph/dashboard/
active-learning intelligence layer, and production hardening. CPU-only by
default; GPUs and protein language models are optional.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

# Single authoritative version lives in pyproject.toml ([project] version).
# When running from a source tree without an installed distribution, fall
# back to the synced constant below (kept honest by
# tests/unit/test_packaging.py::test_version_single_source).
_FALLBACK_VERSION = "1.0.0rc1"


def get_version() -> str:
    """Return the installed Enzyme-X version (metadata-first)."""
    try:
        return version("enzyme-x")
    except PackageNotFoundError:
        return _FALLBACK_VERSION


__version__ = get_version()

__all__ = ["__version__", "get_version"]
