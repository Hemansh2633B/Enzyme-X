"""Literature-layer errors.

Every failure carries a machine-readable reason code so a caller (agent, CLI,
MCP tool) can branch on it without parsing English. None of these errors implies
scientific validation: they describe retrieval, licensing and parsing.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.core.exceptions import EnzymeXError


class LiteratureError(EnzymeXError):
    """Base class for literature-layer failures."""

    default_code = "literature_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.code = code or self.default_code
        self.message = message
        self.details = details or {}


class ProviderUnavailableError(LiteratureError):
    """A provider could not be reached or returned an unusable payload."""

    default_code = "provider_unavailable"


class NoProviderError(LiteratureError):
    """No provider is configured or enabled for the requested operation."""

    default_code = "no_provider"


class FullTextUnavailable(LiteratureError):
    """The full text cannot be retrieved under the licence that applies."""

    default_code = "full_text_unavailable"


class SpanVerificationError(LiteratureError):
    """A quote cannot be located in the cited source text."""

    default_code = "span_mismatch"


class StagingError(LiteratureError):
    """A claim candidate could not be staged (missing session, publication, ...)."""

    default_code = "staging_failed"


class VersionConflictError(LiteratureError):
    """Versions of a work disagree in a way that blocks a comparison."""

    default_code = "version_conflict"


__all__ = [
    "FullTextUnavailable",
    "LiteratureError",
    "NoProviderError",
    "ProviderUnavailableError",
    "SpanVerificationError",
    "StagingError",
    "VersionConflictError",
]
