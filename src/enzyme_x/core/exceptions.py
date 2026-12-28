"""Application exception hierarchy for Enzyme-X.

Every error raised intentionally by Enzyme-X derives from
:class:`EnzymeXError`, so CLI/API layers can present actionable messages
without leaking tracebacks or secrets.
"""

from __future__ import annotations

from typing import Any


class EnzymeXError(Exception):
    """Base class for all Enzyme-X errors.

    ``context`` carries structured detail for programmatic callers. It is never rendered into
    the message, so attaching a payload cannot leak it into logs or an API response.
    """

    def __init__(self, message: str = "", context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context or {})


class ConfigurationError(EnzymeXError):
    """Raised when configuration is invalid or incomplete."""


class DataValidationError(EnzymeXError):
    """Raised when a scientific record fails validation."""


class SourceUnavailableError(EnzymeXError):
    """Raised when an external source cannot be reached after retries."""


class SourceResponseError(EnzymeXError):
    """Raised when an external source returns an unexpected/invalid response."""


class IngestionError(EnzymeXError):
    """Raised when a data ingestion operation fails."""


class ExtractionError(EnzymeXError):
    """Raised when evidence extraction fails or is unavailable."""


class NotFoundError(EnzymeXError):
    """Raised when a requested record does not exist."""

    def __init__(self, resource: str, identifier: object) -> None:
        self.resource = resource
        self.identifier = identifier
        super().__init__(f"{resource} not found: {identifier!r}")


class ProteinModelError(EnzymeXError):
    """Base for protein-model (Phase 2) failures."""


class ModelNotInstalledError(ProteinModelError):
    """Raised when torch/transformers are not installed (optional extra)."""


class ModelLoadError(ProteinModelError):
    """Raised when a model cannot be loaded (device, weights, revision)."""


class ModelInferenceError(ProteinModelError):
    """Raised when embedding inference fails."""


class StructureError(EnzymeXError):
    """Raised when structural retrieval/parsing fails."""
