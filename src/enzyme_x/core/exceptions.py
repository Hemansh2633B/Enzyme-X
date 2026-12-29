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

    ``hint`` is the opposite of ``context``: one short sentence a *human* can act on
    ("run `enzyme-x init` first"). It is rendered by the CLI, the API error envelope and the
    dashboard, and it never contains secrets or record payloads.

    ``exit_code`` is the process exit code the CLI uses for this failure class, so scripts can
    branch on failure kind instead of parsing text:

    * ``1`` — the operation failed (default);
    * ``2`` — the request was wrong (bad arguments, invalid configuration);
    * ``3`` — a precondition is missing or an upstream is unreachable (retryable, environment);
    * ``4`` — the record does not exist.
    """

    code: str = "enzyme_x_error"
    exit_code: int = 1
    hint: str | None = None

    def __init__(
        self,
        message: str = "",
        context: dict[str, Any] | None = None,
        *,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context or {})
        if hint is not None:
            self.hint = hint

    def error_payload(self) -> dict[str, Any]:
        """JSON-safe description used by the API envelope and the CLI's ``--json`` errors."""

        return {
            "code": self.code,
            "message": str(self.message or type(self).__name__),
            "hint": self.hint,
            "exit_code": self.exit_code,
        }


class ConfigurationError(EnzymeXError):
    """Raised when configuration is invalid or incomplete."""

    code = "configuration_error"
    exit_code = 2
    hint = "Check the ENZYME_X_* environment variables (`enzyme-x doctor` prints what is set)."


class DataValidationError(EnzymeXError):
    """Raised when a scientific record fails validation."""

    code = "validation_error"
    exit_code = 2


class SourceUnavailableError(EnzymeXError):
    """Raised when an external source cannot be reached after retries."""

    code = "source_unavailable"
    exit_code = 3
    hint = (
        "The host could not reach the source after retries. Retried work is idempotent; "
        "check egress/proxy settings and try again."
    )


class SourceResponseError(EnzymeXError):
    """Raised when an external source returns an unexpected/invalid response."""

    code = "source_response"
    exit_code = 3


class IngestionError(EnzymeXError):
    """Raised when a data ingestion operation fails."""


class ExtractionError(EnzymeXError):
    """Raised when evidence extraction fails or is unavailable."""


class NotFoundError(EnzymeXError):
    """Raised when a requested record does not exist."""

    code = "not_found"
    exit_code = 4
    hint = "List what exists first (for example `enzyme-x prediction data list`)."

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
