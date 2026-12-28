"""The one shape every protein-tool operation returns.

A result is never just a payload. It carries:

* a **structured result** (the parsed science),
* **artefact pointers** to the bytes the tool produced (checksummed),
* **software identity** (tool name → version string, or ``None`` when the binary
  could not be interrogated — never invented),
* **parameters** actually used, including named thresholds,
* **input checksums** (sequence SHA-256, structure SHA-256),
* **warnings and limitations**, and
* a **claim class** so a prediction cannot be read as a measurement.

``status`` is explicit: ``unavailable`` means a prerequisite (binary, database,
configuration) is missing, and there is no fabricated value behind it.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.protein_intelligence.operations.artifacts import utcnow_iso
from enzyme_x.protein_intelligence.operations.semantics import ClaimClass

ToolRunner = Callable[[list[str], Path, float, str], subprocess.CompletedProcess]


class OperationStatus(StrEnum):
    OK = "ok"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    SKIPPED = "skipped"


class OperationOutcome(NormalizedModel):
    """Structured result + artefacts + provenance for one operation."""

    operation: str
    status: OperationStatus = OperationStatus.OK
    claim_class: ClaimClass = ClaimClass.SEQUENCE_DERIVED
    result: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    checksums: dict[str, str] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    software: dict[str, str | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=utcnow_iso)

    @property
    def ok(self) -> bool:
        return self.status is OperationStatus.OK

    def with_warnings(self, *extra: str) -> OperationOutcome:
        if not extra:
            return self
        merged = list(dict.fromkeys([*self.warnings, *[item for item in extra if item]]))
        return self.model_copy(update={"warnings": merged})

    def to_payload(self) -> dict[str, Any]:
        """Dict shaped for :func:`enzyme_x.mcp.results.normalize_service_output`."""
        payload = self.model_dump(mode="json")
        payload["artifacts"] = [item for item in payload.get("artifacts", []) if item]
        return payload


def outcome(
    operation: str,
    *,
    result: dict[str, Any] | None = None,
    claim_class: ClaimClass = ClaimClass.SEQUENCE_DERIVED,
    status: OperationStatus = OperationStatus.OK,
    artifacts: Sequence[Any] | None = None,
    checksums: dict[str, str] | None = None,
    parameters: dict[str, Any] | None = None,
    software: dict[str, str | None] | None = None,
    warnings: Sequence[str] | None = None,
    limitations: Sequence[str] | None = None,
    source_ids: Sequence[str] | None = None,
    provenance: dict[str, Any] | None = None,
) -> OperationOutcome:
    """Build an outcome, normalising artefact handles and dropping empties."""
    handles: list[dict[str, Any]] = []
    for item in artifacts or ():
        if item is None:
            continue
        handles.append(item.to_dict() if hasattr(item, "to_dict") else dict(item))
    return OperationOutcome(
        operation=operation,
        status=status,
        claim_class=claim_class,
        result=result or {},
        artifacts=handles,
        checksums=checksums or {},
        parameters=parameters or {},
        software=software or {},
        warnings=[item for item in (warnings or []) if item],
        limitations=[item for item in (limitations or []) if item],
        source_ids=list(source_ids or []),
        provenance={"source": "enzyme-x", "generated_at": utcnow_iso(), **(provenance or {})},
    )


def unavailable(
    operation: str,
    reason: str,
    *,
    claim_class: ClaimClass = ClaimClass.SEQUENCE_DERIVED,
    parameters: dict[str, Any] | None = None,
    hints: Sequence[str] | None = None,
    checksums: dict[str, str] | None = None,
) -> OperationOutcome:
    """Explicit 'we did not run this' outcome; there is no fabricated value."""
    return outcome(
        operation,
        status=OperationStatus.UNAVAILABLE,
        claim_class=claim_class,
        result={"available": False, "reason": reason},
        parameters=parameters,
        checksums=checksums,
        warnings=[reason, *(hints or ())],
        limitations=[
            "Nothing was computed for this operation, so no value is reported.",
        ],
    )


def failed(
    operation: str,
    error: str,
    *,
    claim_class: ClaimClass = ClaimClass.SEQUENCE_DERIVED,
    parameters: dict[str, Any] | None = None,
    checksums: dict[str, str] | None = None,
) -> OperationOutcome:
    return outcome(
        operation,
        status=OperationStatus.FAILED,
        claim_class=claim_class,
        result={"error": error},
        parameters=parameters,
        checksums=checksums,
        warnings=[error],
        limitations=["The tool failed; no partial value is presented as a result."],
    )


def detect_software_version(
    executable: str | Path,
    *,
    runner: ToolRunner | None = None,
    timeout: float = 10.0,
) -> str | None:
    """Ask a binary for its version; ``None`` when it cannot be established."""
    argv = [str(executable), "--version"]
    try:
        if runner is not None:
            completed = runner(argv, Path.cwd(), timeout, "version")
        else:
            completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
                argv, capture_output=True, text=True, timeout=timeout, check=False
            )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (completed.stdout or completed.stderr or "").strip().splitlines()
    if not text:
        return None
    first = text[0].strip()
    return first[:120] or None


__all__ = [
    "OperationOutcome",
    "OperationStatus",
    "ToolRunner",
    "detect_software_version",
    "failed",
    "outcome",
    "unavailable",
]
