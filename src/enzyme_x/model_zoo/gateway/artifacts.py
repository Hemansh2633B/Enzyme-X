"""Checksummed artefacts and the structured model-execution record.

Binary and semi-structured outputs (mmCIF, PDB, FASTA, A3M, JSON) are never
kept only as a string in memory: they are written to the artefact store with a
SHA-256, a byte count, a detected format, the NIM key, the NIM version and the
request id, and the store *verifies* the checksum on read. The execution record
carries the same identity so a hosted prediction can never be mistaken for a
local checkpoint run, and it never contains a credential.

Layout::

    <root>/<nim_key>/<YYYY-MM-DD>/<request_id>/<name>.<ext>
    <root>/<nim_key>/<YYYY-MM-DD>/<request_id>/execution.json

Detected formats are checked before storing: a NIM that returns an HTML error
page where a structure should be is a failure, not an artefact.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from enzyme_x.model_zoo.gateway.capabilities import (
    ArtifactRef,
    Capability,
    DeploymentIdentity,
    EvidenceClass,
)

_SECRET_KEY = re.compile(r"(api[_-]?key|token|secret|password|authorization|bearer)", re.IGNORECASE)


class ArtifactFormat(StrEnum):
    CIF = "cif"
    PDB = "pdb"
    FASTA = "fasta"
    A3M = "a3m"
    JSON = "json"
    TEXT = "text"


_MEDIA_TYPES: dict[ArtifactFormat, str] = {
    ArtifactFormat.CIF: "chemical/x-mmcif",
    ArtifactFormat.PDB: "chemical/x-pdb",
    ArtifactFormat.FASTA: "text/x-fasta",
    ArtifactFormat.A3M: "text/x-fasta",
    ArtifactFormat.JSON: "application/json",
    ArtifactFormat.TEXT: "text/plain",
}

_EXTENSIONS: dict[ArtifactFormat, str] = {
    ArtifactFormat.CIF: ".cif",
    ArtifactFormat.PDB: ".pdb",
    ArtifactFormat.FASTA: ".fasta",
    ArtifactFormat.A3M: ".a3m",
    ArtifactFormat.JSON: ".json",
    ArtifactFormat.TEXT: ".txt",
}


class ArtifactStoreError(RuntimeError):
    """Raised when an artefact cannot be stored or fails verification."""


def detect_structure_format(text: str) -> ArtifactFormat | None:
    """Sniff mmCIF vs PDB from content; ``None`` means 'not a structure'."""
    head = text.lstrip()
    if not head:
        return None
    if head.startswith("<"):
        return None
    if head.startswith("data_") or "\nloop_" in head[:4000] or head.startswith("_"):
        return ArtifactFormat.CIF if "data_" in head[:200] else None
    for line in head.splitlines()[:80]:
        record = line[:6]
        if record in {"ATOM  ", "HETATM", "HEADER", "REMARK", "MODEL ", "CRYST1"}:
            return ArtifactFormat.PDB
    return None


def detect_alignment_format(text: str) -> ArtifactFormat:
    """A3M/FASTA detection: A3M may carry lowercase inserts, which is fine."""
    stripped = text.lstrip()
    if stripped.startswith(">"):
        lines = [line for line in stripped.splitlines() if line.strip()]
        sequences = [line for line in lines if not line.startswith(">")]
        if sequences and any(re.search(r"[a-z]", seq) for seq in sequences):
            return ArtifactFormat.A3M
        return ArtifactFormat.FASTA
    if stripped.startswith("#") or "\t" in stripped.splitlines()[0]:
        # Stockholm/A2M headers appear in some MSA exports.
        return ArtifactFormat.A3M
    raise ArtifactStoreError("text does not look like FASTA/A3M")


def sanitize_parameters(values: dict[str, Any] | None) -> dict[str, Any]:
    """Drop anything that looks like a credential before it reaches provenance."""
    if not values:
        return {}
    return {key: value for key, value in values.items() if not _SECRET_KEY.search(str(key))}


class ModelExecutionRecord(BaseModel):
    """Provenance for one gateway call. Never contains a secret."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_id: str
    capability: Capability
    evidence_class: EvidenceClass
    model_key: str
    nim_version: str
    deployment: DeploymentIdentity
    request_id: str
    provider_request_id: str | None = None
    request_sha256: str
    response_sha256: str
    started_at: str
    finished_at: str
    duration_ms: int
    attempts: int = 1
    polled: bool = False
    status: str = "succeeded"
    parameters: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    project_scope: str | None = None
    local_checkpoint: bool = False

    def to_provenance(self) -> dict[str, Any]:
        """Secret-free provenance block for a model execution array."""
        payload = self.model_dump(mode="json")
        payload["parameters"] = sanitize_parameters(self.parameters)
        return payload


class ArtifactStore:
    """Writes checksummed artefacts under a root directory."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- writing -----------------------------------------------------------

    def _target(self, model_key: str, request_id: str, name: str, fmt: ArtifactFormat) -> Path:
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        safe_request = re.sub(r"[^A-Za-z0-9._-]", "_", request_id) or "request"
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name) or "artifact"
        directory = self.root / model_key / day / safe_request
        directory.mkdir(parents=True, exist_ok=True)
        candidate = directory / f"{safe_name}{_EXTENSIONS[fmt]}"
        counter = 1
        while candidate.exists():
            candidate = directory / f"{safe_name}-{counter}{_EXTENSIONS[fmt]}"
            counter += 1
        return candidate

    def store_text(
        self,
        text: str,
        *,
        fmt: ArtifactFormat,
        name: str,
        model_key: str,
        nim_version: str,
        deployment: str,
        request_id: str,
    ) -> ArtifactRef:
        if not text or not text.strip():
            raise ArtifactStoreError(f"refusing to store an empty {fmt.value} artefact")
        if fmt in {ArtifactFormat.CIF, ArtifactFormat.PDB}:
            detected = detect_structure_format(text)
            if detected is None:
                raise ArtifactStoreError(
                    "payload is not mmCIF/PDB text; not storing a fake structure"
                )
            fmt = detected
        elif fmt in {ArtifactFormat.FASTA, ArtifactFormat.A3M}:
            fmt = detect_alignment_format(text)
        return self._write(
            text.encode("utf-8"),
            fmt=fmt,
            name=name,
            model_key=model_key,
            nim_version=nim_version,
            deployment=deployment,
            request_id=request_id,
        )

    def store_json(
        self,
        payload: Any,
        *,
        name: str,
        model_key: str,
        nim_version: str,
        deployment: str,
        request_id: str,
    ) -> ArtifactRef:
        encoded = json.dumps(payload, indent=2, sort_keys=True, default=str).encode("utf-8")
        return self._write(
            encoded,
            fmt=ArtifactFormat.JSON,
            name=name,
            model_key=model_key,
            nim_version=nim_version,
            deployment=deployment,
            request_id=request_id,
        )

    def _write(
        self,
        data: bytes,
        *,
        fmt: ArtifactFormat,
        name: str,
        model_key: str,
        nim_version: str,
        deployment: str,
        request_id: str,
    ) -> ArtifactRef:
        target = self._target(model_key, request_id, name, fmt)
        target.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        return ArtifactRef(
            kind=f"{model_key}:{nim_version}:{fmt.value}",
            path=str(target),
            media_type=_MEDIA_TYPES[fmt],
            sha256=digest,
            size_bytes=len(data),
            deployment=deployment,
            model_key=model_key,
        )

    # -- reading -----------------------------------------------------------

    def verify(self, ref: ArtifactRef) -> bool:
        path = Path(ref.path)
        if not path.is_file():
            return False
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return digest == ref.sha256

    def read_text(self, ref: ArtifactRef) -> str:
        if not self.verify(ref):
            raise ArtifactStoreError(f"checksum mismatch for {ref.path}")
        return Path(ref.path).read_text(encoding="utf-8")

    def write_record(self, record: ModelExecutionRecord) -> ArtifactRef:
        return self.store_json(
            record.to_provenance(),
            name="execution",
            model_key=record.model_key,
            nim_version=record.nim_version,
            deployment=record.deployment.profile,
            request_id=record.request_id,
        )


def default_artifact_store(root: Path | str | None = None) -> ArtifactStore:
    """Resolve the artefact root: explicit path → settings → ``data_dir``."""
    if root is not None:
        return ArtifactStore(root)
    from enzyme_x.config import get_settings  # noqa: PLC0415 - avoid a config import cycle

    settings = get_settings()
    if settings.nim_artifact_dir:
        return ArtifactStore(settings.nim_artifact_dir)
    return ArtifactStore(Path(settings.data_dir) / "artifacts" / "nim")


__all__ = [
    "ArtifactFormat",
    "ArtifactStore",
    "ArtifactStoreError",
    "ModelExecutionRecord",
    "default_artifact_store",
    "detect_alignment_format",
    "detect_structure_format",
    "sanitize_parameters",
]
