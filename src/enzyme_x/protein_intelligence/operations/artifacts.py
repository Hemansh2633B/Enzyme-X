"""Checksummed artefacts for protein-tool operations.

Every operation returns a structured result **and** a pointer to the bytes it
produced (parsed JSON, raw tool output, FASTA, 3Di sequence). Artefacts are written
outside the numeric/DB payloads, named by content hash, and verified on read, so a
dossier can cite exactly what a tool emitted and a reviewer can detect a changed
file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_MEDIA_TYPES = {
    "json": "application/json",
    "tsv": "text/tab-separated-values",
    "txt": "text/plain",
    "fasta": "text/x-fasta",
    "3di": "text/plain",
    "pdb": "chemical/x-pdb",
    "cif": "chemical/x-mmcif",
}


class ArtifactError(RuntimeError):
    """An artefact could not be written or failed verification."""


@dataclass(frozen=True)
class ArtifactHandle:
    """A pointer to stored bytes; never the bytes themselves."""

    uri: str
    checksum: str
    size_bytes: int
    media_type: str
    description: str
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "checksum": self.checksum,
            "sha256": self.checksum,
            "size_bytes": self.size_bytes,
            "media_type": self.media_type,
            "description": self.description,
            "kind": self.kind,
        }


class OperationArtifactStore:
    """Content-addressed store for tool outputs (``<root>/<kind>/<name>-<sha8>``)."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write_bytes(
        self,
        data: bytes,
        *,
        kind: str,
        name: str,
        extension: str = "json",
        description: str = "",
    ) -> ArtifactHandle:
        if not data:
            raise ArtifactError("refusing to store an empty artefact")
        digest = hashlib.sha256(data).hexdigest()
        safe_kind = _safe(kind)
        safe_name = _safe(name)
        directory = self.root / safe_kind
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{safe_name}-{digest[:8]}.{_safe(extension)}"
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        return ArtifactHandle(
            uri=str(path),
            checksum=digest,
            size_bytes=len(data),
            media_type=_MEDIA_TYPES.get(extension, "application/octet-stream"),
            description=description,
            kind=kind,
        )

    def write_text(
        self,
        text: str,
        *,
        kind: str,
        name: str,
        extension: str = "txt",
        description: str = "",
    ) -> ArtifactHandle:
        if not text.strip():
            raise ArtifactError("refusing to store an empty artefact")
        return self.write_bytes(
            text.encode("utf-8"),
            kind=kind,
            name=name,
            extension=extension,
            description=description,
        )

    def write_json(
        self, payload: Any, *, kind: str, name: str, description: str = ""
    ) -> ArtifactHandle:
        text = json.dumps(payload, indent=2, sort_keys=True, default=str)
        return self.write_text(
            text, kind=kind, name=name, extension="json", description=description
        )

    def verify(self, handle: ArtifactHandle | dict[str, Any]) -> bool:
        uri = handle.uri if isinstance(handle, ArtifactHandle) else str(handle.get("uri", ""))
        expected = handle.checksum if isinstance(handle, ArtifactHandle) else handle.get("checksum")
        path = Path(uri)
        if not path.is_file():
            return False
        return hashlib.sha256(path.read_bytes()).hexdigest() == expected

    def read_text(self, handle: ArtifactHandle | dict[str, Any]) -> str:
        if not self.verify(handle):
            raise ArtifactError(
                "artefact checksum does not match its content; the file changed after it "
                "was written"
            )
        uri = handle.uri if isinstance(handle, ArtifactHandle) else str(handle.get("uri"))
        return Path(uri).read_text(encoding="utf-8")


def _safe(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(value))
    return cleaned.strip("._") or "artifact"


def default_operation_store(settings: Any = None) -> OperationArtifactStore:
    """Resolve the artefact root from settings (never a hard-coded absolute path)."""
    if settings is None:
        from enzyme_x.config import get_settings  # noqa: PLC0415

        settings = get_settings()
    configured = getattr(settings, "protein_operations_dir", None)
    root = (
        Path(configured)
        if configured
        else Path(settings.data_dir) / "artifacts" / "protein_operations"
    )
    return OperationArtifactStore(root)


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


__all__ = [
    "ArtifactError",
    "ArtifactHandle",
    "OperationArtifactStore",
    "default_operation_store",
    "utcnow_iso",
]
