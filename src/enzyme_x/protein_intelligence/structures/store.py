"""Local structure-file cache with checksums (Phase 2 §7)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from enzyme_x.protein_intelligence.embeddings.store import sanitize_component

_SUFFIX_BY_FORMAT = {"mmcif": ".cif", "pdb": ".pdb", "pae": ".json", "plddt": ".json"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class StructureStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def structure_dir(self, *, source: str, external_id: str, model_version: str | None) -> Path:
        return (
            self.root
            / sanitize_component(source)
            / sanitize_component(external_id)
            / sanitize_component(model_version or "unversioned")
        )

    def save_bytes(
        self,
        *,
        source: str,
        external_id: str,
        model_version: str | None,
        kind: str,
        data: bytes,
        format: str | None = None,
    ) -> dict:
        """kind ∈ coordinate|pae|plddt. Atomic write; returns relative path+checksum."""
        directory = self.structure_dir(
            source=source, external_id=external_id, model_version=model_version
        )
        directory.mkdir(parents=True, exist_ok=True)
        suffix = _SUFFIX_BY_FORMAT.get((format or "").lower(), ".dat")
        if kind == "pae" or kind == "plddt":
            suffix = ".json"
        filename = f"{kind}{suffix}"
        path = directory / filename
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return {
            "relative_path": str(path.relative_to(self.root)),
            "checksum_sha256": sha256_bytes(data),
            "bytes": len(data),
            "filename": filename,
        }
