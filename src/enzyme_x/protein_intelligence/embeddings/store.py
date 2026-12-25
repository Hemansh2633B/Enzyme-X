"""Binary embedding artifact store (Phase 2 §5.6).

Layout::

    derived/embeddings/<model_name>/<model_revision>/<sequence_sha256>/
        pooled.npy  residue_embeddings.npy (optional)  metadata.json

Arrays are written with ``np.save`` (non-pickled numeric format) and loaded
with ``allow_pickle=False``. Writes are atomic (temp file + rename) so an
interrupted job never leaves a corrupt artifact claiming completion.
Relative paths + checksums are what the database stores.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.protein_intelligence.embeddings.base import EmbeddingResult, ModelMetadata
from enzyme_x.protein_intelligence.sequence.validation import sequence_sha256

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_component(value: str | None) -> str:
    if not value:
        return "unresolved"
    cleaned = _UNSAFE.sub("_", value).strip("._")
    return cleaned or "unresolved"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class EmbeddingStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def artifact_dir(self, *, model_name: str, model_revision: str | None, seq_sha256: str) -> Path:
        return (
            self.root
            / sanitize_component(model_name)
            / sanitize_component(model_revision)
            / seq_sha256
        )

    def save(
        self,
        *,
        sequence: str,
        result: EmbeddingResult,
        metadata: ModelMetadata,
        config: dict[str, Any],
        save_residue_embeddings: bool = False,
        created_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Persist pooled (+optional residue) arrays atomically; return record dict."""
        digest = sequence_sha256(sequence)
        if digest is None:
            raise DataValidationError("cannot store embedding for empty sequence")
        directory = self.artifact_dir(
            model_name=metadata.model_name,
            model_revision=metadata.model_revision,
            seq_sha256=digest,
        )
        directory.mkdir(parents=True, exist_ok=True)

        vector = np.asarray(result.vector, dtype=np.float32)
        if vector.ndim != 1:
            raise DataValidationError(f"pooled embedding must be 1-D, got shape {vector.shape}")
        pooled_path = directory / "pooled.npy"
        self._atomic_save(pooled_path, vector)

        residue_path: Path | None = None
        if save_residue_embeddings and result.residue_embeddings is not None:
            residue_path = directory / "residue_embeddings.npy"
            self._atomic_save(residue_path, np.asarray(result.residue_embeddings, dtype=np.float32))

        record = {
            "sequence_sha256": digest,
            "sequence_length": len(sequence),
            "dimension": int(vector.shape[0]),
            "pooling": result.pooling,
            "layer_index": result.layer_index,
            "is_chunked": result.is_chunked,
            "window_boundaries": [list(w) for w in result.window_boundaries],
            "model": metadata.model_dump(mode="json"),
            "config": config,
            "created_at": (created_at or datetime.now(UTC)).isoformat(),
            "pooled_path": "pooled.npy",
            "pooled_checksum": sha256_file(pooled_path),
            "residue_path": residue_path.name if residue_path else None,
            "residue_checksum": sha256_file(residue_path) if residue_path else None,
        }
        meta_path = directory / "metadata.json"
        tmp = meta_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(meta_path)
        record["relative_dir"] = (
            str(directory.relative_to(self.root))
            if directory.is_relative_to(self.root)
            else str(directory)
        )
        record["pooled_relative_path"] = (
            str(pooled_path.relative_to(self.root))
            if pooled_path.is_relative_to(self.root)
            else str(pooled_path)
        )
        record["residue_relative_path"] = (
            str(residue_path.relative_to(self.root))
            if residue_path and residue_path.is_relative_to(self.root)
            else None
        )
        return record

    @staticmethod
    def _atomic_save(path: Path, array: np.ndarray) -> None:
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, array, allow_pickle=False)
        tmp.replace(path)

    def load_pooled(self, relative_path: str) -> np.ndarray:
        return np.load(self.root / relative_path, allow_pickle=False)

    def load_residue(self, relative_path: str) -> np.ndarray:
        return np.load(self.root / relative_path, allow_pickle=False)

    def exists(self, *, model_name: str, model_revision: str | None, seq_sha256: str) -> bool:
        directory = self.artifact_dir(
            model_name=model_name, model_revision=model_revision, seq_sha256=seq_sha256
        )
        return (directory / "pooled.npy").exists() and (directory / "metadata.json").exists()
