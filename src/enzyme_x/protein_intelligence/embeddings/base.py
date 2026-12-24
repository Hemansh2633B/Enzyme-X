"""Abstract protein embedding model interface (Phase 2 §6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel


class ModelMetadata(NormalizedModel):
    """Provenance recorded for every embedding (Phase 2 §16)."""

    model_name: str
    model_id: str
    model_revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    licence: str | None = None
    citation: str | None = None
    checkpoint_filename: str | None = None
    hidden_size: int | None = None
    num_layers: int | None = None
    max_residues_single_window: int | None = None
    device: str | None = None
    dtype: str | None = None
    model_type: str = "protein_language_model"
    limitations: list[str] = Field(default_factory=list)


class EmbeddingResult(NormalizedModel):
    """One pooled embedding (+ optional residue embeddings)."""

    model_config = {"arbitrary_types_allowed": True}

    vector: Any = None  # np.ndarray (dimension,)
    residue_embeddings: Any = None  # np.ndarray (length, dimension) or None
    window_boundaries: list[tuple[int, int]] = Field(default_factory=list)
    is_chunked: bool = False
    pooling: str = "mean"
    layer_index: int | None = None
    dimension: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "window_boundaries": [list(w) for w in self.window_boundaries],
            "is_chunked": self.is_chunked,
            "pooling": self.pooling,
            "layer_index": self.layer_index,
            "dimension": self.dimension,
        }


class ProteinEmbeddingModel(ABC):
    """Adapter interface implemented by ESM-2 and future models.

    Implementations must load lazily, must never silently truncate, and
    must expose resolved model/tokenizer revisions in their metadata.
    """

    @abstractmethod
    def load(self) -> ModelMetadata:
        """Load model weights (once). Returns resolved metadata."""
        raise NotImplementedError

    @abstractmethod
    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        """Embed one normalized sequence."""
        raise NotImplementedError

    def embed_batch(self, sequences: list[str]) -> list[EmbeddingResult]:
        """Default batch implementation (sequential); adapters may override."""
        return [self.embed_sequence(seq) for seq in sequences]

    @abstractmethod
    def model_metadata(self) -> ModelMetadata:
        """Resolved metadata (loads lazily if needed)."""
        raise NotImplementedError

    def close(self) -> None:
        """Release model resources (idempotent)."""
        return None

    def embed_residue_matrix(self, sequence: str) -> np.ndarray:
        """Residue-level matrix; adapters with window support override this.

        The default derives it via ``embed_sequence`` so generic pooling
        logic stays in one place.
        """
        result = self.embed_sequence(sequence)
        if result.residue_embeddings is None:
            raise ValueError("model did not produce residue embeddings")
        return np.asarray(result.residue_embeddings)
