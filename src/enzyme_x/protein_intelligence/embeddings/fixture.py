"""Deterministic fixture embedding model for offline tests/demos.

⚠️ TEST FIXTURE ONLY — this is **not** a protein language model and its
vectors carry no biological meaning. It exists so the full Phase 2
pipeline (windowing, pooling, caching, storage, exports) can be exercised
in CI without torch, transformers, GPU, or network access. Vectors are a
procedural function of (sequence SHA-256, residue, position), so they are
perfectly reproducible. Metadata is labelled ``model_type="test_fixture"``
everywhere it appears.
"""

from __future__ import annotations

import hashlib

import numpy as np

from enzyme_x.protein_intelligence.embeddings.base import (
    EmbeddingResult,
    ModelMetadata,
    ProteinEmbeddingModel,
)
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
from enzyme_x.protein_intelligence.embeddings.windowing import (
    ResidueAccumulator,
    compute_windows,
)
from enzyme_x.protein_intelligence.sequence.validation import sequence_sha256


class FixtureEmbeddingModel(ProteinEmbeddingModel):
    """Procedural, checkpoint-free stand-in used only in tests/demos."""

    model_type_label = "test_fixture"

    def __init__(self, config: EmbeddingModelConfig | None = None, *, dimension: int = 16) -> None:
        self.config = config or EmbeddingModelConfig(
            model_name="fixture-test",
            model_id="enzyme-x/fixture-test-v0",
            save_residue_embeddings=True,
        )
        self.dimension = dimension
        self._loaded = False
        self.load_calls = 0

    def load(self) -> ModelMetadata:
        self.load_calls += 1
        self._loaded = True
        return self.model_metadata()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name=self.config.model_name,
            model_id=self.config.model_id,
            model_revision="fixture-v0",
            tokenizer_id="enzyme-x/fixture-tokenizer-v0",
            tokenizer_revision="fixture-v0",
            licence="not-applicable-test-fixture",
            citation="None (procedural test double; not a scientific model)",
            hidden_size=self.dimension,
            num_layers=0,
            max_residues_single_window=self.config.max_residues_per_window,
            device="cpu",
            dtype="float32",
            model_type=self.model_type_label,
            limitations=[
                (
                    "TEST FIXTURE ONLY: vectors are a procedural hash function, not protein "
                    "language model embeddings."
                ),
                "Never use for scientific inference or regression training data.",
            ],
        )

    def _residue_vector(self, digest: str, position: int, residue: str) -> np.ndarray:
        seed_material = f"{digest}:{position}:{residue}".encode()
        seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        return rng.standard_normal(self.dimension, dtype=np.float32).astype(np.float32)

    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        if not self._loaded:
            self.load()
        digest = sequence_sha256(sequence) or hashlib.sha256(sequence.encode()).hexdigest()
        windows = compute_windows(
            len(sequence),
            max_residues=self.config.max_residues_per_window,
            overlap=self.config.window_overlap,
        )
        accumulator = ResidueAccumulator(len(sequence), self.dimension)
        for start, end in windows:
            vectors = np.stack(
                [self._residue_vector(digest, pos, sequence[pos]) for pos in range(start, end)]
            )
            accumulator.add(start, vectors)
        residue_matrix = accumulator.finalize()
        if self.config.pooling == "max":
            pooled = residue_matrix.max(axis=0)
        else:
            pooled = residue_matrix.mean(axis=0)
        return EmbeddingResult(
            vector=pooled.astype(np.float32),
            residue_embeddings=residue_matrix if self.config.save_residue_embeddings else None,
            window_boundaries=windows,
            is_chunked=len(windows) > 1,
            pooling=self.config.pooling,
            layer_index=self.config.layer,
            dimension=self.dimension,
        )

    def embed_batch(self, sequences: list[str]) -> list[EmbeddingResult]:
        return [self.embed_sequence(seq) for seq in sequences]

    def close(self) -> None:
        self._loaded = False
