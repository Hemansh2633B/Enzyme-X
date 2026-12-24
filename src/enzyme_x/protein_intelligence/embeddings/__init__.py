"""Protein language model embeddings (adapter-based, lazily loaded)."""

from enzyme_x.protein_intelligence.embeddings.base import (
    EmbeddingResult,
    ModelMetadata,
    ProteinEmbeddingModel,
)
from enzyme_x.protein_intelligence.embeddings.config import (
    DEFAULT_MODEL_ID,
    EmbeddingModelConfig,
)
from enzyme_x.protein_intelligence.embeddings.registry import (
    create_embedding_model,
    get_model_definition,
    list_model_definitions,
)
from enzyme_x.protein_intelligence.embeddings.store import EmbeddingStore
from enzyme_x.protein_intelligence.embeddings.windowing import (
    ResidueAccumulator,
    compute_windows,
)

__all__ = [
    "DEFAULT_MODEL_ID",
    "EmbeddingModelConfig",
    "EmbeddingResult",
    "EmbeddingStore",
    "ModelMetadata",
    "ProteinEmbeddingModel",
    "ResidueAccumulator",
    "compute_windows",
    "create_embedding_model",
    "get_model_definition",
    "list_model_definitions",
]
