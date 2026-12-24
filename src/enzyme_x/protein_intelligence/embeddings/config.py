"""Embedding model configuration (Phase 2 §5.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from enzyme_x.core.schemas import NormalizedModel

DEFAULT_MODEL_ID = "facebook/esm2_t33_650M_UR50D"  # flagship ESM-2 (650M, 33 layers)
DEFAULT_MODEL_NAME = "esm2"


class EmbeddingModelConfig(NormalizedModel):
    """Runtime configuration for a protein embedding model."""

    model_name: str = DEFAULT_MODEL_NAME
    model_id: str = DEFAULT_MODEL_ID
    revision: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    batch_size: int = Field(default=4, ge=1, le=128)
    max_residues_per_window: int = Field(default=1000, ge=16)
    window_overlap: int = Field(default=128, ge=0)
    pooling: str = "mean"
    layer: int | None = None
    save_residue_embeddings: bool = False
    local_files_only: bool = False
    cache_dir: Path | None = None

    @model_validator(mode="after")
    def _check_overlap(self) -> EmbeddingModelConfig:
        if self.window_overlap >= self.max_residues_per_window:
            raise ValueError("window_overlap must be smaller than max_residues_per_window")
        if self.pooling not in {"mean", "max"}:
            raise ValueError("pooling must be 'mean' or 'max'")
        if self.device not in {"auto", "cpu", "cuda"} and not self.device.startswith("cuda:"):
            raise ValueError("device must be auto | cpu | cuda | cuda:N")
        if self.dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValueError("dtype must be auto | float32 | float16 | bfloat16")
        return self

    @classmethod
    def from_settings(cls, settings: Any = None, **overrides: Any) -> EmbeddingModelConfig:
        """Build from application settings with optional per-call overrides."""
        from enzyme_x.config import get_settings

        effective = settings or get_settings()
        values: dict[str, Any] = {
            "model_id": effective.protein_model_id,
            "revision": effective.protein_model_revision,
            "device": effective.protein_device,
            "dtype": effective.protein_dtype,
            "batch_size": effective.protein_batch_size,
            "max_residues_per_window": effective.protein_max_residues_per_window,
            "window_overlap": effective.protein_window_overlap,
            "pooling": effective.protein_pooling,
            "layer": effective.protein_layer,
            "save_residue_embeddings": effective.protein_save_residue_embeddings,
            "local_files_only": effective.protein_local_files_only,
            "cache_dir": effective.protein_models_dir,
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def windowing_parameters(self) -> dict[str, Any]:
        return {
            "max_residues_per_window": self.max_residues_per_window,
            "window_overlap": self.window_overlap,
        }

    def cache_key_components(
        self, sequence_sha256: str, tokenizer_revision: str | None
    ) -> dict[str, Any]:
        """Content-addressed cache identity (Phase 2 §5.5)."""
        return {
            "sequence_sha256": sequence_sha256,
            "model_id": self.model_id,
            "model_revision": self.revision,
            "tokenizer_revision": tokenizer_revision,
            "layer": self.layer,
            "pooling": self.pooling,
            "windowing": self.windowing_parameters(),
            "dtype": self.dtype,
        }

    def as_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        if data.get("cache_dir"):
            data["cache_dir"] = str(data["cache_dir"])
        return data
