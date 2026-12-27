"""ESM C (ESMC) representation adapter.

ESMC (EvolutionaryScale/Biohub, 300M/600M/6B) is accessed through the
``esm`` Python package (Biohub/esm). The adapter is *implemented-gated*:
the loading/inference code path exists, but it has **not** been executed in
the Enzyme-X development sandbox (no ``esm`` package, no GPU, weights not
downloaded), so ``ModelCard.verified_here`` stays ``False`` until a real run
is recorded. When the package is missing the adapter raises
``ModelNotInstalledError`` with install instructions — it never fabricates
embeddings.

Licensing note: Biohub distributes ``biohub/ESMC-*`` checkpoints ungated
under MIT (per model-card research, 2026-12-27); the original
EvolutionaryScale Cambrian weights carried a non-commercial agreement for
some sizes. The registry records this as *conflicting — verify at the
pinned revision before use* (see docs/models/MODEL_LICENSING_REGISTER.md).
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from enzyme_x.core.exceptions import ModelInferenceError, ModelNotInstalledError
from enzyme_x.protein_intelligence.embeddings.base import (
    EmbeddingResult,
    ModelMetadata,
    ProteinEmbeddingModel,
)
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

# checkpoint key -> (esm from_pretrained name, layers, hidden size, params)
ESMC_VARIANTS: dict[str, dict[str, Any]] = {
    "esmc-300m": {
        "esm_name": "esmc_300m",
        "checkpoint_id": "biohub/ESMC-300M",
        "layers": 30,
        "hidden_size": 960,
        "parameters": "300M",
    },
    "esmc-600m": {
        "esm_name": "esmc_600m",
        "checkpoint_id": "biohub/ESMC-600M",
        "layers": 36,
        "hidden_size": 1152,
        "parameters": "600M",
    },
    "esmc-6b": {
        "esm_name": "esmc_6b",
        "checkpoint_id": "biohub/ESMC-6B",
        "layers": 80,
        "hidden_size": 2560,
        "parameters": "6B",
    },
}

_INSTALL_HINT = (
    "ESMC requires the `esm` package (Biohub/esm) and GPU-class hardware "
    "for the 600M/6B sizes. Install it in an isolated environment per "
    "https://github.com/Biohub/esm and pin the checkpoint revision; "
    "Enzyme-X intentionally does not download weights implicitly."
)


class ESMCAdapter(ProteinEmbeddingModel):
    """Lazy ESMC adapter honouring the common embedding interface."""

    def __init__(
        self,
        variant: str = "esmc-300m",
        config: EmbeddingModelConfig | None = None,
    ) -> None:
        if variant not in ESMC_VARIANTS:
            raise ValueError(
                f"unknown ESMC variant {variant!r}; choose from {sorted(ESMC_VARIANTS)}"
            )
        self.variant = variant
        self.spec = ESMC_VARIANTS[variant]
        self.config = config or EmbeddingModelConfig(
            model_name=variant,
            model_id=self.spec["checkpoint_id"],
            device="cuda" if variant != "esmc-300m" else "auto",
            dtype="bfloat16",
        )
        self._model: Any = None
        self._revision: str | None = None

    def load(self) -> ModelMetadata:
        if self._model is None:
            try:
                esm_module = importlib.import_module("esm")
            except ImportError as exc:
                raise ModelNotInstalledError(f"ESMC unavailable: {exc}. {_INSTALL_HINT}") from exc
            esmc_cls = getattr(esm_module, "ESMC", None)
            if esmc_cls is None:
                models_module = importlib.import_module("esm.models.esmc")
                esmc_cls = getattr(models_module, "ESMC", None)
            if esmc_cls is None or not hasattr(esmc_cls, "from_pretrained"):
                raise ModelInferenceError(
                    "installed `esm` package exposes no ESMC.from_pretrained; "
                    "the installed version is not the Biohub/esm ESMC API."
                )
            model = esmc_cls.from_pretrained(self.spec["esm_name"])
            device = self.config.device
            if device not in (None, "auto", "cpu") and hasattr(model, "to"):
                model = model.to(device)
            self._model = model
            revision = getattr(model, "revision", None) or getattr(model, "model_id", None)
            self._revision = str(revision) if revision else None
        return self.model_metadata()

    def _encode_last_layer(self, sequence: str) -> np.ndarray:
        """Return residue-level embeddings (len x hidden) from the last layer."""
        model = self._model
        output: Any = None
        if hasattr(model, "encode"):
            output = model.encode(sequence)
        elif hasattr(model, "tokenize") and callable(model):
            output = model(model.tokenize(sequence))
        elif hasattr(model, "forward") and hasattr(model, "tokenize"):
            output = model.forward(model.tokenize(sequence))
        if output is None:
            raise ModelInferenceError(
                "installed ESMC model exposes neither encode() nor tokenize(); "
                "cannot produce residue embeddings with this API version."
            )
        embeddings = getattr(output, "embeddings", output)
        arr = np.asarray(embeddings)
        if arr.ndim == 3:
            # (layers, tokens, hidden) — take the last layer; strip BOS/EOS
            # when the token axis is exactly sequence length + 2.
            arr = arr[-1]
            if arr.shape[0] == len(sequence) + 2:
                arr = arr[1:-1]
        if arr.ndim != 2 or arr.shape[0] != len(sequence):
            raise ModelInferenceError(
                f"ESMC returned unexpected embedding shape {arr.shape} "
                f"for sequence length {len(sequence)}"
            )
        return arr.astype(np.float32)

    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        self.load()
        residue = self._encode_last_layer(sequence)
        pooled = residue.mean(axis=0) if self.config.pooling == "mean" else residue.max(axis=0)
        return EmbeddingResult(
            vector=pooled,
            residue_embeddings=residue if self.config.save_residue_embeddings else None,
            pooling=self.config.pooling,
            layer_index=int(self.spec["layers"]),
            dimension=int(pooled.shape[0]),
        )

    def embed_batch(self, sequences: list[str]) -> list[EmbeddingResult]:
        # ESMC's public encode() is per-sequence; the HPC worker (Phase 7)
        # shards sequences across GPUs instead of padding here. Length
        # ordering is handled by the planner, preserving input order.
        return [self.embed_sequence(seq) for seq in sequences]

    def model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name=self.variant,
            model_id=self.spec["checkpoint_id"],
            model_revision=self._revision,
            device=self.config.device,
            dtype=self.config.dtype,
            hidden_size=int(self.spec["hidden_size"]),
            num_layers=int(self.spec["layers"]),
            max_residues_single_window=2048,
            licence=(
                "see MODEL_LICENSING_REGISTER (Biohub MIT vs EvolutionaryScale Cambrian — "
                "verify at pinned revision) "
            ),
            citation="EvolutionaryScale/Biohub ESM C (2024-2026)",
            limitations=[
                "Sequence-only representation model; context length 2048 residues.",
                "Not executed/verified in the Enzyme-X development sandbox; "
                "weight licence must be re-verified at the pinned revision.",
            ],
        )

    def close(self) -> None:
        self._model = None
