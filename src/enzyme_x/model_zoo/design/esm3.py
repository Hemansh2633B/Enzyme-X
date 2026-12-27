"""ESM3 adapter (Biohub ``esm`` package, open weights only).

Verified upstream facts (2026-12-27): the Biohub ``esm`` package exposes
``ESM3.from_pretrained("esm3-open")`` — the small, MIT-licensed open
variant that runs locally without an account. The larger ESM3 variants
(small/medium/large/multimer) are **hosted-only** behind an ``ESM_API_KEY``
and carry non-commercial terms; they are deliberately *not* wired here
(they remain carded evaluate-only in the registry). This adapter therefore
implements only the locally-runnable open path, gated on the optional
``esm`` package, and fails loudly when it is absent.

Scientific governance: ESM3 is generative. Anything it produces —
completed sequences, predicted tracks — is a **generated hypothesis**
(evidence class ``generated_hypothesis``), never a measurement and never
a training label for the regression stack. Identity/embedding extraction
uses the SDK ``encode`` path when available.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from enzyme_x.core.exceptions import ModelInferenceError, ModelNotInstalledError
from enzyme_x.protein_intelligence.embeddings.base import (
    EmbeddingResult,
    ModelMetadata,
    ProteinEmbeddingModel,
)
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

ESM3_OPEN_ID = "esm3-open"

_INSTALL_HINT = (
    "ESM3 (open variant) requires the Biohub `esm` package (`pip install "
    "'esm>=3'`, see docs/models/MODEL_INSTALLATION.md). Larger ESM3 variants "
    "are hosted-only under non-commercial terms and are intentionally not "
    "integrated."
)


@dataclass
class ESM3GenerationResult:
    """A generated completion plus its conditioning provenance."""

    sequence: str
    complete_sequence: str
    evidence_class: str = "generated_hypothesis"
    model_id: str = ESM3_OPEN_ID
    model_revision: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    note: str = (
        "generated hypothesis (ESM3); not an experimental measurement and "
        "not admissible as a training label"
    )


class ESM3Adapter(ProteinEmbeddingModel):
    """Gated ESM3-open adapter (embeddings + sequence-track generation)."""

    def __init__(self, config: EmbeddingModelConfig | None = None) -> None:
        self.config = config or EmbeddingModelConfig(
            model_name="esm3-open",
            model_id=ESM3_OPEN_ID,
            device="auto",
            dtype="auto",
        )
        self._model: Any = None
        self._revision: str | None = None
        self._sdk: dict[str, Any] = {}

    # -- loading -----------------------------------------------------------

    def load(self) -> ModelMetadata:
        if self._model is not None:
            return self.model_metadata()
        try:
            esm_module = importlib.import_module("esm")
        except ImportError as exc:
            raise ModelNotInstalledError(f"ESM3 unavailable: {exc}. {_INSTALL_HINT}") from exc
        esm3_module: Any = None
        try:
            esm3_module = importlib.import_module("esm.models.esm3")
        except ImportError:
            esmc_parent = getattr(esm_module, "models", None)
            esm3_module = getattr(esmc_parent, "esm3", None) if esmc_parent else None
        esm3_cls = getattr(esm3_module, "ESM3", None) if esm3_module else None
        if esm3_cls is None:
            esm3_cls = getattr(esm_module, "ESM3", None)
        if esm3_cls is None or not hasattr(esm3_cls, "from_pretrained"):
            raise ModelInferenceError(
                "installed `esm` package exposes no ESM3.from_pretrained; "
                "cannot run the ESM3-open adapter with this API version."
            )
        model_id = self.config.model_id or ESM3_OPEN_ID
        model = esm3_cls.from_pretrained(model_id)
        device = self.config.device
        if device not in (None, "auto", "cpu") and hasattr(model, "to"):
            model = model.to(device)
        self._model = model
        # SDK helpers (ESMProtein / GenerationConfig) live in esm.sdk.api.
        sdk_api: Any = None
        try:
            sdk_api = importlib.import_module("esm.sdk.api")
            self._sdk = {
                "ESMProtein": getattr(sdk_api, "ESMProtein", None),
                "GenerationConfig": getattr(sdk_api, "GenerationConfig", None),
                "SamplingConfig": getattr(sdk_api, "SamplingConfig", None),
            }
        except ImportError:
            import sys

            sdk_api = sys.modules.get("esm.sdk.api")
            if sdk_api is not None:
                self._sdk = {
                    "ESMProtein": getattr(sdk_api, "ESMProtein", None),
                    "GenerationConfig": getattr(sdk_api, "GenerationConfig", None),
                    "SamplingConfig": getattr(sdk_api, "SamplingConfig", None),
                }
            else:
                self._sdk = {}
        revision = getattr(model, "revision", None) or getattr(model, "model_id", None)
        self._revision = str(revision) if revision else None
        return self.model_metadata()

    # -- embeddings --------------------------------------------------------

    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        self.load()
        model = self._model
        protein_cls = self._sdk.get("ESMProtein")
        if protein_cls is not None and hasattr(model, "encode"):
            protein = protein_cls(sequence=sequence)
            tensor = model.encode(protein)
            embeddings = None
            # Verified SDK path (Biohub/esm docs): per-residue embeddings via
            # forward_and_sample(return_per_residue_embeddings=True).
            sampling_cls = self._sdk.get("SamplingConfig")
            if sampling_cls is not None and hasattr(model, "forward_and_sample"):
                sampled = model.forward_and_sample(
                    tensor, sampling_cls(return_per_residue_embeddings=True)
                )
                embeddings = getattr(sampled, "per_residue_embedding", None)
            if embeddings is None and hasattr(model, "logits"):
                output = model.logits(tensor)
                embeddings = getattr(output, "embeddings", None)
            if embeddings is None:
                raise ModelInferenceError(
                    "ESM3 encode path did not return embeddings; refusing to fabricate"
                )
            raw = embeddings.detach().cpu().numpy() if hasattr(embeddings, "detach") else embeddings
            arr = np.asarray(raw)
        else:
            raise ModelInferenceError(
                "installed ESM3 SDK exposes no encode()->embeddings path; "
                "embedding extraction is unavailable with this API version."
            )
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] != len(sequence):
            # SDK embeddings may include specials in some versions; only
            # accept an exact residue-axis match (never silently reshape).
            raise ModelInferenceError(
                f"ESM3 returned unexpected embedding shape {arr.shape} for "
                f"sequence length {len(sequence)}"
            )
        pooled = arr.mean(axis=0) if self.config.pooling == "mean" else arr.max(axis=0)
        return EmbeddingResult(
            vector=pooled.astype(np.float32),
            residue_embeddings=arr.astype(np.float32)
            if self.config.save_residue_embeddings
            else None,
            window_boundaries=[(0, len(sequence))],
            is_chunked=False,
            pooling=self.config.pooling,
            layer_index=None,
            dimension=int(pooled.shape[0]),
        )

    # -- generation (hypotheses only) --------------------------------------

    def generate(
        self,
        sequence: str,
        *,
        track: str = "sequence",
        num_steps: int = 8,
    ) -> ESM3GenerationResult:
        """Complete a masked sequence; output is a generated hypothesis."""
        self.load()
        protein_cls = self._sdk.get("ESMProtein")
        gen_cls = self._sdk.get("GenerationConfig")
        if protein_cls is None or gen_cls is None or not hasattr(self._model, "generate"):
            raise ModelInferenceError(
                "installed ESM3 SDK exposes no generate() path; generation unavailable."
            )
        protein = protein_cls(sequence=sequence)
        config = gen_cls(track=track, num_steps=num_steps)
        result = self._model.generate(protein, config)
        generated = str(getattr(result, "sequence", "") or "")
        return ESM3GenerationResult(
            sequence=generated,
            complete_sequence=generated,
            model_id=str(self.config.model_id or ESM3_OPEN_ID),
            model_revision=self._revision,
            config={
                "track": track,
                "num_steps": num_steps,
                "input_length": len(sequence),
                "masked_positions": sequence.count("_"),
            },
        )

    # -- metadata ----------------------------------------------------------

    def model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name="esm3-open",
            model_id=str(self.config.model_id or ESM3_OPEN_ID),
            model_revision=self._revision,
            device=self.config.device,
            dtype=self.config.dtype,
            max_residues_single_window=None,
            licence="MIT (Biohub/esm package; esm3-open weights)",
            citation="Hayes et al., Science 2025 (ESM3)",
            limitations=[
                "Only the MIT-licensed esm3-open local variant is wired; larger "
                "ESM3 variants are hosted-only (non-commercial) and excluded.",
                "Generative outputs are hypotheses, never measurements or labels.",
                "Not executed in the development sandbox (no esm package/GPU).",
            ],
        )

    def close(self) -> None:
        self._model = None
