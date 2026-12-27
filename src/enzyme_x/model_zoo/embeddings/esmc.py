"""ESM C (ESMC) representation adapter (Biohub ``esm`` package).

ESMC ships in 300M / 600M / 6B sizes through the Biohub ``esm`` Python
package and the ``biohub/ESMC-*`` Hugging Face repositories (MIT licence
for both code and weights; see docs/models/MODEL_LICENSING_REGISTER.md).
The adapter supports two upstream entry points, in order:

1. The Transformers-style Biohub path —
   ``esm.models.esmc.EsmcForMaskedLM.from_pretrained("biohub/ESMC-300M")``
   with ``EsmcTokenizer`` and ``output_hidden_states=True`` (verified
   against the Biohub/esm README, 2026-12-27). This path supports true
   padded batching and arbitrary layer selection.
2. The legacy SDK path — ``ESMC.from_pretrained("esmc_300m")`` with the
   per-sequence ``encode``/``tokenize`` API.

The adapter is *implemented-gated*: construction is lazy, missing
dependencies raise ``ModelNotInstalledError`` with install instructions,
and no embeddings are ever fabricated. Long sequences are covered by
overlapping windows (never truncated) and reconstructed with
:class:`ResidueAccumulator`.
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
from enzyme_x.protein_intelligence.embeddings.windowing import (
    ResidueAccumulator,
    compute_windows,
)

# checkpoint key -> (legacy esm name, HF checkpoint id, layers, hidden, params)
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

# Biohub ESMC context is 2048 tokens including BOS/EOS specials.
CONTEXT_LENGTH = 2048
MAX_RESIDUES_SINGLE_WINDOW = CONTEXT_LENGTH - 2

_INSTALL_HINT = (
    "ESMC requires the `esm` package (Biohub/esm, PyPI `esm>=3`) plus torch. "
    "Install into an isolated environment, e.g. "
    "`pip install 'esm>=3'` (see docs/models/MODEL_INSTALLATION.md), and pin "
    "the checkpoint revision. Enzyme-X never downloads weights implicitly "
    "unless explicitly requested via the embeddings service. The 600M/6B "
    "sizes need GPU-class hardware; 300M also runs on CPU."
)


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch tensor (or array-like) to a numpy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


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
        self._tokenizer: Any = None
        self._mode: str | None = None  # "hf" | "legacy"
        self._revision: str | None = None
        self._resolved_device: str | None = None

    # -- loading -----------------------------------------------------------

    def _resolve_device(self, model: Any) -> str:
        requested = self.config.device or "auto"
        if requested != "auto":
            return requested
        device = getattr(model, "device", None)
        if device is not None:
            return str(device)
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001 - torch is an optional dependency
            return "cpu"

    def load(self) -> ModelMetadata:
        if self._model is not None:
            return self.model_metadata()
        try:
            esm_module = importlib.import_module("esm")
        except ImportError as exc:
            raise ModelNotInstalledError(f"ESMC unavailable: {exc}. {_INSTALL_HINT}") from exc

        esmc_module: Any = None
        try:
            esmc_module = importlib.import_module("esm.models.esmc")
        except ImportError:
            esmc_module = getattr(esm_module, "models", None)

        checkpoint_id = self.config.model_id or self.spec["checkpoint_id"]
        hf_cls = getattr(esmc_module, "EsmcForMaskedLM", None) if esmc_module else None
        tokenizer_cls = getattr(esmc_module, "EsmcTokenizer", None) if esmc_module else None
        device = self.config.device if self.config.device != "auto" else "auto"
        if hf_cls is not None and hasattr(hf_cls, "from_pretrained"):
            # Biohub path: EsmcForMaskedLM.from_pretrained(repo, device=..., revision=...)
            kwargs: dict[str, Any] = {}
            if device != "auto":
                kwargs["device"] = device
            if self.config.revision:
                kwargs["revision"] = self.config.revision
            try:
                model = hf_cls.from_pretrained(checkpoint_id, **kwargs)
            except TypeError:
                model = hf_cls.from_pretrained(checkpoint_id)
            self._model = model
            self._mode = "hf"
            self._tokenizer = tokenizer_cls() if tokenizer_cls is not None else None
        else:
            legacy_cls = getattr(esmc_module, "ESMC", None) if esmc_module else None
            if legacy_cls is None:
                legacy_cls = getattr(esm_module, "ESMC", None)
            if legacy_cls is None or not hasattr(legacy_cls, "from_pretrained"):
                raise ModelInferenceError(
                    "installed `esm` package exposes neither "
                    "esm.models.esmc.EsmcForMaskedLM nor ESMC.from_pretrained; "
                    "the installed version is not the Biohub/esm ESMC API."
                )
            model = legacy_cls.from_pretrained(self.spec["esm_name"])
            if device not in (None, "auto", "cpu") and hasattr(model, "to"):
                model = model.to(device)
            self._model = model
            self._mode = "legacy"

        self._resolved_device = self._resolve_device(self._model)
        revision: Any = (
            getattr(self._model, "revision", None)
            or getattr(self._model.config, "_name_or_path", None)
            or getattr(self._model, "model_id", None)
        )
        self._revision = str(revision) if revision else None
        return self.model_metadata()

    # -- encoding ----------------------------------------------------------

    def _layer_index(self) -> int:
        """Resolved hidden-state index (``None`` config layer → last layer)."""
        if self.config.layer is not None:
            return int(self.config.layer)
        return int(self.spec["layers"])

    def _encode_window_hf(self, sequence: str) -> np.ndarray:
        if self._tokenizer is None or self._model is None:
            raise ModelInferenceError("ESMC HF model/tokenizer not loaded")
        inputs = self._tokenizer([sequence], return_tensors="pt", padding=True)
        device = self._resolved_device
        prepared: dict[str, Any] = {}
        for key, value in dict(inputs).items():
            if hasattr(value, "to") and device:
                try:
                    prepared[key] = value.to(device)
                except Exception:  # noqa: BLE001 - fake tensors in tests
                    prepared[key] = value
            else:
                prepared[key] = value
        output = self._model(**prepared, output_hidden_states=True)
        hidden_states = getattr(output, "hidden_states", None)
        if not hidden_states:
            raise ModelInferenceError("ESMC HF model returned no hidden states")
        layer = self._layer_index()
        if layer < 0 or layer >= len(hidden_states):
            raise ModelInferenceError(
                f"ESMC layer {layer} out of range for {len(hidden_states)} hidden states"
            )
        matrix = _to_numpy(hidden_states[layer])
        if matrix.ndim != 3 or matrix.shape[0] != 1:
            raise ModelInferenceError(f"ESMC returned unexpected hidden-state shape {matrix.shape}")
        residue_rows = matrix[0]
        # Strip BOS/EOS specials when present (tokens == residues + 2).
        if residue_rows.shape[0] == len(sequence) + 2:
            residue_rows = residue_rows[1:-1]
        if residue_rows.shape[0] != len(sequence):
            raise ModelInferenceError(
                f"ESMC returned {residue_rows.shape[0]} residue rows for a "
                f"{len(sequence)}-residue sequence"
            )
        return residue_rows.astype(np.float32)

    def _encode_batch_hf(self, sequences: list[str]) -> list[np.ndarray]:
        """Padded-batch encode (HF path only); returns residue matrices."""
        if self._tokenizer is None or self._model is None:
            raise ModelInferenceError("ESMC HF model/tokenizer not loaded")
        inputs = self._tokenizer(sequences, return_tensors="pt", padding=True)
        device = self._resolved_device
        prepared: dict[str, Any] = {}
        for key, value in dict(inputs).items():
            if hasattr(value, "to") and device:
                try:
                    prepared[key] = value.to(device)
                except Exception:  # noqa: BLE001
                    prepared[key] = value
            else:
                prepared[key] = value
        output = self._model(**prepared, output_hidden_states=True)
        hidden_states = getattr(output, "hidden_states", None)
        if not hidden_states:
            raise ModelInferenceError("ESMC HF model returned no hidden states")
        layer = self._layer_index()
        matrix = _to_numpy(hidden_states[layer])
        if matrix.ndim != 3:
            raise ModelInferenceError(f"ESMC batch returned shape {matrix.shape}")
        results: list[np.ndarray] = []
        for row, sequence in zip(matrix, sequences, strict=True):
            rows = row
            if rows.shape[0] >= len(sequence) + 1:
                # Right-padded batch: residue i sits at token position i+1
                # (position 0 is BOS; trailing rows are EOS/padding).
                rows = rows[1 : 1 + len(sequence)]
            results.append(rows.astype(np.float32))
        return results

    def _encode_window_legacy(self, sequence: str) -> np.ndarray:
        model = self._model
        output: Any = None
        if model is not None and hasattr(model, "encode"):
            output = model.encode(sequence)
        elif model is not None and hasattr(model, "tokenize") and callable(model):
            output = model(model.tokenize(sequence))
        elif model is not None and hasattr(model, "forward") and hasattr(model, "tokenize"):
            output = model.forward(model.tokenize(sequence))
        if output is None:
            raise ModelInferenceError(
                "installed ESMC model exposes neither encode() nor tokenize(); "
                "cannot produce residue embeddings with this API version."
            )
        embeddings = getattr(output, "embeddings", output)
        arr = np.asarray(embeddings)
        if arr.ndim == 3:
            arr = arr[-1]
            if arr.shape[0] == len(sequence) + 2:
                arr = arr[1:-1]
        if arr.ndim != 2 or arr.shape[0] != len(sequence):
            raise ModelInferenceError(
                f"ESMC returned unexpected embedding shape {arr.shape} "
                f"for sequence length {len(sequence)}"
            )
        return arr.astype(np.float32)

    def _encode_window(self, sequence: str) -> np.ndarray:
        if self._mode == "hf":
            return self._encode_window_hf(sequence)
        return self._encode_window_legacy(sequence)

    def single_window_capacity(self) -> int:
        """Maximum residues encoded in one forward pass (context-bound)."""
        return min(int(self.config.max_residues_per_window), MAX_RESIDUES_SINGLE_WINDOW)

    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        self.load()
        capacity = self.single_window_capacity()
        overlap = min(int(self.config.window_overlap), max(0, capacity - 1))
        windows = compute_windows(len(sequence), max_residues=capacity, overlap=overlap)
        if len(windows) == 1:
            residue = self._encode_window(sequence)
        else:
            # Infer width from the first window (never trust spec blindly).
            first = self._encode_window(sequence[windows[0][0] : windows[0][1]])
            accumulator = ResidueAccumulator(len(sequence), int(first.shape[1]))
            accumulator.add(windows[0][0], first)
            for start, end in windows[1:]:
                accumulator.add(start, self._encode_window(sequence[start:end]))
            residue = accumulator.finalize()
        pooled = residue.mean(axis=0) if self.config.pooling == "mean" else residue.max(axis=0)
        return EmbeddingResult(
            vector=pooled,
            residue_embeddings=residue if self.config.save_residue_embeddings else None,
            window_boundaries=[(int(a), int(b)) for a, b in windows],
            is_chunked=len(windows) > 1,
            pooling=self.config.pooling,
            layer_index=self._layer_index(),
            dimension=int(pooled.shape[0]),
        )

    def embed_batch(self, sequences: list[str]) -> list[EmbeddingResult]:
        """Length-bucketed batched embedding (HF path), sequential fallback."""
        self.load()
        capacity = self.single_window_capacity()
        results: list[EmbeddingResult | None] = [None] * len(sequences)
        short = [i for i, s in enumerate(sequences) if len(s) <= capacity]
        long_idx = [i for i, s in enumerate(sequences) if len(s) > capacity]
        batch_size = max(1, int(self.config.batch_size))
        order = sorted(short, key=lambda i: len(sequences[i]))
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            chunk_seqs = [sequences[i] for i in chunk]
            matrices: list[np.ndarray] | None = None
            if self._mode == "hf" and len(chunk_seqs) > 1:
                try:
                    matrices = self._encode_batch_hf(chunk_seqs)
                except Exception:  # noqa: BLE001 - fall back per sequence below
                    matrices = None
            if matrices is None:
                for i in chunk:
                    results[i] = self.embed_sequence(sequences[i])
            else:
                for i, residue in zip(chunk, matrices, strict=True):
                    pooled = (
                        residue.mean(axis=0)
                        if self.config.pooling == "mean"
                        else residue.max(axis=0)
                    )
                    results[i] = EmbeddingResult(
                        vector=pooled,
                        residue_embeddings=residue if self.config.save_residue_embeddings else None,
                        window_boundaries=[(0, len(sequences[i]))],
                        is_chunked=False,
                        pooling=self.config.pooling,
                        layer_index=self._layer_index(),
                        dimension=int(pooled.shape[0]),
                    )
        for i in long_idx:
            results[i] = self.embed_sequence(sequences[i])
        return [r for r in results if r is not None]

    # -- metadata ----------------------------------------------------------

    @property
    def resolved_device(self) -> str | None:
        return self._resolved_device

    @property
    def resolved_precision(self) -> str:
        return str(self.config.dtype or "auto")

    def model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name=self.variant,
            model_id=str(self.config.model_id or self.spec["checkpoint_id"]),
            model_revision=self._revision,
            tokenizer_id="esm.models.esmc.EsmcTokenizer",
            device=self._resolved_device or self.config.device,
            dtype=self.config.dtype,
            hidden_size=int(self.spec["hidden_size"]),
            num_layers=int(self.spec["layers"]),
            max_residues_single_window=MAX_RESIDUES_SINGLE_WINDOW,
            licence="MIT (Biohub/esm code; biohub/ESMC-* weights) — see licensing register",
            citation="Biohub ESM C (2026), https://github.com/Biohub/esm",
            limitations=[
                "Sequence-only representation model; context length 2048 tokens "
                "(long sequences use overlapping windows, never truncation).",
                "Adapter verified against upstream Biohub/esm documentation "
                "(2026-12-27); not yet executed on GPU in the development sandbox.",
                "600M/6B checkpoints require GPU-class memory; 6B is ~25 GB.",
            ],
        )

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        self._mode = None
