"""ESM-2 adapter (Phase 2 §5).

Default checkpoint: ``facebook/esm2_t33_650M_UR50D`` (650M parameters, 33 layers,
1280-dim) — the flagship ESM-2. Smaller checkpoints (8M/35M/150M/3B) are
selectable via the model registry (``esm2-8m`` … ``esm2-3b``) or settings.
Weights load lazily, are cached locally under ``derived/models``, and are
never committed to Git. Remote code execution is disabled
(``trust_remote_code=False``). Inference uses ``torch.inference_mode()``,
excludes BOS/EOS/pad tokens from pooling, reads the hidden dimension from
the loaded model config (never assumed), and covers long sequences with
overlapping windows (ResidueAccumulator averaging — no truncation).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from enzyme_x.core.exceptions import ModelInferenceError, ModelLoadError, ModelNotInstalledError
from enzyme_x.logging import get_logger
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

logger = get_logger(__name__)

ESM2_LICENCE = "MIT"
ESM2_CITATION = (
    "Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure "
    "with a language model. Science (2023)."
)
ESM2_LIMITATIONS = [
    "ESM-2 embeddings are computational representations, not experimental activity measurements.",
    (
        "Single-window capacity is limited by the tokenizer/model positional limit; "
        "longer proteins "
        "use overlapping windows."
    ),
    (
        "Ambiguous residues (X/B/Z/U/O/J) are passed to the tokenizer's unknown-token handling and "
        "reported in validation."
    ),
]


class ESM2Adapter(ProteinEmbeddingModel):
    """Lazy Hugging Face ESM-2 adapter."""

    def __init__(self, config: EmbeddingModelConfig | None = None) -> None:
        self.config = config or EmbeddingModelConfig()
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None
        self._device: str | None = None
        self._dtype_name: str | None = None
        self._resolved_revision: str | None = None
        self._injected = False

    # -- construction for tests ---------------------------------------------
    @classmethod
    def with_components(
        cls, model: Any, tokenizer: Any, config: EmbeddingModelConfig | None = None
    ) -> ESM2Adapter:
        """Inject already-built model/tokenizer (tiny local test fixture)."""
        adapter = cls(config)
        adapter._model = model
        adapter._tokenizer = tokenizer
        adapter._injected = True
        return adapter

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- dependency / device handling ----------------------------------------
    def _import_torch(self) -> Any:
        if self._torch is not None:
            return self._torch
        try:
            import torch
        except ImportError as exc:
            raise ModelNotInstalledError(
                "PyTorch is not installed. Install the optional protein extra: "
                "`uv sync --extra protein` (CPU) — see "
                "docs/protein-intelligence/esm2-integration.md."
            ) from exc
        self._torch = torch
        return torch

    def resolve_device(self) -> str:
        torch = self._import_torch()
        requested = self.config.device
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda"):
            if not torch.cuda.is_available():
                raise ModelLoadError(
                    f"device {requested!r} requested but CUDA is not available; "
                    "use device='auto' or 'cpu', or run on a GPU host"
                )
            return requested
        return "cpu"

    def resolve_dtype(self, device: str) -> Any:
        torch = self._import_torch()
        name = self.config.dtype
        if name == "auto":
            name = "float16" if device.startswith("cuda") else "float32"
        mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        self._dtype_name = name
        return mapping[name]

    def single_window_capacity(self) -> int:
        """Max residues in one forward pass (tokenizer/model capacity bounded)."""
        capacity = self.config.max_residues_per_window
        if self._tokenizer is not None:
            model_max = getattr(self._tokenizer, "model_max_length", None)
            if isinstance(model_max, int) and 0 < model_max < 1_000_000:
                # BOS + residues + EOS
                capacity = min(capacity, max(1, model_max - 2))
        if self._model is not None:
            max_pos = getattr(getattr(self._model, "config", None), "max_position_embeddings", None)
            if isinstance(max_pos, int) and max_pos > 2:
                capacity = min(capacity, max_pos - 2)
        return capacity

    # -- loading --------------------------------------------------------------
    def load(self) -> ModelMetadata:
        if self._model is not None and self._tokenizer is not None:
            return self.model_metadata()
        self._import_torch()  # raises ModelNotInstalledError with install hint
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ModelNotInstalledError(
                "transformers is not installed. Install the optional protein extra: "
                "`uv sync --extra protein`."
            ) from exc

        device = self.resolve_device()
        dtype = self.resolve_dtype(device)
        kwargs: dict[str, Any] = {
            "cache_dir": str(self.config.cache_dir) if self.config.cache_dir else None,
            "local_files_only": self.config.local_files_only,
            "trust_remote_code": False,
        }
        if self.config.revision:
            kwargs["revision"] = self.config.revision
        logger.info(
            "loading ESM-2 model %s (revision=%s, device=%s, dtype=%s, local_only=%s)",
            self.config.model_id,
            self.config.revision or "latest",
            device,
            self._dtype_name,
            self.config.local_files_only,
        )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id, **kwargs)
            self._model = AutoModel.from_pretrained(
                self.config.model_id, torch_dtype=dtype, **kwargs
            )
        except Exception as exc:  # noqa: BLE001 - structured, actionable errors
            hint = (
                " (local-files-only mode: download weights once with "
                "ENZYME_X_PROTEIN_LOCAL_FILES_ONLY=false, then enable local-only)"
                if self.config.local_files_only
                else ""
            )
            raise ModelLoadError(
                f"failed to load protein model {self.config.model_id!r}: {exc}.{hint}"
            ) from exc
        self._device = device
        self._model.to(device)
        self._model.eval()
        self._resolved_revision = (
            getattr(self._model, "_commit_hash", None) or self.config.revision or "unresolved"
        )
        logger.info(
            "ESM-2 loaded: revision=%s hidden=%s layers=%s capacity=%s",
            self._resolved_revision,
            getattr(self._model.config, "hidden_size", None),
            getattr(self._model.config, "num_hidden_layers", None),
            self.single_window_capacity(),
        )
        return self.model_metadata()

    def _ensure_loaded_for_inference(self) -> tuple[Any, str]:
        torch = self._import_torch()
        if self._model is None:
            self.load()
        if self._device is None:
            self._device = self.resolve_device()
            self._model.to(self._device)
            self._model.eval()
        return torch, self._device

    def model_metadata(self) -> ModelMetadata:
        hidden = None
        layers = None
        if self._model is not None:
            cfg = getattr(self._model, "config", None)
            hidden = getattr(cfg, "hidden_size", None)
            layers = getattr(cfg, "num_hidden_layers", None)
        revision = self._resolved_revision or self.config.revision
        return ModelMetadata(
            model_name=self.config.model_name,
            model_id=self.config.model_id,
            model_revision=revision,
            tokenizer_id=self.config.model_id,
            tokenizer_revision=revision,
            licence=ESM2_LICENCE,
            citation=ESM2_CITATION,
            checkpoint_filename=None,
            hidden_size=hidden,
            num_layers=layers,
            max_residues_single_window=self.single_window_capacity()
            if self._tokenizer
            else self.config.max_residues_per_window,
            device=self._device or self.config.device,
            dtype=self._dtype_name or self.config.dtype,
            model_type="protein_language_model",
            limitations=list(ESM2_LIMITATIONS),
        )

    def close(self) -> None:
        if self._model is not None:
            del self._model
        if self._tokenizer is not None:
            del self._tokenizer
        self._model = None
        self._tokenizer = None
        self._injected = False
        if (
            self._torch is not None
            and hasattr(self._torch, "cuda")
            and self._torch.cuda.is_available()
        ):
            self._torch.cuda.empty_cache()

    # -- inference ------------------------------------------------------------
    def _hidden_states(self, sequences: list[str]) -> tuple[np.ndarray, list[int]]:
        """Run one padded batch; return (hidden, residue_lengths)."""
        torch, device = self._ensure_loaded_for_inference()
        try:
            encoded = self._tokenizer(
                list(sequences),
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
        except TypeError:
            encoded = self._tokenizer(list(sequences), return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to(device)
        attention = encoded.get("attention_mask")
        if attention is not None:
            attention = attention.to(device)
        try:
            with torch.inference_mode():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention,
                    output_hidden_states=True,
                )
        except RuntimeError as exc:
            message = str(exc).lower()
            if "out of memory" in message or "cuda error" in message:
                if hasattr(torch, "cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise ModelInferenceError(
                    f"GPU out of memory during embedding (batch={len(sequences)}): {exc}. "
                    "Reduce protein_batch_size or use CPU device."
                ) from exc
            raise ModelInferenceError(f"model inference failed: {exc}") from exc
        hidden_states = outputs.hidden_states
        if not hidden_states:
            raise ModelInferenceError("model returned no hidden states")
        layer_idx = -1 if self.config.layer is None else self.config.layer
        if layer_idx < -len(hidden_states) or layer_idx >= len(hidden_states):
            raise ModelInferenceError(
                f"layer {self.config.layer} out of range for {len(hidden_states)} hidden states"
            )
        hidden = hidden_states[layer_idx].detach().cpu().numpy().astype(np.float32)
        lengths = [len(seq) for seq in sequences]
        return hidden, lengths

    def _residue_rows(self, hidden: np.ndarray, lengths: list[int]) -> list[np.ndarray]:
        """Slice residue tokens (exclude BOS at 0 and EOS/padding after)."""
        rows: list[np.ndarray] = []
        for index, length in enumerate(lengths):
            rows.append(hidden[index, 1 : 1 + length])
        return rows

    def _pool(self, residue_matrix: np.ndarray) -> np.ndarray:
        if residue_matrix.shape[0] == 0:
            raise ModelInferenceError("cannot pool an empty residue matrix")
        if self.config.pooling == "max":
            return residue_matrix.max(axis=0).astype(np.float32)
        return residue_matrix.mean(axis=0).astype(np.float32)

    def embed_window_batch(self, sequences: list[str]) -> list[EmbeddingResult]:
        """Embed sequences that each fit in one window, with padding."""
        if not sequences:
            return []
        hidden, lengths = self._hidden_states(sequences)
        results: list[EmbeddingResult] = []
        resolved_layer = None
        if self._model is not None and self.config.layer is None:
            resolved_layer = int(getattr(self._model.config, "num_hidden_layers", 0))
        elif self.config.layer is not None:
            resolved_layer = self.config.layer
        for rows in self._residue_rows(hidden, lengths):
            results.append(
                EmbeddingResult(
                    vector=self._pool(rows),
                    residue_embeddings=rows if self.config.save_residue_embeddings else None,
                    window_boundaries=[(0, int(rows.shape[0]))],
                    is_chunked=False,
                    pooling=self.config.pooling,
                    layer_index=resolved_layer,
                    dimension=int(rows.shape[1]) if rows.ndim == 2 else 0,
                )
            )
        return results

    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        if not sequence:
            raise ModelInferenceError("cannot embed an empty sequence")
        self._ensure_loaded_for_inference()
        capacity = self.single_window_capacity()
        # Clamp overlap so a small-capacity checkpoint (e.g. tiny test
        # fixtures) cannot violate compute_windows' contract; actual
        # boundaries are recorded in the result either way.
        effective_overlap = min(self.config.window_overlap, max(0, capacity - 1))
        windows = compute_windows(len(sequence), max_residues=capacity, overlap=effective_overlap)
        if len(windows) == 1:
            return self.embed_window_batch([sequence])[0]
        # Long sequence: windowed residue reconstruction (averaged overlaps).
        accumulator: ResidueAccumulator | None = None
        resolved_layer = self.config.layer
        for start, end in windows:
            hidden, lengths = self._hidden_states([sequence[start:end]])
            rows = self._residue_rows(hidden, lengths)[0]
            if accumulator is None:
                accumulator = ResidueAccumulator(len(sequence), int(rows.shape[1]))
                if resolved_layer is None:
                    resolved_layer = int(getattr(self._model.config, "num_hidden_layers", 0))
            accumulator.add(start, rows)
        assert accumulator is not None
        residue_matrix = accumulator.finalize()
        return EmbeddingResult(
            vector=self._pool(residue_matrix),
            residue_embeddings=residue_matrix if self.config.save_residue_embeddings else None,
            window_boundaries=windows,
            is_chunked=True,
            pooling=self.config.pooling,
            layer_index=resolved_layer,
            dimension=int(residue_matrix.shape[1]),
        )

    def embed_batch(self, sequences: list[str]) -> list[EmbeddingResult]:
        self._ensure_loaded_for_inference()
        capacity = self.single_window_capacity()
        results: list[EmbeddingResult | None] = [None] * len(sequences)
        short_indices = [i for i, s in enumerate(sequences) if len(s) <= capacity]
        long_indices = [i for i, s in enumerate(sequences) if len(s) > capacity]
        batch_size = max(1, self.config.batch_size)
        for start in range(0, len(short_indices), batch_size):
            chunk = short_indices[start : start + batch_size]
            try:
                batch_results = self.embed_window_batch([sequences[i] for i in chunk])
            except ModelInferenceError:
                # Fall back to one-by-one so a single bad/OOM sequence does
                # not poison the whole batch (per-record isolation upstream).
                batch_results = [self.embed_sequence(sequences[i]) for i in chunk]
            for i, result in zip(chunk, batch_results, strict=True):
                results[i] = result
        for i in long_indices:
            results[i] = self.embed_sequence(sequences[i])
        return [r for r in results if r is not None]
