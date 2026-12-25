"""ProtT5 adapter (alternative embedding backend).

Uses the encoder of ``Rostlab/prot_t5_xl_uniref50`` (ProtTrans family):
sequences are preprocessed exactly as upstream prescribes (rare amino
acids U/Z/O/B mapped to X, residues space-separated), encoded with
``T5EncoderModel``, and pooled over residue positions (EOS/padding
excluded). Long proteins use the shared overlapping-window machinery —
no silent truncation. Weights load lazily; remote code execution is
disabled. ProtT5 vectors live in a different embedding space than
ESM-2 and are never mixed (registry/cache keys are model-specific).
"""

from __future__ import annotations

import re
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

PROTT5_LICENCE = "Apache-2.0"
PROTT5_CITATION = (
    "Elnaggar, A. et al. ProtTrans: Toward Understanding the Language of Life "
    "through Self-Supervised Learning. IEEE TPAMI (2022)."
)
PROTT5_LIMITATIONS = [
    "ProtT5 embeddings are computational representations, not experimental activity measurements.",
    (
        "ProtT5 was pretrained with 512-token windows; longer proteins are "
        "covered with overlapping windows (no truncation)."
    ),
    "Ambiguous residues U/Z/O/B are mapped to X before tokenization (upstream convention).",
    "ProtT5-XL is a 3B-parameter model: CPU inference is slow and memory-heavy.",
]

_AMBIGUOUS = re.compile(r"[UZOB]")


def _spaced(sequence: str) -> str:
    return " ".join(_AMBIGUOUS.sub("X", sequence))


class ProtT5Adapter(ProteinEmbeddingModel):
    """Lazy Hugging Face ProtT5 encoder adapter."""

    def __init__(self, config: EmbeddingModelConfig | None = None) -> None:
        self.config = config or EmbeddingModelConfig(model_name="prot_t5")
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None
        self._device: str | None = None
        self._dtype_name: str | None = None
        self._resolved_revision: str | None = None
        self._injected = False

    @classmethod
    def with_components(
        cls, model: Any, tokenizer: Any, config: EmbeddingModelConfig | None = None
    ) -> ProtT5Adapter:
        """Inject already-built model/tokenizer (tiny local test fixture)."""
        adapter = cls(config)
        adapter._model = model
        adapter._tokenizer = tokenizer
        adapter._injected = True
        return adapter

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _import_torch(self) -> Any:
        if self._torch is not None:
            return self._torch
        try:
            import torch
        except ImportError as exc:
            raise ModelNotInstalledError(
                "PyTorch is not installed. Install the optional protein extra: "
                "`uv sync --extra protein` — see docs/protein-intelligence/advanced-models.md."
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

    def load(self) -> ModelMetadata:
        if self._model is not None and self._tokenizer is not None:
            return self.model_metadata()
        self._import_torch()
        try:
            from transformers import AutoTokenizer, T5EncoderModel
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
            "loading ProtT5 model %s (revision=%s, device=%s, dtype=%s)",
            self.config.model_id,
            self.config.revision or "latest",
            device,
            self._dtype_name,
        )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id, **kwargs)
            self._model = T5EncoderModel.from_pretrained(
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
                f"failed to load ProtT5 model {self.config.model_id!r}: {exc}.{hint}"
            ) from exc
        self._device = device
        self._model.to(device)
        self._model.eval()
        self._resolved_revision = (
            getattr(self._model, "_commit_hash", None) or self.config.revision or "unresolved"
        )
        return self.model_metadata()

    def model_metadata(self) -> ModelMetadata:
        hidden = None
        layers = None
        if self._model is not None:
            cfg = getattr(self._model, "config", None)
            hidden = getattr(cfg, "d_model", None) or getattr(cfg, "hidden_size", None)
            layers = getattr(cfg, "num_layers", None) or getattr(cfg, "num_hidden_layers", None)
        return ModelMetadata(
            model_name=self.config.model_name,
            model_id=self.config.model_id,
            model_revision=self._resolved_revision or self.config.revision,
            tokenizer_id=self.config.model_id,
            tokenizer_revision=self._resolved_revision or self.config.revision,
            licence=PROTT5_LICENCE,
            citation=PROTT5_CITATION,
            checkpoint_filename=None,
            hidden_size=hidden,
            num_layers=layers,
            max_residues_single_window=self.config.max_residues_per_window,
            device=self._device or self.config.device,
            dtype=self._dtype_name or self.config.dtype,
            model_type="protein_language_model",
            limitations=list(PROTT5_LIMITATIONS),
        )

    def close(self) -> None:
        if self._model is not None:
            del self._model
        if self._tokenizer is not None:
            del self._tokenizer
        self._model = None
        self._tokenizer = None
        self._injected = False

    # -- inference ------------------------------------------------------------
    def _hidden_numpy(self, outputs: Any) -> np.ndarray:
        hidden = None
        if self.config.layer is not None:
            states = (
                outputs.get("hidden_states")
                if isinstance(outputs, dict)
                else getattr(outputs, "hidden_states", None)
            )
            if states is not None:
                hidden = states[self.config.layer]
        if hidden is None:
            hidden = (
                outputs.get("last_hidden_state")
                if isinstance(outputs, dict)
                else getattr(outputs, "last_hidden_state", None)
            )
        if hidden is None:
            raise ModelInferenceError("ProtT5 encoder produced no last_hidden_state")
        if hasattr(hidden, "detach"):
            hidden = hidden.detach().cpu().numpy()
        arr = np.asarray(hidden)
        if arr.ndim == 3:
            arr = arr[0]
        return arr

    def _window_matrix(self, window_sequence: str) -> np.ndarray:
        if self._model is None or self._tokenizer is None:
            self.load()
        spaced = _spaced(window_sequence)
        if self._torch is not None and not self._injected:
            torch = self._torch
            device = self._device or self.resolve_device()
            encoded = self._tokenizer(
                [spaced], add_special_tokens=True, padding="longest", return_tensors="pt"
            )
            input_ids = encoded["input_ids"].to(device)
            attention = encoded.get("attention_mask")
            if attention is not None:
                attention = attention.to(device)
            with torch.inference_mode():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention,
                    output_hidden_states=self.config.layer is not None,
                )
        else:
            encoded = self._tokenizer([spaced], add_special_tokens=True, padding="longest")
            outputs = self._model(
                input_ids=encoded["input_ids"], attention_mask=encoded.get("attention_mask")
            )
        hidden = self._hidden_numpy(outputs)
        rows = hidden[: len(window_sequence)]
        if rows.ndim != 2 or rows.shape[0] < len(window_sequence):
            raise ModelInferenceError(
                f"ProtT5 returned hidden shape {hidden.shape} for "
                f"{len(window_sequence)} residues; refusing to guess alignment"
            )
        return np.asarray(rows, dtype=np.float32)

    def _residue_matrix(self, sequence: str) -> np.ndarray:
        if not sequence:
            raise ModelInferenceError("cannot embed an empty sequence with ProtT5")
        if self._model is None:
            self.load()
        windows = compute_windows(
            len(sequence),
            max_residues=self.config.max_residues_per_window,
            overlap=self.config.window_overlap,
        )
        if len(windows) == 1:
            return self._window_matrix(sequence)
        accumulator: ResidueAccumulator | None = None
        for start, end in windows:
            matrix = self._window_matrix(sequence[start:end])
            if accumulator is None:
                accumulator = ResidueAccumulator(len(sequence), matrix.shape[1])
            accumulator.add(start, matrix)
        assert accumulator is not None
        return accumulator.finalize()

    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        matrix = self._residue_matrix(sequence)
        windows = compute_windows(
            len(sequence),
            max_residues=self.config.max_residues_per_window,
            overlap=self.config.window_overlap,
        )
        vector = matrix.max(axis=0) if self.config.pooling == "max" else matrix.mean(axis=0)
        metadata = self.model_metadata()
        return EmbeddingResult(
            vector=np.asarray(vector, dtype=np.float32),
            residue_embeddings=matrix if self.config.save_residue_embeddings else None,
            window_boundaries=windows,
            is_chunked=len(windows) > 1,
            pooling=self.config.pooling,
            layer_index=self.config.layer or metadata.num_layers,
            dimension=int(vector.shape[0]),
        )

    def embed_residue_matrix(self, sequence: str) -> np.ndarray:
        return self._residue_matrix(sequence)
