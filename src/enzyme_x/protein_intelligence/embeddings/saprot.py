"""SaProt adapter (structure-aware embedding backend).

SaProt (Su et al., ICLR 2024) embeds a protein from its sequence plus
Foldseek 3Di structural tokens: input text is ``<sequence>#<3Di tokens>``
with one 3Di token per residue. This adapter refuses to run without
tokens for the requested sequence — a sequence-only fallback would
silently produce a different (non structure-aware) representation, so
there is none. Tokens come from an accession-keyed TSV file
(``ENZYME_X_SAPROT_TOKENS_FILE`` / ``--saprot-tokens-file``) produced
externally, e.g. by running Foldseek over structure files.

Weights load lazily via Hugging Face ``AutoModel``. Upstream SaProt
checkpoints may require custom modeling code: ``trust_remote_code``
defaults to **False** and must be enabled explicitly
(``ENZYME_X_SAPROT_TRUST_REMOTE_CODE=1``) by the operator.
"""

from __future__ import annotations

from pathlib import Path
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

SAPROT_LICENCE = "MIT"
SAPROT_CITATION = (
    "Su, J. et al. Saprot: Protein Language Modeling with Structure-aware Vocabulary. ICLR (2024)."
)
SAPROT_LIMITATIONS = [
    "SaProt embeddings are computational representations, not experimental activity measurements.",
    (
        "Requires one Foldseek 3Di structure token per residue for the exact "
        "sequence; sequence-only embedding is refused (no silent fallback)."
    ),
    (
        "Upstream checkpoints may ship custom modeling code; loading uses "
        "trust_remote_code=False unless the operator opts in explicitly."
    ),
]

_HEADER_NAMES = {"accession", "uniprot_accession", "protein_accession", "id"}


def load_tokens_file(path: Path) -> dict[str, str]:
    """Load an accession -> 3Di-tokens TSV (tab/whitespace separated).

    Blank lines and ``#`` comments are skipped; a header row whose first
    cell names an accession column is skipped. Tokens must be a single
    whitespace-free string per accession.
    """
    tokens: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        accession, token_string = parts[0], parts[1]
        if accession.lower() in _HEADER_NAMES and not tokens:
            continue
        tokens[accession] = token_string
    return tokens


class SaProtAdapter(ProteinEmbeddingModel):
    """Lazy Hugging Face SaProt adapter (structure-aware)."""

    def __init__(self, config: EmbeddingModelConfig | None = None) -> None:
        self.config = config or EmbeddingModelConfig(model_name="saprot")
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
    ) -> SaProtAdapter:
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
            "trust_remote_code": self.config.trust_remote_code,
        }
        if self.config.revision:
            kwargs["revision"] = self.config.revision
        logger.info(
            "loading SaProt model %s (revision=%s, device=%s, dtype=%s, trust_remote_code=%s)",
            self.config.model_id,
            self.config.revision or "latest",
            device,
            self._dtype_name,
            self.config.trust_remote_code,
        )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id, **kwargs)
            self._model = AutoModel.from_pretrained(
                self.config.model_id, torch_dtype=dtype, **kwargs
            )
        except Exception as exc:  # noqa: BLE001 - structured, actionable errors
            hint = ""
            if "trust_remote_code" in str(exc) and not self.config.trust_remote_code:
                hint = (
                    " This checkpoint appears to require custom modeling code; "
                    "set ENZYME_X_SAPROT_TRUST_REMOTE_CODE=1 to allow "
                    "trust_remote_code=True (only for checkpoints you trust)."
                )
            raise ModelLoadError(
                f"failed to load SaProt model {self.config.model_id!r}: {exc}.{hint}"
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
            hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "d_model", None)
            layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "num_layers", None)
        return ModelMetadata(
            model_name=self.config.model_name,
            model_id=self.config.model_id,
            model_revision=self._resolved_revision or self.config.revision,
            tokenizer_id=self.config.model_id,
            tokenizer_revision=self._resolved_revision or self.config.revision,
            licence=SAPROT_LICENCE,
            citation=SAPROT_CITATION,
            checkpoint_filename=None,
            hidden_size=hidden,
            num_layers=layers,
            max_residues_single_window=self.config.max_residues_per_window,
            device=self._device or self.config.device,
            dtype=self._dtype_name or self.config.dtype,
            model_type="structure_aware_protein_language_model",
            limitations=list(SAPROT_LIMITATIONS),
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
    def _tokens_for(self, sequence: str) -> str:
        tokens_map = self.config.structure_tokens or {}
        tokens = tokens_map.get(sequence)
        if not tokens:
            raise ModelInferenceError(
                "SaProt requires Foldseek 3Di structure tokens for this exact "
                "sequence, but none were provided. Supply them via "
                "ENZYME_X_SAPROT_TOKENS_FILE (accession<TAB>tokens TSV) or "
                "--saprot-tokens-file; refusing a sequence-only fallback."
            )
        if len(tokens) != len(sequence):
            raise ModelInferenceError(
                f"SaProt structure tokens length {len(tokens)} != sequence length "
                f"{len(sequence)}; tokens must align 1:1 with residues"
            )
        return tokens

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
            raise ModelInferenceError("SaProt model produced no last_hidden_state")
        if hasattr(hidden, "detach"):
            hidden = hidden.detach().cpu().numpy()
        arr = np.asarray(hidden)
        if arr.ndim == 3:
            arr = arr[0]
        return arr

    def _window_matrix(self, window_sequence: str, window_tokens: str) -> np.ndarray:
        text = f"{window_sequence}#{window_tokens}"
        if self._torch is not None and not self._injected:
            torch = self._torch
            device = self._device or self.resolve_device()
            encoded = self._tokenizer(
                [text], add_special_tokens=True, padding="longest", return_tensors="pt"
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
            encoded = self._tokenizer([text], add_special_tokens=True, padding="longest")
            outputs = self._model(
                input_ids=encoded["input_ids"], attention_mask=encoded.get("attention_mask")
            )
        hidden = self._hidden_numpy(outputs)
        # SaProt tokenizers prepend a BOS/CLS token; residues follow it.
        rows = hidden[1 : 1 + len(window_sequence)]
        if rows.ndim != 2 or rows.shape[0] < len(window_sequence):
            raise ModelInferenceError(
                f"SaProt returned hidden shape {hidden.shape} for "
                f"{len(window_sequence)} residues; refusing to guess alignment"
            )
        return np.asarray(rows, dtype=np.float32)

    def _residue_matrix(self, sequence: str) -> np.ndarray:
        if not sequence:
            raise ModelInferenceError("cannot embed an empty sequence with SaProt")
        if self._model is None:
            self.load()
        tokens = self._tokens_for(sequence)
        windows = compute_windows(
            len(sequence),
            max_residues=self.config.max_residues_per_window,
            overlap=self.config.window_overlap,
        )
        if len(windows) == 1:
            return self._window_matrix(sequence, tokens)
        accumulator: ResidueAccumulator | None = None
        for start, end in windows:
            matrix = self._window_matrix(sequence[start:end], tokens[start:end])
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
