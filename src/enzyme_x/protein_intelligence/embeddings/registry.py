"""Model registry: independent namespaces per model (Phase 2 §6).

ESM-2 checkpoint sizes are registered as distinct models (``esm2-8m`` …
``esm2-3b``) because each checkpoint is a different embedding space: their
vectors are never mixed, and the content-addressed cache keys on the exact
checkpoint id + resolved revision. The generic ``esm2`` name resolves to
the configured/default checkpoint (flagship 650M unless settings override
``protein_model_id``).
"""

from __future__ import annotations

from typing import Any

from enzyme_x.protein_intelligence.embeddings.base import ModelMetadata, ProteinEmbeddingModel
from enzyme_x.protein_intelligence.embeddings.config import (
    DEFAULT_MODEL_ID,
    EmbeddingModelConfig,
)

_ESM2_LICENCE = "MIT"
_ESM2_CITATION = "Lin et al., Science 2023 (ESM-2)"


def _esm2_variant(
    name: str,
    model_id: str,
    *,
    parameters: str,
    layers: int,
    hidden_size: int,
    note: str = "",
) -> dict:
    return {
        "model_name": name,
        "model_id": model_id,
        "licence": _ESM2_LICENCE,
        "citation": _ESM2_CITATION,
        "description": (
            f"ESM-2 {parameters} ({layers} layers, {hidden_size}-dim) protein "
            f"language model via HF Transformers adapter.{note}"
        ),
        "implemented": True,
        "parameters": parameters,
        "layers": layers,
        "hidden_size": hidden_size,
    }


MODEL_DEFINITIONS: dict[str, dict] = {
    "esm2": _esm2_variant(
        "esm2",
        DEFAULT_MODEL_ID,
        parameters="650M",
        layers=33,
        hidden_size=1280,
        note=" Default checkpoint (flagship ESM-2; follows protein_model_id settings).",
    ),
    "esm2-650m": _esm2_variant(
        "esm2-650m",
        "facebook/esm2_t33_650M_UR50D",
        parameters="650M",
        layers=33,
        hidden_size=1280,
        note=" Flagship ESM-2 checkpoint.",
    ),
    "esm2-150m": _esm2_variant(
        "esm2-150m",
        "facebook/esm2_t30_150M_UR50D",
        parameters="150M",
        layers=30,
        hidden_size=640,
        note=" Good CPU/GPU balance for large batches.",
    ),
    "esm2-35m": _esm2_variant(
        "esm2-35m",
        "facebook/esm2_t12_35M_UR50D",
        parameters="35M",
        layers=12,
        hidden_size=480,
    ),
    "esm2-8m": _esm2_variant(
        "esm2-8m",
        "facebook/esm2_t6_8M_UR50D",
        parameters="8M",
        layers=6,
        hidden_size=320,
        note=" Smallest checkpoint; fast smoke tests on CPU.",
    ),
    "esm2-3b": _esm2_variant(
        "esm2-3b",
        "facebook/esm2_t36_3B_UR50D",
        parameters="3B",
        layers=36,
        hidden_size=2560,
        note=" Largest ESM-2; GPU-class memory (multi-GB weights), not CPU-friendly.",
    ),
    "prot_t5": {
        "model_name": "prot_t5",
        "model_id": "Rostlab/prot_t5_xl_uniref50",
        "licence": "Apache-2.0",
        "citation": "Elnaggar et al., IEEE TPAMI 2022 (ProtTrans)",
        "description": (
            "ProtT5-XL (3B parameters, 24 layers, 1024-dim) T5 encoder via HF "
            "Transformers. Alternative embedding space to ESM-2; CPU-heavy."
        ),
        "implemented": True,
        "parameters": "3B",
        "layers": 24,
        "hidden_size": 1024,
    },
    "saprot": {
        "model_name": "saprot",
        "model_id": "westlake-repl/SaProt-650M-AF2",
        "licence": "MIT",
        "citation": "Su et al., ICLR 2024 (SaProt)",
        "description": (
            "SaProt-650M structure-aware PLM (33 layers, 1280-dim). Requires one "
            "Foldseek 3Di token per residue (ENZYME_X_SAPROT_TOKENS_FILE); "
            "sequence-only embedding is refused."
        ),
        "implemented": True,
        "parameters": "650M",
        "layers": 33,
        "hidden_size": 1280,
    },
    "saprot-35m": {
        "model_name": "saprot-35m",
        "model_id": "westlake-repl/SaProt-35M-AF2",
        "licence": "MIT",
        "citation": "Su et al., ICLR 2024 (SaProt)",
        "description": (
            "SaProt-35M structure-aware PLM (12 layers, 480-dim). Requires "
            "Foldseek 3Di tokens per residue, as with saprot."
        ),
        "implemented": True,
        "parameters": "35M",
        "layers": 12,
        "hidden_size": 480,
    },
    "fixture-test": {
        "model_name": "fixture-test",
        "model_id": "enzyme-x/fixture-test-v0",
        "licence": "not-applicable-test-fixture",
        "citation": "None — procedural test double, not a scientific model.",
        "description": (
            "Deterministic offline test double for CI/demos. NOT a protein language model."
        ),
        "implemented": True,
    },
}

_ESM2_NAMES = {"esm2", "esm2-3b", "esm2-8m", "esm2-35m", "esm2-150m", "esm2-650m"}


def list_model_definitions() -> list[dict]:
    return [dict(v) for v in MODEL_DEFINITIONS.values()]


def get_model_definition(model_key: str) -> dict | None:
    key = model_key.lower()
    if key in MODEL_DEFINITIONS:
        return dict(MODEL_DEFINITIONS[key])
    for definition in MODEL_DEFINITIONS.values():
        if definition["model_id"].lower() == key or definition["model_name"].lower() == key:
            return dict(definition)
    return None


def create_embedding_model(
    model_key: str = "esm2",
    config: EmbeddingModelConfig | None = None,
) -> ProteinEmbeddingModel:
    """Factory returning the adapter for ``model_key`` (lazy; no load yet).

    Checkpoint resolution:

    - An explicit variant (``esm2-8m`` … ``esm2-3b``, or a full checkpoint
      id such as ``facebook/esm2_t30_150M_UR50D``) selects that checkpoint
      regardless of the settings-derived ``model_id``.
    - The generic ``esm2`` name respects the supplied config's ``model_id``
      (settings/env), which defaults to the flagship 650M checkpoint.
    """
    definition = get_model_definition(model_key)
    if definition is None:
        raise ValueError(
            f"unknown protein model {model_key!r}; available: {sorted(MODEL_DEFINITIONS)}"
        )
    if config is None:
        effective = EmbeddingModelConfig(
            model_name=definition["model_name"], model_id=definition["model_id"]
        )
    elif definition["model_name"] in _ESM2_NAMES and model_key.lower() != "esm2":
        effective = config.model_copy(
            update={
                "model_name": definition["model_name"],
                "model_id": definition["model_id"],
            }
        )
    elif definition["model_name"] not in _ESM2_NAMES:
        # Advanced backends (ProtT5/SaProt): adopt the definition's model_id
        # when the config still carries the ESM-2 default; an explicit
        # --model-id override is always respected.
        updates: dict[str, Any] = {"model_name": definition["model_name"]}
        if config.model_id == DEFAULT_MODEL_ID:
            updates["model_id"] = definition["model_id"]
        effective = config.model_copy(update=updates)
    else:
        effective = (
            config
            if config.model_name == definition["model_name"]
            else config.model_copy(update={"model_name": definition["model_name"]})
        )
    if definition["model_name"] == "fixture-test":
        from enzyme_x.protein_intelligence.embeddings.fixture import FixtureEmbeddingModel

        return FixtureEmbeddingModel(effective)
    if definition["model_name"] in _ESM2_NAMES:
        from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

        return ESM2Adapter(effective)
    if definition["model_name"].startswith("prot_t5"):
        from enzyme_x.protein_intelligence.embeddings.prott5 import ProtT5Adapter

        return ProtT5Adapter(effective)
    if definition["model_name"].startswith("saprot"):
        from enzyme_x.protein_intelligence.embeddings.saprot import SaProtAdapter

        return SaProtAdapter(effective)
    raise ValueError(f"model {model_key!r} is registered but not implemented")  # pragma: no cover


def definition_metadata(model_key: str) -> ModelMetadata:
    definition = get_model_definition(model_key)
    if definition is None:
        raise ValueError(f"unknown protein model {model_key!r}")
    return ModelMetadata(
        model_name=definition["model_name"],
        model_id=definition["model_id"],
        licence=definition["licence"],
        citation=definition["citation"],
        limitations=[definition["description"]],
    )
