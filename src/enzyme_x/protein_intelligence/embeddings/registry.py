"""Model registry: independent namespaces per model (Phase 2 §6)."""

from __future__ import annotations

from enzyme_x.protein_intelligence.embeddings.base import ModelMetadata, ProteinEmbeddingModel
from enzyme_x.protein_intelligence.embeddings.config import (
    DEFAULT_MODEL_ID,
    EmbeddingModelConfig,
)

MODEL_DEFINITIONS: dict[str, dict] = {
    "esm2": {
        "model_name": "esm2",
        "model_id": DEFAULT_MODEL_ID,
        "licence": "MIT",
        "citation": "Lin et al., Science 2023 (ESM-2)",
        "description": "ESM-2 8M (t6) protein language model — Phase 2 default checkpoint.",
        "implemented": True,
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
    """Factory returning the adapter for ``model_key`` (lazy; no load yet)."""
    definition = get_model_definition(model_key)
    if definition is None:
        raise ValueError(
            f"unknown protein model {model_key!r}; available: {sorted(MODEL_DEFINITIONS)}"
        )
    effective = config or EmbeddingModelConfig(
        model_name=definition["model_name"], model_id=definition["model_id"]
    )
    if definition["model_name"] == "fixture-test":
        from enzyme_x.protein_intelligence.embeddings.fixture import FixtureEmbeddingModel

        return FixtureEmbeddingModel(effective)
    if definition["model_name"] == "esm2":
        from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

        return ESM2Adapter(effective)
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
