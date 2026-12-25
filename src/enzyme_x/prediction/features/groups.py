"""Feature-group configurations (Phase 3 §6.5) — ablation by design."""

from __future__ import annotations

from pydantic import BaseModel, Field

from enzyme_x.prediction.data.conditions import (
    CONDITION_CATEGORICAL_FEATURES,
    CONDITION_NUMERIC_FEATURES,
)

BLOCK_CONDITIONS = "conditions"
BLOCK_DESCRIPTORS = "descriptors"
BLOCK_EMBEDDING = "embedding"
BLOCK_STRUCTURE = "structure"


class FeatureConfiguration(BaseModel):
    id: str
    name: str
    description: str = ""
    blocks: list[str] = Field(default_factory=list)


FEATURE_CONFIGURATIONS: dict[str, FeatureConfiguration] = {
    "A_conditions_only": FeatureConfiguration(
        id="A_conditions_only",
        name="A — experimental conditions only",
        description="Assay conditions (temperature, pH, duration, loadings, method).",
        blocks=[BLOCK_CONDITIONS],
    ),
    "B_descriptors_only": FeatureConfiguration(
        id="B_descriptors_only",
        name="B — physicochemical descriptors only",
        description="Phase 2 sequence descriptors only.",
        blocks=[BLOCK_DESCRIPTORS],
    ),
    "C_embedding_only": FeatureConfiguration(
        id="C_embedding_only",
        name="C — ESM-2 embeddings only",
        description="Frozen protein language model embedding only.",
        blocks=[BLOCK_EMBEDDING],
    ),
    "D_structure_only": FeatureConfiguration(
        id="D_structure_only",
        name="D — structural features only",
        description="Coverage / confidence structural descriptors only.",
        blocks=[BLOCK_STRUCTURE],
    ),
    "E_descriptors_conditions": FeatureConfiguration(
        id="E_descriptors_conditions",
        name="E — sequence descriptors + conditions",
        blocks=[BLOCK_DESCRIPTORS, BLOCK_CONDITIONS],
    ),
    "F_embedding_conditions": FeatureConfiguration(
        id="F_embedding_conditions",
        name="F — embeddings + conditions",
        blocks=[BLOCK_EMBEDDING, BLOCK_CONDITIONS],
    ),
    "G_embedding_descriptors_conditions": FeatureConfiguration(
        id="G_embedding_descriptors_conditions",
        name="G — embeddings + descriptors + conditions",
        blocks=[BLOCK_EMBEDDING, BLOCK_DESCRIPTORS, BLOCK_CONDITIONS],
    ),
    "H_all": FeatureConfiguration(
        id="H_all",
        name="H — all eligible features",
        blocks=[
            BLOCK_EMBEDDING,
            BLOCK_DESCRIPTORS,
            BLOCK_CONDITIONS,
            BLOCK_STRUCTURE,
        ],
    ),
}


def get_feature_configuration(config_id: str) -> FeatureConfiguration | None:
    return FEATURE_CONFIGURATIONS.get(config_id)


def list_feature_configurations() -> list[FeatureConfiguration]:
    return list(FEATURE_CONFIGURATIONS.values())


# Structural feature keys (kept namespace-separated: pLDDT vs B-factor).
STRUCTURE_FEATURES = ["structure_coverage", "mean_plddt", "bfactor_mean"]
CONDITION_FEATURES = CONDITION_NUMERIC_FEATURES + CONDITION_CATEGORICAL_FEATURES
