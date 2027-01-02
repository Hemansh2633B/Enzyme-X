"""Feature-group configurations (Phase 3 §6.5) — ablation by design."""

from __future__ import annotations

from pydantic import BaseModel, Field

from enzyme_x.prediction.data.conditions import (
    CONDITION_CATEGORICAL_FEATURES,
    CONDITION_NUMERIC_FEATURES,
)
from enzyme_x.simulation.ensemble import ensemble_feature_names
from enzyme_x.simulation.features import FEATURE_NAMES as SIMULATION_FEATURE_NAMES

BLOCK_CONDITIONS = "conditions"
BLOCK_DESCRIPTORS = "descriptors"
BLOCK_EMBEDDING = "embedding"
BLOCK_STRUCTURE = "structure"
BLOCK_SIMULATION = "simulation"
BLOCK_ENSEMBLE = "ensemble"


class FeatureConfiguration(BaseModel):
    id: str
    name: str
    description: str = ""
    blocks: list[str] = Field(default_factory=list)
    # Sprint 5 (§19) registry metadata — all additive/optional.
    embedding_model: str | None = None  # required embedding checkpoint family, if any
    required_blocks: list[str] = Field(default_factory=list)
    optional_blocks: list[str] = Field(default_factory=list)
    missing_value_policy: str = (
        "median imputation inside each training fold (pipeline-level); "
        "absent blocks are reported, never zero-filled at assembly time"
    )
    preprocessing_note: str = (
        "standardisation/PCA/feature selection are fit inside training folds only"
    )


FEATURE_CONFIGURATIONS: dict[str, FeatureConfiguration] = {
    "A_conditions_only": FeatureConfiguration(
        id="A_conditions_only",
        name="A — experimental conditions only",
        description=(
            "Assay conditions (temperature, pH, duration, loadings, method) plus "
            "row-wise derived interactions; no fitted statistics are used."
        ),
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
    # Simulation is opt-in: existing A–H runs keep their original feature set.
    "I_simulation": FeatureConfiguration(
        id="I_simulation",
        name="I — simulation mechanistic features",
        description="Versioned computational predictions with explicit availability masks.",
        blocks=[BLOCK_SIMULATION],
        optional_blocks=[BLOCK_SIMULATION],
        missing_value_policy=(
            "only sim_* values are model inputs; missing values remain NaN. "
            "sim_available/sim_missing flags stay in row/artifact metadata, not the matrix; "
            "no zero imputation at assembly time"
        ),
    ),
    # Ensemble dispersion is a separate opt-in block; counts and masks are
    # metadata, not additional learned features.
    "J_ensemble_dispersion": FeatureConfiguration(
        id="J_ensemble_dispersion",
        name="J — ensemble dispersion",
        description="Schema-v2 ensemble mean and sample-SD computational predictions.",
        blocks=[BLOCK_ENSEMBLE],
        optional_blocks=[BLOCK_ENSEMBLE],
        missing_value_policy=(
            "only ensemble mean/SD values are model inputs; missing values remain NaN. "
            "Counts, availability flags and provenance stay in row/artifact metadata"
        ),
    ),
}


def get_feature_configuration(config_id: str) -> FeatureConfiguration | None:
    return FEATURE_CONFIGURATIONS.get(config_id)


def list_feature_configurations() -> list[FeatureConfiguration]:
    return list(FEATURE_CONFIGURATIONS.values())


# Structural feature keys (kept namespace-separated: pLDDT vs B-factor).
STRUCTURE_FEATURES = ["structure_coverage", "mean_plddt", "bfactor_mean"]
# Canonical row/artifact metadata key names.  These are deliberately not model
# matrix columns; only the sim_* values in assemble_matrix are learned inputs.
SIMULATION_AVAILABILITY_FEATURES = [f"sim_available_{name}" for name in SIMULATION_FEATURE_NAMES]
SIMULATION_MISSING_FEATURES = [f"sim_missing_{name}" for name in SIMULATION_FEATURE_NAMES]
CONDITION_FEATURES = CONDITION_NUMERIC_FEATURES + CONDITION_CATEGORICAL_FEATURES


# -- Sprint 5 (§19) feature-configuration registry ------------------------------
# The A–H legacy configurations above remain valid ids. The entries below name
# the exact fusion questions of §19 so runs/audits can cite them verbatim.
# ``embedding_model`` records the checkpoint family the embedding block must
# come from; a dataset built with a different checkpoint does NOT satisfy the
# configuration (availability then reports the mismatch instead of mixing).

FUSION_CONFIGURATIONS: dict[str, FeatureConfiguration] = {
    "cfg_descriptors_only": FeatureConfiguration(
        id="cfg_descriptors_only",
        name="Physicochemical descriptors only",
        blocks=[BLOCK_DESCRIPTORS],
    ),
    "cfg_esm2_only": FeatureConfiguration(
        id="cfg_esm2_only",
        name="ESM-2 embeddings only",
        blocks=[BLOCK_EMBEDDING],
        embedding_model="esm2",
    ),
    "cfg_esmc_only": FeatureConfiguration(
        id="cfg_esmc_only",
        name="ESMC embeddings only",
        blocks=[BLOCK_EMBEDDING],
        embedding_model="esmc",
    ),
    "cfg_esm3_only": FeatureConfiguration(
        id="cfg_esm3_only",
        name="ESM3-open representations only",
        blocks=[BLOCK_EMBEDDING],
        embedding_model="esm3-open",
    ),
    "cfg_prott5_only": FeatureConfiguration(
        id="cfg_prott5_only",
        name="ProtT5 embeddings only",
        blocks=[BLOCK_EMBEDDING],
        embedding_model="prot_t5",
    ),
    "cfg_saprot_only": FeatureConfiguration(
        id="cfg_saprot_only",
        name="SaProt embeddings only",
        blocks=[BLOCK_EMBEDDING],
        embedding_model="saprot",
    ),
    "cfg_structure_only": FeatureConfiguration(
        id="cfg_structure_only",
        name="Structural features only",
        blocks=[BLOCK_STRUCTURE],
    ),
    "cfg_conditions_only": FeatureConfiguration(
        id="cfg_conditions_only",
        name="Experimental context only (including row-wise derived interactions)",
        description=(
            "Conditions-only arm includes canonical v3 fields and row-wise derived "
            "interactions; imputation remains inside training folds."
        ),
        blocks=[BLOCK_CONDITIONS],
    ),
    "cfg_sequence_descriptors": FeatureConfiguration(
        id="cfg_sequence_descriptors",
        name="Sequence (embedding) + physicochemical descriptors",
        blocks=[BLOCK_EMBEDDING, BLOCK_DESCRIPTORS],
        required_blocks=[BLOCK_EMBEDDING],
        optional_blocks=[BLOCK_DESCRIPTORS],
    ),
    "cfg_sequence_structure": FeatureConfiguration(
        id="cfg_sequence_structure",
        name="Sequence (embedding) + structure",
        blocks=[BLOCK_EMBEDDING, BLOCK_STRUCTURE],
        required_blocks=[BLOCK_EMBEDDING, BLOCK_STRUCTURE],
    ),
    "cfg_sequence_conditions": FeatureConfiguration(
        id="cfg_sequence_conditions",
        name="Sequence (embedding) + experimental context",
        blocks=[BLOCK_EMBEDDING, BLOCK_CONDITIONS],
        required_blocks=[BLOCK_EMBEDDING],
        optional_blocks=[BLOCK_CONDITIONS],
    ),
    "cfg_sequence_structure_conditions": FeatureConfiguration(
        id="cfg_sequence_structure_conditions",
        name="Sequence (embedding) + structure + experimental context",
        blocks=[BLOCK_EMBEDDING, BLOCK_STRUCTURE, BLOCK_CONDITIONS],
        required_blocks=[BLOCK_EMBEDDING],
        optional_blocks=[BLOCK_STRUCTURE, BLOCK_CONDITIONS],
    ),
    "cfg_full_multimodal": FeatureConfiguration(
        id="cfg_full_multimodal",
        name="Combined multimodal representation (all blocks)",
        blocks=[BLOCK_EMBEDDING, BLOCK_DESCRIPTORS, BLOCK_CONDITIONS, BLOCK_STRUCTURE],
        required_blocks=[BLOCK_EMBEDDING],
        optional_blocks=[BLOCK_DESCRIPTORS, BLOCK_CONDITIONS, BLOCK_STRUCTURE],
    ),
}

FEATURE_CONFIGURATIONS.update(FUSION_CONFIGURATIONS)


def _embedding_family(model_name: str | None) -> str | None:
    if not model_name:
        return None
    lowered = model_name.lower()
    for family in ("esmc", "esm3", "saprot", "prot_t5", "prott5"):
        if lowered.startswith(family):
            return "prot_t5" if family == "prott5" else family
    if lowered.startswith("esm2") or lowered.startswith("esm-2"):
        return "esm2"
    return lowered.split("-")[0]


def describe_configuration(
    config_id: str,
    rows: list[dict],
    *,
    embedding_model_name: str | None = None,
) -> dict:
    """Availability/dimension/coverage report for one configuration on rows.

    "Available" requires every required block to be populated on at least
    one row and (when the configuration names an embedding model family)
    the dataset's embedding checkpoint to match that family.
    """
    config = FEATURE_CONFIGURATIONS.get(config_id)
    if config is None:
        raise KeyError(f"unknown feature configuration {config_id!r}")
    n = len(rows)
    block_stats: dict[str, dict] = {}
    for block_key in (
        "conditions",
        "descriptors",
        "embedding",
        "structure",
        "simulation",
        "ensemble",
    ):
        present = 0
        for row in rows:
            value = row.get(block_key)
            if block_key in {"structure", "simulation"}:
                # Availability/mask flags and provenance are metadata, not
                # evidence of a populated feature block.
                value = any(
                    isinstance(item, (int, float)) and not isinstance(item, bool)
                    for item in (value or {}).values()
                )
            elif block_key == "ensemble":
                dispersion_names = set(ensemble_feature_names([row]))
                value = any(
                    key.endswith((".mean", ".sd"))
                    and key[len("ensemble_") :].rsplit(".", 1)[0] in dispersion_names
                    and isinstance(item, (int, float))
                    and not isinstance(item, bool)
                    for key, item in (value or {}).items()
                    if key.startswith("ensemble_")
                )
            if value:
                present += 1
        block_stats[block_key] = {
            "rows_present": present,
            "coverage_fraction": round(present / n, 4) if n else 0.0,
        }
    embedding_dim = None
    for row in rows:
        vec = row.get("embedding")
        if vec is not None:
            try:
                embedding_dim = len(vec)
                break
            except TypeError:
                continue
    required = config.required_blocks or list(config.blocks)
    reasons: list[str] = []
    for block in required:
        if block_stats.get(block, {}).get("rows_present", 0) == 0:
            reasons.append(f"required block {block!r} absent from all rows")
    family = _embedding_family(embedding_model_name)
    if config.embedding_model and BLOCK_EMBEDDING in config.blocks:
        if embedding_model_name is None:
            reasons.append(
                f"configuration requires {config.embedding_model!r} embeddings but the "
                "dataset records no embedding model name"
            )
        elif family != config.embedding_model:
            reasons.append(
                f"configuration requires {config.embedding_model!r} embeddings; "
                f"dataset provides {embedding_model_name!r} (spaces are never mixed)"
            )
    return {
        "config_id": config.id,
        "name": config.name,
        "blocks": list(config.blocks),
        "embedding_model_required": config.embedding_model,
        "embedding_model_dataset": embedding_model_name,
        "embedding_dim": embedding_dim,
        "n_rows": n,
        "block_coverage": block_stats,
        "available": not reasons,
        "unavailable_reasons": reasons,
        "missing_value_policy": config.missing_value_policy,
        "preprocessing_note": config.preprocessing_note,
    }
