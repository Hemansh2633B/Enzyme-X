"""Typed knowledge-graph schema (Phase 5 §2).

Entity types and relationship types are explicit registries. The builder
validates every edge against `RELATIONSHIP_REGISTRY` — ambiguous generic
relationships (bare `RELATED_TO`) are not permitted where a precise type
exists. Evidence status distinguishes direct, experimental, literature,
computational and hypothesis-derived edges.
"""

from __future__ import annotations

from enzyme_x.core.enums import GraphEvidenceStatus

ENTITY_TYPES = frozenset(
    {
        # Biological
        "protein",
        "enzyme_family",
        "organism",
        "taxon",
        "protein_sequence",
        "substrate",
        "polymer",
        "oligomer",
        "degradation_product",
        # Scientific records
        "publication",
        "scientific_claim",
        "experimental_assay",
        "experimental_measurement",
        "experimental_condition",
        "data_source",
        # Computational
        "protein_embedding",
        "protein_feature_set",
        "protein_structure",
        "structural_analysis",
        "regression_model",
        "training_dataset",
        "prediction",
        # Research
        "research_session",
        "research_iteration",
        "research_question",
        "knowledge_gap",
        "research_hypothesis",
        "candidate_claim",
        "dataset_version",
    }
)

# relationship -> (allowed source types, allowed target types, default evidence status)
RELATIONSHIP_REGISTRY: dict[str, tuple[frozenset[str], frozenset[str], GraphEvidenceStatus]] = {
    "BELONGS_TO_ORGANISM": (
        frozenset({"protein"}),
        frozenset({"organism"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "CLASSIFIED_AS_FAMILY": (
        frozenset({"protein"}),
        frozenset({"enzyme_family"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "HAS_SEQUENCE": (
        frozenset({"protein"}),
        frozenset({"protein_sequence"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "HAS_EMBEDDING": (
        frozenset({"protein"}),
        frozenset({"protein_embedding"}),
        GraphEvidenceStatus.COMPUTATIONAL,
    ),
    "HAS_FEATURE_SET": (
        frozenset({"protein"}),
        frozenset({"protein_feature_set"}),
        GraphEvidenceStatus.COMPUTATIONAL,
    ),
    "HAS_STRUCTURE": (
        frozenset({"protein"}),
        frozenset({"protein_structure"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "HAS_STRUCTURAL_ANALYSIS": (
        frozenset({"protein_structure"}),
        frozenset({"structural_analysis"}),
        GraphEvidenceStatus.COMPUTATIONAL,
    ),
    "ASSOCIATED_WITH_SUBSTRATE": (
        frozenset({"protein"}),
        frozenset({"substrate", "polymer", "oligomer"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "CLASSIFIED_AS_MATERIAL": (
        frozenset({"substrate"}),
        frozenset({"polymer", "oligomer"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "DESCRIBED_IN": (
        frozenset({"protein"}),
        frozenset({"publication"}),
        GraphEvidenceStatus.LITERATURE,
    ),
    "INVESTIGATED_IN": (
        frozenset({"protein"}),
        frozenset({"experimental_assay"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "USES_SUBSTRATE": (
        frozenset({"experimental_assay", "experimental_measurement"}),
        frozenset({"substrate", "polymer", "oligomer"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "MEASURES": (
        frozenset({"experimental_assay"}),
        frozenset({"experimental_measurement"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "REPORTS_IN": (
        frozenset({"experimental_measurement", "experimental_assay"}),
        frozenset({"publication"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "HAS_CONDITION": (
        frozenset({"experimental_measurement"}),
        frozenset({"experimental_condition"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "PRODUCES": (
        frozenset({"experimental_measurement", "protein"}),
        frozenset({"degradation_product"}),
        GraphEvidenceStatus.LITERATURE,
    ),
    "MEASURED_ON": (
        frozenset({"experimental_measurement"}),
        frozenset({"protein"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "SUPPORTS": (
        frozenset({"publication", "experimental_measurement"}),
        frozenset({"scientific_claim", "candidate_claim", "experimental_measurement"}),
        GraphEvidenceStatus.LITERATURE,
    ),
    "CONTRADICTS": (
        frozenset({"candidate_claim", "scientific_claim"}),
        frozenset({"candidate_claim", "scientific_claim", "experimental_measurement"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "CANDIDATE_FOR": (
        frozenset({"candidate_claim"}),
        frozenset({"protein", "publication"}),
        GraphEvidenceStatus.HYPOTHESIS,
    ),
    "STAGED_FROM": (
        frozenset({"candidate_claim"}),
        frozenset({"publication"}),
        GraphEvidenceStatus.LITERATURE,
    ),
    "GENERATED_BY": (
        frozenset({"prediction"}),
        frozenset({"regression_model"}),
        GraphEvidenceStatus.COMPUTATIONAL,
    ),
    "CONCERNS_PROTEIN": (
        frozenset(
            {
                "prediction",
                "research_hypothesis",
                "knowledge_gap",
                "candidate_claim",
                "scientific_claim",
            }
        ),
        frozenset({"protein"}),
        GraphEvidenceStatus.COMPUTATIONAL,
    ),
    "USES_DATASET": (
        frozenset({"regression_model", "prediction"}),
        frozenset({"training_dataset", "dataset_version"}),
        GraphEvidenceStatus.COMPUTATIONAL,
    ),
    "TRAINED_ON": (
        frozenset({"regression_model"}),
        frozenset({"training_dataset"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "HAS_PREDICTION": (
        frozenset({"protein"}),
        frozenset({"prediction"}),
        GraphEvidenceStatus.COMPUTATIONAL,
    ),
    "ADDRESSED_BY": (
        frozenset({"knowledge_gap"}),
        frozenset({"research_iteration"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "AFFECTS_QUESTION": (
        frozenset({"knowledge_gap"}),
        frozenset({"research_question"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "PLANNED_IN": (
        frozenset({"research_question"}),
        frozenset({"research_iteration", "research_session"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "BELONGS_TO_SESSION": (
        frozenset(
            {
                "research_iteration",
                "knowledge_gap",
                "research_question",
                "candidate_claim",
                "research_hypothesis",
            }
        ),
        frozenset({"research_session"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "SUPPORTED_BY": (
        frozenset({"research_hypothesis"}),
        frozenset({"scientific_claim", "candidate_claim", "knowledge_gap"}),
        GraphEvidenceStatus.HYPOTHESIS,
    ),
    "CHALLENGED_BY": (
        frozenset({"research_hypothesis"}),
        frozenset({"scientific_claim", "candidate_claim"}),
        GraphEvidenceStatus.HYPOTHESIS,
    ),
    "APPLIED_AS": (
        frozenset({"candidate_claim"}),
        frozenset({"experimental_measurement"}),
        GraphEvidenceStatus.EXPERIMENTAL,
    ),
    "DERIVED_FROM": (
        frozenset({"training_dataset", "dataset_version"}),
        frozenset({"experimental_measurement"}),
        GraphEvidenceStatus.DIRECT,
    ),
    "BELONGS_TO_TAXON": (frozenset({"organism"}), frozenset({"taxon"}), GraphEvidenceStatus.DIRECT),
    "FROM_SOURCE": (
        frozenset({"publication", "protein", "experimental_measurement"}),
        frozenset({"data_source"}),
        GraphEvidenceStatus.DIRECT,
    ),
}


def validate_relationship(
    relationship_type: str, source_type: str, target_type: str
) -> GraphEvidenceStatus:
    """Return the default evidence status or raise ValueError."""
    spec = RELATIONSHIP_REGISTRY.get(relationship_type)
    if spec is None:
        raise ValueError(f"unknown relationship type {relationship_type!r}")
    sources, targets, status = spec
    if source_type not in sources:
        raise ValueError(
            f"{relationship_type} requires source in {sorted(sources)}, got {source_type!r}"
        )
    if target_type not in targets:
        raise ValueError(
            f"{relationship_type} requires target in {sorted(targets)}, got {target_type!r}"
        )
    return status


def relationship_types() -> list[dict[str, object]]:
    return [
        {
            "relationship_type": name,
            "source_types": sorted(sources),
            "target_types": sorted(targets),
            "evidence_status": status.value,
        }
        for name, (sources, targets, status) in sorted(RELATIONSHIP_REGISTRY.items())
    ]
