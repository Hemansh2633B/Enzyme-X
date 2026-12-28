"""Protein-tool operations: reliable, typed connectors over existing capabilities.

The modules here do not re-implement science that Enzyme-X already has. They wrap
it — sequence resolution/validation, embeddings, physicochemical descriptors,
RCSB/AlphaFold retrieval, OpenFold3/Boltz-2/Chai-1 runners, DSSP/FreeSASA/HMMER/
InterProScan/MMseqs2/Foldseek and the model gateway — in one envelope that carries
a structured result, checksummed artefacts, software identity, the parameters and
thresholds actually used, warnings, and a claim class.

``semantics``
    Claim classes, the fixed similarity thresholds with sensitivity reporting, and
    the caveats that keep similarity, homology, function and measurement apart.
``artifacts``
    Content-addressed artefact store with checksum verification on read.
``results``
    :class:`OperationOutcome` — the one shape every operation returns.
``external``
    Tool catalogue: Pfam/HMMER, InterProScan, DSSP, FreeSASA, MMseqs2 search *and
    clustering*, Foldseek search and 3Di token generation.
``dossier``
    The explainable protein dossier with evidence gaps and contradictions.
``candidates``
    PET-scoped, approval-gated design planning (never automatic generation).
"""

from enzyme_x.protein_intelligence.operations.artifacts import (
    ArtifactError,
    ArtifactHandle,
    OperationArtifactStore,
    default_operation_store,
)
from enzyme_x.protein_intelligence.operations.candidates import (
    APPROVED_TASK_DEFINITIONS,
    DesignApproval,
    DesignApprovalRequired,
    DesignConstraintError,
    DesignPlan,
    DesignScopeError,
    DesignScopeViolation,
    DesignTaskDefinition,
    build_design_plan,
    build_sequence_design_requests,
    describe_definitions,
    evaluate_design_target,
    parse_mutations,
    require_approved,
)
from enzyme_x.protein_intelligence.operations.dossier import (
    CitationEntry,
    Contradiction,
    EvidenceGap,
    ProteinDossier,
    SectionClaim,
    build_protein_dossier,
    render_markdown,
)
from enzyme_x.protein_intelligence.operations.external import (
    analyse_secondary_structure,
    analyse_solvent_accessibility,
    annotate_protein_families,
    annotate_protein_interpro,
    cluster_sequences,
    generate_three_di_tokens,
    search_sequence_homologues,
    search_structural_homologues,
    structure_checksum,
    tool_catalogue_status,
)
from enzyme_x.protein_intelligence.operations.results import (
    OperationOutcome,
    OperationStatus,
    detect_software_version,
    failed,
    outcome,
    unavailable,
)
from enzyme_x.protein_intelligence.operations.semantics import (
    CLAIM_LABELS,
    ClaimClass,
    InteractionScope,
    SequenceComparison,
    SequenceRelation,
    SimilarityThresholds,
    classify_relation,
    compare_sequences,
    interpretation_limits,
    material_claim_note,
    structure_claim_class,
)
from enzyme_x.protein_intelligence.operations.service import (
    compute_descriptors,
    compute_structural_features,
    embedding_coverage,
    experimental_assay_context,
    fetch_structure,
    generate_embeddings,
    list_embedding_models,
    list_structures,
    predict_interaction_hypothesis,
    predict_structure_hypothesis,
    resolve_protein,
    resolve_structure_file,
    retrieve_sequence_and_annotation,
)

__all__ = [
    "APPROVED_TASK_DEFINITIONS",
    "CLAIM_LABELS",
    "ArtifactError",
    "ArtifactHandle",
    "CitationEntry",
    "ClaimClass",
    "Contradiction",
    "DesignApproval",
    "DesignApprovalRequired",
    "DesignConstraintError",
    "DesignPlan",
    "DesignScopeError",
    "DesignScopeViolation",
    "DesignTaskDefinition",
    "EvidenceGap",
    "InteractionScope",
    "OperationArtifactStore",
    "OperationOutcome",
    "OperationStatus",
    "ProteinDossier",
    "SectionClaim",
    "SequenceComparison",
    "SequenceRelation",
    "SimilarityThresholds",
    "analyse_secondary_structure",
    "analyse_solvent_accessibility",
    "annotate_protein_families",
    "annotate_protein_interpro",
    "compute_descriptors",
    "compute_structural_features",
    "embedding_coverage",
    "experimental_assay_context",
    "fetch_structure",
    "generate_embeddings",
    "list_embedding_models",
    "list_structures",
    "predict_interaction_hypothesis",
    "predict_structure_hypothesis",
    "resolve_protein",
    "resolve_structure_file",
    "retrieve_sequence_and_annotation",
    "build_design_plan",
    "build_protein_dossier",
    "build_sequence_design_requests",
    "classify_relation",
    "cluster_sequences",
    "compare_sequences",
    "default_operation_store",
    "describe_definitions",
    "detect_software_version",
    "evaluate_design_target",
    "failed",
    "generate_three_di_tokens",
    "interpretation_limits",
    "material_claim_note",
    "outcome",
    "parse_mutations",
    "render_markdown",
    "require_approved",
    "search_sequence_homologues",
    "search_structural_homologues",
    "structure_checksum",
    "structure_claim_class",
    "tool_catalogue_status",
    "unavailable",
]
