"""Enumerations used across the Enzyme-X scientific data model.

These categories are explicitly distinct and must never be collapsed:

* ``EXPERIMENTAL``        — experimentally observed.
* ``CURATED``             — curated database association.
* ``COMPUTATIONAL``       — computational prediction.
* ``LITERATURE_ASSERTION``— literature assertion without directly retrieved
  experimental details.
* ``UNKNOWN``             — unknown or insufficient evidence.
"""

from __future__ import annotations

from enum import Enum


class EvidenceType(str, Enum):
    """Evidence classification for a scientific claim or measurement."""

    EXPERIMENTAL = "experimental"
    CURATED = "curated"
    COMPUTATIONAL = "computational"
    LITERATURE_ASSERTION = "literature_assertion"
    UNKNOWN = "unknown"

    @classmethod
    def from_label(cls, value: object) -> EvidenceType:
        if value is None:
            return cls.UNKNOWN
        if isinstance(value, EvidenceType):
            return value
        text = str(value).strip().lower()
        mapping = {
            "experimental": cls.EXPERIMENTAL,
            "experiment": cls.EXPERIMENTAL,
            "measured": cls.EXPERIMENTAL,
            "curated": cls.CURATED,
            "database": cls.CURATED,
            "database_association": cls.CURATED,
            "computational": cls.COMPUTATIONAL,
            "prediction": cls.COMPUTATIONAL,
            "predicted": cls.COMPUTATIONAL,
            "inferred": cls.COMPUTATIONAL,
            "literature": cls.LITERATURE_ASSERTION,
            "literature_assertion": cls.LITERATURE_ASSERTION,
            "assertion": cls.LITERATURE_ASSERTION,
            "unknown": cls.UNKNOWN,
            "insufficient": cls.UNKNOWN,
        }
        return mapping.get(text, cls.UNKNOWN)


class ReviewStatus(str, Enum):
    """Human/automated review state for an extracted claim."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    REQUIRES_CLARIFICATION = "requires_clarification"

    @classmethod
    def from_label(cls, value: object) -> ReviewStatus:
        if value is None:
            return cls.PENDING
        if isinstance(value, ReviewStatus):
            return value
        text = str(value).strip().lower()
        mapping = {
            "pending": cls.PENDING,
            "new": cls.PENDING,
            "accepted": cls.ACCEPTED,
            "verified": cls.ACCEPTED,
            "rejected": cls.REJECTED,
            "requires_clarification": cls.REQUIRES_CLARIFICATION,
            "clarification": cls.REQUIRES_CLARIFICATION,
        }
        return mapping.get(text, cls.PENDING)


class ExtractionMethod(str, Enum):
    """How an evidence claim or record was produced."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"
    MANUAL = "manual"
    REPLICATED = "replicated"


class ClaimType(str, Enum):
    """The kind of scientific claim an ``EvidenceClaim`` represents."""

    SUBSTRATE_ACTIVITY = "substrate_activity"
    OLIGOMER_ACTIVITY = "oligomer_activity"
    SUBSTRATE_SPECIFICITY = "substrate_specificity"
    DEGRADATION_PRODUCT = "degradation_product"
    KINETIC_PARAMETER = "kinetic_parameter"
    ENZYME_IDENTITY = "enzyme_identity"
    ORGANISM = "organism"
    ASSAY_CONDITION = "assay_condition"
    PROTEIN_SEQUENCE = "protein_sequence"
    TAXONOMY = "taxonomy"


class PublicationType(str, Enum):
    """Coarse publication-type classification."""

    JOURNAL_ARTICLE = "journal_article"
    REVIEW = "review"
    PREPRINT = "preprint"
    BOOK = "book"
    OTHER = "other"

    @classmethod
    def from_pub_type(cls, value: object) -> PublicationType:
        if not value:
            return cls.OTHER
        text = str(value).lower()
        if "review" in text:
            return cls.REVIEW
        if "preprint" in text:
            return cls.PREPRINT
        if "book" in text:
            return cls.BOOK
        if "article" in text or "journal" in text:
            return cls.JOURNAL_ARTICLE
        return cls.OTHER


class MaterialCategory(str, Enum):
    """Polymer vs oligomer vs monomer/material classification."""

    POLYMER = "polymer"
    OLIGOMER = "oligomer"
    MONOMER = "monomer"
    MODEL_SUBSTRATE = "model_substrate"
    UNKNOWN = "unknown"

    @classmethod
    def from_label(cls, value: object) -> MaterialCategory:
        if not value:
            return cls.UNKNOWN
        text = str(value).strip().lower()
        mapping = {
            "polymer": cls.POLYMER,
            "bulk": cls.POLYMER,
            "film": cls.POLYMER,
            "oligomer": cls.OLIGOMER,
            "monomer": cls.MONOMER,
            "model substrate": cls.MODEL_SUBSTRATE,
            "model": cls.MODEL_SUBSTRATE,
        }
        return mapping.get(text, cls.UNKNOWN)


class EvidenceStatus(str, Enum):
    """Whether a measurement is experimentally reported or inferred."""

    EXPERIMENTAL = "experimental"
    INFERRED = "inferred"
    UNKNOWN = "unknown"

    @classmethod
    def from_label(cls, value: object) -> EvidenceStatus:
        if value is None:
            return cls.UNKNOWN
        if isinstance(value, EvidenceStatus):
            return value
        text = str(value).strip().lower()
        if text in {"experimental", "measured", "reported"}:
            return cls.EXPERIMENTAL
        if text in {"inferred", "computed", "estimated", "predicted"}:
            return cls.INFERRED
        return cls.UNKNOWN


class IngestionStatus(str, Enum):
    """Status of a data source retrieval."""

    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class TransformationVersion(str, Enum):
    """Versioned record-transformation identifiers."""

    PAZY_PROTEIN = "pazy-protein-v1"
    UNIPROT_PROTEIN = "uniprot-protein-v1"
    EUROPEPMC_PUBLICATION = "europepmc-publication-v1"
    PAZY_ASSAY = "pazy-assay-v1"
    PAZY_ASSAY_V42 = "pazy-assay-v4.2-1"
    DETERMINISTIC_EVIDENCE = "deterministic-evidence-v1"
    LLM_EVIDENCE = "llm-evidence-v1"


class FeatureCategory(str, Enum):
    """Feature-origin categories. Embeddings, descriptors, and experimental
    annotations must never be conflated (Phase 2 §9)."""

    SEQUENCE_DESCRIPTOR = "sequence_descriptor"
    PROTEIN_EMBEDDING = "protein_embedding"
    STRUCTURAL_DESCRIPTOR = "structural_descriptor"
    STRUCTURAL_CONFIDENCE = "structural_confidence"
    DATABASE_ANNOTATION = "database_annotation"
    EXPERIMENTAL_ANNOTATION = "experimental_annotation"


class SequenceValidationStatus(str, Enum):
    VALID = "valid"
    VALID_WITH_WARNINGS = "valid_with_warnings"
    INVALID = "invalid"
    UNSUPPORTED = "unsupported"


class StructureSource(str, Enum):
    RCSB_PDB = "rcsb_pdb"
    ALPHAFOLD_DB = "alphafold_db"


class StructureClassification(str, Enum):
    """Experimental vs computationally predicted structures stay distinct."""

    EXPERIMENTAL = "experimental"
    PREDICTED = "predicted"


class ModelExecutionStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


# -- Phase 4: autonomous research ---------------------------------------------------


class ResearchSessionState(str, Enum):
    CREATED = "created"
    INITIALIZING = "initializing"
    AUDITING_KNOWLEDGE = "auditing_knowledge"
    IDENTIFYING_GAPS = "identifying_gaps"
    PLANNING_RESEARCH = "planning_research"
    RETRIEVING_EVIDENCE = "retrieving_evidence"
    EXTRACTING_EVIDENCE = "extracting_evidence"
    VERIFYING_EVIDENCE = "verifying_evidence"
    AUDITING_DATA = "auditing_data"
    UPDATING_KNOWLEDGE = "updating_knowledge"
    EVALUATING_MODELS = "evaluating_models"
    COMPARING_RESULTS = "comparing_results"
    SYNTHESIZING = "synthesizing"
    PAUSED = "paused"
    COMPLETED = "completed"
    COMPLETED_WITH_LIMITATIONS = "completed_with_limitations"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_RESEARCH_STATES = {
    ResearchSessionState.COMPLETED,
    ResearchSessionState.COMPLETED_WITH_LIMITATIONS,
    ResearchSessionState.FAILED,
    ResearchSessionState.CANCELLED,
}


class ResearchIterationResult(str, Enum):
    NEW_EVIDENCE_DISCOVERED = "new_evidence_discovered"
    DATA_QUALITY_IMPROVED = "data_quality_improved"
    KNOWLEDGE_GAP_RESOLVED = "knowledge_gap_resolved"
    PREDICTIVE_PERFORMANCE_IMPROVED = "predictive_performance_improved"
    UNCERTAINTY_REDUCED = "uncertainty_reduced"
    CONTRADICTION_IDENTIFIED = "contradiction_identified"
    INCONCLUSIVE = "inconclusive"
    NO_MEANINGFUL_PROGRESS = "no_meaningful_progress"


class KnowledgeGapCategory(str, Enum):
    PROTEIN = "protein"
    EXPERIMENTAL_DATA = "experimental_data"
    MACHINE_LEARNING = "machine_learning"
    LITERATURE = "literature"


class KnowledgeGapStatus(str, Enum):
    IDENTIFIED = "identified"
    UNDER_INVESTIGATION = "under_investigation"
    RESOLVED = "resolved"
    PARTIALLY_RESOLVED = "partially_resolved"
    UNRESOLVED = "unresolved"
    ARCHIVED = "archived"


class ResearchQuestionStatus(str, Enum):
    PROPOSED = "proposed"
    PLANNED = "planned"
    EXECUTED = "executed"
    ANSWERED = "answered"
    INCONCLUSIVE = "inconclusive"
    ARCHIVED = "archived"


class CandidateClaimStatus(str, Enum):
    DISCOVERED = "discovered"
    PENDING_VERIFICATION = "pending_verification"
    VERIFIED = "verified"
    APPROVED = "approved"
    REJECTED = "rejected"
    CONTRADICTORY = "contradictory"
    INSUFFICIENT_INFORMATION = "insufficient_information"
    SUPERSEDED = "superseded"


class EvidenceCategory(str, Enum):
    """What the source actually supports (not a universal quality ranking)."""

    DIRECT_MEASUREMENT = "directly_retrieved_measurement"
    PRIMARY_EXPERIMENTAL = "primary_publication_experimental"
    CURATED_DATABASE = "curated_database"
    SECONDARY_LITERATURE = "secondary_literature"
    COMPUTATIONAL_PREDICTION = "computational_prediction"
    MODEL_HYPOTHESIS = "model_generated_hypothesis"
    UNKNOWN = "unknown"


class HypothesisStatus(str, Enum):
    PROPOSED = "proposed"
    UNDER_INVESTIGATION = "under_investigation"
    SUPPORTED_BY_EXISTING_EVIDENCE = "supported_by_existing_evidence"
    CONTRADICTED = "contradicted"
    INCONCLUSIVE = "inconclusive"
    REQUIRES_EXPERIMENTAL_VALIDATION = "requires_experimental_validation"
    ARCHIVED = "archived"


class AgentRole(str, Enum):
    SUPERVISOR = "supervisor"
    RESEARCHER = "researcher"
    PROTEIN_ANALYST = "protein_analyst"
    EXTRACTOR = "extractor"
    CRITIC = "critic"
    AUDITOR = "auditor"
    PREDICTOR = "predictor"
    SYNTHESIZER = "synthesizer"


class ResearchTaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class AgentExecutionStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    INVALID_OUTPUT = "invalid_output"


class ReviewAction(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    NEEDS_CLARIFICATION = "needs_clarification"
    CONTRADICTORY = "contradictory"
    DEFERRED = "deferred"


class ProposalStatus(str, Enum):
    PROPOSED = "proposed"
    UNDER_REVIEW = "under_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    APPLIED = "applied"
    SUPERSEDED = "superseded"


# -- Phase 5+6: knowledge graph, active learning, evidence integration ----------


class GraphEvidenceStatus(str, Enum):
    """How a graph relationship is supported (never conflated)."""

    DIRECT = "direct"  # curated/direct database relationship
    EXPERIMENTAL = "experimental"  # experimentally supported
    LITERATURE = "literature"  # literature-extracted
    COMPUTATIONAL = "computational"  # computationally inferred
    HYPOTHESIS = "hypothesis"  # model/research-generated hypothesis
    UNKNOWN = "unknown"


class GraphSyncStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"


class AcquisitionStrategy(str, Enum):
    UNCERTAINTY = "uncertainty"
    DIVERSITY = "diversity"
    CLUSTER = "cluster"
    GAP_DRIVEN = "gap_driven"
    COMMITTEE = "committee"
    COMBINED = "combined"
    PARETO = "pareto"
    EXPECTED_IMPROVEMENT = "expected_improvement"
    COST_AWARE = "cost_aware"
    RANDOM = "random"


class RecommendationReviewAction(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    DEFERRED = "deferred"
    ALREADY_INVESTIGATED = "already_investigated"


class EvidenceImportStatus(str, Enum):
    IMPORTED = "imported"
    PENDING_VALIDATION = "pending_validation"
    PENDING_REVIEW = "pending_review"
    VALIDATED = "validated"
    REJECTED = "rejected"
    PROMOTED = "promoted"
    FAILED = "failed"


class EvidenceRecordStatus(str, Enum):
    IMPORTED = "imported"
    PENDING_VALIDATION = "pending_validation"
    PENDING_REVIEW = "pending_review"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DUPLICATE = "duplicate"
    CONTRADICTORY = "contradictory"
    INCOMPLETE = "incomplete"
