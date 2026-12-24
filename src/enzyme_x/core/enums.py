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
