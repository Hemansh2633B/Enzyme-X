"""Normalized scientific record schemas (Pydantic v2).

These models are the *normalized* internal representation exchanged between
source adapters, ingestion services, extraction, the API, and dataset
exporters. They deliberately preserve original values (reported units,
oligomer-only flags, verification status) and keep missing values as ``None``
— never guessed and never converted to zero.

Raw source payloads are carried alongside records (``raw_payload``) so the
original data can be stored in the provenance table separately from the
normalized record.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enzyme_x.core.enums import (
    ClaimType,
    EvidenceStatus,
    EvidenceType,
    ExtractionMethod,
    MaterialCategory,
    PublicationType,
    ReviewStatus,
)
from enzyme_x.core.identifiers import (
    normalize_accession,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_sequence,
    sequence_length,
    sequence_md5,
    validate_sequence,
)


class NormalizedModel(BaseModel):
    """Base model: strict-ish, allows population by field name."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True, str_strip_whitespace=True)


class SourceLocation(NormalizedModel):
    """Location of evidence inside a publication/dataset, where known."""

    section: str | None = None
    table: str | None = None
    figure: str | None = None
    page: int | None = None
    supplementary: str | None = None
    # Free-form fallback, e.g. "Abstract", "Results and discussion".
    locator: str | None = None


class OrganismRecord(NormalizedModel):
    """Normalized organism record."""

    scientific_name: str | None = None
    common_name: str | None = None
    ncbi_taxonomy_id: int | None = None
    domain: str | None = None
    kingdom: str | None = None
    phylum: str | None = None
    organism_class: str | None = Field(default=None, alias="class_")
    order: str | None = None
    family: str | None = None
    genus: str | None = None
    lineage: list[str] = Field(default_factory=list)
    source: str = "unknown"
    source_id: str | None = None
    source_url: str | None = None
    raw_payload: dict[str, Any] | None = None


class SubstrateRecord(NormalizedModel):
    """Normalized plastic substrate (e.g. PET, PEF, PLA)."""

    name: str
    abbreviation: str | None = None
    material_category: MaterialCategory = MaterialCategory.UNKNOWN
    polymer_classification: str | None = None
    chemical_classification: str | None = None
    source: str = "unknown"
    source_id: str | None = None
    raw_payload: dict[str, Any] | None = None

    @field_validator("abbreviation", mode="before")
    @classmethod
    def _abbr_upper(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper() or None
        return value


class ProteinSubstrateRecord(NormalizedModel):
    """Protein–substrate association, preserving oligomer-only status."""

    substrate: SubstrateRecord
    oligomer_only: bool | None = None
    verified: bool | None = None
    evidence_type: EvidenceType = EvidenceType.CURATED
    supporting_publication_dois: list[str] = Field(default_factory=list)
    supporting_publications: list[PublicationRecord] = Field(default_factory=list)


class ProteinRecord(NormalizedModel):
    """Normalized protein record from PAZy/UniProt/other sources."""

    name: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    sequence: str | None = None
    sequence_md5: str | None = None
    uniprot_accession: str | None = None
    uniprot_id: str | None = None
    accessions: list[str] = Field(default_factory=list)
    gene_names: list[str] = Field(default_factory=list)
    ec_numbers: list[str] = Field(default_factory=list)
    protein_family: str | None = None
    organism: OrganismRecord | None = None
    strain_identifier: str | None = None
    substrates: list[ProteinSubstrateRecord] = Field(default_factory=list)
    verified: bool | None = None
    publications: list[PublicationRecord] = Field(default_factory=list)
    annotations: dict[str, Any] = Field(default_factory=dict)
    external_refs: dict[str, Any] = Field(default_factory=dict)
    source: str = "unknown"
    source_id: str | None = None
    source_url: str | None = None
    raw_payload: dict[str, Any] | None = None
    retrieved_at: datetime | None = None

    @field_validator("sequence", mode="before")
    @classmethod
    def _normalize_seq(cls, value: Any) -> Any:
        return normalize_sequence(value) if isinstance(value, str) else value

    @field_validator("uniprot_accession", mode="before")
    @classmethod
    def _norm_acc(cls, value: Any) -> Any:
        return normalize_accession(value) if isinstance(value, str) else value

    @field_validator("accessions", mode="before")
    @classmethod
    def _norm_accessions(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            out: list[str] = []
            for item in value:
                if isinstance(item, dict):
                    acc = item.get("accession") or item.get("id") or item.get("value")
                else:
                    acc = item
                normalized = normalize_accession(str(acc)) if acc else None
                if normalized and normalized not in out:
                    out.append(normalized)
            return out
        return value

    @field_validator("synonyms", "gene_names", "ec_numbers", mode="before")
    @classmethod
    def _dedupe_str_list(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            out: list[str] = []
            for item in value:
                if isinstance(item, dict):
                    text = item.get("name") or item.get("value") or item.get("fullName")
                else:
                    text = item
                if text is None:
                    continue
                s = str(text).strip()
                if s and s not in out:
                    out.append(s)
            return out
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return value

    @model_validator(mode="after")
    def _sequence_consistency(self) -> ProteinRecord:
        if self.sequence and self.sequence_md5 is None:
            self.sequence_md5 = sequence_md5(self.sequence)
        return self

    @property
    def sequence_length(self) -> int | None:
        return sequence_length(self.sequence)

    def sequence_problems(self) -> list[str]:
        return validate_sequence(self.sequence)


class PublicationRecord(NormalizedModel):
    """Normalized publication record (Europe PMC / PAZy literature)."""

    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    publication_year: int | None = None
    publication_date: datetime | None = None
    abstract: str | None = None
    publication_type: PublicationType = PublicationType.OTHER
    is_open_access: bool | None = None
    full_text_available: bool | None = None
    full_text_url: str | None = None
    source_url: str | None = None
    citation_metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = "unknown"
    source_id: str | None = None
    raw_payload: dict[str, Any] | None = None
    retrieved_at: datetime | None = None

    @field_validator("doi", mode="before")
    @classmethod
    def _norm_doi(cls, value: Any) -> Any:
        return normalize_doi(value) if isinstance(value, str) else value

    @field_validator("pmid", mode="before")
    @classmethod
    def _norm_pmid(cls, value: Any) -> Any:
        return normalize_pmid(value) if isinstance(value, str) else value

    @field_validator("pmcid", mode="before")
    @classmethod
    def _norm_pmcid(cls, value: Any) -> Any:
        return normalize_pmcid(value) if isinstance(value, str) else value

    @field_validator("authors", mode="before")
    @classmethod
    def _norm_authors(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [a.strip() for a in value.split(",") if a.strip()]
        if isinstance(value, (list, tuple)):
            out: list[str] = []
            for item in value:
                if isinstance(item, dict):
                    text = item.get("fullName") or item.get("name") or item.get("authorString")
                    if text is None and "lastName" in item:
                        text = " ".join(
                            str(item.get(k, "")).strip()
                            for k in ("initials", "firstName", "lastName")
                        ).strip()
                else:
                    text = item
                if text is not None and str(text).strip():
                    out.append(str(text).strip())
            return out
        return value


class ExperimentRecord(NormalizedModel):
    """Normalized experimentally reported measurement.

    Original value and unit are always preserved. Normalized value/unit are
    optional and only populated when an explicit, documented conversion has
    been applied — Phase 1 performs **no** silent unit conversion.
    """

    protein_source_id: str | None = None
    protein_name: str | None = None
    protein_uniprot_accession: str | None = None
    publication_doi: str | None = None
    publication_pmid: str | None = None
    substrate_name: str | None = None
    substrate_abbreviation: str | None = None
    material_name: str | None = None
    material_category: MaterialCategory = MaterialCategory.UNKNOWN
    endpoint: str
    # PAZy v4.2 measurement structure (additive, Phase 1): metric/analyte
    # are kept separately from the derived endpoint so distinct endpoints
    # (TPA vs MHET vs total soluble products vs mass loss) are never merged.
    metric_type: str | None = None
    analyte: str | None = None
    qualifier: str | None = None
    categorical_result: str | None = None
    reported_result: str | None = None
    uncertainty_value: float | None = None
    uncertainty_type: str | None = None
    replicate_n: int | None = None
    replicate_n_reported: str | None = None
    value_is_digitized: bool | None = None
    # PAZy v4.2 protein/assay-level provenance (additive).
    reference_role: str | None = None
    supporting_types: list[str] = Field(default_factory=list)
    is_representative: bool | None = None
    representative_group: str | None = None
    value: float | None = None
    value_text: str | None = None
    unit: str | None = None
    normalized_value: float | None = None
    normalized_unit: str | None = None
    temperature_c: float | None = None
    ph: float | None = None
    duration_value: float | None = None
    duration_unit: str | None = None
    enzyme_concentration_value: float | None = None
    enzyme_concentration_unit: str | None = None
    substrate_properties: dict[str, Any] = Field(default_factory=dict)
    assay_method: str | None = None
    conditions: dict[str, Any] = Field(default_factory=dict)
    degradation_products: list[str] = Field(default_factory=list)
    evidence_status: EvidenceStatus = EvidenceStatus.EXPERIMENTAL
    evidence_type: EvidenceType = EvidenceType.EXPERIMENTAL
    source_location: SourceLocation = Field(default_factory=SourceLocation)
    limitations: str | None = None
    source: str = "unknown"
    source_record_id: str | None = None
    dataset_version: str | None = None
    raw_payload: dict[str, Any] | None = None

    @field_validator("publication_doi", mode="before")
    @classmethod
    def _norm_doi(cls, value: Any) -> Any:
        return normalize_doi(value) if isinstance(value, str) else value

    @field_validator("protein_uniprot_accession", mode="before")
    @classmethod
    def _norm_acc(cls, value: Any) -> Any:
        return normalize_accession(value) if isinstance(value, str) else value


class EvidenceClaimRecord(NormalizedModel):
    """A single traceable scientific claim extracted from a source."""

    claim_id: str | None = None
    protein_source: str | None = None
    protein_source_id: str | None = None
    protein_uniprot_accession: str | None = None
    publication_doi: str | None = None
    publication_pmid: str | None = None
    publication_pmcid: str | None = None
    claim_type: ClaimType = ClaimType.SUBSTRATE_ACTIVITY
    substrate: str | None = None
    evidence_type: EvidenceType = EvidenceType.UNKNOWN
    experimental_validation: bool = False
    content: dict[str, Any] = Field(default_factory=dict)
    extracted_text: str | None = None
    confidence: float | None = None
    source_location: SourceLocation = Field(default_factory=SourceLocation)
    extraction_method: ExtractionMethod = ExtractionMethod.DETERMINISTIC
    review_status: ReviewStatus = ReviewStatus.PENDING
    source_database: str = "unknown"
    source_record_id: str | None = None
    source_url: str | None = None
    transformation_version: str | None = None
    raw_payload: dict[str, Any] | None = None


class ProvenanceRecord(NormalizedModel):
    """Origin metadata attached to every imported record."""

    entity_type: str
    entity_id: str | None = None
    source_name: str
    source_record_id: str | None = None
    source_url: str | None = None
    retrieved_at: datetime | None = None
    transformation_version: str | None = None
    dataset_version: str | None = None
    content_checksum: str
    raw_payload: dict[str, Any] | None = None


class IngestionSummary(NormalizedModel):
    """Counters describing one ingestion operation."""

    records_retrieved: int = 0
    records_created: int = 0
    records_updated: int = 0
    records_skipped: int = 0
    errors: list[str] = Field(default_factory=list)
    dataset_checksum: str | None = None
    dataset_version: str | None = None


class PaginatedResult(NormalizedModel):
    """Generic paginated container used by source adapters."""

    count: int | None = None
    next_offset: int | None = None
    results: list[dict[str, Any]] = Field(default_factory=list)
    raw: dict[str, Any] | None = None
