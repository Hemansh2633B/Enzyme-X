"""API response schemas (validated output; no raw DB exposure)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="ignore")


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str


class SourceOut(ORMModel):
    id: str
    name: str
    base_url: str | None = None
    api_version: str | None = None
    status: str
    last_successful_retrieval: datetime | None = None
    last_failed_retrieval: datetime | None = None


class OrganismOut(ORMModel):
    id: str
    scientific_name: str | None = None
    common_name: str | None = None
    ncbi_taxonomy_id: int | None = None
    domain: str | None = None
    kingdom: str | None = None
    phylum: str | None = None
    lineage: list[str] = Field(default_factory=list)
    source: str


class SubstrateOut(ORMModel):
    id: str
    name: str
    abbreviation: str | None = None
    material_category: str
    source: str


class ProteinAssociationOut(ORMModel):
    substrate_id: str
    oligomer_only: bool | None = None
    verified: bool | None = None
    evidence_type: str
    supporting_publication_dois: list[str] = Field(default_factory=list)


class ProteinOut(ORMModel):
    id: str
    name: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    sequence_length: int | None = None
    sequence_md5: str | None = None
    has_sequence: bool = False
    uniprot_accession: str | None = None
    uniprot_id: str | None = None
    accessions: list[str] = Field(default_factory=list)
    gene_names: list[str] = Field(default_factory=list)
    ec_numbers: list[str] = Field(default_factory=list)
    protein_family: str | None = None
    organism_id: str | None = None
    strain_identifier: str | None = None
    verified: bool | None = None
    source: str
    source_id: str | None = None
    source_url: str | None = None
    associations: list[ProteinAssociationOut] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ProteinDetailOut(ProteinOut):
    sequence: str | None = None
    organism: OrganismOut | None = None
    annotations: dict[str, Any] = Field(default_factory=dict)
    external_refs: dict[str, Any] = Field(default_factory=dict)
    publication_ids: list[str] = Field(default_factory=list)


class PublicationOut(ORMModel):
    id: str
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    publication_year: int | None = None
    publication_type: str
    is_open_access: bool | None = None
    full_text_available: bool | None = None
    source_url: str | None = None
    source: str
    source_id: str | None = None
    abstract: str | None = None


class ExperimentOut(ORMModel):
    id: str
    protein_id: str
    publication_id: str | None = None
    substrate_id: str | None = None
    material_name: str | None = None
    material_category: str
    endpoint: str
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
    assay_method: str | None = None
    degradation_products: list[str] = Field(default_factory=list)
    evidence_status: str
    evidence_type: str
    source: str
    source_record_id: str | None = None
    dataset_version: str | None = None


class EvidenceOut(ORMModel):
    id: str
    claim_id: str
    protein_id: str | None = None
    publication_id: str | None = None
    claim_type: str
    substrate_name: str | None = None
    evidence_type: str
    experimental_validation: bool
    content: dict[str, Any] = Field(default_factory=dict)
    extracted_text: str | None = None
    confidence: float | None = None
    source_location: dict[str, Any] = Field(default_factory=dict)
    extraction_method: str
    review_status: str
    source_database: str
    source_record_id: str | None = None
    source_url: str | None = None
    extracted_at: datetime | None = None


class IngestionRunOut(ORMModel):
    id: str
    source: str
    operation: str
    status: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime
    ended_at: datetime | None = None
    records_retrieved: int
    records_created: int
    records_updated: int
    records_skipped: int
    errors: list[str] = Field(default_factory=list)
    dataset_version: str | None = None
    dataset_checksum: str | None = None


class DatasetOut(ORMModel):
    id: str
    name: str
    source: str
    source_url: str | None = None
    filename: str | None = None
    version: str | None = None
    checksum: str
    record_count: int
    assay_count: int
    downloaded_at: datetime | None = None
    local_path: str | None = None


class PageOut(BaseModel):
    total: int | None = None
    limit: int
    offset: int
    items: list[Any]
