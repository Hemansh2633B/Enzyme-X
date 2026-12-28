"""Declared return schemas for the smoke tools.

MCP tools advertise an output schema; these models are that declaration. They
describe the *content* after normalisation (source ids, artifacts, warnings and
truncation travel in the envelope), and allow extra fields so a service can grow
its payload without breaking a client that already validates.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ContentModel(BaseModel):
    """Base for declared tool output content (forward compatible)."""

    model_config = ConfigDict(extra="allow")


class LiteratureSearchOutput(ContentModel):
    query: str
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class LiteratureGetOutput(ContentModel):
    publication: dict


class ProteinProfileOutput(ContentModel):
    protein: dict
    limitations: list[str] = Field(default_factory=list)


class ProteinListOutput(ContentModel):
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)


class ProteinExperimentsOutput(ContentModel):
    protein_id: str
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)


class DatasetVersionsOutput(ContentModel):
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)


class ModelRunsOutput(ContentModel):
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class HpcJobsOutput(ContentModel):
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class HpcJobOutput(ContentModel):
    job: dict


class SessionSummaryOutput(ContentModel):
    session: dict
    limitations: list[str] = Field(default_factory=list)


class RunBundleOutput(ContentModel):
    bundle: dict
    limitations: list[str] = Field(default_factory=list)


class WebMetadataOutput(ContentModel):
    url: str
    status: int | None = None
    content_type: str | None = None
    bytes_read: int = 0
    truncated: bool = False
    title: str | None = None
    fetched_at: str | None = None
    limitations: list[str] = Field(default_factory=list)


# -- literature intelligence (Milestone 4) -----------------------------------


class LiteratureFederatedSearchOutput(ContentModel):
    query: dict
    count: int = Field(ge=0)
    counts: dict = Field(default_factory=dict)
    works: list[dict] = Field(default_factory=list)
    provider_status: list[dict] = Field(default_factory=list)
    provider_errors: list[dict] = Field(default_factory=list)
    ranking: dict = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class LiteraturePublicationOutput(ContentModel):
    publication: dict
    versions: dict = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LiteratureFullTextOutput(ContentModel):
    work: dict
    document: dict
    document_checksum: str
    paragraphs: list[dict] = Field(default_factory=list)
    truncated: bool = False
    parameters: dict = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LiteratureRelationsOutput(ContentModel):
    work: dict
    relation: str
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)
    providers_used: list[str] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LiteratureVersionsOutput(ContentModel):
    work_id: str
    versions: list[dict] = Field(default_factory=list)
    has_preprint: bool = False
    has_published: bool = False
    retracted: bool = False
    corrections: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    conflicts: list[dict] = Field(default_factory=list)
    requires_review: bool = False
    recommended_citation: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LiteratureVersionCompareOutput(ContentModel):
    work_id: str
    left: dict
    right: dict
    changes: list[dict] = Field(default_factory=list)
    state_changes: dict = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    requires_review: bool = False
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LiteratureExtractionOutput(ContentModel):
    extraction: dict
    staging: dict
    claims: list[dict] = Field(default_factory=list)
    rejected: list[dict] = Field(default_factory=list)
    injection_flags: list[dict] = Field(default_factory=list)
    work: dict = Field(default_factory=dict)
    versions: dict = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LiteratureClaimSpansOutput(ContentModel):
    claim_id: str
    count: int = Field(ge=0)
    spans: list[dict] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


__all__ = [
    "ContentModel",
    "DatasetVersionsOutput",
    "HpcJobOutput",
    "HpcJobsOutput",
    "LiteratureClaimSpansOutput",
    "LiteratureExtractionOutput",
    "LiteratureFederatedSearchOutput",
    "LiteratureFullTextOutput",
    "LiteratureGetOutput",
    "LiteraturePublicationOutput",
    "LiteratureRelationsOutput",
    "LiteratureSearchOutput",
    "LiteratureVersionCompareOutput",
    "LiteratureVersionsOutput",
    "ModelRunsOutput",
    "ProteinExperimentsOutput",
    "ProteinListOutput",
    "ProteinProfileOutput",
    "RunBundleOutput",
    "SessionSummaryOutput",
    "WebMetadataOutput",
]


# ---------------------------------------------------------------------------
# protein operations (M6)
# ---------------------------------------------------------------------------


class OperationOutput(ContentModel):
    """One protein operation: structured result plus its provenance envelope.

    ``claim_class`` is part of the declaration on purpose: a client must be able to
    tell a measurement from a prediction without reading prose.
    """

    operation: str
    status: str
    claim_class: str
    result: dict = Field(default_factory=dict)
    parameters: dict = Field(default_factory=dict)
    software: dict = Field(default_factory=dict)
    checksums: dict = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    generated_at: str | None = None


class ToolStatusOutput(ContentModel):
    operation: str
    status: str
    claim_class: str
    result: dict = Field(default_factory=dict)


class DossierOutput(ContentModel):
    dossier_version: str
    identifier: str
    protein_id: str
    status: str
    sections: list[dict] = Field(default_factory=list)
    gaps: list[dict] = Field(default_factory=list)
    contradictions: list[dict] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    thresholds: dict = Field(default_factory=dict)
    classification_labels: dict = Field(default_factory=dict)
    statement: str = ""
    limitations: list[str] = Field(default_factory=list)


class DesignDefinitionsOutput(ContentModel):
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DesignPlanOutput(ContentModel):
    plan_id: str
    task_definition: str
    task_version: str
    status: str
    target: dict = Field(default_factory=dict)
    mutations: list[dict] = Field(default_factory=list)
    constraints: dict = Field(default_factory=dict)
    required_review_steps: list[str] = Field(default_factory=list)
    claim_class: str = "generated_hypothesis"
    limitations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# workforce (Milestone 9)
# ---------------------------------------------------------------------------


class WorkforceRosterOutput(ContentModel):
    roles: list[dict] = Field(default_factory=list)
    grants: list[dict] = Field(default_factory=list)
    note: str = ""
    limitations: list[str] = Field(default_factory=list)


class WorkforcePlanOutput(ContentModel):
    run_id: str
    objective: str
    tasks: int = Field(ge=0)
    roles: list[str] = Field(default_factory=list)
    groups: list[list[str]] = Field(default_factory=list)
    max_parallel: int = 1
    serialised: list[str] = Field(default_factory=list)
    conflicts: list[dict] = Field(default_factory=list)
    skipped_roles: list[str] = Field(default_factory=list)
    rationale: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class WorkforceRunOutput(ContentModel):
    run: dict
    limitations: list[str] = Field(default_factory=list)


class WorkforceRunsOutput(ContentModel):
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class WorkforceReportsOutput(ContentModel):
    count: int = Field(ge=0)
    items: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class WorkforceSynthesisOutput(ContentModel):
    synthesis: dict | None = None
    limitations: list[str] = Field(default_factory=list)


class WorkforceCritiqueOutput(ContentModel):
    critique: dict | None = None
    limitations: list[str] = Field(default_factory=list)


class WorkforceMemoryOutput(ContentModel):
    count: int = Field(ge=0)
    records: list[dict] = Field(default_factory=list)
    contradictions: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class WorkforceContradictionsOutput(ContentModel):
    count: int = Field(ge=0)
    groups: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class WorkforceMemoryRecordOutput(ContentModel):
    record: dict
    limitations: list[str] = Field(default_factory=list)


class WorkforceApprovalOutput(ContentModel):
    approval: dict
    limitations: list[str] = Field(default_factory=list)


class WorkforceSkillsOutput(ContentModel):
    count: int = Field(default=0, ge=0)
    items: list[dict] = Field(default_factory=list)
    playbook: dict | None = None
    limitations: list[str] = Field(default_factory=list)
