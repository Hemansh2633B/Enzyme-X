"""Canonical literature records.

Two shapes matter here:

``ProviderRecord``
    One provider's normalised view of one work. It keeps the provider's own
    identifier, the payload checksum and the retrieval timestamp, so a value can
    always be traced back to the response that produced it.

``LiteratureWork``
    The merged, deduplicated work: every source identifier preserved, every
    contributing provider recorded as a hit, per-field provenance, and any
    metadata conflict between providers listed explicitly instead of silently
    resolved.

Neither model asserts that a paper is correct. Retraction, correction and
preprint state are *reported* facts with a provider attached; they are never
inferred from a title.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from enzyme_x.core.identifiers import (
    content_checksum,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
)


class LiteratureModel(BaseModel):
    """Permissive base: providers grow fields, readers ignore unknown ones."""

    model_config = ConfigDict(extra="allow", populate_by_name=True, str_strip_whitespace=True)


class WorkState(str, Enum):
    """Publication states that change how a paper may be cited."""

    PREPRINT = "preprint"
    PEER_REVIEWED = "peer_reviewed"
    CORRECTION = "correction"
    EXPRESSION_OF_CONCERN = "expression_of_concern"
    RETRACTION = "retraction"
    UNKNOWN = "unknown"

    @classmethod
    def from_label(cls, value: object) -> WorkState:
        text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "preprint": cls.PREPRINT,
            "posted_content": cls.PREPRINT,
            "accepted_manuscript": cls.PEER_REVIEWED,
            "peer_reviewed": cls.PEER_REVIEWED,
            "published": cls.PEER_REVIEWED,
            "journal_article": cls.PEER_REVIEWED,
            "correction": cls.CORRECTION,
            "erratum": cls.CORRECTION,
            "corrigendum": cls.CORRECTION,
            "retraction": cls.RETRACTION,
            "retracted": cls.RETRACTION,
            "retraction_of_publication": cls.RETRACTION,
            "expression_of_concern": cls.EXPRESSION_OF_CONCERN,
        }
        return aliases.get(text, cls.UNKNOWN)


class WorkIdentifiers(LiteratureModel):
    """Every identifier a work is known by, across providers."""

    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    openalex_id: str | None = None
    crossref_id: str | None = None
    arxiv_id: str | None = None
    semantic_scholar_id: str | None = None
    pazy_publication_ids: list[str] = Field(default_factory=list)

    @field_validator("doi", mode="before")
    @classmethod
    def _doi(cls, value: Any) -> Any:
        return normalize_doi(value) if isinstance(value, str) else value

    @field_validator("pmid", mode="before")
    @classmethod
    def _pmid(cls, value: Any) -> Any:
        return normalize_pmid(value) if isinstance(value, str) else value

    @field_validator("pmcid", mode="before")
    @classmethod
    def _pmcid(cls, value: Any) -> Any:
        return normalize_pmcid(value) if isinstance(value, str) else value

    def identity_keys(self) -> list[str]:
        """Strong identity keys, strongest first (used for clustering)."""
        keys: list[str] = []
        if self.doi:
            keys.append(f"doi:{self.doi}")
        if self.pmid:
            keys.append(f"pmid:{self.pmid}")
        if self.pmcid:
            keys.append(f"pmcid:{self.pmcid}")
        if self.openalex_id:
            keys.append(f"openalex:{self.openalex_id.rsplit('/', 1)[-1]}")
        return keys

    def as_dict(self) -> dict[str, Any]:
        return {
            "doi": self.doi,
            "pmid": self.pmid,
            "pmcid": self.pmcid,
            "openalex_id": self.openalex_id,
            "crossref_id": self.crossref_id,
            "arxiv_id": self.arxiv_id,
            "semantic_scholar_id": self.semantic_scholar_id,
        }

    def merge(self, other: WorkIdentifiers) -> WorkIdentifiers:
        """Union two identifier sets, keeping the first non-empty value."""
        data = self.as_dict()
        for key, value in other.as_dict().items():
            if not data.get(key) and value:
                data[key] = value
        pazy = sorted({*self.pazy_publication_ids, *other.pazy_publication_ids})
        return WorkIdentifiers(**data, pazy_publication_ids=pazy)


class WorkDates(LiteratureModel):
    """Dates that matter for version and retraction tracking."""

    published: date | None = None
    online: date | None = None
    updated: date | None = None
    retracted: date | None = None
    version: date | None = None
    reported: str | None = None
    """The raw date string a provider returned, kept when it cannot be parsed."""

    def merge(self, other: WorkDates) -> WorkDates:
        data = self.model_dump(exclude={"reported"})
        for key, value in other.model_dump(exclude={"reported"}).items():
            if data.get(key) is None and value is not None:
                data[key] = value
        reported = self.reported or other.reported
        return WorkDates(**data, reported=reported)


class FullTextRoute(LiteratureModel):
    """A legitimate route to the full text, with its licence."""

    kind: str
    """``jats_xml``, ``pdf``, ``html`` or ``pmc_oa_subset``."""

    url: str
    provider: str
    is_open_access: bool | None = None
    license: str | None = None
    reuse_allowed: bool | None = None
    note: str | None = None


class ProviderHit(LiteratureModel):
    """One provider's normalised record, kept verbatim enough to be audited."""

    provider: str
    provider_id: str
    identifiers: WorkIdentifiers = Field(default_factory=WorkIdentifiers)
    title: str | None = None
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    year: int | None = None
    dates: WorkDates = Field(default_factory=WorkDates)
    states: list[WorkState] = Field(default_factory=list)
    publication_type: str | None = None
    is_open_access: bool | None = None
    license: str | None = None
    full_text_routes: list[FullTextRoute] = Field(default_factory=list)
    citation_count: int | None = None
    reference_count: int | None = None
    references: list[WorkIdentifiers] = Field(default_factory=list)
    citations: list[WorkIdentifiers] = Field(default_factory=list)
    url: str | None = None
    retrieved_at: datetime | None = None
    payload_checksum: str | None = None
    raw_payload: dict[str, Any] | None = Field(default=None, exclude=True)

    def states_or_unknown(self) -> list[WorkState]:
        return self.states or [WorkState.UNKNOWN]


# Backwards-friendly alias: providers return "records".
ProviderRecord = ProviderHit


class MetadataConflict(LiteratureModel):
    """Providers disagree about a field; the disagreement is reported, not hidden."""

    field: str
    values: dict[str, str] = Field(default_factory=dict)
    severity: str = "medium"
    resolution: str | None = None
    note: str | None = None


class LiteratureWork(LiteratureModel):
    """Deduplicated work assembled from one or more provider hits."""

    work_id: str
    identifiers: WorkIdentifiers = Field(default_factory=WorkIdentifiers)
    title: str | None = None
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    year: int | None = None
    dates: WorkDates = Field(default_factory=WorkDates)
    states: list[WorkState] = Field(default_factory=list)
    publication_type: str | None = None
    is_open_access: bool | None = None
    license: str | None = None
    full_text_routes: list[FullTextRoute] = Field(default_factory=list)
    citation_count: int | None = None
    reference_count: int | None = None
    hits: list[ProviderHit] = Field(default_factory=list)
    conflicts: list[MetadataConflict] = Field(default_factory=list)
    merged_fields: dict[str, str] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)

    # -- derived views -------------------------------------------------------
    @property
    def providers(self) -> list[str]:
        return [hit.provider for hit in self.hits]

    @property
    def is_retracted(self) -> bool:
        return WorkState.RETRACTION in self.states

    @property
    def has_concern(self) -> bool:
        return bool({WorkState.EXPRESSION_OF_CONCERN, WorkState.CORRECTION} & set(self.states))

    @property
    def is_preprint(self) -> bool:
        return WorkState.PREPRINT in self.states and WorkState.PEER_REVIEWED not in self.states

    @property
    def peer_reviewed(self) -> bool:
        return WorkState.PEER_REVIEWED in self.states

    def primary_hit(self) -> ProviderHit | None:
        return self.hits[0] if self.hits else None

    def hit(self, provider: str) -> ProviderHit | None:
        for item in self.hits:
            if item.provider == provider:
                return item
        return None

    def citation_label(self) -> str:
        """Short citable label: first author, year, DOI or PMID."""
        first = self.authors[0].split()[-1] if self.authors and self.authors[0].split() else "?"
        identifier = (
            self.identifiers.doi or self.identifiers.pmid or self.identifiers.pmcid or "no id"
        )
        return f"{first} et al., {self.year or 'n.d.'} ({identifier})"

    def checksum(self) -> str:
        return content_checksum(self.model_dump(mode="json", exclude={"hits"}))

    def to_summary(self) -> dict[str, Any]:
        """Compact, citation-ready projection used by tools and dossiers."""
        return {
            "work_id": self.work_id,
            "title": self.title,
            "authors": self.authors[:10],
            "journal": self.journal,
            "year": self.year,
            "identifiers": self.identifiers.as_dict(),
            "providers": self.providers,
            "states": [state.value for state in self.states],
            "is_preprint": self.is_preprint,
            "peer_reviewed": self.peer_reviewed,
            "retracted": self.is_retracted,
            "is_open_access": self.is_open_access,
            "citation_count": self.citation_count,
            "conflicts": [conflict.field for conflict in self.conflicts],
            "citation_label": self.citation_label(),
        }

    def to_detail(self) -> dict[str, Any]:
        payload = self.to_summary()
        payload.update(
            {
                "abstract": self.abstract,
                "dates": self.dates.model_dump(mode="json"),
                "license": self.license,
                "full_text_routes": [
                    route.model_dump(mode="json") for route in self.full_text_routes
                ],
                "publication_type": self.publication_type,
                "reference_count": self.reference_count,
                "hits": [
                    {
                        "provider": hit.provider,
                        "provider_id": hit.provider_id,
                        "url": hit.url,
                        "retrieved_at": hit.retrieved_at.isoformat() if hit.retrieved_at else None,
                        "payload_checksum": hit.payload_checksum,
                        "citation_count": hit.citation_count,
                    }
                    for hit in self.hits
                ],
                "conflicts": [conflict.model_dump(mode="json") for conflict in self.conflicts],
                "merged_fields": dict(self.merged_fields),
                "limitations": list(self.limitations),
            }
        )
        return payload


__all__ = [
    "FullTextRoute",
    "LiteratureModel",
    "LiteratureWork",
    "MetadataConflict",
    "ProviderHit",
    "ProviderRecord",
    "WorkDates",
    "WorkIdentifiers",
    "WorkState",
]
