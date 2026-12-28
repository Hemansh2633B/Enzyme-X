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


__all__ = [
    "ContentModel",
    "DatasetVersionsOutput",
    "HpcJobOutput",
    "HpcJobsOutput",
    "LiteratureGetOutput",
    "LiteratureSearchOutput",
    "ModelRunsOutput",
    "ProteinExperimentsOutput",
    "ProteinListOutput",
    "ProteinProfileOutput",
    "RunBundleOutput",
    "SessionSummaryOutput",
    "WebMetadataOutput",
]
