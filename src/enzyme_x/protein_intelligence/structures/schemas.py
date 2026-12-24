"""Normalized structure records (RCSB PDB / AlphaFold DB)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from enzyme_x.core.enums import StructureClassification, StructureSource
from enzyme_x.core.schemas import NormalizedModel


class StructureChainRecord(NormalizedModel):
    chain_id: str | None = None
    entity_id: str | None = None
    sequence: str | None = None
    sequence_length: int | None = None
    uniprot_accessions: list[str] = Field(default_factory=list)


class StructureRecord(NormalizedModel):
    """A discoverable structure, experimental or predicted (kept distinct)."""

    external_id: str
    source: StructureSource
    classification: StructureClassification
    title: str | None = None
    experimental_method: str | None = None
    resolution: float | None = None
    model_version: str | None = None
    chains: list[StructureChainRecord] = Field(default_factory=list)
    uniprot_accessions: list[str] = Field(default_factory=list)
    coordinate_url: str | None = None
    coordinate_format: str | None = None
    pae_url: str | None = None
    plddt_url: str | None = None
    source_url: str | None = None
    experimental_metadata: dict[str, Any] = Field(default_factory=dict)
    confidence_metadata: dict[str, Any] = Field(default_factory=dict)
    raw_payload: dict[str, Any] | None = None
