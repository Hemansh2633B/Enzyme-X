"""RCSB PDB adapter (Phase 2 §7.1).

Uses the current RCSB APIs:
* Search API — ``POST https://search.rcsb.org/rcsbsearch/v2/query``
* Data API — ``GET https://data.rcsb.org/rest/v1/core/entry/{id}`` and
  ``.../core/polymer_entity/{id}_{entity}``
* File download — ``https://files.rcsb.org/download/{id}.cif``

Structure→protein mapping is sequence-based downstream; a name match alone
never establishes identity. RCSB data: CC0 1.0 (see docs/model-provenance).
"""

from __future__ import annotations

import re
from typing import Any

from enzyme_x.core.enums import StructureClassification, StructureSource
from enzyme_x.core.exceptions import SourceResponseError
from enzyme_x.core.identifiers import normalize_accession
from enzyme_x.logging import get_logger
from enzyme_x.protein_intelligence.structures.schemas import (
    StructureChainRecord,
    StructureRecord,
)
from enzyme_x.sources.base import HttpSourceClient

logger = get_logger(__name__)

RCSB_DATA_BASE = "https://data.rcsb.org/rest/v1"
RCSB_SEARCH_BASE = "https://search.rcsb.org"
RCSB_FILES_BASE = "https://files.rcsb.org"
_PDB_ID_RE = re.compile(r"^[A-Za-z0-9]{4,8}$")


def _first(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    return None


def _num_list(value: Any) -> list[float]:
    if isinstance(value, list):
        out: list[float] = []
        for item in value:
            try:
                out.append(float(item))
            except (TypeError, ValueError):
                pass
        return out
    return []


def parse_polymer_entity(payload: dict[str, Any]) -> StructureChainRecord | None:
    entity_poly = payload.get("entity_poly") or {}
    sequence = None
    if isinstance(entity_poly, dict):
        sequence = _first(
            entity_poly,
            "pdbx_seq_one_letter_code_can",
            "pdbx_seq_one_letter_code",
            "nstd_linkage",
        )
    identifiers = payload.get("rcsb_polymer_entity_container_identifiers") or {}
    uniprot_ids: list[str] = []
    if isinstance(identifiers, dict):
        for key in ("uniprot_ids", "reference_sequence_identifiers"):
            raw = identifiers.get(key) or []
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict):
                        # Real shape: {database_name, database_accession, ...}.
                        db_name = str(item.get("database_name") or "").lower()
                        accession = item.get("database_accession") or item.get("id")
                        if accession and (not db_name or "uniprot" in db_name):
                            uniprot_ids.append(str(accession))
                    elif item:
                        uniprot_ids.append(str(item))
            elif isinstance(raw, dict):
                accession = raw.get("database_accession") or raw.get("id")
                if accession:
                    uniprot_ids.append(str(accession))
            elif raw:
                uniprot_ids.append(str(raw))
    entity_id = payload.get("entity_id")
    if entity_id is None and isinstance(identifiers, dict):
        entity_id = _first(identifiers, "entity_id", "polymer_entity_id")
    if entity_id is None and isinstance(entity_poly, dict):
        entity_id = entity_poly.get("entity_id")
    if sequence and isinstance(sequence, str):
        sequence = re.sub(r"\s+", "", sequence).upper()
    return StructureChainRecord(
        chain_id=None,
        entity_id=str(entity_id) if entity_id is not None else None,
        sequence=sequence,
        sequence_length=len(sequence) if sequence else None,
        uniprot_accessions=sorted({normalize_accession(u) or u for u in uniprot_ids}),
    )


def parse_rcsb_entry(
    payload: dict[str, Any],
    entities: list[dict[str, Any]] | None = None,
) -> StructureRecord:
    """Normalize a Data API core/entry payload (+ optional polymer entities)."""
    if not isinstance(payload, dict):
        raise SourceResponseError("RCSB entry payload is not an object")
    entry_container = payload.get("rcsb_entry_container_identifiers") or {}
    entry_id = str(
        _first(payload.get("entry") or {}, "id")
        or entry_container.get("entry_id")
        or payload.get("rcsb_id")
        or ""
    ).upper()
    if not entry_id:
        raise SourceResponseError("RCSB entry payload has no entry id")
    info = payload.get("rcsb_entry_info") or {}
    struct = payload.get("struct") or {}
    exptl = payload.get("exptl") or []
    method = None
    if isinstance(info, dict):
        method = info.get("experimental_method") or info.get("structure_determination_methodology")
    if not method and isinstance(exptl, list) and exptl and isinstance(exptl[0], dict):
        method = exptl[0].get("method")
    resolutions = _num_list(info.get("resolution_combined")) if isinstance(info, dict) else []
    methodology = (
        str(info.get("structure_determination_methodology", "")).lower()
        if isinstance(info, dict)
        else ""
    )
    classification = (
        StructureClassification.EXPERIMENTAL
        if methodology.startswith("experimental") or method
        else StructureClassification.PREDICTED
    )
    chains: list[StructureChainRecord] = []
    uniprot_ids: list[str] = []
    for entity_payload in entities or []:
        chain = parse_polymer_entity(entity_payload)
        if chain:
            chains.append(chain)
            uniprot_ids.extend(chain.uniprot_accessions)
    experimental_metadata: dict[str, Any] = {
        "resolution_combined": resolutions or None,
        "deposited_atom_count": info.get("deposited_atom_count")
        if isinstance(info, dict)
        else None,
        "deposited_modeled_polymer_monomer_count": info.get(
            "deposited_modeled_polymer_monomer_count"
        )
        if isinstance(info, dict)
        else None,
        "deposited_unmodeled_polymer_monomer_count": info.get(
            "deposited_unmodeled_polymer_monomer_count"
        )
        if isinstance(info, dict)
        else None,
        "software_programs_combined": info.get("software_programs_combined")
        if isinstance(info, dict)
        else None,
        "status_code": info.get("status_code") if isinstance(info, dict) else None,
    }
    citation = payload.get("rcsb_primary_citation") or {}
    if not citation:
        # REST core/entry returns a citation list; the primary citation is first.
        citations = payload.get("citation") or []
        if isinstance(citations, list) and citations and isinstance(citations[0], dict):
            citation = citations[0]
    if isinstance(citation, dict) and citation.get("title"):
        experimental_metadata["primary_citation"] = {
            "title": citation.get("title"),
            "doi": citation.get("pdbx_database_id_DOI"),
            "pubmed_id": citation.get("pdbx_database_id_PubMed"),
            "journal_abbrev": citation.get("journal_abbrev"),
            "year": citation.get("year"),
        }
    return StructureRecord(
        external_id=entry_id,
        source=StructureSource.RCSB_PDB,
        classification=classification,
        title=struct.get("title") if isinstance(struct, dict) else None,
        experimental_method=method,
        resolution=resolutions[0] if resolutions else None,
        model_version=None,
        chains=chains,
        uniprot_accessions=sorted(set(uniprot_ids)),
        coordinate_url=f"{RCSB_FILES_BASE}/download/{entry_id}.cif",
        coordinate_format="mmcif",
        source_url=f"https://www.rcsb.org/structure/{entry_id}",
        experimental_metadata={k: v for k, v in experimental_metadata.items() if v is not None},
        raw_payload=payload,
    )


class RCSBAdapter:
    """Search + metadata + coordinate download for RCSB PDB."""

    name = "rcsb_pdb"
    base_url = RCSB_DATA_BASE

    def __init__(
        self,
        data_client: HttpSourceClient | None = None,
        search_client: HttpSourceClient | None = None,
        files_client: HttpSourceClient | None = None,
        **kwargs: Any,
    ) -> None:
        self.data_client = data_client or HttpSourceClient(RCSB_DATA_BASE, **kwargs)
        self.search_client = search_client or HttpSourceClient(
            RCSB_SEARCH_BASE,
            settings=self.data_client.settings,
            cache_dir=self.data_client.cache_dir,
            use_cache=self.data_client.use_cache,
            backoff_base=self.data_client.backoff_base,
        )
        self.files_client = files_client or HttpSourceClient(
            RCSB_FILES_BASE,
            settings=self.data_client.settings,
            cache_dir=self.data_client.cache_dir,
            use_cache=self.data_client.use_cache,
            backoff_base=self.data_client.backoff_base,
        )

    async def close(self) -> None:
        await self.data_client.close()
        await self.search_client.close()
        await self.files_client.close()

    def build_uniprot_search_body(self, accession: str, *, rows: int = 25) -> dict[str, Any]:
        normalized = normalize_accession(accession) or accession
        return {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers.uniprot_ids",
                    "operator": "exact_match",
                    "value": normalized,
                },
            },
            "return_type": "entry",
            "request_options": {
                "paginate": {"start": 0, "rows": max(1, min(rows, 100))},
                "results_content_type": ["experimental"],
            },
        }

    def build_sequence_search_body(self, sequence: str, *, rows: int = 25) -> dict[str, Any]:
        return {
            "query": {
                "type": "terminal",
                "service": "sequence",
                "parameters": {
                    "operator": "exact_match",
                    "value": sequence,
                    "sequence_type": "protein",
                    "evalue_cutoff": 1,
                    "identity_cutoff": 0.9,
                },
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": 0, "rows": max(1, min(rows, 100))}},
        }

    async def search_by_uniprot(self, accession: str, *, rows: int = 25) -> list[str]:
        body = self.build_uniprot_search_body(accession, rows=rows)
        payload = await self.search_client.post_json(
            "/rcsbsearch/v2/query", json_body=body, use_cache=False
        )
        return self._result_ids(payload)

    async def search_by_sequence(self, sequence: str, *, rows: int = 25) -> list[str]:
        body = self.build_sequence_search_body(sequence, rows=rows)
        payload = await self.search_client.post_json(
            "/rcsbsearch/v2/query", json_body=body, use_cache=False
        )
        return self._result_ids(payload)

    @staticmethod
    def _result_ids(payload: Any) -> list[str]:
        if not isinstance(payload, dict):
            return []
        results = payload.get("result_set") or []
        ids: list[str] = []
        for item in results:
            if isinstance(item, dict) and item.get("identifier"):
                ids.append(str(item["identifier"]).upper())
        return ids

    async def get_entry(self, pdb_id: str) -> dict[str, Any]:
        normalized = pdb_id.strip().upper()
        if not _PDB_ID_RE.match(normalized):
            raise SourceResponseError(f"invalid PDB id {pdb_id!r}")
        payload = await self.data_client.get_json(f"/core/entry/{normalized}")
        if not isinstance(payload, dict):
            raise SourceResponseError("RCSB core/entry returned a non-object payload")
        return payload

    async def get_polymer_entity(self, pdb_id: str, entity_id: str) -> dict[str, Any]:
        normalized = pdb_id.strip().upper()
        payload = await self.data_client.get_json(f"/core/polymer_entity/{normalized}_{entity_id}")
        return payload if isinstance(payload, dict) else {}

    async def get_structure(self, pdb_id: str, *, include_entities: bool = True) -> StructureRecord:
        entry = await self.get_entry(pdb_id)
        entities: list[dict[str, Any]] = []
        if include_entities:
            container = entry.get("rcsb_entry_container_identifiers") or {}
            entity_ids = container.get("polymer_entity_ids") or []
            for entity_id in entity_ids:
                try:
                    entities.append(await self.get_polymer_entity(pdb_id, str(entity_id)))
                except Exception as exc:  # noqa: BLE001 - entity detail is enrichment
                    logger.warning(
                        "could not fetch polymer entity %s_%s: %s", pdb_id, entity_id, exc
                    )
        return parse_rcsb_entry(entry, entities)

    async def search_structures(
        self, *, uniprot_accession: str | None = None, sequence: str | None = None, limit: int = 5
    ) -> list[StructureRecord]:
        ids: list[str] = []
        if uniprot_accession:
            ids = await self.search_by_uniprot(uniprot_accession, rows=max(limit, 1))
        if not ids and sequence:
            ids = await self.search_by_sequence(sequence, rows=max(limit, 1))
        records: list[StructureRecord] = []
        for pdb_id in ids[:limit]:
            records.append(await self.get_structure(pdb_id))
        return records

    async def download_cif(self, pdb_id: str) -> bytes:
        normalized = pdb_id.strip().upper()
        return await self.files_client.get_bytes(f"/download/{normalized}.cif", use_cache=False)
