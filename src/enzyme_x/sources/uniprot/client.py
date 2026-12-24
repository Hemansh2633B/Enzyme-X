"""UniProtKB adapter.

UniProt accessions are strong identifiers: enrichment matches records by
accession only, never by approximate protein-name similarity. Annotations
(function, catalytic activity, family, active sites, cross-references,
evidence) are preserved in the normalized record's ``annotations`` /
``external_refs`` fields together with the raw payload for provenance.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from enzyme_x.core.enums import TransformationVersion
from enzyme_x.core.exceptions import SourceResponseError
from enzyme_x.core.identifiers import normalize_accession
from enzyme_x.core.schemas import OrganismRecord, ProteinRecord
from enzyme_x.logging import get_logger
from enzyme_x.sources.base import BaseSourceAdapter, HttpSourceClient

logger = get_logger(__name__)

UNIPROT_BASE_URL = "https://rest.uniprot.org/uniprotkb"


def _value(obj: Any) -> str | None:
    if isinstance(obj, dict):
        value = obj.get("value")
        return str(value) if value is not None else None
    return str(obj) if obj is not None else None


def _values(items: Any) -> list[str]:
    out: list[str] = []
    for item in items or []:
        value = _value(item)
        if value and value not in out:
            out.append(value)
    return out


def _recommended_name(protein_description: dict[str, Any]) -> tuple[str | None, list[str]]:
    recommended = protein_description.get("recommendedName") or {}
    name = _value(recommended.get("fullName")) or _value(recommended.get("shortName"))
    short_names = _values(recommended.get("shortNames"))
    if name and name not in short_names:
        short_names.append(name)
    return name, short_names


def _ec_numbers(protein_description: dict[str, Any]) -> list[str]:
    ecs: list[str] = []

    def collect(node: Any) -> None:
        if isinstance(node, dict):
            for key in node:
                if key == "ecNumbers":
                    ecs.extend(_values(node.get(key)))
                else:
                    collect(node[key])
        elif isinstance(node, list):
            for item in node:
                collect(item)

    collect(protein_description)
    return list(dict.fromkeys(ecs))


def _extract_comments(comments: list[dict[str, Any]]) -> dict[str, Any]:
    annotations: dict[str, Any] = {}
    functions: list[str] = []
    catalytic: list[Any] = []
    family: str | None = None
    for comment in comments or []:
        ctype = str(comment.get("commentType", "")).upper()
        texts = _values(comment.get("texts"))
        if ctype == "FUNCTION":
            functions.extend(t for t in texts if t not in functions)
        elif ctype == "CATALYTIC ACTIVITY":
            for reaction in comment.get("reactions") or []:
                catalytic.append(reaction)
            if texts:
                catalytic.extend(t for t in texts if t not in catalytic)
        elif ctype == "SIMILARITY":
            for text in texts:
                if "belongs to" in text.lower() or family is None:
                    family = text
        annotations.setdefault(ctype.lower().replace(" ", "_"), []).append(comment)
    annotations["function"] = functions
    annotations["catalytic_activity"] = catalytic
    if family:
        annotations["family_comment"] = family
    return annotations


def _extract_active_sites(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sites: list[dict[str, Any]] = []
    for feature in features or []:
        if str(feature.get("type", "")).lower() == "active site":
            sites.append(feature)
    return sites


def _extract_cross_refs(cross_references: list[dict[str, Any]]) -> dict[str, Any]:
    refs: dict[str, list[str]] = {}
    for xref in cross_references or []:
        db = str(xref.get("database", "unknown"))
        ids = xref.get("ids") or ([xref["id"]] if xref.get("id") else [])
        bucket = refs.setdefault(db, [])
        for ref_id in ids:
            if str(ref_id) not in bucket:
                bucket.append(str(ref_id))
    return refs


def parse_uniprot_entry(payload: dict[str, Any]) -> ProteinRecord:
    """Normalize one UniProtKB JSON entry."""
    if not isinstance(payload, dict):
        raise SourceResponseError("UniProt entry payload is not an object")
    accession = normalize_accession(payload.get("primaryAccession"))
    protein_description = payload.get("proteinDescription") or {}
    name, short_names = _recommended_name(protein_description)
    if not name:
        # Fall back to submissionNames / alternative names if present.
        for key in ("submissionNames", "alternativeNames"):
            names_list = protein_description.get(key) or []
            if names_list:
                name = _value((names_list[0] or {}).get("fullName"))
                if name:
                    break

    organism_payload = payload.get("organism") or {}
    lineage = organism_payload.get("lineage") or []
    lineage_names = [str(item) for item in lineage]
    organism = OrganismRecord(
        scientific_name=organism_payload.get("scientificName"),
        common_name=organism_payload.get("commonName"),
        ncbi_taxonomy_id=organism_payload.get("taxonomyId"),
        domain=lineage_names[0] if lineage_names else None,
        kingdom=None,
        phylum=None,
        lineage=lineage_names,
        source="uniprot",
        source_id=str(organism_payload["taxonomyId"])
        if organism_payload.get("taxonomyId") is not None
        else None,
        raw_payload=organism_payload,
    )
    # Best-effort taxon ranks from lineage strings are *not* guessed:
    # lineage order varies, so callers must not treat positions as ranks.

    sequence_payload = payload.get("sequence") or {}
    sequence = sequence_payload.get("value")

    annotations = _extract_comments(payload.get("comments") or [])
    family = None
    for key in ("proteinDescription",):
        _ = key
    pd_family = (
        protein_description.get("recommendedName", {}).get("proteinFamily")
        if isinstance(protein_description.get("recommendedName"), dict)
        else None
    )
    if isinstance(pd_family, dict):
        family = _value(pd_family.get("value")) or _value(pd_family)
    if not family:
        family = annotations.get("family_comment")

    gene_names: list[str] = []
    for gene in payload.get("genes") or []:
        if isinstance(gene, dict):
            gene_names.extend(_values(gene.get("geneSynonyms")))
            primary = _value(gene.get("geneName"))
            if primary and primary not in gene_names:
                gene_names.insert(0, primary)

    annotations["active_sites"] = _extract_active_sites(payload.get("features") or [])
    annotations["entry_type"] = payload.get("entryType")
    annotations["uniProtkbId"] = payload.get("uniProtkbId")
    annotations["existence"] = payload.get("proteinExistence")

    references = payload.get("uniProtKBCrossReferences") or payload.get("references") or []
    external_refs = _extract_cross_refs(payload.get("uniProtKBCrossReferences") or [])
    if references:
        external_refs["references_count"] = len(references)

    synonyms = [s for s in short_names if s != name]
    for alt in protein_description.get("alternativeNames") or []:
        alt_name = _value((alt or {}).get("fullName")) if isinstance(alt, dict) else None
        if alt_name and alt_name != name and alt_name not in synonyms:
            synonyms.append(alt_name)

    return ProteinRecord(
        name=name,
        synonyms=synonyms,
        sequence=sequence,
        uniprot_accession=accession,
        uniprot_id=payload.get("uniProtkbId"),
        gene_names=gene_names,
        ec_numbers=_ec_numbers(protein_description),
        protein_family=family,
        organism=organism,
        annotations=annotations,
        external_refs=external_refs,
        source="uniprot",
        source_id=accession,
        source_url=f"https://rest.uniprot.org/uniprotkb/{accession}" if accession else None,
        raw_payload=payload,
        retrieved_at=datetime.now(UTC),
    )


class UniProtAdapter(BaseSourceAdapter):
    """Adapter for the UniProtKB REST API."""

    name = "uniprot"
    base_url = UNIPROT_BASE_URL
    transformation_version = TransformationVersion.UNIPROT_PROTEIN.value

    def __init__(self, client: HttpSourceClient | None = None, **kwargs: Any) -> None:
        super().__init__(client or HttpSourceClient(UNIPROT_BASE_URL, **kwargs))

    async def health_check(self) -> bool:
        try:
            await self.client.get_json(
                "/stream", params={"query": "accession:P53_HUMAN", "size": 1}
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("UniProt health check failed: %s", exc)
            return False

    async def get_by_accession(self, accession: str) -> ProteinRecord:
        normalized = normalize_accession(accession)
        if not normalized:
            raise SourceResponseError("empty UniProt accession")
        payload = await self.client.get_json(f"/{quote(normalized, safe='')}")
        if isinstance(payload, list):
            if not payload:
                raise SourceResponseError(f"UniProt returned no entry for {normalized}")
            payload = payload[0]
        return parse_uniprot_entry(payload)

    async def get_fasta(self, accession: str) -> str:
        normalized = normalize_accession(accession) or ""
        return await self.client.get_text(
            f"/{quote(normalized, safe='')}.fasta",
            params={"format": "fasta"},
        )

    async def search(
        self, query: str, *, size: int = 25, cursor: str | None = None
    ) -> tuple[list[ProteinRecord], str | None]:
        response_params: dict[str, Any] = {"query": query, "size": size, "format": "json"}
        if cursor:
            response_params["cursor"] = cursor
        # Use request() to read the Link/cursor response headers.
        response = await self.client.request("", params=response_params)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceResponseError(f"invalid JSON from UniProt search: {exc}") from exc
        items = payload if isinstance(payload, list) else [payload]
        records = [parse_uniprot_entry(item) for item in items if isinstance(item, dict)]
        next_cursor = response.headers.get("X-Next-Cursor")
        return records, next_cursor

    async def iter_search(
        self, query: str, *, size: int = 100, max_records: int = 0
    ) -> AsyncIterator[ProteinRecord]:
        cursor: str | None = None
        fetched = 0
        while True:
            records, cursor = await self.search(query, size=size, cursor=cursor)
            if not records:
                break
            for record in records:
                yield record
                fetched += 1
                if max_records and fetched >= max_records:
                    return
            if not cursor:
                break
