"""PAZy API adapter.

PAZy (https://www.pazy.eu/) is the primary discovery source for
experimentally characterized plastic-active enzymes. The REST API base is
``https://api.pazy.eu/api`` and exposes paginated protein records with
nested organism, substrate (including the crucial ``oligomer_only`` flag),
accession, literature, and sequence information.

Assay-level experimental activity tables are **not** exposed through the
REST API; they are distributed as versioned downloads from the Activities
section. This adapter exposes :meth:`PAZyAdapter.download_assay_dataset`
for that file, and ``enzyme_x.datasets.importers.pazy_assays`` parses it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from enzyme_x.core.enums import EvidenceType, MaterialCategory, TransformationVersion
from enzyme_x.core.exceptions import SourceResponseError
from enzyme_x.core.identifiers import normalize_doi, sequence_length, sequence_md5
from enzyme_x.core.schemas import (
    OrganismRecord,
    ProteinRecord,
    ProteinSubstrateRecord,
    PublicationRecord,
    SubstrateRecord,
)
from enzyme_x.logging import get_logger
from enzyme_x.sources.base import BaseSourceAdapter, HttpSourceClient

logger = get_logger(__name__)

PAZY_BASE_URL = "https://api.pazy.eu/api"
PAZY_ASSAY_DATASET_URL = "https://www.pazy.eu/downloads/pazy_polymer_assays.json.gz"
PAZY_ASSAY_FILENAME = "pazy_polymer_assays.json.gz"


class PAZyProteinPage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    count: int | None = None
    next: str | None = None
    previous: str | None = None
    results: list[ProteinRecord] = Field(default_factory=list)
    raw_results: list[dict[str, Any]] = Field(default_factory=list)
    raw: dict[str, Any] | None = None


def _first(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    return None


def _strain_identifier(payload: dict[str, Any]) -> str | None:
    """Textual strain identifier from string or nested-object encodings.

    The live PAZy API nests strain data as an object (``strain: {id, ...}``)
    rather than the flat ``strain_identifier`` string used in fixtures.
    Extract a name-like field when present; otherwise return ``None``
    (the full object remains available in ``raw_payload``) instead of
    crashing the whole sync on a pydantic type error.
    """
    raw = _first(payload, "strain_identifier", "strain", "strain_name")
    if isinstance(raw, dict):
        for key in (
            "strain_identifier",
            "identifier",
            "name",
            "scientific_name",
            "strain_name",
            "label",
            "code",
        ):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, int):
                return str(value)
        return None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(raw, int):
        return str(raw)
    return None


def parse_organism(payload: Any) -> OrganismRecord | None:
    if not isinstance(payload, dict):
        return None
    taxid = _first(payload, "ncbi_taxonomy_id", "taxonomy_id", "taxid", "ncbi_taxon_id")
    try:
        taxid_int = int(taxid) if taxid is not None else None
    except (TypeError, ValueError):
        taxid_int = None
    return OrganismRecord.model_validate(
        {
            "scientific_name": _first(payload, "scientific_name", "name", "organism_name"),
            "ncbi_taxonomy_id": taxid_int,
            "domain": payload.get("domain"),
            "kingdom": payload.get("kingdom"),
            "phylum": payload.get("phylum"),
            "class_": payload.get("class_") or payload.get("class"),
            "order": payload.get("order"),
            "family": payload.get("family"),
            "genus": payload.get("genus"),
            "lineage": payload.get("lineage") or [],
            "source": "pazy",
            "source_id": str(payload["id"]) if payload.get("id") is not None else None,
            "raw_payload": payload,
        }
    )


def parse_substrate(payload: Any) -> SubstrateRecord | None:
    if payload is None:
        return None
    if isinstance(payload, str):
        return SubstrateRecord(name=payload, source="pazy")
    if not isinstance(payload, dict):
        return None
    name = _first(payload, "name", "substrate", "substrate_name")
    if not name:
        return None
    category_raw = _first(payload, "material_category", "category", "classification")
    return SubstrateRecord(
        name=str(name),
        abbreviation=_first(payload, "abbreviation", "abbr", "symbol"),
        material_category=MaterialCategory.from_label(
            payload.get("material_category")
            or ("oligomer" if payload.get("oligomer_only") else None)
        )
        if category_raw or payload.get("oligomer_only") is not None
        else MaterialCategory.UNKNOWN,
        polymer_classification=payload.get("polymer_classification"),
        chemical_classification=payload.get("chemical_classification"),
        source="pazy",
        source_id=str(payload["id"]) if payload.get("id") is not None else None,
        raw_payload=payload,
    )


def parse_publication_ref(payload: Any) -> PublicationRecord | None:
    if payload is None:
        return None
    if isinstance(payload, (str, int)):
        text = str(payload)
        if text.startswith("10."):
            return PublicationRecord(doi=normalize_doi(text), source="pazy")
        return PublicationRecord(source_id=text, source="pazy")
    if not isinstance(payload, dict):
        return None
    year_raw = payload.get("year") or payload.get("publication_year")
    try:
        year = int(year_raw) if year_raw is not None else None
    except (TypeError, ValueError):
        year = None
    return PublicationRecord(
        doi=normalize_doi(payload.get("doi")),
        title=payload.get("title"),
        authors=payload.get("authors") or payload.get("author") or [],
        publication_year=year,
        source="pazy",
        source_id=str(payload["id"]) if payload.get("id") is not None else None,
        raw_payload=payload,
    )


def parse_protein(payload: dict[str, Any]) -> ProteinRecord:
    """Normalize one PAZy protein payload (list item or detail)."""
    if not isinstance(payload, dict):
        raise SourceResponseError(f"PAZy protein payload is not an object: {type(payload)!r}")

    sequence = _first(payload, "sequence", "amino_acid_sequence", "aa_sequence", "seq")
    md5 = _first(payload, "md5", "sequence_md5", "checksum") or sequence_md5(sequence)
    reported_length = _first(payload, "length", "sequence_length", "aa_length")
    length = sequence_length(sequence)
    if reported_length is not None and length is not None:
        try:
            if int(reported_length) != length:
                logger.warning(
                    "PAZy protein %s reports length %s but sequence has %s residues",
                    payload.get("id"),
                    reported_length,
                    length,
                )
        except (TypeError, ValueError):
            pass

    substrates: list[ProteinSubstrateRecord] = []
    for sub_payload in payload.get("substrates") or []:
        substrate = parse_substrate(sub_payload)
        if substrate is None:
            continue
        oligomer_only = None
        verified = None
        dois: list[str] = []
        supp_pubs: list[PublicationRecord] = []
        if isinstance(sub_payload, dict):
            oligomer_only = sub_payload.get("oligomer_only")
            if oligomer_only is None:
                oligomer_only = sub_payload.get("oligomer")
            verified = sub_payload.get("verified")
            for ref in sub_payload.get("literature") or sub_payload.get("publications") or []:
                pub = parse_publication_ref(ref)
                if pub is not None:
                    supp_pubs.append(pub)
                    if pub.doi:
                        dois.append(pub.doi)
        substrates.append(
            ProteinSubstrateRecord(
                substrate=substrate,
                oligomer_only=bool(oligomer_only) if oligomer_only is not None else None,
                verified=bool(verified) if verified is not None else None,
                evidence_type=EvidenceType.CURATED,
                supporting_publication_dois=dois,
                supporting_publications=supp_pubs,
            )
        )

    publications: list[PublicationRecord] = []
    for ref in payload.get("literature") or payload.get("publications") or []:
        pub = parse_publication_ref(ref)
        if pub is not None:
            publications.append(pub)

    organism = parse_organism(payload.get("organism"))
    uniprot_accession = _first(payload, "uniprot_accession", "uniprot", "primary_accession")
    accessions_raw = payload.get("accessions") or []
    external_refs: dict[str, Any] = {}
    if payload.get("alphafold_url"):
        external_refs["alphafold_url"] = payload["alphafold_url"]
    if payload.get("pdb"):
        external_refs["pdb"] = payload["pdb"]
    for key in ("doi", "pmid", "links", "external_links", "xrefs"):
        if payload.get(key) is not None:
            external_refs[key] = payload[key]

    return ProteinRecord(
        name=_first(payload, "name", "protein_name", "title"),
        synonyms=payload.get("synonyms") or [],
        sequence=sequence,
        sequence_md5=md5,
        uniprot_accession=str(uniprot_accession) if uniprot_accession else None,
        accessions=accessions_raw,
        gene_names=payload.get("genes") or payload.get("gene_names") or [],
        organism=organism,
        strain_identifier=_strain_identifier(payload),
        substrates=substrates,
        verified=payload.get("verified"),
        publications=publications,
        external_refs=external_refs,
        source="pazy",
        source_id=str(payload["id"]) if payload.get("id") is not None else None,
        source_url=(
            f"https://www.pazy.eu/protein/{payload['id']}"
            if payload.get("id") is not None
            else None
        ),
        raw_payload=payload,
        retrieved_at=datetime.now(UTC),
    )


class PAZyAdapter(BaseSourceAdapter):
    """Adapter for the PAZy REST API and assay dataset download."""

    name = "pazy"
    base_url = PAZY_BASE_URL
    api_version = None  # PAZy does not publish a REST API version string.
    assay_dataset_url = PAZY_ASSAY_DATASET_URL
    assay_filename = PAZY_ASSAY_FILENAME
    transformation_version = TransformationVersion.PAZY_PROTEIN.value

    def __init__(self, client: HttpSourceClient | None = None, **kwargs: Any) -> None:
        super().__init__(client or HttpSourceClient(PAZY_BASE_URL, **kwargs))

    async def health_check(self) -> bool:
        try:
            await self.client.get_json("/proteins/counts/", use_cache=False)
            return True
        except Exception as exc:  # noqa: BLE001 - health probe must not raise
            logger.warning("PAZy health check failed: %s", exc)
            return False

    # -- proteins ----------------------------------------------------------
    def _protein_params(
        self,
        *,
        substrates: list[str] | None = None,
        substrate_mode: str | None = None,
        accession: str | None = None,
        organism: str | None = None,
        domain: str | None = None,
        phylum: str | None = None,
        doi: str | None = None,
        verified: bool | None = None,
        has_sequence: bool | None = None,
        exclude_oligomer_only: bool | None = None,
        name: str | None = None,
        sort: str | None = None,
        direction: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, Any]]:
        params: list[tuple[str, Any]] = []
        for sub in substrates or []:
            params.append(("substrate", sub))
        if substrate_mode:
            params.append(("substrate_mode", substrate_mode))
        for key, value in (
            ("accession", accession),
            ("organism", organism),
            ("domain", domain),
            ("phylum", phylum),
            ("doi", doi),
            ("name", name),
            ("sort", sort),
            ("dir", direction),
        ):
            if value is not None:
                params.append((key, value))
        if verified is not None:
            params.append(("verified", str(verified).lower()))
        if has_sequence is not None:
            params.append(("has_sequence", str(has_sequence).lower()))
        if exclude_oligomer_only is not None:
            params.append(("exclude_oligomer_only", str(exclude_oligomer_only).lower()))
        params.append(("limit", limit))
        params.append(("offset", offset))
        return params

    async def list_proteins_page(
        self, *, limit: int = 100, offset: int = 0, **filters: Any
    ) -> PAZyProteinPage:
        params = self._protein_params(limit=limit, offset=offset, **filters)
        payload = await self.client.get_json("/proteins/", params=params)
        if isinstance(payload, list):
            raw_results = [p for p in payload if isinstance(p, dict)]
            return PAZyProteinPage(
                count=len(raw_results),
                results=[parse_protein(p) for p in raw_results],
                raw_results=raw_results,
                raw={"results": raw_results},
            )
        if not isinstance(payload, dict):
            raise SourceResponseError("PAZy /proteins/ returned an unexpected payload")
        raw_results = [p for p in (payload.get("results") or []) if isinstance(p, dict)]
        return PAZyProteinPage(
            count=payload.get("count"),
            next=payload.get("next"),
            previous=payload.get("previous"),
            results=[parse_protein(p) for p in raw_results],
            raw_results=raw_results,
            raw=payload,
        )

    async def iter_proteins(
        self, *, page_size: int = 100, max_records: int = 0, **filters: Any
    ) -> AsyncIterator[ProteinRecord]:
        """Yield normalized proteins page by page (incremental sync)."""
        offset = 0
        fetched = 0
        while True:
            page = await self.list_proteins_page(limit=page_size, offset=offset, **filters)
            if not page.results:
                break
            for record in page.results:
                yield record
                fetched += 1
                if max_records and fetched >= max_records:
                    return
            offset += len(page.results)
            if page.count is not None and offset >= page.count:
                break
            if len(page.results) < page_size:
                break

    async def get_protein(self, protein_id: str | int) -> ProteinRecord:
        payload = await self.client.get_json(f"/proteins/{quote(str(protein_id), safe='')}/")
        if not isinstance(payload, dict):
            raise SourceResponseError("PAZy protein detail payload is not an object")
        return parse_protein(payload)

    async def get_counts(self, **filters: Any) -> dict[str, Any]:
        params = self._protein_params(limit=1, offset=0, **filters)
        # counts endpoint takes the same filters minus pagination semantics
        params = [(k, v) for k, v in params if k not in ("limit", "offset")]
        payload = await self.client.get_json("/proteins/counts/", params=params)
        if not isinstance(payload, dict):
            raise SourceResponseError("PAZy /proteins/counts/ returned an unexpected payload")
        return payload

    # -- reference data ----------------------------------------------------
    async def get_filters(self) -> dict[str, Any]:
        payload = await self.client.get_json("/filters/")
        return payload if isinstance(payload, dict) else {"raw": payload}

    async def list_substrates(self) -> list[SubstrateRecord]:
        payload = await self.client.get_json("/substrates/")
        items = payload if isinstance(payload, list) else (payload or {}).get("results") or []
        out: list[SubstrateRecord] = []
        for item in items:
            sub = parse_substrate(item)
            if sub is not None:
                sub.source = "pazy"
                out.append(sub)
        return out

    async def list_organisms(self, *, limit: int = 100, offset: int = 0) -> list[OrganismRecord]:
        payload = await self.client.get_json(
            "/organisms/", params={"limit": limit, "offset": offset}
        )
        items = payload if isinstance(payload, list) else (payload or {}).get("results") or []
        out: list[OrganismRecord] = []
        for item in items:
            org = parse_organism(item)
            if org is not None:
                out.append(org)
        return out

    async def list_strain_identifiers(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        payload = await self.client.get_json(
            "/strain-identifiers/", params={"limit": limit, "offset": offset}
        )
        if isinstance(payload, list):
            return payload
        return list((payload or {}).get("results") or [])

    async def list_literature(
        self,
        *,
        doi: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[PublicationRecord]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if doi:
            params["doi"] = doi
        payload = await self.client.get_json("/literature/", params=params)
        items = payload if isinstance(payload, list) else (payload or {}).get("results") or []
        out: list[PublicationRecord] = []
        for item in items:
            pub = parse_publication_ref(item)
            if pub is not None:
                out.append(pub)
        return out

    # -- bulk exports ------------------------------------------------------
    async def get_fasta(self, **filters: Any) -> str:
        params = self._protein_params(limit=10000, offset=0, **filters)
        return await self.client.get_text("/proteins/fasta/", params=params)

    async def get_csv(self, **filters: Any) -> str:
        params = self._protein_params(limit=10000, offset=0, **filters)
        return await self.client.get_text("/proteins/csv/", params=params)

    async def get_csv_sequences(self, **filters: Any) -> str:
        params = self._protein_params(limit=10000, offset=0, **filters)
        return await self.client.get_text("/proteins/csv-sequences/", params=params)

    async def get_json_export(self, **filters: Any) -> Any:
        params = self._protein_params(limit=10000, offset=0, **filters)
        return await self.client.get_json("/proteins/json/", params=params)

    # -- assay dataset -----------------------------------------------------
    async def download_assay_dataset(
        self,
        target_path: Path | None = None,
        *,
        url: str | None = None,
    ) -> Path:
        """Download the versioned PAZy assay dataset to the local raw area.

        The caller (dataset importer) records checksum, filename, download
        date, source URL, and a validation report.
        """
        from enzyme_x.config import get_settings

        settings = get_settings()
        destination = Path(target_path) if target_path else settings.raw_dir / self.assay_filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_url = url or self.assay_dataset_url
        # The download lives on www.pazy.eu, not the API host: use a one-off
        # client based at that origin.
        from enzyme_x.sources.base import HttpSourceClient as _Client

        origin = self.assay_dataset_url.rsplit("/downloads/", 1)[0]
        async with _Client(origin, settings=self.client.settings) as dl_client:
            path = "/downloads/" + source_url.rsplit("/downloads/", 1)[-1]
            data = await dl_client.get_bytes(path, use_cache=False)
        destination.write_bytes(data)
        logger.info("downloaded PAZy assay dataset to %s (%s bytes)", destination, len(data))
        return destination
