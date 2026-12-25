"""AlphaFold Protein Structure Database adapter (Phase 2 §7.2).

Current official API (inspected 2026-12-24): ``GET
https://alphafold.ebi.ac.uk/api/prediction/{uniprot_accession}`` returns a
list of prediction entries (model version via ``latestVersion``, ``cifUrl``,
``pdbUrl``, ``plddtDocUrl``, ``paeDocUrl``, ``globalMetricValue`` mean pLDDT,
fraction fields, entity/chain info). AlphaFold data: CC BY 4.0 (Kinome:
CC BY-NC 4.0) — see docs/model-provenance.md.

Predicted structures are classified ``predicted`` and are never presented
as experimental.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from enzyme_x.core.enums import StructureClassification, StructureSource
from enzyme_x.core.exceptions import SourceResponseError
from enzyme_x.core.identifiers import normalize_accession
from enzyme_x.protein_intelligence.structures.schemas import (
    StructureChainRecord,
    StructureRecord,
)
from enzyme_x.sources.base import HttpSourceClient

ALPHAFOLD_API_BASE = "https://alphafold.ebi.ac.uk/api"
ALPHAFOLD_FILES_BASE = "https://alphafold.ebi.ac.uk"


def parse_alphafold_entry(payload: dict[str, Any]) -> StructureRecord:
    """Normalize one entry of the current /api/prediction response."""
    if not isinstance(payload, dict):
        raise SourceResponseError("AlphaFold prediction entry is not an object")
    accession = normalize_accession(payload.get("uniprotAccession") or payload.get("uniprotId"))
    entry_id = str(payload.get("entryId") or payload.get("modelEntityId") or "")
    if not entry_id and accession:
        entry_id = f"AF-{accession}-F1"
    version = payload.get("latestVersion")
    sequence = payload.get("sequence") or payload.get("uniprotSequence")
    confidence: dict[str, Any] = {}
    for key, out_key in [
        ("globalMetricValue", "mean_plddt_reported"),
        ("fractionPlddtVeryLow", "fraction_plddt_very_low_lt50"),
        ("fractionPlddtLow", "fraction_plddt_low_50_70"),
        ("fractionPlddtConfident", "fraction_plddt_confident_70_90"),
        ("fractionPlddtVeryHigh", "fraction_plddt_very_high_gt90"),
    ]:
        if payload.get(key) is not None:
            confidence[out_key] = payload[key]
    return StructureRecord(
        external_id=entry_id,
        source=StructureSource.ALPHAFOLD_DB,
        classification=StructureClassification.PREDICTED,
        title=payload.get("uniprotDescription") or payload.get("gene"),
        experimental_method=None,
        resolution=None,
        model_version=f"v{version}" if version is not None else None,
        chains=[
            StructureChainRecord(
                chain_id=payload.get("chainId"),
                entity_id=payload.get("modelEntityId"),
                sequence=sequence,
                sequence_length=len(sequence) if isinstance(sequence, str) else None,
                uniprot_accessions=[accession] if accession else [],
            )
        ]
        if sequence or payload.get("chainId")
        else [],
        uniprot_accessions=[accession] if accession else [],
        coordinate_url=payload.get("cifUrl"),
        coordinate_format="mmcif" if payload.get("cifUrl") else None,
        pae_url=payload.get("paeDocUrl"),
        plddt_url=payload.get("plddtDocUrl"),
        source_url=f"https://alphafold.ebi.ac.uk/entry/{accession}" if accession else None,
        experimental_metadata={},
        confidence_metadata=confidence,
        raw_payload=payload,
    )


class AlphaFoldAdapter:
    """Metadata + file retrieval for AlphaFold DB predictions."""

    name = "alphafold_db"
    base_url = ALPHAFOLD_API_BASE

    def __init__(self, client: HttpSourceClient | None = None, **kwargs: Any) -> None:
        self.client = client or HttpSourceClient(ALPHAFOLD_API_BASE, **kwargs)

    async def close(self) -> None:
        await self.client.close()

    async def get_predictions(self, uniprot_accession: str) -> list[StructureRecord]:
        normalized = normalize_accession(uniprot_accession)
        if not normalized:
            raise SourceResponseError("empty UniProt accession for AlphaFold lookup")
        payload = await self.client.get_json(f"/prediction/{quote(normalized, safe='')}")
        items = payload if isinstance(payload, list) else [payload]
        return [parse_alphafold_entry(item) for item in items if isinstance(item, dict)]

    async def get_prediction(
        self, uniprot_accession: str, *, fragment: int = 1
    ) -> StructureRecord | None:
        predictions = await self.get_predictions(uniprot_accession)
        suffix = f"-F{fragment}"
        for record in predictions:
            if record.external_id.endswith(suffix) or fragment == 1:
                return record
        return predictions[0] if predictions else None

    async def download_url(self, url: str) -> bytes:
        """Download an absolute AlphaFold file URL (cif/pdb/pae/plddt JSON)."""
        from urllib.parse import urlparse

        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        async with HttpSourceClient(
            origin,
            settings=self.client.settings,
            cache_dir=self.client.cache_dir,
            use_cache=self.client.use_cache,
            backoff_base=self.client.backoff_base,
        ) as dl_client:
            return await dl_client.get_bytes(path, use_cache=False)
