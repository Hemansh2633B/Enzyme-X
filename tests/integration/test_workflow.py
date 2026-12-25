"""Integration tests: complete offline research ingestion workflow.

Synthetic (fixture-based) PAZy -> UniProt -> Europe PMC -> evidence ->
export -> re-ingest, asserting idempotency at every step (prompt §16.2).
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from enzyme_x.database.repositories import (
    EvidenceRepository,
    ExperimentRepository,
    ProteinRepository,
    PublicationRepository,
)
from enzyme_x.datasets.exporters import export_dataset
from enzyme_x.datasets.importers.pazy_assays import PAZyAssayImporter, parse_pazy_assay_payload
from enzyme_x.research.coordinator import ResearchCoordinator
from enzyme_x.research.query import ResearchQuery
from enzyme_x.services.ingestion import IngestionService
from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter, parse_europepmc_result
from enzyme_x.sources.pazy.client import PAZyAdapter, parse_protein
from enzyme_x.sources.uniprot.client import UniProtAdapter, parse_uniprot_entry


def test_ingest_proteins_idempotent(db, pazy_page) -> None:
    service = IngestionService(db)
    records = [parse_protein(p) for p in pazy_page["results"]]
    first = service.ingest_proteins(records)
    assert first.records_created == 2

    second = service.ingest_proteins(records)
    assert second.records_created == 0
    assert second.records_updated == 2
    assert ProteinRepository(db).count() == 2

    # Re-ingestion must not duplicate substrate associations.
    protein = ProteinRepository(db).by_uniprot_accession("A0A0K8P6T7")
    assert protein is not None
    assert len(protein.associations) == 1
    assert protein.associations[0].oligomer_only is False
    mhetase = ProteinRepository(db).by_uniprot_accession("A0A0K8P6T8")
    assert mhetase is not None
    assert mhetase.associations[0].oligomer_only is True


def test_uniprot_enrichment_fills_without_overwriting_sequence(
    db, pazy_page, uniprot_entry
) -> None:
    service = IngestionService(db)
    service.ingest_proteins([parse_protein(p) for p in pazy_page["results"]])
    enriched = parse_uniprot_entry(uniprot_entry)
    # Same sequence as fixture PAZy record -> clean enrichment.
    _, created = service.upsert_protein(enriched, commit=True)
    assert created is False
    protein = ProteinRepository(db).by_uniprot_accession("A0A0K8P6T7")
    assert protein is not None
    assert protein.ec_numbers == ["3.1.1.101"]


def test_sequence_conflict_is_recorded_not_overwritten(db, pazy_page) -> None:
    service = IngestionService(db)
    service.ingest_proteins([parse_protein(pazy_page["results"][0])])
    original_md5 = ProteinRepository(db).by_uniprot_accession("A0A0K8P6T7").sequence_md5  # type: ignore[union-attr]

    conflicting = parse_protein(pazy_page["results"][0])
    conflicting.sequence = "ACDEFGHIKLMNPQRSTVWY"
    from enzyme_x.core.identifiers import sequence_md5

    conflicting.sequence_md5 = sequence_md5(conflicting.sequence)
    service.upsert_protein(conflicting, commit=True)

    protein = ProteinRepository(db).by_uniprot_accession("A0A0K8P6T7")
    assert protein is not None
    assert protein.sequence_md5 == original_md5


def test_publication_dedup_by_doi(db, europepmc_search) -> None:
    pub = parse_europepmc_result(europepmc_search["resultList"]["result"][0])
    service = IngestionService(db)
    first, created1 = service.upsert_publication(pub, commit=True)
    second, created2 = service.upsert_publication(pub, commit=True)
    assert created1 and not created2
    assert first.id == second.id
    assert PublicationRepository(db).count() == 1


def test_assay_import_idempotent(db, pazy_page, pazy_assays, tmp_path) -> None:
    service = IngestionService(db)
    service.ingest_proteins([parse_protein(p) for p in pazy_page["results"]])

    path = tmp_path / "pazy_assays.json"
    path.write_text(json.dumps(pazy_assays), encoding="utf-8")
    importer = PAZyAssayImporter(service)
    result1 = importer.import_file(path)
    assert result1["status"] == "completed"
    assert result1["ingestion"]["records_created"] == 3
    assert ExperimentRepository(db).count() == 3

    result2 = importer.import_file(path)
    assert result2["ingestion"]["records_created"] == 0
    assert ExperimentRepository(db).count() == 3

    # Original units preserved; normalized values remain NULL (no conversion).
    experiments = ExperimentRepository(db).list(limit=10)
    mass_loss = [e for e in experiments if e.endpoint == "mass_loss_percent"][0]
    assert mass_loss.unit == "%"
    assert mass_loss.value == 0.2
    assert mass_loss.normalized_value is None
    # Oligomer assay kept distinct from polymer assay.
    categories = {e.material_category for e in experiments}
    assert categories == {"polymer", "oligomer"}


def test_assay_parser_rejects_unknown_shape() -> None:
    with pytest.raises(ValueError):
        parse_pazy_assay_payload({"unexpected": object()})


def test_export_roundtrip(db, pazy_page, tmp_path) -> None:
    service = IngestionService(db)
    service.ingest_proteins([parse_protein(p) for p in pazy_page["results"]])
    csv_result = export_dataset(
        db, table="proteins", format="csv", output_path=tmp_path / "proteins.csv"
    )
    assert csv_result["files"][0]["checksum_sha256"]
    assert (tmp_path / "proteins.csv").read_text().count("IsPETase") == 1
    json_result = export_dataset(
        db, table="proteins", format="json", output_path=tmp_path / "proteins.json"
    )
    data = json.loads((tmp_path / "proteins.json").read_text())
    assert len(data) == 2
    assert json_result["files"][0]["bytes"] > 0


@pytest.mark.asyncio
@respx.mock
async def test_full_research_workflow_offline(
    db, settings, pazy_page, uniprot_entry, europepmc_search
) -> None:
    """End-to-end offline workflow: PAZy -> UniProt -> Europe PMC -> evidence -> re-run."""
    settings.retry_count = 1

    def pazy_client():
        from enzyme_x.sources.base import HttpSourceClient

        return HttpSourceClient(
            "https://api.pazy.eu/api", settings=settings, use_cache=False, backoff_base=0.001
        )

    respx.get("https://api.pazy.eu/api/proteins/").mock(
        return_value=httpx.Response(200, json=pazy_page)
    )
    respx.get("https://rest.uniprot.org/uniprotkb/A0A0K8P6T7").mock(
        return_value=httpx.Response(200, json=uniprot_entry)
    )
    respx.get("https://rest.uniprot.org/uniprotkb/A0A0K8P6T8").mock(
        return_value=httpx.Response(200, json=uniprot_entry)
    )
    respx.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search").mock(
        return_value=httpx.Response(200, json=europepmc_search)
    )

    query = ResearchQuery.from_topic(
        "PET-degrading enzymes",
        substrates=["PET"],
        max_publications_per_term=5,
    )

    async def run_once():
        coordinator = ResearchCoordinator(
            db,
            pazy=PAZyAdapter(client=pazy_client()),
            uniprot=UniProtAdapter(
                client=__import__(
                    "enzyme_x.sources.base", fromlist=["HttpSourceClient"]
                ).HttpSourceClient(
                    "https://rest.uniprot.org/uniprotkb",
                    settings=settings,
                    use_cache=False,
                    backoff_base=0.001,
                )
            ),
            europe_pmc=EuropePMCAdapter(
                client=__import__(
                    "enzyme_x.sources.base", fromlist=["HttpSourceClient"]
                ).HttpSourceClient(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/",
                    settings=settings,
                    use_cache=False,
                    backoff_base=0.001,
                )
            ),
        )
        try:
            return await coordinator.run(query)
        finally:
            await coordinator.close()

    summary1 = await run_once()
    assert summary1.proteins_retrieved == 2
    assert summary1.publications_retrieved >= 1
    assert summary1.evidence_claims_created > 0
    assert ProteinRepository(db).count() == 2
    assert PublicationRepository(db).count() >= 1
    assert EvidenceRepository(db).count() > 0

    protein_count = ProteinRepository(db).count()
    publication_count = PublicationRepository(db).count()
    evidence_count = EvidenceRepository(db).count()

    summary2 = await run_once()
    assert summary2.proteins_created == 0
    assert summary2.publications_created == 0
    assert ProteinRepository(db).count() == protein_count
    assert PublicationRepository(db).count() == publication_count
    assert EvidenceRepository(db).count() == evidence_count


def test_evidence_review_queue(db, pazy_page) -> None:
    service = IngestionService(db)
    service.ingest_proteins([parse_protein(pazy_page["results"][0])])
    from enzyme_x.research.evidence import claims_from_protein

    claims = claims_from_protein(parse_protein(pazy_page["results"][0]))
    summary = service.ingest_evidence_claims(claims)
    assert summary.records_created >= 1
    claim = EvidenceRepository(db).list(limit=1)[0]
    assert claim.review_status == "pending"
    claim.review_status = "accepted"
    db.commit()
    assert EvidenceRepository(db).get_or_404(claim.claim_id).review_status == "accepted"
    # Re-ingesting must not duplicate or reset the reviewed claim.
    service.ingest_evidence_claims(claims)
    assert EvidenceRepository(db).count() == summary.records_created
