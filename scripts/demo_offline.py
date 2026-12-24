"""Offline demonstration of the Enzyme-X Phase 1 research workflow.

This script is explicitly **fixture-based**: HTTP responses are served from
``tests/fixtures`` (transcribed from the real PAZy / UniProt / Europe PMC
response schemas) through an ``httpx`` mock transport. No network access is
used and no scientific claim in the demo should be treated as a live result.

It demonstrates, end to end:

1. Database initialization.
2. PAZy PET protein synchronization (fixture).
3. UniProt enrichment by accession (fixture).
4. Europe PMC literature search (fixture).
5. Storage + publication matching + deterministic evidence extraction.
6. Listing proteins.
7. Dataset export (CSV).
8. Re-running the identical ingestion and confirming zero duplicates.

Usage::

    uv run python scripts/demo_offline.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from enzyme_x.config import get_settings
from enzyme_x.database.models import Base
from enzyme_x.database.repositories import ProteinRepository
from enzyme_x.database.session import create_engine_and_sessionmaker
from enzyme_x.datasets.exporters import export_dataset
from enzyme_x.research.coordinator import ResearchCoordinator
from enzyme_x.research.query import ResearchQuery
from enzyme_x.sources.base import HttpSourceClient
from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter
from enzyme_x.sources.pazy.client import PAZyAdapter
from enzyme_x.sources.uniprot.client import UniProtAdapter

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "api.pazy.eu" in url and "/proteins/" in url:
        return httpx.Response(200, json=_load("pazy_proteins_page.json"))
    if "rest.uniprot.org" in url:
        return httpx.Response(200, json=_load("uniprot_entry.json"))
    if "europepmc" in url and "/search" in url:
        return httpx.Response(200, json=_load("europepmc_search.json"))
    return httpx.Response(404, text=f"no fixture for {url}")


def _client(base_url: str, settings) -> HttpSourceClient:
    transport = httpx.MockTransport(_handler)
    client = httpx.AsyncClient(base_url=base_url, transport=transport, follow_redirects=True)
    return HttpSourceClient(
        base_url,
        settings=settings,
        client=client,
        use_cache=False,
        backoff_base=0.001,
    )


async def main() -> None:
    settings = get_settings()
    engine, factory = create_engine_and_sessionmaker(settings)
    Base.metadata.create_all(engine)
    print(f"Database: {settings.resolved_database_url}")
    print("Mode: OFFLINE FIXTURE DEMO (responses transcribed from real schemas)")

    session = factory()
    try:
        coordinator = ResearchCoordinator(
            session,
            pazy=PAZyAdapter(client=_client("https://api.pazy.eu/api", settings)),
            uniprot=UniProtAdapter(client=_client("https://rest.uniprot.org/uniprotkb", settings)),
            europe_pmc=EuropePMCAdapter(
                client=_client("https://www.ebi.ac.uk/europepmc/webservices/rest/", settings)
            ),
        )
        query = ResearchQuery.from_topic(
            "PET-degrading enzymes", substrates=["PET"], max_publications_per_term=5
        )
        print("\n--- Run 1 ---")
        summary = await coordinator.run(query)
        print(summary.as_text())
        await coordinator.close()

        proteins = ProteinRepository(session).list(limit=10, offset=0)
        print("\nStored proteins:")
        for protein in proteins:
            print(
                f"  - {protein.name} (UniProt {protein.uniprot_accession}, "
                f"PAZy {protein.source_id}, length {protein.sequence_length})"
            )

        export = export_dataset(
            session,
            table="proteins",
            format="csv",
            settings_data_dir=settings.datasets_dir,
        )
        print(
            f"\nExport: {export['files'][0]['path']} sha256={export['files'][0]['checksum_sha256']}"
        )

        # Re-run the identical workflow: idempotency check.
        coordinator2 = ResearchCoordinator(
            session,
            pazy=PAZyAdapter(client=_client("https://api.pazy.eu/api", settings)),
            uniprot=UniProtAdapter(client=_client("https://rest.uniprot.org/uniprotkb", settings)),
            europe_pmc=EuropePMCAdapter(
                client=_client("https://www.ebi.ac.uk/europepmc/webservices/rest/", settings)
            ),
        )
        print("\n--- Run 2 (re-ingestion; expect 0 created) ---")
        summary2 = await coordinator2.run(query)
        print(
            f"proteins_created={summary2.proteins_created} "
            f"publications_created={summary2.publications_created} "
            f"evidence_created={summary2.evidence_claims_created}"
        )
        await coordinator2.close()
        total = ProteinRepository(session).count()
        print(f"Total proteins after re-ingestion: {total} (no duplicates)")
        assert summary2.proteins_created == 0
        assert summary2.publications_created == 0
        assert summary2.evidence_claims_created == 0
    finally:
        session.close()
        engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
