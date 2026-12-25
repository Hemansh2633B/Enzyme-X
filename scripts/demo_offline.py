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
9. Phase 4 (offline): one deterministic EGIR iteration (gap detection,
   fake retrieval, candidate verification, scorecard).
10. Phase 2 (offline): sequence validation, 43 physicochemical descriptors,
   a fixture-model embedding (cache reuse verified), and a JSON profile
   export under ``data/derived/demo_exports/``.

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
    import enzyme_x.database.intelligence_models  # noqa: F401 - register Phase 5+6 tables
    import enzyme_x.database.prediction_models  # noqa: F401 - register Phase 3 tables
    import enzyme_x.database.protein_models  # noqa: F401 - register Phase 2 tables
    import enzyme_x.database.research_models  # noqa: F401 - register Phase 4 tables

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

        # --- Phase 2: protein intelligence (offline, fixture model) ---
        print("\n--- Phase 2: sequence validation + features + embeddings ---")
        from enzyme_x.protein_intelligence.consolidation.profile import (
            export_profile_json,
        )
        from enzyme_x.protein_intelligence.embeddings.config import (
            EmbeddingModelConfig,
        )
        from enzyme_x.protein_intelligence.embeddings.fixture import (
            FixtureEmbeddingModel,
        )
        from enzyme_x.protein_intelligence.service import (
            ProteinIntelligenceService,
        )

        intel = ProteinIntelligenceService(session, settings=settings)
        report = intel.validate_protein("A0A0K8P6T7")
        print(
            f"validation: status={report['status']} length={report['length']} "
            f"sha256={report['sequence_sha256'][:16]}..."
        )
        analyzed = intel.analyze_protein("A0A0K8P6T7")
        print(
            f"descriptors: {len(analyzed['features'])} "
            f"(schema {analyzed['feature_schema_version']})"
        )

        fixture_cfg = EmbeddingModelConfig(
            model_name="fixture-test",
            model_id="enzyme-x/fixture-test-v0",
            device="cpu",
            dtype="float32",
            local_files_only=True,
        )
        emb1 = intel.generate_embedding(
            "A0A0K8P6T7", model=FixtureEmbeddingModel(), config=fixture_cfg
        )
        emb2 = intel.generate_embedding(
            "A0A0K8P6T7", model=FixtureEmbeddingModel(), config=fixture_cfg
        )
        print(
            f"embedding: created={emb1['created']} dim={emb1['dimension']} "
            f"second_run_reused={emb2['reused']} (TEST FIXTURE model, not a PLM)"
        )
        assert emb2["reused"] is True and emb2["embedding_id"] == emb1["embedding_id"]

        exports_dir = settings.data_dir / "derived" / "demo_exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        info = export_profile_json(intel.get_profile("A0A0K8P6T7"), exports_dir / "profile.json")
        print(f"profile export: {info['path']} sha256={info['checksum_sha256'][:16]}...")

        # Phase 3: audit + dataset build on the seeded fixture experiments.
        # The fixture holds only a handful of rows, so the honest outcome is
        # a persisted `not_eligible` dataset listing the exact missing gates.
        from enzyme_x.prediction.service import PredictionService

        prediction = PredictionService(session, settings=settings)
        audit = prediction.audit()
        print(
            f"prediction audit: experiments={audit['total_experiments']} "
            f"numeric={audit['experiments_with_numeric_value']} "
            f"targets={audit['target_mapping_preview']}"
        )
        built = prediction.build_dataset("tpa_release", embedding_model_name="fixture-test")
        print(
            f"dataset build: status={built['status']} "
            f"observations={built['observation_count']} "
            f"reasons={built['eligibility']['reasons']}"
        )

        # Phase 4: one deterministic EGIR iteration with a fake searcher.
        # The fixture protein A0A0K8P6T7 gains a structured-evidence
        # candidate claim that must verify (or be honestly reported).
        import uuid as _uuid

        from enzyme_x.core.schemas import PublicationRecord
        from enzyme_x.research.orchestrator import ResearchOrchestrator
        from enzyme_x.research.retrieval import FakeSearcher

        _suffix = _uuid.uuid4().hex[:8]
        demo_record = PublicationRecord(
            source="fake",
            source_id=f"demo-fake-{_suffix}",
            doi=f"10.9999/demo.petase.{_suffix}",
            title="PETase TPA release from PET film (demo fixture)",
            abstract="TPA release was quantified during PET film incubation.",
            citation_metadata={
                "structured_evidence": [
                    {
                        "protein_uniprot_accession": "A0A0K8P6T7",
                        "substrate": "PET",
                        "material_category": "polymer",
                        "endpoint": "TPA_concentration",
                        "value": 0.5,
                        "unit": "mM",
                        "conditions": {"temperature_c": 70.0, "ph": 8.0},
                        "extracted_text": (
                            "TPA concentration reached 0.5 mM after incubation "
                            "of PET film at 70 C and pH 8.0."
                        ),
                    }
                ]
            },
        )
        searcher = FakeSearcher(handler=lambda query, limit: [demo_record])
        orchestrator = ResearchOrchestrator(session, settings=settings, searcher=searcher)
        research_session = orchestrator.create_session(
            "Demo: find PET TPA-release evidence for A0A0K8P6T7"
        )
        finished = orchestrator.run(research_session.id, max_iterations=1)
        summary = orchestrator.session_summary(finished.id)
        ev = summary["indicators"]["evidence"]
        print(
            f"autonomous research: status={finished.status} "
            f"verified_claims={ev['verified_claims']} "
            f"candidates={ev['candidate_claims']} "
            f"open_gaps={summary['open_gaps']}"
        )
        # Phase 5+6: knowledge graph, dashboard statistics, active learning,
        # and the evidence-import -> review -> promote journey.
        from enzyme_x.active_learning.service import recommend as al_recommend
        from enzyme_x.active_learning.service import run_summary as al_summary
        from enzyme_x.evidence_integration.service import create_import as ev_create
        from enzyme_x.evidence_integration.service import promote_import as ev_promote
        from enzyme_x.evidence_integration.service import review_record as ev_review
        from enzyme_x.evidence_integration.service import validate_import as ev_validate
        from enzyme_x.knowledge_graph.builder import sync_graph, validate_graph
        from enzyme_x.knowledge_graph.dashboard import overview as dash_overview
        from enzyme_x.knowledge_graph.dashboard import research_statistics as dash_research

        sync = sync_graph(session)
        quality = validate_graph(session)
        print(
            f"knowledge graph: status={sync['status']} nodes={quality['total_nodes']} "
            f"edges={quality['total_edges']} orphans={quality['orphan_count']} "
            f"invalid_edges={len(quality['invalid_edges'])}"
        )
        dash = dash_overview(session)
        print(
            f"dashboard: proteins={dash['proteins_total']} experiments={dash['experiments_total']} "
            f"publications={dash['publications_total']}"
        )
        # Active learning over the demo proteins (no champion needed for the
        # structural scores; predictions are optional and stay computational).
        run = al_recommend(
            session,
            settings,
            target_key="tpa_release",
            strategy="combined",
            batch_size=2,
            use_predictions=False,
        )
        summary = al_summary(session, run.id)
        selected = [c for c in summary["candidates"] if c["selected"]]
        print(
            f"active learning: pool={run.candidate_count} selected={run.selected_count} "
            f"top={[c.get('accession') or c['protein_id'] for c in selected]}"
        )
        first_selected = selected[0] if selected else None
        if first_selected:
            ev_review_selected = [c for c in summary["candidates"] if c["selected"]][0]
            from enzyme_x.active_learning.service import review_candidate as al_review

            al_review(
                session,
                ev_review_selected["id"],
                action="approved",
                reviewer="demo",
                note="demo approval",
            )
            print("active learning: top candidate approved by demo reviewer")
        # Evidence import journey for one measured/demo protein accession.
        demo_accession = None
        from enzyme_x.database.repositories import ProteinRepository as _PR

        proteins = _PR(session).list(limit=1)
        if proteins:
            demo_accession = proteins[0].uniprot_accession or proteins[0].id
        if demo_accession:
            from enzyme_x.database.models import Experiment as _Experiment

            prior = (
                session.query(_Experiment)
                .filter(_Experiment.source_record_id.like("evidence_import:%"))
                .count()
            )
            demo_value = 0.42 + 0.01 * prior
            csv_text = (
                "accession,substrate,endpoint,value,unit,doi,temperature_c,ph\n"
                f"{demo_accession},PET,TPA_concentration,{demo_value:.2f},mM,"
                f"10.0/demo-offline-{prior + 1},70,8.0\n"
            )
            imp = ev_create(
                session,
                settings=settings,
                filename="demo_measurements.csv",
                raw=csv_text.encode(),
                source_name="offline_demo",
            )
            counts = ev_validate(session, imp.id)
            print(f"evidence import: id={imp.id[:8]}… counts={counts['counts']}")
            from enzyme_x.database.repositories import IntelligenceRepository as _IR

            records = _IR(session).import_records(imp.id)
            pending = [r for r in records if r.status == "pending_review"]
            if pending:
                ev_review(
                    session, pending[0].id, action="accept", reviewer="demo", note="demo review"
                )
                promoted = ev_promote(
                    session, imp.id, settings=settings, actor="demo", rebuild=False
                )
                print(
                    f"evidence import: promoted={len(promoted['added_experiments'])} experiment(s)"
                )
            sync2 = sync_graph(session)
            print(
                f"knowledge graph resync: nodes+{sync2['nodes_created']} "
                f"edges+{sync2['edges_created']}"
            )
        research_stats = dash_research(session)
        print(
            f"research statistics: sessions={research_stats['sessions_total']} "
            f"claims={research_stats['claims_total']}"
        )
    finally:
        session.close()
        engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
