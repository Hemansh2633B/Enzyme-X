"""Research coordinator: the end-to-end Phase 1 research workflow.

Workflow (prompt §5):

1. Interpret the topic and expand search terms (stored with the run).
2. Retrieve enzyme records from PAZy (primary discovery).
3. Enrich records carrying a UniProt accession via UniProt.
4. Discover publications with Europe PMC.
5. Match publications to proteins (DOI-strong and textual, reason recorded).
6. Optionally retrieve open-access full text (legal access only).
7. Extract deterministic evidence claims (classified, pending review).
8. Persist everything idempotently with provenance and record an
   ``IngestionRun`` trace.
9. Return a research summary.

Source failures degrade gracefully: a Europe PMC outage, for example, is
recorded in the run errors but never discards PAZy records already stored.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.core.schemas import IngestionSummary, ProteinRecord, PublicationRecord
from enzyme_x.extraction.deterministic import DeterministicExtractor
from enzyme_x.extraction.llm import LLMExtractor
from enzyme_x.logging import get_logger
from enzyme_x.research.evidence import claims_from_protein, claims_from_publication
from enzyme_x.research.literature import match_publications_to_proteins
from enzyme_x.research.query import ResearchQuery
from enzyme_x.services.ingestion import IngestionService
from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter
from enzyme_x.sources.pazy.client import PAZyAdapter
from enzyme_x.sources.uniprot.client import UniProtAdapter

logger = get_logger(__name__)


class ResearchSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str
    search_terms: list[str] = Field(default_factory=list)
    proteins_retrieved: int = 0
    proteins_created: int = 0
    proteins_updated: int = 0
    proteins_enriched: int = 0
    publications_retrieved: int = 0
    publications_created: int = 0
    publication_matches: int = 0
    evidence_claims_created: int = 0
    degraded_sources: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    protein_ids: list[str] = Field(default_factory=list)
    uniprot_accessions: list[str] = Field(default_factory=list)
    publication_dois: list[str] = Field(default_factory=list)

    def as_text(self) -> str:
        lines = [
            f"Research topic: {self.topic}",
            f"Search terms: {', '.join(self.search_terms)}",
            f"Proteins retrieved: {self.proteins_retrieved} "
            f"(created {self.proteins_created}, updated {self.proteins_updated}, "
            f"UniProt-enriched {self.proteins_enriched})",
            f"Publications retrieved: {self.publications_retrieved} "
            f"(created {self.publications_created}, matched {self.publication_matches})",
            f"Evidence claims created (pending review): {self.evidence_claims_created}",
        ]
        if self.degraded_sources:
            lines.append(f"Degraded sources: {', '.join(self.degraded_sources)}")
        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"  - {w}" for w in self.warnings)
        if self.errors:
            lines.append("Errors:")
            lines.extend(f"  - {e}" for e in self.errors)
        lines.append(
            "Note: evidence claims are classified (curated / literature assertion / "
            "experimental) and pending human review; they are not validated "
            "experimental ground truth."
        )
        return "\n".join(lines)


class ResearchCoordinator:
    """Coordinates PAZy, UniProt, and Europe PMC adapters + ingestion."""

    def __init__(
        self,
        session: Session,
        *,
        pazy: PAZyAdapter | None = None,
        uniprot: UniProtAdapter | None = None,
        europe_pmc: EuropePMCAdapter | None = None,
        llm_extractor: LLMExtractor | None = None,
        use_llm: bool = False,
    ) -> None:
        self.session = session
        self.ingestion = IngestionService(session)
        self.pazy = pazy or PAZyAdapter()
        self.uniprot = uniprot or UniProtAdapter()
        self.europe_pmc = europe_pmc or EuropePMCAdapter()
        self.llm_extractor = llm_extractor
        self.use_llm = use_llm
        self.deterministic = DeterministicExtractor()

    async def run(
        self,
        query: ResearchQuery,
        *,
        max_proteins: int = 0,
    ) -> ResearchSummary:
        summary = ResearchSummary(topic=query.topic, search_terms=query.search_terms)
        run = self.ingestion.start_run(
            source="research",
            operation="research",
            parameters={
                **query.model_dump(),
                "max_proteins_override": max_proteins,
            },
        )
        total = IngestionSummary()

        # 1-2. PAZy discovery -------------------------------------------------
        proteins: list[ProteinRecord] = []
        try:
            limit = max_proteins or query.max_proteins
            async for record in self.pazy.iter_proteins(
                page_size=100,
                max_records=limit,
                substrates=query.substrates or None,
            ):
                proteins.append(record)
            self.ingestion.record_source_status("pazy", base_url=self.pazy.base_url, success=True)
        except EnzymeXError as exc:
            message = f"PAZy retrieval failed: {exc}"
            summary.errors.append(message)
            summary.degraded_sources.append("pazy")
            logger.warning(message)
            self.ingestion.record_source_status("pazy", base_url=self.pazy.base_url, success=False)
            proteins = []

        summary.proteins_retrieved = len(proteins)
        total.records_retrieved += len(proteins)
        if proteins:
            result = self.ingestion.ingest_proteins(proteins, commit=True)
            summary.proteins_created = result.records_created
            summary.proteins_updated = result.records_updated
            total.records_created += result.records_created
            total.records_updated += result.records_updated
            total.records_skipped += result.records_skipped
            summary.errors.extend(result.errors)
            summary.protein_ids = [p.source_id for p in proteins if p.source_id]
            summary.uniprot_accessions = [
                p.uniprot_accession for p in proteins if p.uniprot_accession
            ]

            # Deterministic curated-association evidence (pending review).
            claim_records = []
            for protein in proteins:
                claim_records.extend(claims_from_protein(protein))
            if claim_records:
                claim_result = self.ingestion.ingest_evidence_claims(claim_records, commit=True)
                summary.evidence_claims_created += claim_result.records_created
                total.records_created += claim_result.records_created

        # 3. UniProt enrichment ------------------------------------------------
        if query.enrich_uniprot and proteins:
            enriched_by_accession: dict[str, ProteinRecord] = {}
            for protein in proteins:
                accession = protein.uniprot_accession
                if not accession or accession in enriched_by_accession:
                    continue
                try:
                    enriched = await self.uniprot.get_by_accession(accession)
                    enriched_by_accession[accession] = enriched
                except EnzymeXError as exc:
                    summary.warnings.append(f"UniProt enrichment skipped for {accession}: {exc}")
                    logger.warning("UniProt enrichment failed for %s: %s", accession, exc)
            if enriched_by_accession:
                self.ingestion.record_source_status(
                    "uniprot", base_url=self.uniprot.base_url, success=True
                )
                enrich_result = self.ingestion.ingest_proteins(
                    list(enriched_by_accession.values()), commit=True
                )
                summary.proteins_enriched = len(enriched_by_accession)
                summary.errors.extend(enrich_result.errors)
                # Re-attach substrate associations/organism the enrichment
                # record may lack by re-ingesting the PAZy records first is
                # unnecessary: upsert fills missing fields only and keeps
                # existing associations (stored separately). Update the
                # in-memory protein list for literature matching.
                for index, protein in enumerate(proteins):
                    enriched_match = enriched_by_accession.get(protein.uniprot_accession or "")
                    if enriched_match is not None:
                        merged = enriched_match.model_copy(deep=True)
                        merged.substrates = protein.substrates
                        merged.publications = protein.publications
                        merged.source_id = protein.source_id
                        merged.source = protein.source
                        proteins[index] = merged

        # 4-6. Literature --------------------------------------------------------
        publications: list[PublicationRecord] = []
        if query.literature:
            try:
                for term in query.search_terms:
                    async for publication in self.europe_pmc.iter_search(
                        query.europepmc_query(term),
                        page_size=25,
                        max_records=query.max_publications_per_term,
                    ):
                        publications.append(publication)
                self.ingestion.record_source_status(
                    "europepmc", base_url=self.europe_pmc.base_url, success=True
                )
            except EnzymeXError as exc:
                message = f"Europe PMC retrieval failed: {exc}"
                summary.errors.append(message)
                summary.degraded_sources.append("europepmc")
                summary.warnings.append(
                    "Literature discovery unavailable; previously stored PAZy "
                    "records remain queryable."
                )
                logger.warning(message)
                self.ingestion.record_source_status(
                    "europepmc", base_url=self.europe_pmc.base_url, success=False
                )

        # De-duplicate publications by DOI/PMID/PMCID before storing claims.
        unique_publications: list[PublicationRecord] = []
        seen_keys: set[str] = set()
        for publication in publications:
            key = (
                publication.doi
                or publication.pmid
                or publication.pmcid
                or publication.source_id
                or ""
            )
            if key and key in seen_keys:
                continue
            if key:
                seen_keys.add(key)
            unique_publications.append(publication)
        publications = unique_publications
        summary.publications_retrieved = len(publications)
        total.records_retrieved += len(publications)
        if publications:
            pub_result = self.ingestion.ingest_publications(publications, commit=True)
            summary.publications_created = pub_result.records_created
            total.records_created += pub_result.records_created
            total.records_updated += pub_result.records_updated
            summary.publication_dois = [p.doi for p in publications if p.doi]

            # Optional legal full-text retrieval.
            if query.include_full_text:
                for publication in publications:
                    if publication.pmcid and publication.is_open_access:
                        try:
                            xml = await self.europe_pmc.get_full_text_xml(publication.pmcid)
                            publication.raw_payload = {
                                **(publication.raw_payload or {}),
                                "fullTextXML": xml[:200000],
                            }
                            _, _ = self.ingestion.upsert_publication(publication)
                        except EnzymeXError as exc:
                            summary.warnings.append(
                                f"Full text unavailable for {publication.pmcid}: {exc}"
                            )
                self.session.commit()

            # Match + link + extract literature claims.
            matches = match_publications_to_proteins(publications, proteins)
            summary.publication_matches = len(matches)
            protein_by_key = {}
            for protein in proteins:
                if protein.source_id:
                    protein_by_key[protein.source_id] = protein
                if protein.uniprot_accession:
                    protein_by_key[protein.uniprot_accession] = protein
            for match in matches:
                protein_record = protein_by_key.get(
                    match.protein_source_id or ""
                ) or protein_by_key.get(match.protein_uniprot_accession or "")
                pub_row = self.ingestion.publications.resolve(
                    match.publication.doi or match.publication.pmid or ""
                )
                if protein_record is None or pub_row is None:
                    continue
                protein_row = self.ingestion.proteins.resolve(
                    protein_record.source_id or protein_record.uniprot_accession or ""
                )
                if protein_row is None:
                    continue
                self.ingestion.link_protein_publication(
                    protein_row,
                    pub_row,
                    relationship_type=f"literature_match:{match.strength}",
                    source="europepmc",
                )
                claim_records = claims_from_publication(match.publication, protein=protein_record)
                for claim_record in claim_records:
                    claim_record.protein_source_id = protein_record.source_id
                    claim_record.protein_uniprot_accession = protein_record.uniprot_accession
                if claim_records:
                    result = self.ingestion.ingest_evidence_claims(claim_records, commit=True)
                    summary.evidence_claims_created += result.records_created
                    total.records_created += result.records_created
                    summary.errors.extend(result.errors)

            # Optional LLM extraction (always pending, never experimental).
            if self.use_llm and self.llm_extractor is not None:
                for publication in publications:
                    text = publication.abstract or ""
                    if not text:
                        continue
                    try:
                        llm_claims = await self.llm_extractor.extract_from_text_async(
                            text,
                            context={
                                "publication_doi": publication.doi,
                                "source_database": publication.source,
                                "source_record_id": publication.source_id,
                                "source_url": publication.source_url,
                            },
                        )
                    except EnzymeXError as exc:
                        summary.warnings.append(f"LLM extraction skipped: {exc}")
                        continue
                    records = [c.to_record() for c in llm_claims]
                    if records:
                        result = self.ingestion.ingest_evidence_claims(records, commit=True)
                        summary.evidence_claims_created += result.records_created
                        total.records_created += result.records_created

        total.errors = summary.errors
        self.ingestion.finish_run(run, total, status="completed")
        logger.info("research run complete: %s", summary.model_dump())
        return summary

    async def close(self) -> None:
        await self.pazy.close()
        await self.uniprot.close()
        await self.europe_pmc.close()
