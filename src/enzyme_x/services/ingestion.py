"""Idempotent ingestion service.

All writes to the scientific database flow through this service. Rules:

* Match proteins by strong identifiers only: source + source id, then
  UniProt accession, then sequence MD5. Never merge by name similarity.
* Match publications by DOI, then PMID, then PMCID, then source id.
* Re-ingesting the same payload creates no duplicates (unique constraints
  plus content-checksum dedup for provenance).
* Conflicting incoming values (e.g. a different sequence for an existing
  accession) are kept as ``annotation_conflicts`` rows — never silently
  overwritten.
* Every imported record gets a ``data_provenance`` row carrying source,
  source record id, URL, retrieval time, transformation version, dataset
  version, and a content checksum, with the raw payload stored separately
  from normalized columns.
* Missing values stay NULL. Nothing is guessed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.core.enums import TransformationVersion
from enzyme_x.core.identifiers import content_checksum, normalize_doi, sequence_length
from enzyme_x.core.schemas import (
    EvidenceClaimRecord,
    ExperimentRecord,
    IngestionSummary,
    OrganismRecord,
    ProteinRecord,
    PublicationRecord,
    SubstrateRecord,
)
from enzyme_x.database.models import (
    AnnotationConflict,
    DataProvenance,
    EvidenceClaim,
    Experiment,
    ImportedDataset,
    IngestionRun,
    Organism,
    Protein,
    ProteinPublicationTable,
    ProteinSubstrateAssociation,
    Publication,
    Substrate,
    _new_id,
    _utcnow,
)
from enzyme_x.database.repositories import (
    DatasetRepository,
    EvidenceRepository,
    ExperimentRepository,
    OrganismRepository,
    ProteinRepository,
    ProvenanceRepository,
    PublicationRepository,
    SourceRepository,
    SubstrateRepository,
)
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

_TRANSFORM_BY_SOURCE = {
    "pazy": TransformationVersion.PAZY_PROTEIN.value,
    "uniprot": TransformationVersion.UNIPROT_PROTEIN.value,
    "europepmc": TransformationVersion.EUROPEPMC_PUBLICATION.value,
    "pazy_assay": TransformationVersion.PAZY_ASSAY.value,
}


def _fill_if_missing(obj: Any, field: str, value: Any) -> bool:
    """Set ``field`` only when currently empty; return True if changed."""
    if value in (None, "", [], {}):
        return False
    current = getattr(obj, field, None)
    if current in (None, "", [], {}):
        setattr(obj, field, value)
        return True
    return False


class IngestionService:
    """Transactional, idempotent writer for normalized scientific records."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.organisms = OrganismRepository(session)
        self.substrates = SubstrateRepository(session)
        self.proteins = ProteinRepository(session)
        self.publications = PublicationRepository(session)
        self.experiments = ExperimentRepository(session)
        self.evidence = EvidenceRepository(session)
        self.provenance = ProvenanceRepository(session)
        self.sources = SourceRepository(session)
        self.datasets = DatasetRepository(session)

    # -- provenance ---------------------------------------------------------
    def add_provenance(
        self,
        *,
        entity_type: str,
        entity_id: str,
        source_name: str,
        source_record_id: str | None = None,
        source_url: str | None = None,
        raw_payload: dict[str, Any] | None = None,
        normalized: Any | None = None,
        transformation_version: str | None = None,
        dataset_version: str | None = None,
        retrieved_at: datetime | None = None,
        checksum_data: Any | None = None,
    ) -> DataProvenance | None:
        checksum = content_checksum(
            checksum_data
            if checksum_data is not None
            else (raw_payload if raw_payload is not None else normalized)
        )
        if self.provenance.exists(entity_type, entity_id, checksum):
            return None
        row = DataProvenance(
            entity_type=entity_type,
            entity_id=entity_id,
            source_name=source_name,
            source_record_id=str(source_record_id) if source_record_id is not None else None,
            source_url=source_url,
            retrieved_at=retrieved_at or _utcnow(),
            transformation_version=transformation_version or _TRANSFORM_BY_SOURCE.get(source_name),
            dataset_version=dataset_version,
            content_checksum=checksum,
            raw_payload=raw_payload,
        )
        self.session.add(row)
        self.session.flush()
        return row

    def _record_conflict(
        self,
        *,
        entity_type: str,
        entity_id: str,
        source: str,
        field: str,
        existing: Any,
        incoming: Any,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.session.add(
            AnnotationConflict(
                entity_type=entity_type,
                entity_id=entity_id,
                source=source,
                field=field,
                existing_value=None if existing is None else str(existing)[:2000],
                incoming_value=None if incoming is None else str(incoming)[:2000],
                status="open",
                details=details or {},
            )
        )
        logger.warning(
            "annotation conflict on %s %s field=%s source=%s (existing kept)",
            entity_type,
            entity_id,
            field,
            source,
        )

    # -- organisms / substrates ---------------------------------------------
    def upsert_organism(self, record: OrganismRecord) -> Organism | None:
        if not record.scientific_name and record.ncbi_taxonomy_id is None:
            return None
        existing = (
            self.organisms.by_taxonomy_id(record.ncbi_taxonomy_id)
            or self.organisms.by_source_id(record.source, record.source_id)
            or self.organisms.by_name(record.scientific_name)
        )
        if existing is None:
            existing = Organism(
                scientific_name=record.scientific_name,
                common_name=record.common_name,
                ncbi_taxonomy_id=record.ncbi_taxonomy_id,
                domain=record.domain,
                kingdom=record.kingdom,
                phylum=record.phylum,
                class_=record.organism_class,
                order=record.order,
                family=record.family,
                genus=record.genus,
                lineage=record.lineage,
                source=record.source,
                source_id=record.source_id,
                source_url=record.source_url,
            )
            self.session.add(existing)
            self.session.flush()
        else:
            changed = False
            for field in (
                "scientific_name",
                "common_name",
                "ncbi_taxonomy_id",
                "domain",
                "kingdom",
                "phylum",
                "class_",
                "order",
                "family",
                "genus",
                "source_url",
            ):
                changed = _fill_if_missing(existing, field, getattr(record, field, None)) or changed
            if record.lineage and not existing.lineage:
                existing.lineage = record.lineage
                changed = True
            if changed:
                existing.updated_at = _utcnow()
            self.session.flush()
        self.add_provenance(
            entity_type="organism",
            entity_id=existing.id,
            source_name=record.source,
            source_record_id=record.source_id
            or (str(record.ncbi_taxonomy_id) if record.ncbi_taxonomy_id else None),
            source_url=record.source_url,
            raw_payload=record.raw_payload,
            checksum_data=record.raw_payload
            if record.raw_payload is not None
            else record.model_dump(exclude_none=True),
        )
        return existing

    def upsert_substrate(self, record: SubstrateRecord) -> Substrate:
        existing = (
            self.substrates.by_source_id(record.source, record.source_id)
            or (self.substrates.by_name(record.name) if record.source_id is None else None)
            or self.substrates.by_abbreviation(record.abbreviation)
        )
        if existing is None:
            existing = self.substrates.by_name(record.name)
        if existing is None:
            existing = Substrate(
                name=record.name,
                abbreviation=record.abbreviation,
                material_category=record.material_category.value,
                polymer_classification=record.polymer_classification,
                chemical_classification=record.chemical_classification,
                source=record.source,
                source_id=record.source_id,
            )
            self.session.add(existing)
            self.session.flush()
        else:
            for field in (
                "abbreviation",
                "polymer_classification",
                "chemical_classification",
            ):
                _fill_if_missing(existing, field, getattr(record, field, None))
            if (
                existing.material_category == "unknown"
                and record.material_category.value != "unknown"
            ):
                existing.material_category = record.material_category.value
            self.session.flush()
        return existing

    # -- publications --------------------------------------------------------
    def upsert_publication(
        self, record: PublicationRecord, *, commit: bool = False
    ) -> tuple[Publication, bool]:
        doi = normalize_doi(record.doi)
        existing = (
            self.publications.by_doi(doi)
            or self.publications.by_pmid(record.pmid)
            or self.publications.by_pmcid(record.pmcid)
        )
        if existing is None and record.source_id and not (doi or record.pmid or record.pmcid):
            existing = self.publications.by_source_id_any(record.source_id)

        created = existing is None
        if created:
            existing = Publication(
                doi=doi,
                pmid=record.pmid,
                pmcid=record.pmcid,
                title=record.title,
                authors=record.authors,
                journal=record.journal,
                publication_year=record.publication_year,
                publication_date=record.publication_date,
                abstract=record.abstract,
                full_text=None,
                publication_type=record.publication_type.value,
                is_open_access=record.is_open_access,
                full_text_available=record.full_text_available,
                full_text_url=record.full_text_url,
                source_url=record.source_url,
                citation_metadata=record.citation_metadata,
                source=record.source,
                source_id=record.source_id,
            )
            self.session.add(existing)
            self.session.flush()
        else:
            assert existing is not None
            for field in (
                "doi",
                "pmid",
                "pmcid",
                "title",
                "journal",
                "publication_year",
                "publication_date",
                "abstract",
                "full_text_url",
                "source_url",
            ):
                value = getattr(record, field, None)
                if field == "doi":
                    value = doi
                _fill_if_missing(existing, field, value)
            if record.authors and not existing.authors:
                existing.authors = record.authors
            if record.is_open_access is not None and existing.is_open_access is None:
                existing.is_open_access = record.is_open_access
            if record.full_text_available is not None and existing.full_text_available is None:
                existing.full_text_available = record.full_text_available
            if existing.publication_type == "other":
                existing.publication_type = record.publication_type.value
            if record.citation_metadata and not existing.citation_metadata:
                existing.citation_metadata = record.citation_metadata
            self.session.flush()

        self.add_provenance(
            entity_type="publication",
            entity_id=existing.id,
            source_name=record.source,
            source_record_id=record.source_id or doi or record.pmid or record.pmcid,
            source_url=record.source_url,
            raw_payload=record.raw_payload,
            checksum_data=record.raw_payload
            if record.raw_payload is not None
            else record.model_dump(exclude_none=True),
            retrieved_at=record.retrieved_at,
        )
        if commit:
            self.session.commit()
        return existing, created

    def link_protein_publication(
        self,
        protein: Protein,
        publication: Publication,
        *,
        relationship_type: str = "associated",
        source: str = "unknown",
    ) -> bool:
        exists = self.session.scalar(
            ProteinPublicationTable.select().where(
                ProteinPublicationTable.c.protein_id == protein.id,
                ProteinPublicationTable.c.publication_id == publication.id,
            )
        )
        if exists is not None:
            return False
        self.session.execute(
            ProteinPublicationTable.insert().values(
                protein_id=protein.id,
                publication_id=publication.id,
                relationship_type=relationship_type,
                source=source,
            )
        )
        self.session.flush()
        return True

    # -- proteins ------------------------------------------------------------
    def upsert_protein(
        self, record: ProteinRecord, *, commit: bool = False
    ) -> tuple[Protein, bool]:
        """Insert or update a protein by strong identifiers only.

        Returns ``(protein, created)``. Association and publication links
        from the record are applied. Sequence conflicts are recorded, not
        overwritten.
        """
        existing: Protein | None = None
        if record.source_id:
            existing = self.proteins.by_source_id(record.source, record.source_id)
        if existing is None and record.uniprot_accession:
            existing = self.proteins.by_uniprot_accession(record.uniprot_accession)
        if existing is None and record.sequence_md5:
            candidate = self.proteins.by_sequence_md5(record.sequence_md5)
            # Sequence MD5 is a strong identifier, but only merge when the
            # candidate is not already bound to a *different* accession.
            if candidate is not None and (
                not candidate.uniprot_accession
                or not record.uniprot_accession
                or candidate.uniprot_accession == record.uniprot_accession
            ):
                existing = candidate

        organism = self.upsert_organism(record.organism) if record.organism else None

        created = existing is None
        if created:
            existing = Protein(
                name=record.name,
                synonyms=record.synonyms,
                sequence=record.sequence,
                sequence_length=sequence_length(record.sequence),
                sequence_md5=record.sequence_md5,
                uniprot_accession=record.uniprot_accession,
                uniprot_id=record.uniprot_id,
                accessions=record.accessions,
                gene_names=record.gene_names,
                ec_numbers=record.ec_numbers,
                protein_family=record.protein_family,
                organism_id=organism.id if organism else None,
                strain_identifier=record.strain_identifier,
                verified=record.verified,
                annotations=record.annotations,
                external_refs=record.external_refs,
                source=record.source,
                source_id=record.source_id,
                source_url=record.source_url,
                first_discovered_at=_utcnow(),
                last_retrieved_at=record.retrieved_at or _utcnow(),
            )
            self.session.add(existing)
            self.session.flush()
        else:
            assert existing is not None
            # Sequence: never overwrite a stored sequence with a different one.
            if record.sequence and existing.sequence:
                if (
                    existing.sequence_md5
                    and record.sequence_md5
                    and (existing.sequence_md5 != record.sequence_md5)
                ):
                    self._record_conflict(
                        entity_type="protein",
                        entity_id=existing.id,
                        source=record.source,
                        field="sequence",
                        existing=existing.sequence_md5,
                        incoming=record.sequence_md5,
                        details={
                            "existing_length": existing.sequence_length,
                            "incoming_length": sequence_length(record.sequence),
                            "accession": record.uniprot_accession,
                        },
                    )
                # identical sequences: nothing to do
            elif record.sequence and not existing.sequence:
                existing.sequence = record.sequence
                existing.sequence_md5 = record.sequence_md5
                existing.sequence_length = sequence_length(record.sequence)

            changed_fields = []
            for field in (
                "name",
                "uniprot_id",
                "strain_identifier",
                "protein_family",
                "source_url",
            ):
                if _fill_if_missing(existing, field, getattr(record, field, None)):
                    changed_fields.append(field)
            if existing.verified is None and record.verified is not None:
                existing.verified = record.verified
                changed_fields.append("verified")
            # Accession: fill when missing; conflict when different (the
            # unique constraint also protects this, so check first).
            # Duplicate-accession sources exist in the wild (e.g. two PAZy
            # entries sharing one UniProt accession with different
            # sequences): if another row already owns the accession, keep
            # this row's accession unset and record a conflict instead of
            # violating the UNIQUE constraint and losing the whole record
            # (including its sequence).
            if record.uniprot_accession and not existing.uniprot_accession:
                owner = self.proteins.by_uniprot_accession(record.uniprot_accession)
                if owner is not None and owner.id != existing.id:
                    self._record_conflict(
                        entity_type="protein",
                        entity_id=existing.id,
                        source=record.source,
                        field="uniprot_accession",
                        existing=f"{owner.source}:{owner.source_id}",
                        incoming=record.uniprot_accession,
                        details={
                            "accession_owner_protein_id": owner.id,
                            "accession_owner_source_id": owner.source_id,
                            "accession": record.uniprot_accession,
                        },
                    )
                else:
                    existing.uniprot_accession = record.uniprot_accession
                    changed_fields.append("uniprot_accession")
            elif (
                record.uniprot_accession
                and existing.uniprot_accession
                and (existing.uniprot_accession != record.uniprot_accession)
            ):
                self._record_conflict(
                    entity_type="protein",
                    entity_id=existing.id,
                    source=record.source,
                    field="uniprot_accession",
                    existing=existing.uniprot_accession,
                    incoming=record.uniprot_accession,
                )
            for field in ("synonyms", "accessions", "gene_names", "ec_numbers"):
                incoming = getattr(record, field) or []
                current = getattr(existing, field) or []
                merged = list(current)
                for item in incoming:
                    if item not in merged:
                        merged.append(item)
                if merged != current:
                    setattr(existing, field, merged)
                    changed_fields.append(field)
            if record.annotations:
                merged_ann = dict(existing.annotations or {})
                for key, value in record.annotations.items():
                    if key not in merged_ann or merged_ann[key] in (None, "", [], {}):
                        merged_ann[key] = value
                if merged_ann != existing.annotations:
                    existing.annotations = merged_ann
                    changed_fields.append("annotations")
            if record.external_refs:
                merged_refs = dict(existing.external_refs or {})
                for key, value in record.external_refs.items():
                    merged_refs.setdefault(key, value)
                if merged_refs != existing.external_refs:
                    existing.external_refs = merged_refs
                    changed_fields.append("external_refs")
            if organism is not None and existing.organism_id is None:
                existing.organism_id = organism.id
                changed_fields.append("organism_id")
            existing.last_retrieved_at = record.retrieved_at or _utcnow()
            if changed_fields:
                existing.updated_at = _utcnow()
            self.session.flush()

        # Substrate associations (oligomer_only preserved verbatim).
        for assoc in record.substrates or []:
            substrate = self.upsert_substrate(assoc.substrate)
            row = self.session.scalar(
                select(ProteinSubstrateAssociation).where(
                    ProteinSubstrateAssociation.protein_id == existing.id,
                    ProteinSubstrateAssociation.substrate_id == substrate.id,
                )
            )
            if row is None:
                row = ProteinSubstrateAssociation(
                    protein_id=existing.id,
                    substrate_id=substrate.id,
                    oligomer_only=assoc.oligomer_only,
                    verified=assoc.verified,
                    evidence_type=assoc.evidence_type.value,
                    supporting_publication_dois=assoc.supporting_publication_dois,
                    supporting_publications=[
                        p.model_dump(exclude_none=True) for p in assoc.supporting_publications
                    ],
                    source=record.source,
                )
                self.session.add(row)
                self.session.flush()
            else:
                if row.oligomer_only is None and assoc.oligomer_only is not None:
                    row.oligomer_only = assoc.oligomer_only
                if row.verified is None and assoc.verified is not None:
                    row.verified = assoc.verified
                if assoc.supporting_publication_dois and not row.supporting_publication_dois:
                    row.supporting_publication_dois = assoc.supporting_publication_dois
                self.session.flush()
            for doi in assoc.supporting_publication_dois or []:
                pub, _ = self.upsert_publication(PublicationRecord(doi=doi, source=record.source))
                self.link_protein_publication(
                    existing, pub, relationship_type="substrate_supporting", source=record.source
                )

        # Publication links from the protein record itself.
        for pub_record in record.publications or []:
            pub, _ = self.upsert_publication(pub_record)
            self.link_protein_publication(
                existing, pub, relationship_type="associated", source=record.source
            )

        self.add_provenance(
            entity_type="protein",
            entity_id=existing.id,
            source_name=record.source,
            source_record_id=record.source_id or record.uniprot_accession,
            source_url=record.source_url,
            raw_payload=record.raw_payload,
            checksum_data=record.raw_payload
            if record.raw_payload is not None
            else record.model_dump(exclude_none=True),
            retrieved_at=record.retrieved_at,
        )
        if commit:
            self.session.commit()
        return existing, created

    def resolve_protein_for_experiment(self, record: ExperimentRecord) -> Protein | None:
        if record.protein_uniprot_accession:
            protein = self.proteins.by_uniprot_accession(record.protein_uniprot_accession)
            if protein is not None:
                return protein
        if record.protein_source_id:
            protein = self.proteins.by_source_id("pazy", record.protein_source_id)
            if protein is not None:
                return protein
        return None

    # -- experiments ---------------------------------------------------------
    def upsert_experiment(
        self, record: ExperimentRecord, *, commit: bool = False
    ) -> tuple[Experiment | None, bool]:
        protein = self.resolve_protein_for_experiment(record)
        if protein is None:
            # Create a minimal protein stub only when we have a strong
            # identifier (PAZy id or accession) — never fabricate a protein
            # from a bare name. The stub carries no sequence.
            if record.protein_source_id or record.protein_uniprot_accession:
                protein, _ = self.upsert_protein(
                    ProteinRecord(
                        name=record.protein_name,
                        uniprot_accession=record.protein_uniprot_accession,
                        source="pazy" if record.protein_source_id else "unknown",
                        source_id=record.protein_source_id,
                        synonyms=record.raw_payload.get("synonyms", [])
                        if isinstance(record.raw_payload, dict)
                        else [],
                    )
                )
            else:
                logger.warning(
                    "skipping experiment without resolvable protein: endpoint=%s",
                    record.endpoint,
                )
                return None, False

        publication = None
        if record.publication_doi:
            publication, _ = self.upsert_publication(
                PublicationRecord(doi=record.publication_doi, source=record.source)
            )

        substrate = None
        if record.substrate_abbreviation or record.substrate_name:
            substrate = self.upsert_substrate(
                SubstrateRecord(
                    name=record.substrate_name or record.substrate_abbreviation or "unknown",
                    abbreviation=record.substrate_abbreviation,
                    source=record.source,
                )
            )

        existing = None
        if record.source_record_id:
            existing = self.experiments.by_source_record(record.source, record.source_record_id)
        if existing is not None:
            if commit:
                self.session.commit()
            return existing, False

        row = Experiment(
            protein_id=protein.id,
            publication_id=publication.id if publication else None,
            substrate_id=substrate.id if substrate else None,
            material_name=record.material_name or record.substrate_name,
            material_category=record.material_category.value,
            endpoint=record.endpoint,
            metric_type=record.metric_type,
            analyte=record.analyte,
            qualifier=record.qualifier,
            categorical_result=record.categorical_result,
            reported_result=record.reported_result,
            uncertainty_value=record.uncertainty_value,
            uncertainty_type=record.uncertainty_type,
            replicate_n=record.replicate_n,
            replicate_n_reported=record.replicate_n_reported,
            value_is_digitized=record.value_is_digitized,
            reference_role=record.reference_role,
            supporting_types=record.supporting_types,
            is_representative=record.is_representative,
            representative_group=record.representative_group,
            value=record.value,
            value_text=record.value_text,
            unit=record.unit,
            normalized_value=record.normalized_value,
            normalized_unit=record.normalized_unit,
            temperature_c=record.temperature_c,
            ph=record.ph,
            duration_value=record.duration_value,
            duration_unit=record.duration_unit,
            enzyme_concentration_value=record.enzyme_concentration_value,
            enzyme_concentration_unit=record.enzyme_concentration_unit,
            substrate_properties=record.substrate_properties,
            assay_method=record.assay_method,
            conditions=record.conditions,
            degradation_products=record.degradation_products,
            limitations=record.limitations,
            evidence_status=record.evidence_status.value,
            evidence_type=record.evidence_type.value,
            source_location=record.source_location.model_dump(exclude_none=True),
            source=record.source,
            source_record_id=record.source_record_id,
            dataset_version=record.dataset_version,
        )
        self.session.add(row)
        self.session.flush()
        self.add_provenance(
            entity_type="experiment",
            entity_id=row.id,
            source_name=record.source,
            source_record_id=record.source_record_id,
            raw_payload=record.raw_payload,
            checksum_data=record.raw_payload
            if record.raw_payload is not None
            else record.model_dump(exclude_none=True),
            dataset_version=record.dataset_version,
            transformation_version=TransformationVersion.PAZY_ASSAY.value,
        )
        if commit:
            self.session.commit()
        return row, True

    # -- evidence claims -----------------------------------------------------
    def upsert_evidence_claim(
        self, record: EvidenceClaimRecord, *, commit: bool = False
    ) -> tuple[EvidenceClaim | None, bool]:
        from enzyme_x.extraction.dedup import evidence_dedup_key

        protein = None
        if record.protein_uniprot_accession:
            protein = self.proteins.by_uniprot_accession(record.protein_uniprot_accession)
        if protein is None and record.protein_source_id:
            protein = self.proteins.by_source_id(
                record.protein_source or "pazy", record.protein_source_id
            )
        if protein is None and record.protein_source_id:
            protein = self.proteins.by_source_id("pazy", record.protein_source_id)

        publication = None
        if record.publication_doi:
            publication, _ = self.upsert_publication(
                PublicationRecord(doi=record.publication_doi, source=record.source_database)
            )
        elif record.publication_pmid:
            publication, _ = self.upsert_publication(
                PublicationRecord(pmid=record.publication_pmid, source=record.source_database)
            )
        elif record.publication_pmcid:
            publication, _ = self.upsert_publication(
                PublicationRecord(pmcid=record.publication_pmcid, source=record.source_database)
            )

        substrate = None
        if record.substrate:
            substrate = self.substrates.by_abbreviation(
                record.substrate
            ) or self.substrates.by_name(record.substrate)

        dedup_key = evidence_dedup_key(
            protein_id=protein.id
            if protein
            else (record.protein_uniprot_accession or record.protein_source_id),
            publication_id=publication.id
            if publication
            else (record.publication_doi or record.publication_pmid or record.publication_pmcid),
            claim_type=record.claim_type.value,
            content=record.content,
            extracted_text=record.extracted_text,
        )
        existing = self.evidence.by_dedup_key(dedup_key)
        if existing is not None:
            if commit:
                self.session.commit()
            return existing, False

        claim_id = record.claim_id or f"claim_{_new_id()}"
        # Ensure claim_id uniqueness even if a caller reuses one.
        if self.evidence.by_claim_id(claim_id) is not None:
            claim_id = f"claim_{_new_id()}"

        row = EvidenceClaim(
            claim_id=claim_id,
            dedup_key=dedup_key,
            protein_id=protein.id if protein else None,
            publication_id=publication.id if publication else None,
            substrate_id=substrate.id if substrate else None,
            claim_type=record.claim_type.value,
            substrate_name=record.substrate,
            # LLM/machine claims are never experimental ground truth.
            evidence_type=record.evidence_type.value,
            experimental_validation=bool(
                record.experimental_validation and record.evidence_type.value == "experimental"
            ),
            content=record.content,
            extracted_text=record.extracted_text,
            confidence=record.confidence,
            source_location=record.source_location.model_dump(exclude_none=True),
            extraction_method=record.extraction_method.value,
            # Machine-extracted claims always enter the review queue.
            review_status=record.review_status.value,
            source_database=record.source_database,
            source_record_id=record.source_record_id,
            source_url=record.source_url,
            transformation_version=record.transformation_version,
            extracted_at=_utcnow(),
        )
        self.session.add(row)
        self.session.flush()
        self.add_provenance(
            entity_type="evidence_claim",
            entity_id=row.id,
            source_name=record.source_database,
            source_record_id=record.source_record_id or claim_id,
            source_url=record.source_url,
            raw_payload=record.raw_payload,
            checksum_data=record.raw_payload
            if record.raw_payload is not None
            else record.model_dump(exclude_none=True),
            transformation_version=record.transformation_version,
            retrieved_at=_utcnow(),
        )
        if commit:
            self.session.commit()
        return row, True

    # -- batch helpers --------------------------------------------------------
    def ingest_proteins(
        self, records: list[ProteinRecord], *, commit: bool = True
    ) -> IngestionSummary:
        summary = IngestionSummary(records_retrieved=len(records))
        for record in records:
            try:
                _, created = self.upsert_protein(record)
                if created:
                    summary.records_created += 1
                else:
                    summary.records_updated += 1
            except Exception as exc:  # per-record isolation; caller commits good rows
                self.session.rollback()
                summary.records_skipped += 1
                summary.errors.append(f"protein {record.source_id or record.name}: {exc}")
                logger.exception("failed to ingest protein %s", record.source_id)
        if commit:
            self.session.commit()
        return summary

    def ingest_publications(
        self, records: list[PublicationRecord], *, commit: bool = True
    ) -> IngestionSummary:
        summary = IngestionSummary(records_retrieved=len(records))
        for record in records:
            try:
                _, created = self.upsert_publication(record)
                if created:
                    summary.records_created += 1
                else:
                    summary.records_updated += 1
            except Exception as exc:
                self.session.rollback()
                summary.records_skipped += 1
                summary.errors.append(f"publication {record.doi or record.title}: {exc}")
                logger.exception("failed to ingest publication %s", record.doi)
        if commit:
            self.session.commit()
        return summary

    def ingest_experiments(
        self, records: list[ExperimentRecord], *, commit: bool = True
    ) -> IngestionSummary:
        summary = IngestionSummary(records_retrieved=len(records))
        for record in records:
            try:
                row, created = self.upsert_experiment(record)
                if row is None:
                    summary.records_skipped += 1
                elif created:
                    summary.records_created += 1
                else:
                    summary.records_updated += 1
            except Exception as exc:
                self.session.rollback()
                summary.records_skipped += 1
                summary.errors.append(f"experiment {record.endpoint}: {exc}")
                logger.exception("failed to ingest experiment %s", record.endpoint)
        if commit:
            self.session.commit()
        return summary

    def ingest_evidence_claims(
        self, records: list[EvidenceClaimRecord], *, commit: bool = True
    ) -> IngestionSummary:
        summary = IngestionSummary(records_retrieved=len(records))
        for record in records:
            try:
                row, created = self.upsert_evidence_claim(record)
                if row is None:
                    summary.records_skipped += 1
                elif created:
                    summary.records_created += 1
                else:
                    summary.records_updated += 1
            except Exception as exc:
                self.session.rollback()
                summary.records_skipped += 1
                summary.errors.append(f"evidence {record.claim_type}: {exc}")
                logger.exception("failed to ingest evidence claim")
        if commit:
            self.session.commit()
        return summary

    # -- runs / sources / datasets -------------------------------------------
    def start_run(
        self, source: str, operation: str, parameters: dict[str, Any] | None = None
    ) -> IngestionRun:
        run = IngestionRun(
            source=source,
            operation=operation,
            parameters=parameters or {},
            status="running",
            started_at=_utcnow(),
        )
        self.session.add(run)
        self.session.commit()
        self.session.refresh(run)
        return run

    def finish_run(
        self,
        run: IngestionRun,
        summary: IngestionSummary | None = None,
        *,
        status: str = "completed",
        errors: list[str] | None = None,
    ) -> IngestionRun:
        run.status = status
        run.ended_at = _utcnow()
        if summary is not None:
            run.records_retrieved = summary.records_retrieved
            run.records_created = summary.records_created
            run.records_updated = summary.records_updated
            run.records_skipped = summary.records_skipped
            run.errors = list(summary.errors)
            run.dataset_checksum = summary.dataset_checksum
            run.dataset_version = summary.dataset_version
        if errors:
            run.errors = list(run.errors or []) + list(errors)
        self.session.commit()
        self.session.refresh(run)
        return run

    def record_source_status(
        self,
        name: str,
        *,
        base_url: str | None = None,
        api_version: str | None = None,
        success: bool = True,
    ) -> None:
        self.sources.upsert_status(
            name, base_url=base_url, api_version=api_version, success=success
        )
        self.session.commit()

    def register_dataset(
        self,
        *,
        name: str,
        source: str,
        checksum: str,
        source_url: str | None = None,
        filename: str | None = None,
        version: str | None = None,
        record_count: int = 0,
        assay_count: int = 0,
        validation_report: dict[str, Any] | None = None,
        local_path: str | None = None,
        commit: bool = True,
    ) -> tuple[ImportedDataset, bool]:
        existing = self.datasets.by_checksum(checksum)
        if existing is not None:
            return existing, False
        row = ImportedDataset(
            name=name,
            source=source,
            source_url=source_url,
            filename=filename,
            version=version,
            checksum=checksum,
            record_count=record_count,
            assay_count=assay_count,
            downloaded_at=_utcnow(),
            validation_report=validation_report or {},
            local_path=local_path,
        )
        self.session.add(row)
        self.session.flush()
        if commit:
            self.session.commit()
        return row, True
