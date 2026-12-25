"""Repository layer: typed query helpers over the SQLAlchemy models.

Repositories contain only persistence/query logic. Business rules
(idempotent upserts, conflict handling) live in the services layer, and
source adapters never touch the database directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.models import (
    DataProvenance,
    DataSource,
    EvidenceClaim,
    Experiment,
    ImportedDataset,
    IngestionRun,
    Organism,
    Protein,
    ProteinSubstrateAssociation,
    Publication,
    Substrate,
)


def _paginate(stmt: Any, limit: int, offset: int) -> Any:
    return stmt.limit(limit).offset(offset)


class OrganismRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_taxonomy_id(self, taxid: int | None) -> Organism | None:
        if taxid is None:
            return None
        return self.session.scalar(select(Organism).where(Organism.ncbi_taxonomy_id == taxid))

    def by_name(self, name: str | None) -> Organism | None:
        if not name:
            return None
        return self.session.scalar(select(Organism).where(Organism.scientific_name == name))

    def by_source_id(self, source: str, source_id: str | None) -> Organism | None:
        if not source_id:
            return None
        return self.session.scalar(
            select(Organism).where(Organism.source == source, Organism.source_id == str(source_id))
        )

    def list(self, limit: int = 50, offset: int = 0) -> Sequence[Organism]:
        stmt = _paginate(select(Organism).order_by(Organism.scientific_name), limit, offset)
        return list(self.session.scalars(stmt))

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(Organism)) or 0)


class SubstrateRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_name(self, name: str | None) -> Substrate | None:
        if not name:
            return None
        return self.session.scalar(select(Substrate).where(Substrate.name == name))

    def by_abbreviation(self, abbreviation: str | None) -> Substrate | None:
        if not abbreviation:
            return None
        return self.session.scalar(
            select(Substrate).where(Substrate.abbreviation == abbreviation.upper())
        )

    def by_source_id(self, source: str, source_id: str | None) -> Substrate | None:
        if not source_id:
            return None
        return self.session.scalar(
            select(Substrate).where(
                Substrate.source == source, Substrate.source_id == str(source_id)
            )
        )

    def list(self) -> Sequence[Substrate]:
        return list(self.session.scalars(select(Substrate).order_by(Substrate.name)))


class ProteinRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_id(self, protein_id: str) -> Protein | None:
        return self.session.get(Protein, protein_id)

    def by_source_id(self, source: str, source_id: str | None) -> Protein | None:
        if not source_id:
            return None
        return self.session.scalar(
            select(Protein).where(Protein.source == source, Protein.source_id == str(source_id))
        )

    def by_uniprot_accession(self, accession: str | None) -> Protein | None:
        if not accession:
            return None
        return self.session.scalar(
            select(Protein).where(Protein.uniprot_accession == accession.upper())
        )

    def by_sequence_md5(self, md5: str | None) -> Protein | None:
        if not md5:
            return None
        return self.session.scalar(select(Protein).where(Protein.sequence_md5 == md5))

    def resolve(self, identifier: str) -> Protein | None:
        """Resolve by internal id, UniProt accession, or source id."""
        protein = self.by_id(identifier)
        if protein is not None:
            return protein
        protein = self.by_uniprot_accession(identifier)
        if protein is not None:
            return protein
        for source in ("pazy", "uniprot"):
            protein = self.by_source_id(source, identifier)
            if protein is not None:
                return protein
        return None

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        substrate: str | None = None,
        organism: str | None = None,
        verified: bool | None = None,
        has_sequence: bool | None = None,
        query: str | None = None,
        uniprot_accession: str | None = None,
    ) -> Sequence[Protein]:
        stmt = select(Protein)
        if substrate:
            stmt = stmt.join(
                ProteinSubstrateAssociation,
                ProteinSubstrateAssociation.protein_id == Protein.id,
            ).join(
                Substrate,
                Substrate.id == ProteinSubstrateAssociation.substrate_id,
            )
            stmt = stmt.where(
                (Substrate.abbreviation == substrate.upper()) | (Substrate.name == substrate)
            )
        if organism:
            stmt = stmt.join(Organism, Organism.id == Protein.organism_id).where(
                Organism.scientific_name == organism
            )
        if verified is not None:
            stmt = stmt.where(Protein.verified.is_(verified))
        if has_sequence is not None:
            if has_sequence:
                stmt = stmt.where(Protein.sequence.is_not(None))
            else:
                stmt = stmt.where(Protein.sequence.is_(None))
        if uniprot_accession:
            stmt = stmt.where(Protein.uniprot_accession == uniprot_accession.upper())
        if query:
            like = f"%{query}%"
            stmt = stmt.where(
                (Protein.name.ilike(like))
                | (Protein.uniprot_accession.ilike(like))
                | (Protein.source_id.ilike(like))
            )
        stmt = stmt.order_by(Protein.name).distinct()
        return list(self.session.scalars(_paginate(stmt, limit, offset)))

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(Protein)) or 0)


class PublicationRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_id(self, publication_id: str) -> Publication | None:
        return self.session.get(Publication, publication_id)

    def by_doi(self, doi: str | None) -> Publication | None:
        if not doi:
            return None
        return self.session.scalar(select(Publication).where(Publication.doi == doi.lower()))

    def by_pmid(self, pmid: str | None) -> Publication | None:
        if not pmid:
            return None
        return self.session.scalar(select(Publication).where(Publication.pmid == str(pmid)))

    def by_pmcid(self, pmcid: str | None) -> Publication | None:
        if not pmcid:
            return None
        return self.session.scalar(select(Publication).where(Publication.pmcid == pmcid.upper()))

    def resolve(self, identifier: str) -> Publication | None:
        pub = self.by_id(identifier) or self.by_doi(identifier)
        if pub is None:
            pub = (
                self.by_pmid(identifier)
                or self.by_pmcid(identifier)
                or self.by_source_id_any(identifier)
            )
        return pub

    def by_source_id_any(self, source_id: str) -> Publication | None:
        return self.session.scalar(
            select(Publication).where(Publication.source_id == str(source_id))
        )

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        query: str | None = None,
        year: int | None = None,
        protein_id: str | None = None,
    ) -> Sequence[Publication]:
        stmt = select(Publication)
        if protein_id:
            from enzyme_x.database.models import ProteinPublicationTable

            stmt = stmt.join(
                ProteinPublicationTable,
                ProteinPublicationTable.c.publication_id == Publication.id,
            ).where(ProteinPublicationTable.c.protein_id == protein_id)
        if year is not None:
            stmt = stmt.where(Publication.publication_year == year)
        if query:
            like = f"%{query}%"
            stmt = stmt.where(
                (Publication.title.ilike(like))
                | (Publication.abstract.ilike(like))
                | (Publication.doi.ilike(like))
            )
        stmt = stmt.order_by(Publication.publication_year.desc().nulls_last(), Publication.title)
        return list(self.session.scalars(_paginate(stmt, limit, offset)))

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(Publication)) or 0)


class ExperimentRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_source_record(self, source: str, source_record_id: str | None) -> Experiment | None:
        if not source_record_id:
            return None
        return self.session.scalar(
            select(Experiment).where(
                Experiment.source == source,
                Experiment.source_record_id == source_record_id,
            )
        )

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        protein_id: str | None = None,
        substrate: str | None = None,
        endpoint: str | None = None,
    ) -> Sequence[Experiment]:
        stmt = select(Experiment)
        if protein_id:
            stmt = stmt.where(Experiment.protein_id == protein_id)
        if endpoint:
            stmt = stmt.where(Experiment.endpoint == endpoint)
        if substrate:
            stmt = stmt.join(Substrate, Substrate.id == Experiment.substrate_id).where(
                (Substrate.abbreviation == substrate.upper()) | (Substrate.name == substrate)
            )
        stmt = stmt.order_by(Experiment.endpoint, Experiment.id)
        return list(self.session.scalars(_paginate(stmt, limit, offset)))

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(Experiment)) or 0)


class EvidenceRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_claim_id(self, claim_id: str) -> EvidenceClaim | None:
        return self.session.scalar(select(EvidenceClaim).where(EvidenceClaim.claim_id == claim_id))

    def by_dedup_key(self, dedup_key: str) -> EvidenceClaim | None:
        return self.session.scalar(
            select(EvidenceClaim).where(EvidenceClaim.dedup_key == dedup_key)
        )

    def get_or_404(self, claim_id: str) -> EvidenceClaim:
        claim = self.by_claim_id(claim_id) or self.session.get(EvidenceClaim, claim_id)
        if claim is None:
            raise NotFoundError("EvidenceClaim", claim_id)
        return claim

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        protein_id: str | None = None,
        review_status: str | None = None,
        evidence_type: str | None = None,
        claim_type: str | None = None,
    ) -> Sequence[EvidenceClaim]:
        stmt = select(EvidenceClaim)
        if protein_id:
            stmt = stmt.where(EvidenceClaim.protein_id == protein_id)
        if review_status:
            stmt = stmt.where(EvidenceClaim.review_status == review_status)
        if evidence_type:
            stmt = stmt.where(EvidenceClaim.evidence_type == evidence_type)
        if claim_type:
            stmt = stmt.where(EvidenceClaim.claim_type == claim_type)
        stmt = stmt.order_by(EvidenceClaim.extracted_at.desc())
        return list(self.session.scalars(_paginate(stmt, limit, offset)))

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(EvidenceClaim)) or 0)


class ProvenanceRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, row: DataProvenance) -> DataProvenance:
        self.session.add(row)
        self.session.flush()
        return row

    def exists(self, entity_type: str, entity_id: str, checksum: str) -> bool:
        found = self.session.scalar(
            select(DataProvenance).where(
                DataProvenance.entity_type == entity_type,
                DataProvenance.entity_id == entity_id,
                DataProvenance.content_checksum == checksum,
            )
        )
        return found is not None

    def for_entity(self, entity_type: str, entity_id: str) -> Sequence[DataProvenance]:
        return list(
            self.session.scalars(
                select(DataProvenance)
                .where(
                    DataProvenance.entity_type == entity_type,
                    DataProvenance.entity_id == entity_id,
                )
                .order_by(DataProvenance.retrieved_at)
            )
        )


class SourceRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_name(self, name: str) -> DataSource | None:
        return self.session.scalar(select(DataSource).where(DataSource.name == name))

    def list(self) -> Sequence[DataSource]:
        return list(self.session.scalars(select(DataSource).order_by(DataSource.name)))

    def upsert_status(
        self,
        name: str,
        *,
        base_url: str | None = None,
        api_version: str | None = None,
        success: bool = True,
    ) -> DataSource:
        from enzyme_x.database.models import _utcnow

        row = self.by_name(name)
        if row is None:
            row = DataSource(name=name, base_url=base_url, api_version=api_version)
            self.session.add(row)
        if base_url:
            row.base_url = base_url
        if api_version:
            row.api_version = api_version
        if success:
            row.last_successful_retrieval = _utcnow()
            row.status = "ok"
        else:
            row.last_failed_retrieval = _utcnow()
            row.status = "failed"
        self.session.flush()
        return row


class IngestionRunRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def list(self, limit: int = 50, offset: int = 0) -> Sequence[IngestionRun]:
        stmt = _paginate(
            select(IngestionRun).order_by(IngestionRun.started_at.desc()), limit, offset
        )
        return list(self.session.scalars(stmt))

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(IngestionRun)) or 0)


class DatasetRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def list(self) -> Sequence[ImportedDataset]:
        return list(
            self.session.scalars(
                select(ImportedDataset).order_by(ImportedDataset.downloaded_at.desc())
            )
        )

    def by_checksum(self, checksum: str) -> ImportedDataset | None:
        return self.session.scalar(
            select(ImportedDataset).where(ImportedDataset.checksum == checksum)
        )


class ProteinIntelligenceRepository:
    """Phase 2 lookups: sequence analyses, feature sets, embeddings, structures."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # -- sequence analyses ---------------------------------------------------
    def sequence_analysis(self, protein_id: str, seq_sha256: str, version: str) -> Any | None:
        from enzyme_x.database.protein_models import SequenceAnalysis

        return self.session.scalar(
            select(SequenceAnalysis).where(
                SequenceAnalysis.protein_id == protein_id,
                SequenceAnalysis.sequence_sha256 == seq_sha256,
                SequenceAnalysis.analysis_version == version,
            )
        )

    def sequence_analyses_for(self, protein_id: str) -> Sequence[Any]:
        from enzyme_x.database.protein_models import SequenceAnalysis

        return list(
            self.session.scalars(
                select(SequenceAnalysis)
                .where(SequenceAnalysis.protein_id == protein_id)
                .order_by(SequenceAnalysis.created_at.desc())
            )
        )

    # -- feature sets -----------------------------------------------------------
    def feature_set(
        self, protein_id: str, seq_sha256: str, version: str, category: str
    ) -> Any | None:
        from enzyme_x.database.protein_models import ProteinFeatureSet

        return self.session.scalar(
            select(ProteinFeatureSet).where(
                ProteinFeatureSet.protein_id == protein_id,
                ProteinFeatureSet.sequence_sha256 == seq_sha256,
                ProteinFeatureSet.feature_schema_version == version,
                ProteinFeatureSet.category == category,
            )
        )

    def feature_sets_for(self, protein_id: str) -> Sequence[Any]:
        from enzyme_x.database.protein_models import ProteinFeatureSet

        return list(
            self.session.scalars(
                select(ProteinFeatureSet)
                .where(ProteinFeatureSet.protein_id == protein_id)
                .order_by(ProteinFeatureSet.created_at.desc())
            )
        )

    # -- embeddings ---------------------------------------------------------------
    def embedding_by_cache_key(self, cache_key: str) -> Any | None:
        from enzyme_x.database.protein_models import ProteinEmbedding

        return self.session.scalar(
            select(ProteinEmbedding).where(ProteinEmbedding.cache_key == cache_key)
        )

    def embeddings_for(self, protein_id: str) -> Sequence[Any]:
        from enzyme_x.database.protein_models import ProteinEmbedding

        return list(
            self.session.scalars(
                select(ProteinEmbedding)
                .where(ProteinEmbedding.protein_id == protein_id)
                .order_by(ProteinEmbedding.created_at.desc())
            )
        )

    # -- structures -----------------------------------------------------------------
    def structure_by_external(
        self, source: str, external_id: str, model_version: str | None
    ) -> Any | None:
        from enzyme_x.database.protein_models import ProteinStructure

        stmt = select(ProteinStructure).where(
            ProteinStructure.source == source,
            ProteinStructure.external_id == external_id,
        )
        if model_version is None:
            stmt = stmt.where(ProteinStructure.model_version.is_(None))
        else:
            stmt = stmt.where(ProteinStructure.model_version == model_version)
        return self.session.scalar(stmt)

    def structures_for(self, protein_id: str) -> Sequence[Any]:
        from enzyme_x.database.protein_models import ProteinStructure

        return list(
            self.session.scalars(
                select(ProteinStructure)
                .where(ProteinStructure.protein_id == protein_id)
                .order_by(
                    ProteinStructure.classification,
                    ProteinStructure.retrieved_at.desc(),
                )
            )
        )

    def structure_analyses_for(self, structure_id: str) -> Sequence[Any]:
        from enzyme_x.database.protein_models import StructureAnalysis

        return list(
            self.session.scalars(
                select(StructureAnalysis)
                .where(StructureAnalysis.structure_id == structure_id)
                .order_by(StructureAnalysis.created_at.desc())
            )
        )

    # -- executions -------------------------------------------------------------------
    def executions(self, limit: int = 50, offset: int = 0) -> Sequence[Any]:
        from enzyme_x.database.protein_models import ModelExecution

        return list(
            self.session.scalars(
                select(ModelExecution)
                .order_by(ModelExecution.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        )

    def execution_by_id(self, execution_id: str) -> Any | None:
        from enzyme_x.database.protein_models import ModelExecution

        return self.session.get(ModelExecution, execution_id)


class PredictionRepository:
    """Phase 3 lookups: targets, datasets, observations, runs, models."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # -- targets ------------------------------------------------------------------
    def get_target(self, target_key: str) -> Any | None:
        from enzyme_x.database.prediction_models import PredictionTarget

        return self.session.scalar(
            select(PredictionTarget).where(PredictionTarget.target_key == target_key)
        )

    def list_targets(self) -> Sequence[Any]:
        from enzyme_x.database.prediction_models import PredictionTarget

        return list(
            self.session.scalars(select(PredictionTarget).order_by(PredictionTarget.target_key))
        )

    def upsert_target(self, **fields: Any) -> Any:
        from enzyme_x.database.prediction_models import PredictionTarget

        row = self.get_target(fields["target_key"])
        if row is None:
            row = PredictionTarget(**fields)
            self.session.add(row)
        else:
            for key, value in fields.items():
                setattr(row, key, value)
        return row

    # -- datasets -------------------------------------------------------------------
    def latest_dataset_version(self, target_key: str) -> int:
        from enzyme_x.database.prediction_models import PredictionDataset

        version = self.session.scalar(
            select(func.max(PredictionDataset.version)).where(
                PredictionDataset.target_key == target_key
            )
        )
        return int(version or 0)

    def get_dataset(self, dataset_id: str) -> Any | None:
        from enzyme_x.database.prediction_models import PredictionDataset

        return self.session.get(PredictionDataset, dataset_id)

    def dataset_by_version(self, target_key: str, version: int) -> Any | None:
        from enzyme_x.database.prediction_models import PredictionDataset

        return self.session.scalar(
            select(PredictionDataset).where(
                PredictionDataset.target_key == target_key,
                PredictionDataset.version == version,
            )
        )

    def list_datasets(self, target_key: str | None = None, limit: int = 50) -> Sequence[Any]:
        from enzyme_x.database.prediction_models import PredictionDataset

        stmt = select(PredictionDataset).order_by(
            PredictionDataset.target_key, PredictionDataset.version.desc()
        )
        if target_key:
            stmt = stmt.where(PredictionDataset.target_key == target_key)
        return list(self.session.scalars(stmt.limit(limit)))

    def observations_for(self, dataset_id: str) -> Sequence[Any]:
        from enzyme_x.database.prediction_models import DatasetObservation

        return list(
            self.session.scalars(
                select(DatasetObservation)
                .where(DatasetObservation.dataset_id == dataset_id)
                .order_by(DatasetObservation.row_index)
            )
        )

    # -- training runs ----------------------------------------------------------------
    def get_run(self, run_id: str) -> Any | None:
        from enzyme_x.database.prediction_models import TrainingRun

        return self.session.get(TrainingRun, run_id)

    def run_by_key(self, run_key: str) -> Any | None:
        from enzyme_x.database.prediction_models import TrainingRun

        return self.session.scalar(select(TrainingRun).where(TrainingRun.run_key == run_key))

    def list_runs(
        self, target_key: str | None = None, limit: int = 100, offset: int = 0
    ) -> Sequence[Any]:
        from enzyme_x.database.prediction_models import TrainingRun

        stmt = select(TrainingRun).order_by(TrainingRun.created_at.desc())
        if target_key:
            stmt = stmt.where(TrainingRun.target_key == target_key)
        return list(self.session.scalars(stmt.limit(limit).offset(offset)))

    # -- registered models -------------------------------------------------------------
    def get_model(self, model_id: str) -> Any | None:
        from enzyme_x.database.prediction_models import RegisteredModel

        return self.session.get(RegisteredModel, model_id)

    def model_by_key(self, model_key: str) -> Any | None:
        from enzyme_x.database.prediction_models import RegisteredModel

        return self.session.scalar(
            select(RegisteredModel).where(RegisteredModel.model_key == model_key)
        )

    def list_models(
        self, target_key: str | None = None, status: str | None = None, limit: int = 100
    ) -> Sequence[Any]:
        from enzyme_x.database.prediction_models import RegisteredModel

        stmt = select(RegisteredModel).order_by(
            RegisteredModel.target_key, RegisteredModel.version.desc()
        )
        if target_key:
            stmt = stmt.where(RegisteredModel.target_key == target_key)
        if status:
            stmt = stmt.where(RegisteredModel.status == status)
        return list(self.session.scalars(stmt.limit(limit)))

    def champion_for(self, target_key: str) -> Any | None:
        from enzyme_x.database.prediction_models import RegisteredModel

        return self.session.scalar(
            select(RegisteredModel).where(
                RegisteredModel.target_key == target_key,
                RegisteredModel.status == "champion",
            )
        )

    def latest_model_version(self, target_key: str) -> int:
        from enzyme_x.database.prediction_models import RegisteredModel

        version = self.session.scalar(
            select(func.max(RegisteredModel.version)).where(
                RegisteredModel.target_key == target_key
            )
        )
        return int(version or 0)


class ResearchRepository:
    """Phase 4 lookups: sessions, iterations, gaps, questions, claims, events."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_session(self, session_id: str) -> Any | None:
        from enzyme_x.database.research_models import ResearchSession

        return self.session.get(ResearchSession, session_id)

    def list_sessions(self, limit: int = 50, offset: int = 0) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchSession

        return list(
            self.session.scalars(
                select(ResearchSession)
                .order_by(ResearchSession.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        )

    def iterations_for(self, session_id: str) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchIteration

        return list(
            self.session.scalars(
                select(ResearchIteration)
                .where(ResearchIteration.session_id == session_id)
                .order_by(ResearchIteration.number)
            )
        )

    def iteration_by_number(self, session_id: str, number: int) -> Any | None:
        from enzyme_x.database.research_models import ResearchIteration

        return self.session.scalar(
            select(ResearchIteration).where(
                ResearchIteration.session_id == session_id,
                ResearchIteration.number == number,
            )
        )

    def tasks_for(self, session_id: str, iteration_id: str | None = None) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchTask

        stmt = select(ResearchTask).where(ResearchTask.session_id == session_id)
        if iteration_id:
            stmt = stmt.where(ResearchTask.iteration_id == iteration_id)
        return list(self.session.scalars(stmt.order_by(ResearchTask.created_at)))

    def executions_for(self, session_id: str, limit: int = 200) -> Sequence[Any]:
        from enzyme_x.database.research_models import AgentExecution

        return list(
            self.session.scalars(
                select(AgentExecution)
                .where(AgentExecution.session_id == session_id)
                .order_by(AgentExecution.created_at.desc())
                .limit(limit)
            )
        )

    def gaps_for(
        self, session_id: str | None = None, status: str | None = None, limit: int = 200
    ) -> Sequence[Any]:
        from enzyme_x.database.research_models import KnowledgeGap

        stmt = select(KnowledgeGap).order_by(KnowledgeGap.priority_score.desc())
        if session_id:
            stmt = stmt.where(KnowledgeGap.session_id == session_id)
        if status:
            stmt = stmt.where(KnowledgeGap.status == status)
        return list(self.session.scalars(stmt.limit(limit)))

    def gap_by_key(self, session_id: str | None, gap_key: str) -> Any | None:
        from enzyme_x.database.research_models import KnowledgeGap

        stmt = select(KnowledgeGap).where(KnowledgeGap.gap_key == gap_key)
        if session_id:
            stmt = stmt.where(KnowledgeGap.session_id == session_id)
        else:
            stmt = stmt.where(KnowledgeGap.session_id.is_(None))
        return self.session.scalar(stmt)

    def questions_for(self, session_id: str | None = None, limit: int = 200) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchQuestion

        stmt = select(ResearchQuestion).order_by(ResearchQuestion.priority_score.desc())
        if session_id:
            stmt = stmt.where(ResearchQuestion.session_id == session_id)
        return list(self.session.scalars(stmt.limit(limit)))

    def hypotheses_for(self, session_id: str | None = None, limit: int = 200) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchHypothesis

        stmt = select(ResearchHypothesis).order_by(ResearchHypothesis.created_at.desc())
        if session_id:
            stmt = stmt.where(ResearchHypothesis.session_id == session_id)
        return list(self.session.scalars(stmt.limit(limit)))

    def searches_for(self, session_id: str, limit: int = 200) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchSearch

        return list(
            self.session.scalars(
                select(ResearchSearch)
                .where(ResearchSearch.session_id == session_id)
                .order_by(ResearchSearch.created_at.desc())
                .limit(limit)
            )
        )

    def claims_for(
        self,
        session_id: str | None = None,
        status: str | None = None,
        review_status: str | None = None,
        limit: int = 200,
    ) -> Sequence[Any]:
        from enzyme_x.database.research_models import CandidateClaim

        stmt = select(CandidateClaim).order_by(CandidateClaim.created_at.desc())
        if session_id:
            stmt = stmt.where(CandidateClaim.session_id == session_id)
        if status:
            stmt = stmt.where(CandidateClaim.status == status)
        if review_status:
            stmt = stmt.where(CandidateClaim.review_status == review_status)
        return list(self.session.scalars(stmt.limit(limit)))

    def claim_by_dedup(self, dedup_key: str) -> Any | None:
        from enzyme_x.database.research_models import CandidateClaim

        return self.session.scalar(
            select(CandidateClaim).where(CandidateClaim.dedup_key == dedup_key)
        )

    def get_claim(self, claim_id: str) -> Any | None:
        from enzyme_x.database.research_models import CandidateClaim

        return self.session.get(CandidateClaim, claim_id)

    def contradictory_claims(self, limit: int = 200) -> Sequence[Any]:
        from enzyme_x.database.research_models import CandidateClaim

        return list(
            self.session.scalars(
                select(CandidateClaim)
                .where(CandidateClaim.status == "contradictory")
                .order_by(CandidateClaim.created_at.desc())
                .limit(limit)
            )
        )

    def decisions_for(self, session_id: str) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchDecision

        return list(
            self.session.scalars(
                select(ResearchDecision)
                .where(ResearchDecision.session_id == session_id)
                .order_by(ResearchDecision.created_at)
            )
        )

    def proposals_for(self, session_id: str) -> Sequence[Any]:
        from enzyme_x.database.research_models import DatasetChangeProposal

        return list(
            self.session.scalars(
                select(DatasetChangeProposal)
                .where(DatasetChangeProposal.session_id == session_id)
                .order_by(DatasetChangeProposal.created_at.desc())
            )
        )

    def events_for(self, session_id: str, limit: int = 200) -> Sequence[Any]:
        from enzyme_x.database.research_models import ResearchEvent

        return list(
            self.session.scalars(
                select(ResearchEvent)
                .where(ResearchEvent.session_id == session_id)
                .order_by(ResearchEvent.created_at.desc())
                .limit(limit)
            )
        )


class IntelligenceRepository:
    """Phase 5+6 lookups: graph projection, acquisition runs, evidence imports."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # -- graph -------------------------------------------------------------------
    def node_by_key(self, node_key: str) -> Any | None:
        from enzyme_x.database.intelligence_models import GraphNode

        return self.session.scalar(select(GraphNode).where(GraphNode.node_key == node_key))

    def get_node(self, node_id: str) -> Any | None:
        from enzyme_x.database.intelligence_models import GraphNode

        return self.session.get(GraphNode, node_id) or self.node_by_key(node_id)

    def list_nodes(
        self,
        entity_type: str | None = None,
        *,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Any]:
        from enzyme_x.database.intelligence_models import GraphNode

        stmt = select(GraphNode).order_by(GraphNode.entity_type, GraphNode.display_name)
        if entity_type:
            stmt = stmt.where(GraphNode.entity_type == entity_type)
        if search:
            stmt = stmt.where(GraphNode.display_name.ilike(f"%{search}%"))
        return list(self.session.scalars(stmt.limit(limit).offset(offset)))

    def edges_for(
        self,
        *,
        source_node_id: str | None = None,
        target_node_id: str | None = None,
        relationship_type: str | None = None,
        limit: int = 200,
    ) -> Sequence[Any]:
        from enzyme_x.database.intelligence_models import GraphEdge

        stmt = select(GraphEdge).order_by(GraphEdge.relationship_type)
        if source_node_id:
            stmt = stmt.where(GraphEdge.source_node_id == source_node_id)
        if target_node_id:
            stmt = stmt.where(GraphEdge.target_node_id == target_node_id)
        if relationship_type:
            stmt = stmt.where(GraphEdge.relationship_type == relationship_type)
        return list(self.session.scalars(stmt.limit(limit)))

    def latest_sync(self) -> Any | None:
        from enzyme_x.database.intelligence_models import GraphSynchronization

        return self.session.scalar(
            select(GraphSynchronization)
            .where(GraphSynchronization.status.like("completed%"))
            .order_by(GraphSynchronization.created_at.desc())
            .limit(1)
        )

    def graph_version(self) -> int:
        latest = self.latest_sync()
        return int(latest.graph_version) if latest is not None else 0

    # -- active learning -----------------------------------------------------------
    def get_run(self, run_id: str) -> Any | None:
        from enzyme_x.database.intelligence_models import AcquisitionRun

        return self.session.get(AcquisitionRun, run_id)

    def list_runs(self, limit: int = 50) -> Sequence[Any]:
        from enzyme_x.database.intelligence_models import AcquisitionRun

        return list(
            self.session.scalars(
                select(AcquisitionRun).order_by(AcquisitionRun.created_at.desc()).limit(limit)
            )
        )

    def candidates_for_run(
        self, run_id: str, *, selected_only: bool = False, limit: int = 500
    ) -> Sequence[Any]:
        from enzyme_x.database.intelligence_models import ActiveLearningCandidate

        stmt = (
            select(ActiveLearningCandidate)
            .where(ActiveLearningCandidate.run_id == run_id)
            .order_by(ActiveLearningCandidate.rank)
        )
        if selected_only:
            stmt = stmt.where(ActiveLearningCandidate.selected.is_(True))
        return list(self.session.scalars(stmt.limit(limit)))

    def get_candidate(self, candidate_id: str) -> Any | None:
        from enzyme_x.database.intelligence_models import ActiveLearningCandidate

        return self.session.get(ActiveLearningCandidate, candidate_id)

    # -- evidence imports ------------------------------------------------------------
    def get_import(self, import_id: str) -> Any | None:
        from enzyme_x.database.intelligence_models import EvidenceImport

        return self.session.get(EvidenceImport, import_id)

    def list_imports(self, limit: int = 50) -> Sequence[Any]:
        from enzyme_x.database.intelligence_models import EvidenceImport

        return list(
            self.session.scalars(
                select(EvidenceImport).order_by(EvidenceImport.uploaded_at.desc()).limit(limit)
            )
        )

    def import_records(
        self, import_id: str, *, status: str | None = None, limit: int = 1000
    ) -> Sequence[Any]:
        from enzyme_x.database.intelligence_models import EvidenceImportRecord

        stmt = (
            select(EvidenceImportRecord)
            .where(EvidenceImportRecord.import_id == import_id)
            .order_by(EvidenceImportRecord.row_number)
        )
        if status:
            stmt = stmt.where(EvidenceImportRecord.status == status)
        return list(self.session.scalars(stmt.limit(limit)))

    def get_import_record(self, record_id: str) -> Any | None:
        from enzyme_x.database.intelligence_models import EvidenceImportRecord

        return self.session.get(EvidenceImportRecord, record_id)

    def version_changes(self, limit: int = 50) -> Sequence[Any]:
        from enzyme_x.database.intelligence_models import DatasetVersionChange

        return list(
            self.session.scalars(
                select(DatasetVersionChange)
                .order_by(DatasetVersionChange.created_at.desc())
                .limit(limit)
            )
        )
