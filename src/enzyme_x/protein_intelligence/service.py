"""Protein intelligence service: DB + artifact orchestration (Phase 2).

Coordinates validation, physicochemical features, embeddings (content-
addressed cache, resumable batches, per-record failure isolation),
structural retrieval/download/analysis, and consolidated profiles.
Phase 1 models/APIs are untouched; this service only reads Phase 1
protein records and writes Phase 2 tables/artifacts with provenance.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.enums import (
    FeatureCategory,
    ModelExecutionStatus,
    SequenceValidationStatus,
)
from enzyme_x.core.exceptions import (
    DataValidationError,
    EnzymeXError,
    NotFoundError,
    StructureError,
)
from enzyme_x.core.identifiers import content_checksum
from enzyme_x.database.models import Protein, _utcnow
from enzyme_x.database.protein_models import (
    ModelExecution,
    ProteinEmbedding,
    ProteinFeatureSet,
    ProteinStructure,
    SequenceAnalysis,
    StructureAnalysis,
)
from enzyme_x.database.repositories import (
    ProteinIntelligenceRepository,
    ProteinRepository,
)
from enzyme_x.logging import get_logger
from enzyme_x.protein_intelligence.consolidation.profile import build_profile
from enzyme_x.protein_intelligence.embeddings.base import ProteinEmbeddingModel
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
from enzyme_x.protein_intelligence.embeddings.registry import (
    create_embedding_model,
    list_model_definitions,
)
from enzyme_x.protein_intelligence.embeddings.store import EmbeddingStore
from enzyme_x.protein_intelligence.features.physicochemical import (
    FEATURE_SCHEMA_VERSION,
    FeatureValue,
    extract_physicochemical_features,
)
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
    validate_sequence,
)
from enzyme_x.protein_intelligence.structures.analysis import (
    STRUCTURE_ANALYSIS_VERSION,
    analyze_structure_file,
)
from enzyme_x.protein_intelligence.structures.schemas import StructureRecord
from enzyme_x.protein_intelligence.structures.store import StructureStore
from enzyme_x.services.ingestion import IngestionService

logger = get_logger(__name__)


def _software_versions() -> dict[str, str]:
    import enzyme_x

    versions = {"enzyme-x": enzyme_x.__version__, "python": platform.python_version()}
    for package in ("torch", "transformers", "numpy", "biopython", "sqlalchemy"):
        try:
            from importlib import metadata as _md

            versions[package] = _md.version(package)
        except Exception:  # noqa: BLE001
            versions[package] = "not-installed"
    return versions


class ProteinIntelligenceService:
    def __init__(
        self,
        session: Session,
        *,
        settings: Settings | None = None,
        embedding_store: EmbeddingStore | None = None,
        structure_store: StructureStore | None = None,
    ) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self.repo = ProteinIntelligenceRepository(session)
        self.proteins = ProteinRepository(session)
        self.ingestion = IngestionService(session)
        self.embedding_store = embedding_store or EmbeddingStore(self.settings.embeddings_dir)
        self.structure_store = structure_store or StructureStore(self.settings.structures_dir)

    # -- helpers -------------------------------------------------------------
    def get_protein(self, identifier: str) -> Protein:
        protein = self.proteins.resolve(identifier)
        if protein is None:
            raise NotFoundError("Protein", identifier)
        return protein

    def _normalized_sequence(self, protein: Protein) -> tuple[str | None, str | None]:
        normalized = normalize_sequence_for_analysis(protein.sequence)
        return normalized, sequence_sha256(normalized)

    def _provenance(
        self, entity_type: str, entity_id: str, source: str, checksum_data: Any
    ) -> None:
        try:
            self.ingestion.add_provenance(
                entity_type=entity_type,
                entity_id=entity_id,
                source_name=source,
                source_record_id=entity_id,
                checksum_data=checksum_data,
            )
        except Exception as exc:  # noqa: BLE001 - provenance must not break analysis
            logger.warning("provenance write failed for %s %s: %s", entity_type, entity_id, exc)

    # -- validation / features -------------------------------------------------
    def validate_protein(self, identifier: str, *, save: bool = True) -> dict[str, Any]:
        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        report = validate_sequence(
            protein.sequence,
            protein_id=protein.id,
            external_id=protein.uniprot_accession or protein.source_id,
            sequence_md5_phase1=protein.sequence_md5,
        )
        payload = report.as_dict()
        payload["protein_internal_id"] = protein.id
        if save and digest:
            existing = self.repo.sequence_analysis(protein.id, digest, report.validation_version)
            if existing is None:
                row = SequenceAnalysis(
                    protein_id=protein.id,
                    sequence_sha256=digest,
                    sequence_md5_phase1=protein.sequence_md5,
                    status=report.status.value,
                    is_valid=report.is_valid,
                    sequence_length=report.length,
                    validation_report=payload,
                    analysis_version=report.validation_version,
                    software_version=_software_versions()["enzyme-x"],
                )
                self.session.add(row)
                self.session.flush()
                self._provenance("sequence_analysis", row.id, "enzyme-x", payload)
                self.session.commit()
                payload["sequence_analysis_id"] = row.id
            else:
                payload["sequence_analysis_id"] = existing.id
        return payload

    def analyze_protein(self, identifier: str, *, save: bool = True) -> dict[str, Any]:
        """Validation + physicochemical descriptors (persisted artifact)."""
        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        validation = self.validate_protein(identifier, save=save)
        features = extract_physicochemical_features(normalized)
        result: dict[str, Any] = {
            "protein_id": protein.id,
            "validation": validation,
            "features": [f.model_dump(mode="json") for f in features],
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
        }
        if save and digest:
            artifact_dir = self.settings.feature_sets_dir / digest
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifact_dir / f"features_{FEATURE_SCHEMA_VERSION}.json"
            payload_text = json.dumps(
                {
                    "protein_id": protein.id,
                    "sequence_sha256": digest,
                    "feature_schema_version": FEATURE_SCHEMA_VERSION,
                    "features": result["features"],
                },
                indent=2,
                sort_keys=True,
                default=str,
            )
            tmp = artifact_path.with_suffix(".tmp.json")
            tmp.write_text(payload_text, encoding="utf-8")
            tmp.replace(artifact_path)
            checksum = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
            relative = str(artifact_path.relative_to(self.settings.data_dir))
            existing = self.repo.feature_set(
                protein.id,
                digest,
                FEATURE_SCHEMA_VERSION,
                FeatureCategory.SEQUENCE_DESCRIPTOR.value,
            )
            if existing is None:
                row = ProteinFeatureSet(
                    protein_id=protein.id,
                    sequence_sha256=digest,
                    feature_schema_version=FEATURE_SCHEMA_VERSION,
                    category=FeatureCategory.SEQUENCE_DESCRIPTOR.value,
                    artifact_path=relative,
                    artifact_checksum=checksum,
                    descriptor_count=len(features),
                    extraction_software_version=_software_versions()["biopython"],
                    metadata_={"validation_status": validation.get("status")},
                )
                self.session.add(row)
                self.session.flush()
                self._provenance(
                    "protein_feature_set", row.id, "enzyme-x-biopython", result["features"]
                )
                self.session.commit()
                result["feature_set_id"] = row.id
            else:
                existing.artifact_path = relative
                existing.artifact_checksum = checksum
                self.session.commit()
                result["feature_set_id"] = existing.id
            result["feature_artifact_path"] = relative
            result["feature_artifact_checksum"] = checksum
        return result

    def get_features(self, identifier: str) -> list[FeatureValue]:
        """Latest stored descriptors for a protein (recomputed from artifact)."""
        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        _ = normalized
        row = self.repo.feature_set(
            protein.id,
            digest or "",
            FEATURE_SCHEMA_VERSION,
            FeatureCategory.SEQUENCE_DESCRIPTOR.value,
        )
        if row is None or not row.artifact_path:
            return []
        path = self.settings.data_dir / row.artifact_path
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return [FeatureValue.model_validate(item) for item in data.get("features", [])]

    # -- embeddings --------------------------------------------------------------
    def _cache_key(
        self,
        *,
        sequence_sha: str,
        config: EmbeddingModelConfig,
        metadata: Any,
    ) -> tuple[str, dict[str, Any]]:
        capacity = config.max_residues_per_window
        single = getattr(metadata, "max_residues_single_window", None)
        resolved_layer = config.layer
        if resolved_layer is None and getattr(metadata, "num_layers", None):
            resolved_layer = int(metadata.num_layers)
        components = {
            "sequence_sha256": sequence_sha,
            "model_id": metadata.model_id,
            "model_revision": metadata.model_revision,
            "tokenizer_id": metadata.tokenizer_id,
            "tokenizer_revision": metadata.tokenizer_revision,
            "layer": resolved_layer,
            "pooling": config.pooling,
            "windowing": {
                "max_residues_per_window": single or capacity,
                "window_overlap": config.window_overlap,
            },
            "dtype": metadata.dtype or config.dtype,
        }
        # SaProt: structure tokens are part of embedding identity. Only add
        # the component when present so existing cache keys stay valid.
        if getattr(config, "saprot_tokens_digest", None):
            components["saprot_tokens_digest"] = config.saprot_tokens_digest
        return content_checksum(components), components

    def _apply_saprot_tokens(
        self, config: EmbeddingModelConfig, protein: Protein, normalized: str
    ) -> EmbeddingModelConfig:
        """Translate accession-keyed SaProt tokens for one protein.

        Sets the sequence-keyed token map (adapter-facing) and the tokens
        digest (cache identity). Raises early — before any weight download —
        when a SaProt model is requested without tokens for this protein.
        """
        if not config.model_name.lower().startswith("saprot"):
            return config
        by_accession = config.structure_tokens_by_accession or {}
        token_string = by_accession.get(protein.uniprot_accession or "")
        if not token_string and config.structure_tokens:
            token_string = config.structure_tokens.get(normalized)
        if not token_string:
            from enzyme_x.core.exceptions import DataValidationError

            raise DataValidationError(
                "SaProt embedding requires Foldseek 3Di structure tokens for "
                f"protein {protein.uniprot_accession or protein.id}; none found. "
                "Supply ENZYME_X_SAPROT_TOKENS_FILE (accession<TAB>tokens TSV) "
                "or --saprot-tokens-file. Refusing sequence-only fallback."
            )
        sequence_tokens = dict(config.structure_tokens or {})
        sequence_tokens[normalized] = token_string
        return config.model_copy(
            update={
                "structure_tokens": sequence_tokens,
                "saprot_tokens_digest": hashlib.sha256(token_string.encode()).hexdigest(),
            }
        )

    def _saprot_batch_tokens(
        self, config: EmbeddingModelConfig, identifiers: list[str]
    ) -> EmbeddingModelConfig:
        """Build the sequence-keyed token map for a whole batch up front."""
        if not config.structure_tokens_by_accession:
            return config
        sequence_tokens = dict(config.structure_tokens or {})
        for identifier in identifiers:
            try:
                protein = self.get_protein(identifier)
                normalized, _digest = self._normalized_sequence(protein)
            except Exception:  # noqa: BLE001 - per-item failures are isolated by the batch loop
                continue
            token_string = config.structure_tokens_by_accession.get(protein.uniprot_accession or "")
            if token_string and normalized:
                sequence_tokens[normalized] = token_string
        if sequence_tokens == (config.structure_tokens or {}):
            return config
        return config.model_copy(update={"structure_tokens": sequence_tokens})

    def generate_embedding(
        self,
        identifier: str,
        *,
        model: ProteinEmbeddingModel | None = None,
        config: EmbeddingModelConfig | None = None,
        force: bool = False,
        execution: ModelExecution | None = None,
    ) -> dict[str, Any]:
        """Embed one protein (cache reuse unless ``force``)."""
        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        if not normalized or not digest:
            raise DataValidationError(f"protein {identifier} has no sequence to embed")
        report = validate_sequence(
            protein.sequence,
            protein_id=protein.id,
            model_max_residues=(config.max_residues_per_window if config else None),
        )
        if report.status is SequenceValidationStatus.INVALID:
            raise DataValidationError(f"protein {identifier} sequence is invalid: {report.errors}")
        active_config = config or EmbeddingModelConfig.from_settings(self.settings)
        active_config = self._apply_saprot_tokens(active_config, protein, normalized)
        adapter = model or create_embedding_model(active_config.model_name, active_config)
        metadata = adapter.load()
        cache_key, components = self._cache_key(
            sequence_sha=digest, config=active_config, metadata=metadata
        )
        existing = self.repo.embedding_by_cache_key(cache_key)
        if existing is not None and not force:
            artifact_abs = self._resolve_artifact(existing.artifact_path)
            if artifact_abs is not None and artifact_abs.exists():
                return {
                    "embedding_id": existing.id,
                    "protein_id": protein.id,
                    "sequence_sha256": digest,
                    "cache_key": cache_key,
                    "created": False,
                    "reused": True,
                    "dimension": existing.dimension,
                    "artifact_path": existing.artifact_path,
                    "artifact_checksum": existing.artifact_checksum,
                    "model_name": existing.model_name,
                    "model_revision": existing.model_revision,
                    "model_type": existing.model_type,
                }
        result = adapter.embed_sequence(normalized)
        stored = self.embedding_store.save(
            sequence=normalized,
            result=result,
            metadata=metadata,
            config={**active_config.as_dict(), "cache_key_components": components},
            save_residue_embeddings=active_config.save_residue_embeddings,
        )
        resolved_layer = result.layer_index
        if resolved_layer is None and metadata.num_layers:
            resolved_layer = int(metadata.num_layers)
        if existing is not None:
            # force=True recompute: same content-addressed identity, refresh
            # the artifact + row in place (cache_key is unique by design).
            existing.dimension = stored["dimension"]
            existing.layer_index = resolved_layer
            existing.pooling = result.pooling
            existing.artifact_path = stored["pooled_relative_path"]
            existing.artifact_checksum = stored["pooled_checksum"]
            existing.residue_artifact_path = stored.get("residue_relative_path")
            existing.dtype = metadata.dtype or active_config.dtype
            existing.device = metadata.device or active_config.device
            existing.is_chunked = result.is_chunked
            existing.windowing = {
                "boundaries": stored["window_boundaries"],
                "is_chunked": result.is_chunked,
                "aggregation": "mean across overlapping windows (no double-counting)",
                "parameters": active_config.windowing_parameters(),
            }
            existing.model_metadata = metadata.model_dump(mode="json")
            existing.configuration = active_config.as_dict()
            self.session.commit()
            return {
                "embedding_id": existing.id,
                "protein_id": protein.id,
                "sequence_sha256": digest,
                "cache_key": cache_key,
                "created": False,
                "reused": False,
                "recomputed": True,
                "dimension": existing.dimension,
                "artifact_path": existing.artifact_path,
                "artifact_checksum": existing.artifact_checksum,
                "model_name": existing.model_name,
                "model_revision": existing.model_revision,
                "model_type": existing.model_type,
                "is_chunked": result.is_chunked,
                "window_boundaries": stored["window_boundaries"],
            }
        row = ProteinEmbedding(
            protein_id=protein.id,
            sequence_sha256=digest,
            cache_key=cache_key,
            model_name=metadata.model_name,
            model_id=metadata.model_id,
            model_revision=metadata.model_revision,
            tokenizer_id=metadata.tokenizer_id,
            tokenizer_revision=metadata.tokenizer_revision,
            dimension=stored["dimension"],
            layer_index=resolved_layer,
            pooling=result.pooling,
            model_type=metadata.model_type,
            artifact_path=stored["pooled_relative_path"],
            artifact_checksum=stored["pooled_checksum"],
            residue_artifact_path=stored.get("residue_relative_path"),
            dtype=metadata.dtype or active_config.dtype,
            device=metadata.device or active_config.device,
            is_chunked=result.is_chunked,
            windowing={
                "boundaries": stored["window_boundaries"],
                "is_chunked": result.is_chunked,
                "aggregation": "mean across overlapping windows (no double-counting)",
                "parameters": active_config.windowing_parameters(),
            },
            model_metadata=metadata.model_dump(mode="json"),
            configuration=active_config.as_dict(),
        )
        self.session.add(row)
        self.session.flush()
        self._provenance("protein_embedding", row.id, metadata.model_name, components)
        self.session.commit()
        return {
            "embedding_id": row.id,
            "protein_id": protein.id,
            "sequence_sha256": digest,
            "cache_key": cache_key,
            "created": True,
            "reused": False,
            "dimension": row.dimension,
            "artifact_path": row.artifact_path,
            "artifact_checksum": row.artifact_checksum,
            "model_name": row.model_name,
            "model_revision": row.model_revision,
            "model_type": row.model_type,
            "is_chunked": result.is_chunked,
            "window_boundaries": stored["window_boundaries"],
        }

    def _resolve_artifact(self, relative_path: str) -> Path:
        """Embedding artifacts are stored relative to the embeddings root."""
        candidate = self.embedding_store.root / relative_path
        if candidate.exists():
            return candidate
        alt = self.settings.data_dir / relative_path
        return alt if alt.exists() else candidate

    def generate_embeddings_batch(
        self,
        identifiers: list[str],
        *,
        model: ProteinEmbeddingModel | None = None,
        config: EmbeddingModelConfig | None = None,
        force: bool = False,
        execution: ModelExecution | None = None,
    ) -> dict[str, Any]:
        """Resumable batch: completed work is reused, failures are isolated.

        ``execution`` may be supplied (e.g. pre-created as ``queued`` by the
        API layer for background work); otherwise one is created here.
        """
        active_config = config or EmbeddingModelConfig.from_settings(self.settings)
        active_config = self._saprot_batch_tokens(active_config, identifiers)
        adapter = model or create_embedding_model(active_config.model_name, active_config)
        if execution is None:
            execution = ModelExecution(
                model_name=active_config.model_name,
                model_id=active_config.model_id,
                device=active_config.device,
                dtype=active_config.dtype,
                status=ModelExecutionStatus.RUNNING.value,
                input_count=len(identifiers),
                configuration=active_config.as_dict(),
                software_versions=_software_versions(),
                started_at=_utcnow(),
                log=[],
            )
            self.session.add(execution)
        else:
            execution.status = ModelExecutionStatus.RUNNING.value
            execution.model_name = active_config.model_name
            execution.model_id = active_config.model_id
            execution.device = active_config.device
            execution.dtype = active_config.dtype
            execution.input_count = len(identifiers)
            execution.configuration = active_config.as_dict()
            execution.software_versions = _software_versions()
            execution.started_at = execution.started_at or _utcnow()
            execution.log = execution.log or []
        self.session.commit()
        self.session.refresh(execution)
        results: list[dict[str, Any]] = []
        errors: list[str] = []
        try:
            for identifier in identifiers:
                try:
                    outcome = self.generate_embedding(
                        identifier,
                        model=adapter,
                        config=active_config,
                        force=force,
                        execution=execution,
                    )
                    results.append(outcome)
                    execution.success_count += 1
                    execution.log = list(execution.log or []) + [
                        {
                            "protein": identifier,
                            "status": "reused" if outcome["reused"] else "created",
                            "embedding_id": outcome["embedding_id"],
                        }
                    ]
                except Exception as exc:  # noqa: BLE001 - per-record isolation
                    self.session.rollback()
                    execution = self.repo.execution_by_id(execution.id) or execution
                    execution.failed_count += 1
                    message = f"{identifier}: {exc}"
                    errors.append(message)
                    execution.log = list(execution.log or []) + [
                        {"protein": identifier, "status": "failed", "error": str(exc)}
                    ]
                    logger.warning("embedding failed for %s: %s", identifier, exc)
                self.session.commit()
        finally:
            adapter.close()
            execution.ended_at = _utcnow()
            if execution.failed_count and execution.success_count:
                execution.status = ModelExecutionStatus.PARTIAL.value
            elif execution.failed_count:
                execution.status = ModelExecutionStatus.FAILED.value
                execution.error = "; ".join(errors)[:2000]
            else:
                execution.status = ModelExecutionStatus.COMPLETED.value
            self.session.commit()
        return {
            "execution_id": execution.id,
            "status": execution.status,
            "input_count": execution.input_count,
            "success_count": execution.success_count,
            "failed_count": execution.failed_count,
            "errors": errors,
            "results": results,
        }

    def proteins_with_sequences(self, limit: int = 0) -> list[Protein]:
        proteins = self.proteins.list(limit=limit or 100000, offset=0, has_sequence=True)
        return list(proteins)

    # -- structures ----------------------------------------------------------------
    def _upsert_structure(self, protein: Protein, record: StructureRecord) -> ProteinStructure:
        existing = self.repo.structure_by_external(
            record.source.value, record.external_id, record.model_version
        )
        if existing is not None:
            if existing.protein_id != protein.id:
                logger.warning(
                    (
                        "structure %s already linked to a different protein; keeping both mappings "
                        "separate"
                    ),
                    record.external_id,
                )
                # Unique constraint is on (source, external, version): keep
                # the first mapping and surface the ambiguity via provenance.
                self._provenance(
                    "protein_structure",
                    existing.id,
                    record.source.value,
                    {"ambiguous_protein_id": protein.id, "external_id": record.external_id},
                )
                self.session.commit()
            return existing
        confidence_metadata = dict(record.confidence_metadata or {})
        for url_key, url_value in (
            ("coordinate_url", record.coordinate_url),
            ("pae_url", record.pae_url),
            ("plddt_url", record.plddt_url),
        ):
            if url_value and url_key not in confidence_metadata:
                confidence_metadata[url_key] = url_value
        row = ProteinStructure(
            protein_id=protein.id,
            external_id=record.external_id,
            source=record.source.value,
            classification=record.classification.value,
            title=record.title,
            experimental_method=record.experimental_method,
            resolution=record.resolution,
            model_version=record.model_version,
            chains=[c.model_dump(mode="json") for c in record.chains],
            coordinate_format=record.coordinate_format,
            experimental_metadata=record.experimental_metadata,
            confidence_metadata=confidence_metadata,
            source_url=record.source_url,
        )
        self.session.add(row)
        self.session.flush()
        self._provenance(
            "protein_structure",
            row.id,
            record.source.value,
            record.raw_payload
            if record.raw_payload is not None
            else record.model_dump(mode="json", exclude_none=True),
        )
        self.session.commit()
        return row

    async def search_structures(
        self,
        identifier: str,
        *,
        sources: tuple[str, ...] = ("rcsb", "alphafold"),
        include_sequence_search: bool = False,
        limit: int = 5,
        rcsb_adapter: Any = None,
        alphafold_adapter: Any = None,
    ) -> list[dict[str, Any]]:
        protein = self.get_protein(identifier)
        records: list[StructureRecord] = []
        errors: list[str] = []
        if "rcsb" in sources:
            adapter = rcsb_adapter or self._default_rcsb()
            try:
                found = await adapter.search_structures(
                    uniprot_accession=protein.uniprot_accession,
                    sequence=protein.sequence if include_sequence_search else None,
                    limit=limit,
                )
                records.extend(found)
            except EnzymeXError as exc:
                errors.append(f"rcsb: {exc}")
                logger.warning("RCSB search failed for %s: %s", identifier, exc)
            finally:
                if rcsb_adapter is None:
                    await adapter.close()
        if "alphafold" in sources and protein.uniprot_accession:
            adapter = alphafold_adapter or self._default_alphafold()
            try:
                found = await adapter.get_predictions(protein.uniprot_accession)
                records.extend(found[:limit])
            except EnzymeXError as exc:
                errors.append(f"alphafold: {exc}")
                logger.warning("AlphaFold search failed for %s: %s", identifier, exc)
            finally:
                if alphafold_adapter is None:
                    await adapter.close()
        rows = [self._upsert_structure(protein, record) for record in records]
        return [
            {
                "structure_id": row.id,
                "external_id": row.external_id,
                "source": row.source,
                "classification": row.classification,
                "title": row.title,
                "experimental_method": row.experimental_method,
                "resolution": row.resolution,
                "model_version": row.model_version,
                "chains": row.chains,
                "source_url": row.source_url,
                "confidence_metadata": row.confidence_metadata,
                "errors": errors,
            }
            for row in rows
        ]

    def _default_rcsb(self) -> Any:
        from enzyme_x.protein_intelligence.structures.rcsb import RCSBAdapter

        return RCSBAdapter()

    def _default_alphafold(self) -> Any:
        from enzyme_x.protein_intelligence.structures.alphafold import AlphaFoldAdapter

        return AlphaFoldAdapter()

    async def download_structure(
        self,
        identifier: str,
        *,
        source: str,
        external_id: str,
        model_version: str | None = None,
        rcsb_adapter: Any = None,
        alphafold_adapter: Any = None,
        coordinate_url: str | None = None,
    ) -> dict[str, Any]:
        protein = self.get_protein(identifier)
        row = self.repo.structure_by_external(source, external_id, model_version)
        if row is None:
            raise NotFoundError("ProteinStructure", f"{source}:{external_id}")
        if row.protein_id != protein.id:
            raise DataValidationError(
                f"structure {external_id} is linked to a different protein ({row.protein_id})"
            )
        data: bytes
        fmt = row.coordinate_format or "mmcif"
        if source == "rcsb_pdb":
            adapter = rcsb_adapter or self._default_rcsb()
            try:
                data = await adapter.download_cif(external_id)
            finally:
                if rcsb_adapter is None:
                    await adapter.close()
        elif source == "alphafold_db":
            adapter = alphafold_adapter or self._default_alphafold()
            url = coordinate_url or self._alphafold_coordinate_url(row)
            if not url:
                raise StructureError(f"no coordinate URL stored for AlphaFold entry {external_id}")
            try:
                data = await adapter.download_url(url)
            finally:
                if alphafold_adapter is None:
                    await adapter.close()
            fmt = "mmcif" if url.endswith(".cif") else fmt
        else:
            raise DataValidationError(f"unknown structure source {source!r}")
        stored = self.structure_store.save_bytes(
            source=source,
            external_id=external_id,
            model_version=row.model_version,
            kind="coordinate",
            data=data,
            format=fmt,
        )
        row.coordinate_path = stored["relative_path"]
        row.coordinate_checksum = stored["checksum_sha256"]
        row.coordinate_format = fmt
        row.sequence_mapping_status = "downloaded"
        self.session.commit()
        return {
            "structure_id": row.id,
            "external_id": external_id,
            "source": source,
            "classification": row.classification,
            "coordinate_path": stored["relative_path"],
            "coordinate_checksum": stored["checksum_sha256"],
            "bytes": stored["bytes"],
        }

    def _alphafold_coordinate_url(self, row: ProteinStructure) -> str | None:
        meta = row.confidence_metadata or {}
        url = meta.get("coordinate_url") or meta.get("cif_url")
        return url if isinstance(url, str) else None

    def analyze_structure(
        self, identifier: str, *, source: str, external_id: str, model_version: str | None = None
    ) -> dict[str, Any]:
        protein = self.get_protein(identifier)
        normalized, _digest = self._normalized_sequence(protein)
        if not normalized:
            raise DataValidationError(f"protein {identifier} has no sequence for mapping")
        row = self.repo.structure_by_external(source, external_id, model_version)
        if row is None:
            raise NotFoundError("ProteinStructure", f"{source}:{external_id}")
        if not row.coordinate_path:
            raise StructureError("structure has no downloaded coordinate file; download it first")
        path = (
            self.settings.structures_dir / row.coordinate_path
            if not Path(row.coordinate_path).is_absolute()
            else Path(row.coordinate_path)
        )
        if not path.exists():
            alt = self.structure_store.root / row.coordinate_path
            if alt.exists():
                path = alt
            else:
                raise StructureError(f"coordinate file missing on disk: {row.coordinate_path}")
        analysis = analyze_structure_file(
            path, target_sequence=normalized, classification=row.classification
        )
        chain_results = analysis["chains"]
        for chain_result in chain_results:
            mapping = []
            if chain_result["chain_id"] == analysis["best_chain"]:
                mapping = analysis["best_chain_mapping"]
            existing = (
                self.session.query(StructureAnalysis)
                .filter_by(
                    structure_id=row.id,
                    analysis_version=STRUCTURE_ANALYSIS_VERSION,
                    chain_id=chain_result["chain_id"],
                )
                .one_or_none()
            )
            values = {
                "resolved_residue_count": chain_result["resolved_residue_count"],
                "missing_residues": chain_result["missing_ranges_1based"],
                "sequence_length": chain_result["sequence_length"],
                "coverage": chain_result["coverage"],
                "identical_coverage": chain_result["identical_coverage"],
                "atom_count": chain_result["atom_count"],
                "residue_mapping": mapping,
                "confidence_summary": chain_result["confidence"],
                "confidence_kind": chain_result["confidence_kind"],
                "summary": {
                    k: v for k, v in chain_result.items() if k not in ("mapping", "confidence")
                },
            }
            if existing is None:
                existing = StructureAnalysis(
                    structure_id=row.id,
                    analysis_version=STRUCTURE_ANALYSIS_VERSION,
                    software_version=_software_versions()["biopython"],
                    chain_id=chain_result["chain_id"],
                    **values,
                )
                self.session.add(existing)
            else:
                for key, value in values.items():
                    setattr(existing, key, value)
            self.session.flush()
        row.coverage = analysis["best_chain_coverage"]
        row.sequence_mapping_status = "analyzed"
        self.session.commit()
        return {
            "structure_id": row.id,
            "external_id": row.external_id,
            "classification": row.classification,
            "analysis_version": STRUCTURE_ANALYSIS_VERSION,
            "best_chain": analysis["best_chain"],
            "coverage": analysis["best_chain_coverage"],
            "identical_coverage": analysis["best_chain_identical_coverage"],
            "confidence": analysis["confidence"],
            "confidence_kind": analysis["confidence_kind"],
            "chains": [dict(c) for c in chain_results],
        }

    # -- profile / models -------------------------------------------------------
    def get_profile(self, identifier: str) -> dict[str, Any]:
        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        validation = None
        if digest:
            analyses = self.repo.sequence_analyses_for(protein.id)
            for row in analyses:
                if row.sequence_sha256 == digest:
                    validation = row.validation_report
                    break
        descriptors = self.get_features(identifier)
        embeddings = [
            {
                "id": row.id,
                "model_name": row.model_name,
                "model_id": row.model_id,
                "model_revision": row.model_revision,
                "tokenizer_revision": row.tokenizer_revision,
                "dimension": row.dimension,
                "layer_index": row.layer_index,
                "pooling": row.pooling,
                "model_type": row.model_type,
                "category": FeatureCategory.PROTEIN_EMBEDDING.value,
                "artifact_path": row.artifact_path,
                "artifact_checksum": row.artifact_checksum,
                "is_chunked": row.is_chunked,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in self.repo.embeddings_for(protein.id)
        ]
        structures = []
        for row in self.repo.structures_for(protein.id):
            item = {
                "id": row.id,
                "external_id": row.external_id,
                "source": row.source,
                "classification": row.classification,
                "category": FeatureCategory.STRUCTURAL_DESCRIPTOR.value,
                "title": row.title,
                "experimental_method": row.experimental_method,
                "resolution": row.resolution,
                "model_version": row.model_version,
                "coverage": row.coverage,
                "sequence_mapping_status": row.sequence_mapping_status,
                "confidence_metadata": row.confidence_metadata,
                "confidence_category": FeatureCategory.STRUCTURAL_CONFIDENCE.value,
                "analyses": [
                    {
                        "chain_id": a.chain_id,
                        "coverage": a.coverage,
                        "identical_coverage": a.identical_coverage,
                        "resolved_residue_count": a.resolved_residue_count,
                        "missing_residues": a.missing_residues,
                        "confidence_summary": a.confidence_summary,
                        "confidence_kind": a.confidence_kind,
                    }
                    for a in self.repo.structure_analyses_for(row.id)
                ],
            }
            structures.append(item)
        protein_dict = {
            "id": protein.id,
            "name": protein.name,
            "uniprot_accession": protein.uniprot_accession,
            "source": protein.source,
            "source_id": protein.source_id,
            "sequence_length": protein.sequence_length,
            "sequence_md5_phase1": protein.sequence_md5,
            "sequence_sha256": digest,
            "organism": protein.organism.scientific_name if protein.organism else None,
        }
        feature_sets = [
            {
                "id": row.id,
                "category": row.category,
                "feature_schema_version": row.feature_schema_version,
                "artifact_path": row.artifact_path,
                "artifact_checksum": row.artifact_checksum,
                "descriptor_count": row.descriptor_count,
            }
            for row in self.repo.feature_sets_for(protein.id)
        ]
        return build_profile(
            protein=protein_dict,
            validation=validation,
            descriptors=descriptors,
            embeddings=embeddings,
            structures=structures,
            feature_sets=feature_sets,
        )

    def models_info(self) -> list[dict[str, Any]]:
        info = []
        for definition in list_model_definitions():
            entry = dict(definition)
            entry["torch_installed"] = importlib.util.find_spec("torch") is not None
            entry["transformers_installed"] = importlib.util.find_spec("transformers") is not None
            entry["configured_model_id"] = self.settings.protein_model_id
            entry["configured_revision"] = self.settings.protein_model_revision
            entry["device"] = self.settings.protein_device
            entry["local_files_only"] = self.settings.protein_local_files_only
            info.append(entry)
        return info

    def new_execution(
        self,
        *,
        model_name: str,
        model_id: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        configuration: dict[str, Any] | None = None,
        input_count: int = 0,
    ) -> ModelExecution:
        """Create a queued execution row (used by non-blocking API calls)."""
        execution = ModelExecution(
            model_name=model_name,
            model_id=model_id,
            device=device,
            dtype=dtype,
            status=ModelExecutionStatus.QUEUED.value,
            input_count=input_count,
            configuration=configuration or {},
            software_versions=_software_versions(),
            log=[],
        )
        self.session.add(execution)
        self.session.commit()
        self.session.refresh(execution)
        return execution

    def list_executions(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        return [
            {
                "id": row.id,
                "model_name": row.model_name,
                "model_id": row.model_id,
                "model_revision": row.model_revision,
                "device": row.device,
                "dtype": row.dtype,
                "status": row.status,
                "input_count": row.input_count,
                "success_count": row.success_count,
                "failed_count": row.failed_count,
                "error": row.error,
                "started_at": row.started_at.isoformat() if row.started_at else None,
                "ended_at": row.ended_at.isoformat() if row.ended_at else None,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in self.repo.executions(limit=limit, offset=offset)
        ]
