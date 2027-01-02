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

    def _make_adapter(self, config: EmbeddingModelConfig) -> ProteinEmbeddingModel:
        """Create an embedding adapter, zoo-aware for Sprint 2/3 models.

        ESMC/ESM3/BioNeMo keys route through the model zoo; established
        ESM-2/ProtT5/SaProt/fixture adapters stay in the embeddings
        registry (no behaviour change for existing models).
        """
        name = (config.model_name or "").lower()
        if name.startswith("esmc-") or name in {"esm3-open", "bionemo-esm2", "bionemo-esm1nv"}:
            from enzyme_x.model_zoo.registry import create_adapter as _zoo_create

            return _zoo_create(name, config)  # type: ignore[return-value]
        return create_embedding_model(config.model_name, config)

    def _reuse_outcome(
        self, protein: Protein, existing: Any, digest: str, cache_key: str
    ) -> dict[str, Any]:
        """Outcome dict for a cache hit (shared by singular + batch paths)."""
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
        adapter = model or self._make_adapter(active_config)
        metadata = adapter.load()
        cache_key, components = self._cache_key(
            sequence_sha=digest, config=active_config, metadata=metadata
        )
        existing = self.repo.embedding_by_cache_key(cache_key)
        if existing is not None and not force:
            artifact_abs = self._resolve_artifact(existing.artifact_path)
            if artifact_abs is not None and artifact_abs.exists():
                return self._reuse_outcome(protein, existing, digest, cache_key)
        result = adapter.embed_sequence(normalized)
        return self._persist_embedding(
            protein=protein,
            normalized=normalized,
            digest=digest,
            cache_key=cache_key,
            components=components,
            existing=existing,
            result=result,
            metadata=metadata,
            config=active_config,
        )

    def _persist_embedding(
        self,
        *,
        protein: Protein,
        normalized: str,
        digest: str,
        cache_key: str,
        components: dict[str, Any],
        existing: Any,
        result: Any,
        metadata: Any,
        config: EmbeddingModelConfig,
    ) -> dict[str, Any]:
        """Store one computed embedding (create or force-refresh in place).

        Extracted verbatim from the original singular path so the batched
        engine persists through exactly the same identity/provenance logic.
        """
        stored = self.embedding_store.save(
            sequence=normalized,
            result=result,
            metadata=metadata,
            config={**config.as_dict(), "cache_key_components": components},
            save_residue_embeddings=config.save_residue_embeddings,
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
            existing.dtype = metadata.dtype or config.dtype
            existing.device = metadata.device or config.device
            existing.is_chunked = result.is_chunked
            existing.windowing = {
                "boundaries": stored["window_boundaries"],
                "is_chunked": result.is_chunked,
                "aggregation": "mean across overlapping windows (no double-counting)",
                "parameters": config.windowing_parameters(),
            }
            existing.model_metadata = metadata.model_dump(mode="json")
            existing.configuration = config.as_dict()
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
            dtype=metadata.dtype or config.dtype,
            device=metadata.device or config.device,
            is_chunked=result.is_chunked,
            windowing={
                "boundaries": stored["window_boundaries"],
                "is_chunked": result.is_chunked,
                "aggregation": "mean across overlapping windows (no double-counting)",
                "parameters": config.windowing_parameters(),
            },
            model_metadata=metadata.model_dump(mode="json"),
            configuration=config.as_dict(),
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
        """Batched, resumable embedding generation (Sprint 2/3 engine).

        Resolves/validates every identifier, serves cache hits without
        recompute, then embeds all misses through the length-bucketed
        batch engine (``adapter.embed_batch`` per bucket with per-record
        isolation). SaProt keeps the legacy sequential path because its
        per-protein structure-token config changes cache identity per
        item. Return shape matches the legacy sequential implementation.
        """
        from enzyme_x.protein_intelligence.embeddings.batch import (
            EmbeddingBatchItem,
            run_embedding_batches,
        )

        probe_config = config or EmbeddingModelConfig.from_settings(self.settings)
        if (probe_config.model_name or "").lower().startswith("saprot"):
            return self._generate_embeddings_batch_sequential(
                identifiers, model=model, config=probe_config, force=force, execution=execution
            )
        active_config = self._saprot_batch_tokens(probe_config, identifiers)
        adapter = model or self._make_adapter(active_config)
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

        results_by_index: dict[int, dict[str, Any]] = {}
        errors: list[str] = []
        plan_info: dict[str, Any] = {}
        try:
            try:
                metadata = adapter.load()
            except Exception as exc:
                execution.status = ModelExecutionStatus.FAILED.value
                execution.error = str(exc)[:2000]
                execution.ended_at = _utcnow()
                self.session.commit()
                raise
            # Phase 1: resolve + validate + cache-check every identifier.
            misses: list[EmbeddingBatchItem] = []
            pending: dict[int, dict[str, Any]] = {}
            for index, identifier in enumerate(identifiers):
                try:
                    protein = self.get_protein(identifier)
                    normalized, digest = self._normalized_sequence(protein)
                    if not normalized or not digest:
                        raise DataValidationError(f"protein {identifier} has no sequence to embed")
                    report = validate_sequence(protein.sequence, protein_id=protein.id)
                    if report.status is SequenceValidationStatus.INVALID:
                        raise DataValidationError(
                            f"protein {identifier} sequence is invalid: {report.errors}"
                        )
                    cache_key, components = self._cache_key(
                        sequence_sha=digest, config=active_config, metadata=metadata
                    )
                    existing = self.repo.embedding_by_cache_key(cache_key)
                    if existing is not None and not force:
                        artifact_abs = self._resolve_artifact(existing.artifact_path)
                        if artifact_abs is not None and artifact_abs.exists():
                            reused = self._reuse_outcome(protein, existing, digest, cache_key)
                            results_by_index[index] = reused
                            execution.success_count += 1
                            execution.log = list(execution.log or []) + [
                                {
                                    "protein": identifier,
                                    "status": "reused",
                                    "embedding_id": reused["embedding_id"],
                                }
                            ]
                            self.session.commit()
                            continue
                    misses.append(
                        EmbeddingBatchItem(key=identifier, sequence=normalized, index=index)
                    )
                    pending[index] = {
                        "protein": protein,
                        "normalized": normalized,
                        "digest": digest,
                        "cache_key": cache_key,
                        "components": components,
                        "existing": existing,
                    }
                except Exception as exc:  # noqa: BLE001 - per-record isolation
                    self.session.rollback()
                    execution = self.repo.execution_by_id(execution.id) or execution
                    execution.failed_count += 1
                    errors.append(f"{identifier}: {exc}")
                    execution.log = list(execution.log or []) + [
                        {"protein": identifier, "status": "failed", "error": str(exc)}
                    ]
                    logger.warning("embedding failed for %s: %s", identifier, exc)
                    self.session.commit()
            # Phase 2: batched inference over misses (order preserved).
            outcomes, plan = run_embedding_batches(
                adapter,
                misses,
                batch_size=active_config.batch_size,
                max_residues_per_batch=active_config.batch_size
                * max(1, active_config.max_residues_per_window),
            )
            plan_info = plan.as_dict()
            for outcome in outcomes:
                entry = pending[outcome.index]
                identifier = outcome.key
                if outcome.error is not None or outcome.result is None:
                    execution.failed_count += 1
                    errors.append(f"{identifier}: {outcome.error}")
                    execution.log = list(execution.log or []) + [
                        {
                            "protein": identifier,
                            "status": "failed",
                            "error": outcome.error,
                            "batch_id": outcome.batch_id,
                        }
                    ]
                    self.session.commit()
                    continue
                try:
                    # Identical sequences in one batch share a cache key: an
                    # earlier item may have just created the row (the legacy
                    # sequential loop reused it via its per-item cache check).
                    existing_now = self.repo.embedding_by_cache_key(entry["cache_key"])
                    if existing_now is not None and not force:
                        artifact_abs = self._resolve_artifact(existing_now.artifact_path)
                        if artifact_abs is not None and artifact_abs.exists():
                            stored_outcome = self._reuse_outcome(
                                entry["protein"],
                                existing_now,
                                entry["digest"],
                                entry["cache_key"],
                            )
                        else:
                            stored_outcome = self._persist_embedding(
                                protein=entry["protein"],
                                normalized=entry["normalized"],
                                digest=entry["digest"],
                                cache_key=entry["cache_key"],
                                components=entry["components"],
                                existing=existing_now,
                                result=outcome.result,
                                metadata=metadata,
                                config=active_config,
                            )
                    else:
                        stored_outcome = self._persist_embedding(
                            protein=entry["protein"],
                            normalized=entry["normalized"],
                            digest=entry["digest"],
                            cache_key=entry["cache_key"],
                            components=entry["components"],
                            existing=existing_now or entry["existing"],
                            result=outcome.result,
                            metadata=metadata,
                            config=active_config,
                        )
                    results_by_index[outcome.index] = stored_outcome
                    execution.success_count += 1
                    execution.log = list(execution.log or []) + [
                        {
                            "protein": identifier,
                            "status": "reused" if stored_outcome["reused"] else "created",
                            "embedding_id": stored_outcome["embedding_id"],
                            "batch_id": outcome.batch_id,
                            "batched": outcome.batched,
                        }
                    ]
                except Exception as exc:  # noqa: BLE001 - per-record isolation
                    self.session.rollback()
                    execution = self.repo.execution_by_id(execution.id) or execution
                    execution.failed_count += 1
                    errors.append(f"{identifier}: {exc}")
                    execution.log = list(execution.log or []) + [
                        {"protein": identifier, "status": "failed", "error": str(exc)}
                    ]
                    logger.warning("embedding failed for %s: %s", identifier, exc)
                self.session.commit()
        finally:
            adapter.close()
            if execution.status == ModelExecutionStatus.RUNNING.value:
                execution.ended_at = _utcnow()
                if execution.failed_count and execution.success_count:
                    execution.status = ModelExecutionStatus.PARTIAL.value
                elif execution.failed_count:
                    execution.status = ModelExecutionStatus.FAILED.value
                    execution.error = "; ".join(errors)[:2000]
                else:
                    execution.status = ModelExecutionStatus.COMPLETED.value
                self.session.commit()
        results = [results_by_index[i] for i in sorted(results_by_index)]
        return {
            "execution_id": execution.id,
            "status": execution.status,
            "input_count": execution.input_count,
            "success_count": execution.success_count,
            "failed_count": execution.failed_count,
            "errors": errors,
            "results": results,
            "batch_plan": plan_info,
        }

    def _generate_embeddings_batch_sequential(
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
        adapter = model or self._make_adapter(active_config)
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

    def extract_static_geometry_features(
        self,
        identifier: str,
        fixture: dict[str, Any],
        *,
        save: bool = True,
        structure_id: str | None = None,
    ) -> dict[str, Any]:
        """Extract and optionally persist an explicit static fixture.

        The fixture is deliberately data-only: coordinates, motif patterns,
        atom selection and optional reference sequences are supplied by the
        caller.  No remote structure, family assignment, or experimental label
        is created.  This is the service path used by the CLI and fixture tests.
        """

        from collections.abc import Mapping

        from enzyme_x.protein_intelligence.features.static import build_static_feature_set
        from enzyme_x.protein_intelligence.features.static_store import write_static_feature_set

        if not isinstance(fixture, Mapping):
            raise DataValidationError("static fixture must be a JSON object")
        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        if not normalized or not digest:
            raise DataValidationError(f"protein {identifier} has no sequence for static features")
        structure = None
        if structure_id:
            structure = self.session.get(ProteinStructure, structure_id)
            if structure is None or structure.protein_id != protein.id:
                raise NotFoundError("ProteinStructure", structure_id)
        payload = build_static_feature_set(
            normalized,
            coordinates=fixture.get("coordinates"),
            motifs=fixture.get("motifs"),
            atom_selection=fixture.get("atom_selection"),
            references=fixture.get("references"),
            metadata=fixture.get("metadata"),
        )
        supplied_provenance = fixture.get("provenance") or {}
        if not isinstance(supplied_provenance, Mapping):
            raise DataValidationError("static fixture provenance must be an object")
        if (
            supplied_provenance.get("record_type", "computational_prediction")
            != "computational_prediction"
            or supplied_provenance.get("experimental_validation") is True
        ):
            raise DataValidationError("static fixture provenance cannot be experimental")
        payload["provenance"].update(supplied_provenance)
        payload["provenance"]["sequence_sha256"] = digest
        payload["provenance"]["record_type"] = "computational_prediction"
        payload["provenance"]["experimental_validation"] = False
        if save:
            row = write_static_feature_set(
                self.session,
                self.settings,
                protein=protein,
                payload=payload,
                structure=structure,
            )
            payload["persistence"] = {
                "feature_set_id": row.id,
                "feature_schema_version": row.feature_schema_version,
                "artifact_path": row.artifact_path,
                "artifact_checksum": row.artifact_checksum,
            }
        return payload

    # -- structural feature engine (Sprint 2/3 Phase H) ------------------------

    def _structure_path(self, row: Any) -> Path:
        """Resolve a stored structure's coordinate file (mirrors analyze)."""
        if not row.coordinate_path:
            raise StructureError("structure has no coordinate file; download/predict it first")
        path = (
            self.settings.structures_dir / row.coordinate_path
            if not Path(row.coordinate_path).is_absolute()
            else Path(row.coordinate_path)
        )
        if not path.exists():
            alt = self.structure_store.root / row.coordinate_path
            if alt.exists():
                return alt
            raise StructureError(f"coordinate file missing on disk: {row.coordinate_path}")
        return path

    def resolve_structure_file(
        self,
        identifier: str,
        *,
        source: str,
        external_id: str,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        """Resolve a stored structure to its on-disk coordinate file."""
        protein = self.get_protein(identifier)
        row = self.repo.structure_by_external(source, external_id, model_version)
        if row is None:
            raise NotFoundError("ProteinStructure", f"{source}:{external_id}")
        return {
            "protein_id": protein.id,
            "structure_id": row.id,
            "source": row.source,
            "external_id": row.external_id,
            "classification": row.classification,
            "model_version": row.model_version,
            "coordinate_checksum": row.coordinate_checksum,
            "path": str(self._structure_path(row)),
        }

    def extract_structural_features(
        self,
        identifier: str,
        *,
        source: str,
        external_id: str,
        model_version: str | None = None,
        run_dssp: bool = False,
        run_freesasa: bool = False,
    ) -> dict[str, Any]:
        """Compute + store versioned structural features for one structure.

        Experimental and predicted structures produce distinct feature
        sets (per-structure schema versions). DSSP/FreeSASA layers run
        only when requested *and* the binary is available; unavailable
        tools degrade to explicit warnings, never fabricated values.
        """
        from enzyme_x.protein_intelligence.structures.features import (
            STRUCTURAL_FEATURES_VERSION,
            compute_structural_features,
            feature_artifact_checksum,
            feature_artifact_payload,
            structural_feature_schema_version,
        )
        from enzyme_x.protein_intelligence.structures.tools import (
            run_dssp as _run_dssp_binary,
        )
        from enzyme_x.protein_intelligence.structures.tools import (
            run_freesasa as _run_freesasa_binary,
        )

        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        if not normalized or not digest:
            raise DataValidationError(f"protein {identifier} has no sequence for mapping")
        row = self.repo.structure_by_external(source, external_id, model_version)
        if row is None:
            raise NotFoundError("ProteinStructure", f"{source}:{external_id}")
        path = self._structure_path(row)
        checksum = row.coordinate_checksum or hashlib.sha256(path.read_bytes()).hexdigest()
        warnings: list[str] = []
        dssp_result: dict[str, Any] | None = None
        freesasa_result: dict[str, Any] | None = None
        if run_dssp:
            try:
                dssp_result = _run_dssp_binary(path, settings=self.settings)
            except Exception as exc:  # noqa: BLE001 - recorded, never fabricated
                warnings.append(f"DSSP requested but unavailable/failed: {exc}")
        if run_freesasa:
            try:
                freesasa_result = _run_freesasa_binary(path, settings=self.settings)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"FreeSASA requested but unavailable/failed: {exc}")
        computed = compute_structural_features(
            structure_path=path,
            classification=row.classification,
            target_sequence=normalized,
            sequence_sha256=digest,
            dssp_result=dssp_result,
            freesasa_result=freesasa_result,
        )
        computed["warnings"] = [*warnings, *computed.get("warnings", [])]
        schema_version = structural_feature_schema_version(
            source=row.source, coordinate_checksum=checksum
        )
        text, _payload = feature_artifact_payload(
            protein_id=protein.id,
            sequence_sha256=digest,
            schema_version=schema_version,
            structure_source=row.source,
            external_id=row.external_id,
            coordinate_checksum=checksum,
            classification=row.classification,
            computed=computed,
        )
        artifact_dir = self.settings.feature_sets_dir / digest
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_dir / f"structural_{row.source}_{checksum[:12]}.json"
        tmp = artifact_path.with_suffix(".tmp.json")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(artifact_path)
        artifact_checksum = feature_artifact_checksum(text)
        relative = str(artifact_path.relative_to(self.settings.data_dir))
        existing = self.repo.feature_set(
            protein.id,
            digest,
            schema_version,
            FeatureCategory.STRUCTURAL_DESCRIPTOR.value,
        )
        metadata = {
            "structure": {
                "id": row.id,
                "source": row.source,
                "external_id": row.external_id,
                "model_version": row.model_version,
                "coordinate_checksum_sha256": checksum,
            },
            "classification": row.classification,
            "confidence_kind": computed["confidence_kind"],
            "tools_used": computed["tools_used"],
            "warnings": computed["warnings"],
        }
        if existing is None:
            feature_row = ProteinFeatureSet(
                protein_id=protein.id,
                sequence_sha256=digest,
                feature_schema_version=schema_version,
                category=FeatureCategory.STRUCTURAL_DESCRIPTOR.value,
                artifact_path=relative,
                artifact_checksum=artifact_checksum,
                descriptor_count=len(computed["descriptors"]),
                extraction_software_version=STRUCTURAL_FEATURES_VERSION,
                metadata_=metadata,
            )
            self.session.add(feature_row)
            self.session.flush()
            self._provenance(
                "protein_feature_set", feature_row.id, "enzyme-x-structural-features", metadata
            )
            self.session.commit()
            feature_set_id = feature_row.id
        else:
            existing.artifact_path = relative
            existing.artifact_checksum = artifact_checksum
            existing.descriptor_count = len(computed["descriptors"])
            existing.metadata_ = metadata
            self.session.commit()
            feature_set_id = existing.id
        return {
            "protein_id": protein.id,
            "structure_id": row.id,
            "source": row.source,
            "external_id": row.external_id,
            "classification": row.classification,
            "feature_schema_version": schema_version,
            "feature_set_id": feature_set_id,
            "descriptor_count": len(computed["descriptors"]),
            "descriptor_values": computed["descriptor_values"],
            "confidence_kind": computed["confidence_kind"],
            "coverage": computed["coverage"],
            "identical_coverage": computed["identical_coverage"],
            "residue_count": len(computed["residues"]),
            "tools_used": computed["tools_used"],
            "warnings": computed["warnings"],
            "artifact_path": relative,
            "artifact_checksum": artifact_checksum,
        }

    def get_multimodal_profile(self, identifier: str) -> dict[str, Any]:
        """Grouped multimodal profile (Phase I): modalities stay separate.

        Embeddings are keyed by model, structural feature sets stay tied
        to their structure/classification, and interaction hypotheses are
        labelled computational. Missing modalities report as absent.
        """
        from enzyme_x.protein_intelligence.consolidation.multimodal import (
            assemble_multimodal_profile,
        )

        protein = self.get_protein(identifier)
        normalized, digest = self._normalized_sequence(protein)
        _ = normalized
        descriptors = [f.model_dump(mode="json") for f in self.get_features(identifier)]
        embeddings_by_model: dict[str, list[dict[str, Any]]] = {}
        for row in self.repo.embeddings_for(protein.id):
            embeddings_by_model.setdefault(row.model_name, []).append(
                {
                    "id": row.id,
                    "model_name": row.model_name,
                    "model_id": row.model_id,
                    "model_revision": row.model_revision,
                    "dimension": row.dimension,
                    "layer_index": row.layer_index,
                    "pooling": row.pooling,
                    "artifact_path": row.artifact_path,
                    "artifact_checksum": row.artifact_checksum,
                    "evidence_class": "computational_prediction",
                }
            )
        structural_features: list[dict[str, Any]] = []
        for row in self.repo.feature_sets_for(protein.id):
            if not row.feature_schema_version.startswith("structural-features-v1"):
                continue
            summary: dict[str, Any] = {}
            if row.artifact_path:
                artifact = self.settings.data_dir / row.artifact_path
                if artifact.exists():
                    try:
                        payload = json.loads(artifact.read_text(encoding="utf-8"))
                        summary = payload.get("summary", {}) or {}
                    except (OSError, json.JSONDecodeError):
                        summary = {"warning": "feature artifact unreadable"}
            structural_features.append(
                {
                    "feature_set_id": row.id,
                    "feature_schema_version": row.feature_schema_version,
                    "category": row.category,
                    "structure": (row.metadata_ or {}).get("structure"),
                    "classification": (row.metadata_ or {}).get("classification"),
                    "confidence_kind": (row.metadata_ or {}).get("confidence_kind"),
                    "descriptor_count": row.descriptor_count,
                    "descriptor_values": summary.get("descriptor_values", {}),
                    "warnings": summary.get("warnings", []),
                    "artifact_path": row.artifact_path,
                    "artifact_checksum": row.artifact_checksum,
                }
            )
        interactions: list[dict[str, Any]] = []
        for row in self.repo.structures_for(protein.id):
            if row.source not in {"boltz2", "chai1"}:
                continue
            meta = row.experimental_metadata or {}
            interactions.append(
                {
                    "structure_id": row.id,
                    "external_id": row.external_id,
                    "source": row.source,
                    "evidence_class": "computational_prediction",
                    "ligand_smiles": meta.get("ligand_smiles"),
                    "partner_accession": meta.get("partner_accession"),
                    "confidence": row.confidence_metadata or {},
                    "affinity": meta.get("affinity"),
                }
            )
        protein_dict = {
            "id": protein.id,
            "name": protein.name,
            "uniprot_accession": protein.uniprot_accession,
            "sequence_length": protein.sequence_length,
            "sequence_sha256": digest,
        }
        return assemble_multimodal_profile(
            protein=protein_dict,
            sequence_descriptors=descriptors,
            embeddings_by_model=embeddings_by_model,
            structural_features=structural_features,
            interaction_hypotheses=interactions,
            experimental_annotations=[],
            sequence_sha256=digest,
        )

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
        feature_sets_rows = list(self.repo.feature_sets_for(protein.id))
        feature_sets = [
            {
                "id": row.id,
                "category": row.category,
                "feature_schema_version": row.feature_schema_version,
                "artifact_path": row.artifact_path,
                "artifact_checksum": row.artifact_checksum,
                "descriptor_count": row.descriptor_count,
            }
            for row in feature_sets_rows
        ]
        structural_feature_sets = [
            {
                "id": row.id,
                "category": row.category,
                "feature_schema_version": row.feature_schema_version,
                "artifact_path": row.artifact_path,
                "artifact_checksum": row.artifact_checksum,
                "descriptor_count": row.descriptor_count,
                "structure": (row.metadata_ or {}).get("structure"),
                "classification": (row.metadata_ or {}).get("classification"),
                "confidence_kind": (row.metadata_ or {}).get("confidence_kind"),
            }
            for row in feature_sets_rows
            if row.feature_schema_version.startswith("structural-features-v1")
        ]
        interaction_hypotheses = []
        for row in self.repo.structures_for(protein.id):
            if row.source not in {"boltz2", "chai1"}:
                continue
            meta = row.experimental_metadata or {}
            interaction_hypotheses.append(
                {
                    "structure_id": row.id,
                    "external_id": row.external_id,
                    "source": row.source,
                    "model_version": row.model_version,
                    "classification": row.classification,
                    "evidence_class": "computational_prediction",
                    "ligand_smiles": meta.get("ligand_smiles"),
                    "partner_accession": meta.get("partner_accession"),
                    "confidence": row.confidence_metadata or {},
                    "affinity": meta.get("affinity"),
                    "note": (
                        "computational interaction hypothesis; not measured binding "
                        "and not PET-degradation evidence"
                    ),
                }
            )
        return build_profile(
            protein=protein_dict,
            validation=validation,
            descriptors=descriptors,
            embeddings=embeddings,
            structures=structures,
            feature_sets=feature_sets,
            structural_features=structural_feature_sets,
            interaction_hypotheses=interaction_hypotheses,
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
