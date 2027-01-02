"""Canonical simulation run service shared by CLI, REST and MCP.

The service owns persistence and integrity checks; engine adapters own only
scientific execution.  Failed backend requests become explicit failed run
records, while direct adapter calls still raise actionable exceptions.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.models import Protein
from enzyme_x.database.protein_models import ProteinStructure
from enzyme_x.database.simulation_models import SimulationRun
from enzyme_x.protein_intelligence.sequence.validation import sequence_sha256
from enzyme_x.simulation.backends import BackendRegistry, get_backend, list_backends
from enzyme_x.simulation.errors import ArtifactChecksumError, SimulationValidationError
from enzyme_x.simulation.features import write_phase2_features
from enzyme_x.simulation.hardware import (
    detect_simulation_hardware,
    executable_availability,
    inspect_openmm_platforms,
)
from enzyme_x.simulation.schemas import (
    PROVENANCE_RECORD_TYPE,
    SimulationConfig,
    SimulationResult,
    sha256_bytes,
    sha256_file,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _sequence_hash(sequence: str | None) -> str | None:
    # Use the same analysis-normalized digest as ProteinFeatureSet and dataset
    # joins; raw whitespace/case must not create a different exact-digest row.
    return sequence_sha256(sequence)


def run_to_dict(row: SimulationRun) -> dict[str, Any]:
    """JSON-safe representation shared by API and MCP responses."""

    return {
        "id": row.id,
        "protein_id": row.protein_id,
        "structure_id": row.structure_id,
        "engine": row.engine,
        "status": row.status,
        "config": row.config or {},
        "config_hash": row.config_hash,
        "structure_hash": row.structure_hash,
        "ligand_hash": row.ligand_hash,
        "cache_key": row.cache_key,
        "versions": row.versions or {},
        "artifacts": row.artifacts or [],
        "artifact_checksums": row.artifact_checksums or {},
        "features": row.features or {},
        "ensemble": row.ensemble or {},
        "feature_availability": row.feature_availability or {},
        "feature_masks": row.feature_masks or {},
        "feature_schema_version": row.feature_schema_version,
        "runtime_metrics": row.runtime_metrics or {},
        "wall_clock_seconds": row.wall_clock_seconds,
        "record_type": row.record_type,
        "provenance": row.provenance or {},
        "error": row.error,
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


class SimulationService:
    def __init__(
        self,
        db: Session | None = None,
        settings: Settings | None = None,
        *,
        registry: BackendRegistry | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.registry = registry or BackendRegistry()

    def _require_db(self) -> Session:
        if self.db is None:
            raise SimulationValidationError("a database session is required for persistent runs")
        return self.db

    def _protein(self, identifier: str | None) -> Protein | None:
        if not identifier:
            return None
        db = self._require_db()
        row = db.get(Protein, identifier)
        if row is not None:
            return row
        row = db.scalar(
            select(Protein).where(
                (Protein.uniprot_accession == identifier) | (Protein.source_id == identifier)
            )
        )
        if row is None:
            raise NotFoundError("Protein", identifier)
        return row

    def _structure(self, identifier: str | None) -> ProteinStructure | None:
        if not identifier:
            return None
        db = self._require_db()
        row = db.get(ProteinStructure, identifier)
        if row is None:
            row = db.scalar(
                select(ProteinStructure).where(ProteinStructure.external_id == identifier)
            )
        if row is None:
            raise NotFoundError("ProteinStructure", identifier)
        return row

    def _resolve_config(
        self,
        config: SimulationConfig,
        *,
        protein_identifier: str | None = None,
        structure_id: str | None = None,
    ) -> tuple[SimulationConfig, Protein | None, ProteinStructure | None]:
        protein = self._protein(protein_identifier or config.metadata.get("protein_id"))
        structure = self._structure(structure_id or config.structure_id)
        values = config.model_dump()
        if protein is not None:
            values.setdefault("metadata", {})["protein_id"] = protein.id
            if not values.get("sequence") and protein.sequence:
                values["sequence"] = protein.sequence
        if structure is not None:
            values["structure_id"] = structure.id
            if not values.get("structure_path") and structure.coordinate_path:
                path = Path(structure.coordinate_path)
                if not path.is_absolute():
                    path = self.settings.structures_dir / path
                values["structure_path"] = str(path)
        resolved = SimulationConfig.model_validate(values)
        resolved = resolved.with_resolved_hashes()
        if not resolved.output_dir:
            resolved.output_dir = str(
                self.settings.derived_dir / "simulation" / "runs" / resolved.cache_key
            )
        if not resolved.cache_dir:
            resolved.cache_dir = str(self.settings.derived_dir / "simulation" / "cache")
        return resolved, protein, structure

    def _backend(self, config: SimulationConfig) -> Any:
        if self.registry is not None and config.engine.lower() in self.registry.names():
            return self.registry.get(config.engine)
        return get_backend(config.engine)

    def validate(
        self,
        config: SimulationConfig,
        *,
        protein_identifier: str | None = None,
        structure_id: str | None = None,
        check_dependencies: bool = True,
    ) -> SimulationConfig:
        """Resolve and validate inputs without creating a run or executing an engine.

        With ``check_dependencies=False`` the backend receives a dry-run copy,
        so planning can validate paths and scientific inputs on a host without
        the optional engine installed.
        """

        resolved, _protein, _structure = self._resolve_config(
            config, protein_identifier=protein_identifier, structure_id=structure_id
        )
        validation_config = (
            resolved if check_dependencies else resolved.model_copy(update={"dry_run": True})
        )
        self._backend(validation_config).validate(validation_config)
        return resolved

    def submit(
        self,
        config: SimulationConfig,
        *,
        protein_identifier: str | None = None,
        structure_id: str | None = None,
        check_dependencies: bool = True,
    ) -> SimulationRun:
        """Create a pending row; call :meth:`execute` to run it.

        ``check_dependencies=False`` is for a queue that may execute on another
        host.  Input and scientific validation still happen now, using a dry-run
        validation copy; the persisted configuration remains executable.
        """

        resolved, protein, structure = self._resolve_config(
            config, protein_identifier=protein_identifier, structure_id=structure_id
        )
        validation_config = (
            resolved if check_dependencies else resolved.model_copy(update={"dry_run": True})
        )
        self._backend(validation_config).validate(validation_config)
        run_id = str(uuid.uuid4())
        resolved = resolved.model_copy(update={"run_id": run_id})
        db = self._require_db()
        row = SimulationRun(
            id=run_id,
            protein_id=protein.id if protein else None,
            structure_id=structure.id if structure else None,
            engine=resolved.engine,
            status="pending",
            config=resolved.as_dict(),
            config_hash=resolved.config_hash,
            structure_hash=resolved.structure_hash,
            ligand_hash=resolved.ligand_hash,
            cache_key=resolved.cache_key,
            versions={},
            artifacts=[],
            artifact_checksums={},
            features={},
            ensemble={},
            feature_availability={},
            feature_masks={},
            runtime_metrics={},
            record_type=PROVENANCE_RECORD_TYPE,
            provenance={
                "record_type": PROVENANCE_RECORD_TYPE,
                "evidence_type": "computational",
                "experimental_validation": False,
                "source": "simulation",
            },
        )
        db.add(row)
        db.commit()
        return row

    def execute(self, run_id: str, *, raise_on_error: bool = False) -> SimulationRun:
        db = self._require_db()
        row = db.get(SimulationRun, run_id)
        if row is None:
            raise NotFoundError("SimulationRun", run_id)
        if row.status in {"running", "completed", "dry_run"}:
            return row
        config = SimulationConfig.model_validate(row.config or {})
        row.status = "running"
        row.started_at = _utcnow()
        row.error = None
        db.commit()
        try:
            result = self._backend(config).run(config)
            self._apply_result(row, result)
        except Exception as exc:  # noqa: BLE001 - failed runs are pollable records
            row.status = "failed"
            row.error = f"{type(exc).__name__}: {exc}"[:4000]
            row.finished_at = _utcnow()
            row.record_type = PROVENANCE_RECORD_TYPE
            db.commit()
            if raise_on_error:
                raise
        return row

    def _apply_result(self, row: SimulationRun, result: SimulationResult) -> None:
        if result.record_type != PROVENANCE_RECORD_TYPE:
            raise SimulationValidationError(
                "refusing to persist non-computational simulation output"
            )
        # A backend may return a cached result created under another run.  The
        # database row is the canonical identity for this execution.
        result.run_id = row.id
        if result.config is not None:
            result.config = result.config.model_copy(update={"run_id": row.id})
        self.verify_result_artifacts(result)
        row.status = result.status
        row.versions = result.versions
        row.artifacts = [artifact.model_dump(mode="json") for artifact in result.artifacts]
        row.artifact_checksums = result.artifact_checksums
        row.features = result.features
        row.ensemble = result.ensemble
        row.feature_availability = result.feature_availability
        row.feature_masks = result.feature_masks
        row.feature_schema_version = result.feature_schema_version
        row.runtime_metrics = result.runtime_metrics
        row.wall_clock_seconds = result.wall_clock_seconds
        row.record_type = PROVENANCE_RECORD_TYPE
        row.provenance = result.provenance.model_dump(mode="json")
        row.error = result.error
        row.finished_at = _utcnow()
        if row.protein_id and result.features and result.status != "dry_run":
            protein = self._require_db().get(Protein, row.protein_id)
            sequence_hash = _sequence_hash(protein.sequence if protein else None)
            if sequence_hash:
                extraction = {
                    "record_type": result.record_type,
                    "provenance": result.provenance.model_dump(mode="json"),
                    "features": result.features,
                    "ensemble": result.ensemble,
                    "availability": result.feature_availability,
                    "masks": result.feature_masks,
                    "metadata": {
                        "engine": result.engine,
                        "config_hash": row.config_hash,
                        "run_id": row.id,
                    },
                    "warnings": result.warnings,
                }
                write_phase2_features(
                    self._require_db(),
                    protein_id=row.protein_id,
                    sequence_sha256=sequence_hash,
                    extraction=extraction,
                    artifact_path=result.artifact_paths.get("features"),
                    artifact_checksum=result.artifact_checksums.get("features"),
                    engine=result.engine,
                    config_hash=row.config_hash,
                    run_id=row.id,
                    commit=False,
                )
        self._require_db().commit()

    @staticmethod
    def verify_result_artifacts(result: SimulationResult) -> None:
        for artifact in result.artifacts:
            path = Path(artifact.path)
            if not path.is_file():
                raise ArtifactChecksumError(f"simulation artifact is missing: {path}")
            if sha256_file(path) != artifact.sha256:
                raise ArtifactChecksumError(f"simulation artifact checksum mismatch: {path}")

    def verify_run_artifacts(self, row: SimulationRun) -> None:
        for artifact in row.artifacts or []:
            if not isinstance(artifact, dict):
                continue
            path = Path(str(artifact.get("path", "")))
            expected = str(artifact.get("sha256", ""))
            if not path.is_absolute() and not path.exists():
                path = self.settings.data_dir / path
            if not path.is_file():
                raise ArtifactChecksumError(f"simulation artifact is missing: {path}")
            if expected and sha256_file(path) != expected:
                raise ArtifactChecksumError(f"simulation artifact checksum mismatch: {path}")

    def run(
        self,
        config: SimulationConfig,
        *,
        protein_identifier: str | None = None,
        structure_id: str | None = None,
        persist: bool = True,
        raise_on_error: bool = False,
    ) -> SimulationRun | SimulationResult:
        if not persist or self.db is None:
            resolved, _protein, _structure = self._resolve_config(
                config, protein_identifier=protein_identifier, structure_id=structure_id
            )
            return self._backend(resolved).run(resolved)
        row = self.submit(config, protein_identifier=protein_identifier, structure_id=structure_id)
        return self.execute(row.id, raise_on_error=raise_on_error)

    def get(self, run_id: str) -> SimulationRun:
        row = self._require_db().get(SimulationRun, run_id)
        if row is None:
            raise NotFoundError("SimulationRun", run_id)
        return row

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        engine: str | None = None,
        status: str | None = None,
    ) -> list[SimulationRun]:
        query = (
            select(SimulationRun)
            .order_by(SimulationRun.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        if engine:
            query = query.where(SimulationRun.engine == engine)
        if status:
            query = query.where(SimulationRun.status == status)
        return list(self._require_db().scalars(query))

    def ensemble_fixture(
        self,
        observations: dict[str, Any],
        *,
        output_dir: str | Path,
        protein_identifier: str | None = None,
        run_id: str | None = None,
        engine: str = "fixture",
    ) -> dict[str, Any]:
        """Summarize and optionally persist an explicit ensemble fixture.

        This is an offline plumbing path, not an engine invocation.  The input
        must be a mapping of feature names to observation iterables.  A
        checksummed artifact is always written; persistence additionally
        requires an existing protein or simulation run.
        """

        import json

        from enzyme_x.simulation.ensemble import ensemble_schema_v2, validate_ensemble_payload
        from enzyme_x.simulation.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

        payload = ensemble_schema_v2(observations)
        validate_ensemble_payload(payload)
        destination = Path(output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        persistence: dict[str, Any] | None = None
        run_row: SimulationRun | None = None
        extraction: dict[str, Any] | None = None
        if protein_identifier or run_id:
            db = self._require_db()
            run_row = db.get(SimulationRun, run_id) if run_id else None
            if run_id and run_row is None:
                raise NotFoundError("SimulationRun", run_id)
            if run_row is not None and not protein_identifier:
                protein_identifier = run_row.protein_id
            if not protein_identifier:
                raise SimulationValidationError(
                    "ensemble persistence requires --protein or a protein-linked run"
                )
            protein = self._protein(protein_identifier)
            if protein is None or not protein.sequence:
                raise SimulationValidationError("protein has no sequence for ensemble storage")
            if run_row is not None and run_row.protein_id != protein.id:
                raise SimulationValidationError("run and protein identifiers do not match")
            digest = _sequence_hash(protein.sequence)
            if digest is None:  # defensive: a non-empty sequence was checked above
                raise SimulationValidationError(
                    "protein has no sequence digest for ensemble storage"
                )
            # A fixture may be attached to a queued or already executed run.
            # Preserve real scalar features when present; only the ensemble
            # payload is replaced by this explicitly supplied observation set.
            if run_row is not None and run_row.features:
                scalar_features = dict(run_row.features)
                scalar_availability = dict(run_row.feature_availability or {})
                scalar_masks = dict(run_row.feature_masks or {})
            else:
                scalar_features = dict.fromkeys(FEATURE_NAMES)
                scalar_availability = dict.fromkeys(FEATURE_NAMES, False)
                scalar_masks = dict.fromkeys(FEATURE_NAMES, True)
            fixture_provenance: dict[str, Any] = {
                "record_type": PROVENANCE_RECORD_TYPE,
                "experimental_validation": False,
                "source": "explicit_ensemble_fixture",
                "engine": engine,
                "sequence_sha256": digest,
            }
            if run_row is not None:
                fixture_provenance["run_id"] = run_row.id
            payload["provenance"].update(fixture_provenance)
            extraction = {
                "record_type": PROVENANCE_RECORD_TYPE,
                "features": scalar_features,
                "availability": scalar_availability,
                "masks": scalar_masks,
                "ensemble": payload,
                "metadata": {"engine": engine, "source": "explicit_ensemble_fixture"},
                "warnings": [],
                "provenance": fixture_provenance,
            }
        # Write only after provenance is final.  The artifact contains an
        # explicit envelope; the nested ensemble payload remains schema-v2.
        document = {
            "record_type": PROVENANCE_RECORD_TYPE,
            "ensemble": payload,
            "provenance": payload["provenance"],
        }
        if extraction is not None:
            document["simulation_features"] = {
                "features": extraction["features"],
                "availability": extraction["availability"],
                "masks": extraction["masks"],
                "metadata": extraction["metadata"],
                "provenance": extraction["provenance"],
            }
        text = json.dumps(document, indent=2, sort_keys=True) + "\n"
        checksum = sha256_bytes(text.encode("utf-8"))
        artifact = destination / f"ensemble_{checksum[:20]}.json"
        artifact.write_text(text, encoding="utf-8")
        if extraction is not None:
            # The extraction branch resolves both values above.
            assert protein is not None and digest is not None
            feature_row = write_phase2_features(
                db,
                protein_id=protein.id,
                sequence_sha256=digest,
                extraction=extraction,
                artifact_path=str(artifact),
                artifact_checksum=checksum,
                engine=engine,
                config_hash=run_row.config_hash if run_row is not None else None,
                run_id=run_id,
            )
            persistence = {
                "feature_set_id": feature_row.id,
                "run_id": run_row.id if run_row is not None else None,
                "artifact_path": str(artifact),
                "artifact_checksum": checksum,
            }
            if run_row is not None:
                # This is an explicitly named fixture execution, not a claim
                # that a scientific engine ran.  Keep the run pollable and
                # expose the same payload through run_to_dict/API responses.
                run_row.ensemble = payload
                run_row.features = extraction["features"]
                run_row.feature_availability = extraction["availability"]
                run_row.feature_masks = extraction["masks"]
                run_row.feature_schema_version = FEATURE_SCHEMA_VERSION
                run_row.artifacts = [
                    item
                    for item in (run_row.artifacts or [])
                    if not isinstance(item, dict) or item.get("kind") != "ensemble"
                ] + [
                    {
                        "kind": "ensemble",
                        "path": str(artifact),
                        "sha256": checksum,
                        "bytes": artifact.stat().st_size,
                    }
                ]
                run_row.artifact_checksums = {
                    **(run_row.artifact_checksums or {}),
                    "ensemble": checksum,
                }
                run_row.runtime_metrics = {
                    **(run_row.runtime_metrics or {}),
                    "ensemble_fixture": True,
                }
                run_row.provenance = {
                    **(run_row.provenance or {}),
                    **fixture_provenance,
                    "evidence_type": "computational",
                    "ensemble_schema_version": payload["schema_version"],
                }
                run_row.status = "completed"
                run_row.error = None
                run_row.finished_at = _utcnow()
                db.commit()
        payload["artifact"] = {"path": str(artifact), "sha256": checksum}
        if persistence is not None:
            payload["persistence"] = persistence
        return payload

    def features(self, run_id: str) -> dict[str, Any]:
        row = self.get(run_id)
        self.verify_run_artifacts(row)
        return {
            "run_id": row.id,
            "schema_version": row.feature_schema_version,
            "record_type": PROVENANCE_RECORD_TYPE,
            "features": row.features or {},
            "ensemble": row.ensemble or {},
            "availability": row.feature_availability or {},
            "masks": row.feature_masks or {},
            "artifact_checksums": row.artifact_checksums or {},
            "provenance": row.provenance or {},
        }


def simulation_catalog() -> dict[str, Any]:
    """Backend/hardware diagnostic payload used by API, CLI and MCP."""

    return {
        "record_type": PROVENANCE_RECORD_TYPE,
        "backends": list_backends(),
        "hardware": detect_simulation_hardware(),
        "openmm_platforms": inspect_openmm_platforms(),
        "executables": executable_availability(),
    }


__all__ = ["SimulationService", "run_to_dict", "simulation_catalog"]
