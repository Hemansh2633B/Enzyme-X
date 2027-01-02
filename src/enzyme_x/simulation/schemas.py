"""Versioned input/output contracts for protein simulation.

Only standard-library and Pydantic code lives here.  In particular, importing
this module never imports an engine.  A simulation result has one provenance
value by construction: ``computational_prediction``.  It can never be used to
create an experimental label.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enzyme_x.simulation.errors import SimulationValidationError

PROVENANCE_RECORD_TYPE: Literal["computational_prediction"] = "computational_prediction"
SIMULATION_CONFIG_SCHEMA_VERSION = "enzyme-x.simulation.config/1"
SIMULATION_RESULT_SCHEMA_VERSION = "enzyme-x.simulation.result/1"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid.uuid4())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    """Stable JSON used for hashes (sorted keys, no insignificant whitespace)."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class SimulationConfig(BaseModel):
    """Scientific configuration shared by all simulation backends.

    Paths are runtime locations, not scientific settings.  They are excluded
    from :attr:`config_hash`; structure and ligand content are represented by
    their own SHA-256 hashes in the cache key.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SIMULATION_CONFIG_SCHEMA_VERSION
    engine: str = "openmm"
    # Runtime identifier for persistent service runs.  It is deliberately not
    # part of scientific cache identity; the service replaces it per run.
    run_id: str | None = Field(default=None, max_length=100)
    seed: int = Field(default=42, ge=0)
    deterministic: bool = True
    temperature_k: float = Field(default=310.0, gt=0, le=1000)
    pressure_bar: float = Field(default=1.0, ge=0)
    barostat: str | None = "MonteCarlo"
    ensemble: str = "NPT"
    solvent_model: str = "TIP3P"
    force_field: str = "amber14/protein.ff14SB"
    ligand_parameterization: str = "none"
    simulation_length_ns: float = Field(default=0.0, ge=0)
    steps: int = Field(default=0, ge=0)
    timestep_fs: float = Field(default=2.0, gt=0, le=10)
    minimization_steps: int = Field(default=1000, ge=0)
    structure_path: str | None = None
    structure_source: str = "local"
    structure_id: str | None = None
    structure_hash: str | None = None
    sequence: str | None = None
    chain_ids: list[str] = Field(default_factory=list)
    ligand_smiles: str | None = None
    ligand_identifier: str | None = None
    ligand_path: str | None = None
    ligand_hash: str | None = None
    docking_center: list[float] = Field(default_factory=list)
    docking_size: list[float] = Field(default_factory=list)
    executable: str | None = None
    platform: str | None = None
    device: str = "auto"
    num_samples: int = Field(default=100, ge=1, le=100_000)
    checkpoint: str = "bioemu-v1.0"
    steering_flags: dict[str, Any] = Field(default_factory=dict)
    relaxation: bool = False
    relaxation_steps: int = Field(default=1000, ge=0)
    active_site_residues: list[int] = Field(default_factory=list)
    loop_residues: list[int] = Field(default_factory=list)
    output_dir: str | None = None
    cache_dir: str | None = None
    dry_run: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("engine")
    @classmethod
    def _engine_name(cls, value: str) -> str:
        name = value.strip().lower()
        if not name:
            raise ValueError("engine must not be empty")
        return name

    @field_validator("ensemble")
    @classmethod
    def _ensemble_name(cls, value: str) -> str:
        name = value.strip().upper().replace("-", "")
        if name not in {"NVT", "NPT"}:
            raise ValueError("ensemble must be NVT or NPT")
        return name

    @field_validator("solvent_model")
    @classmethod
    def _solvent_name(cls, value: str) -> str:
        name = value.strip().upper()
        if name in {"NONE", "VACUUM", "NO_SOLVENT"}:
            return "none"
        if not name:
            raise ValueError("solvent_model must not be empty")
        return name

    @field_validator("ligand_parameterization")
    @classmethod
    def _parameterization_name(cls, value: str) -> str:
        name = value.strip().lower().replace("-", "").replace("_", "")
        if name != "none":
            raise ValueError(
                "automatic ligand parameterization is not included under the license policy; "
                "supply a prepared ligand/complex and use ligand_parameterization='none'"
            )
        return "none"

    @model_validator(mode="before")
    @classmethod
    def _temperature_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        values = dict(data)
        if "temperature_k" not in values and "temperature" in values:
            values["temperature_k"] = values.pop("temperature")
        if "temperature_k" not in values and "temperature_c" in values:
            values["temperature_k"] = float(values.pop("temperature_c")) + 273.15
        if "length_ns" in values and "simulation_length_ns" not in values:
            values["simulation_length_ns"] = values.pop("length_ns")
        return values

    @model_validator(mode="after")
    def _ensemble_consistency(self) -> SimulationConfig:
        if self.ensemble == "NVT" and self.barostat is not None:
            # NVT is an explicit request: do not silently add a barostat.
            object.__setattr__(self, "barostat", None)
        if self.ensemble == "NPT" and self.barostat is None:
            object.__setattr__(self, "barostat", "MonteCarlo")
        if bool(self.docking_center) != bool(self.docking_size):
            raise ValueError("docking_center and docking_size must be supplied together")
        if self.docking_center and (
            len(self.docking_center) != 3
            or any(not math.isfinite(value) for value in self.docking_center)
        ):
            raise ValueError("docking_center must contain three finite coordinates")
        if self.docking_size and (
            len(self.docking_size) != 3
            or any(value <= 0 or not math.isfinite(value) for value in self.docking_size)
        ):
            raise ValueError("docking_size must contain three finite positive dimensions")
        return self

    @property
    def cache_payload(self) -> dict[str, Any]:
        """Scientific fields used for deterministic cache identity."""

        excluded = {
            "structure_path",
            "ligand_path",
            "executable",
            "run_id",
            "structure_hash",
            "ligand_hash",
            "output_dir",
            "cache_dir",
            "dry_run",
        }
        return self.model_dump(mode="json", exclude=excluded)

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(canonical_json(self.cache_payload).encode("utf-8")).hexdigest()

    def compute_config_hash(self) -> str:
        """Method form for callers that prefer an explicit computation."""

        return self.config_hash

    @staticmethod
    def _checked_fingerprint(actual: str, supplied: str | None, kind: str) -> str:
        if supplied and supplied.lower() != actual:
            raise SimulationValidationError(
                f"supplied {kind} SHA-256 does not match the input file"
            )
        return actual

    def structure_fingerprint(self) -> str:
        if self.structure_path:
            path = Path(self.structure_path).expanduser()
            if not path.is_file():
                raise SimulationValidationError(f"structure file does not exist: {path}")
            return self._checked_fingerprint(sha256_file(path), self.structure_hash, "structure")
        if self.structure_hash:
            return self.structure_hash
        if self.sequence:
            return sha256_bytes(self.sequence.strip().encode("utf-8"))
        identifier = self.structure_id or "unspecified-structure"
        return sha256_bytes(canonical_json([self.structure_source, identifier]).encode("utf-8"))

    def ligand_fingerprint(self) -> str:
        if self.ligand_path:
            path = Path(self.ligand_path).expanduser()
            if not path.is_file():
                raise SimulationValidationError(f"ligand file does not exist: {path}")
            return self._checked_fingerprint(sha256_file(path), self.ligand_hash, "ligand")
        if self.ligand_hash:
            return self.ligand_hash
        if self.ligand_smiles:
            normalized = "".join(self.ligand_smiles.split())
            if not normalized:
                raise SimulationValidationError("ligand SMILES must not be empty")
            return sha256_bytes(normalized.encode("utf-8"))
        if self.ligand_identifier:
            return sha256_bytes(self.ligand_identifier.strip().encode("utf-8"))
        return ""

    @property
    def cache_key(self) -> str:
        return self.compute_cache_key()

    def compute_cache_key(self) -> str:
        """Return SHA-256 over ``(structure_hash, ligand_hash, config_hash)``."""

        payload = [self.structure_fingerprint(), self.ligand_fingerprint(), self.config_hash]
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def with_resolved_hashes(self) -> SimulationConfig:
        return self.model_copy(
            update={
                "structure_hash": self.structure_fingerprint(),
                "ligand_hash": self.ligand_fingerprint() or None,
            }
        )

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ProvenanceMetadata(BaseModel):
    """Provenance attached to every simulation output."""

    model_config = ConfigDict(extra="forbid")

    record_type: Literal["computational_prediction"] = PROVENANCE_RECORD_TYPE
    evidence_type: Literal["computational"] = "computational"
    experimental_validation: Literal[False] = False
    source: str = "simulation"
    schema_version: str = "enzyme-x.provenance/1"


class SimulationArtifact(BaseModel):
    """A file produced by a backend, with an independently checkable hash."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    path: str
    sha256: str = Field(min_length=64, max_length=64, pattern="^[0-9a-f]{64}$")
    bytes: int = Field(default=0, ge=0)


class SimulationResult(BaseModel):
    """Backend-neutral result with explicit feature availability."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SIMULATION_RESULT_SCHEMA_VERSION
    run_id: str = Field(default_factory=_new_id)
    engine: str
    status: str = "completed"
    record_type: Literal["computational_prediction"] = PROVENANCE_RECORD_TYPE
    provenance: ProvenanceMetadata = Field(default_factory=ProvenanceMetadata)
    config: SimulationConfig | None = None
    cache_key: str | None = None
    cache_hit: bool = False
    dry_run: bool = False
    versions: dict[str, str] = Field(default_factory=dict)
    engine_version: str | None = None
    force_field_version: str | None = None
    checkpoint_version: str | None = None
    artifacts: list[SimulationArtifact] = Field(default_factory=list)
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    artifact_checksums: dict[str, str] = Field(default_factory=dict)
    wall_clock_seconds: float = Field(default=0.0, ge=0)
    runtime_metrics: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, Any] = Field(default_factory=dict)
    # Optional schema-v2 ensemble dispersion, kept separate from scalar
    # mechanistic features so counts/masks cannot silently become labels.
    ensemble: dict[str, Any] = Field(default_factory=dict)
    feature_schema_version: str | None = None
    feature_availability: dict[str, bool] = Field(default_factory=dict)
    feature_masks: dict[str, bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)

    @model_validator(mode="before")
    @classmethod
    def _inherit_persistent_run_id(cls, data: Any) -> Any:
        """Use the service run id when a backend result has a resolved config."""

        if not isinstance(data, dict) or data.get("run_id"):
            return data
        config = data.get("config")
        if isinstance(config, SimulationConfig):
            run_id = config.run_id
        elif isinstance(config, dict):
            run_id = config.get("run_id")
        else:
            run_id = None
        if run_id:
            return {**data, "run_id": str(run_id)}
        return data

    @model_validator(mode="after")
    def _provenance_and_masks_are_consistent(self) -> SimulationResult:
        if self.provenance.record_type != self.record_type:
            raise ValueError("simulation provenance record_type must be computational_prediction")
        if self.provenance.experimental_validation:
            raise ValueError("simulation output cannot be marked experimentally validated")
        if self.ensemble:
            from enzyme_x.simulation.ensemble import validate_ensemble_payload

            validate_ensemble_payload(self.ensemble)
        names = set(self.features) | set(self.feature_availability) | set(self.feature_masks)
        for name in names:
            value = self.features.get(name)
            available = self.feature_availability.get(name)
            missing = self.feature_masks.get(name)
            if available is None or missing is None:
                raise ValueError(f"feature {name!r} requires explicit availability and mask flags")
            if available is True and (value is None or missing is not False):
                raise ValueError(f"available feature {name!r} must have a value and mask=false")
            if available is False and missing is not True:
                raise ValueError(f"unavailable feature {name!r} must have mask=true")
            if available is False and value is not None:
                raise ValueError(f"unavailable feature {name!r} must have value=None")
            if available is True and missing is True:
                raise ValueError(f"feature {name!r} has contradictory availability/mask flags")
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and not math.isfinite(value)
            ):
                raise ValueError(f"feature {name!r} must be finite or explicitly unavailable")
        return self

    def add_artifact(self, kind: str, path: str | Path, *, checksum: str | None = None) -> None:
        artifact_path = Path(path)
        if not artifact_path.is_file():
            raise SimulationValidationError(f"artifact does not exist: {artifact_path}")
        actual = sha256_file(artifact_path)
        if checksum is not None and checksum.lower() != actual:
            raise SimulationValidationError(f"artifact checksum mismatch for {artifact_path}")
        item = SimulationArtifact(
            kind=kind,
            path=str(artifact_path),
            sha256=actual,
            bytes=artifact_path.stat().st_size,
        )
        self.artifacts = [existing for existing in self.artifacts if existing.kind != kind]
        self.artifacts.append(item)
        self.artifact_paths[kind] = str(artifact_path)
        self.artifact_checksums[kind] = actual

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


__all__ = [
    "PROVENANCE_RECORD_TYPE",
    "SIMULATION_CONFIG_SCHEMA_VERSION",
    "SIMULATION_RESULT_SCHEMA_VERSION",
    "ProvenanceMetadata",
    "SimulationArtifact",
    "SimulationConfig",
    "SimulationResult",
    "canonical_json",
    "sha256_file",
]
