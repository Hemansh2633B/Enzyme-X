"""Validated REST schemas for simulation runs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from enzyme_x.simulation.schemas import SimulationConfig


class SimulationRunRequest(BaseModel):
    """Accept either ``{"config": {...}}`` or flattened config fields."""

    model_config = ConfigDict(extra="ignore")

    config: SimulationConfig | None = None
    protein_id: str | None = None
    structure_id: str | None = None
    wait: bool = False

    @model_validator(mode="before")
    @classmethod
    def _flatten_config(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "config" in data:
            return data
        reserved = {"protein_id", "structure_id", "wait"}
        config = {key: value for key, value in data.items() if key not in reserved}
        if config:
            return {**data, "config": config}
        return data

    @model_validator(mode="after")
    def _config_present(self) -> SimulationRunRequest:
        if self.config is None:
            raise ValueError("config is required")
        return self


class SimulationRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    protein_id: str | None = None
    structure_id: str | None = None
    engine: str
    status: str
    config: dict[str, Any] = Field(default_factory=dict)
    config_hash: str
    structure_hash: str | None = None
    ligand_hash: str | None = None
    cache_key: str
    versions: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    artifact_checksums: dict[str, str] = Field(default_factory=dict)
    features: dict[str, Any] = Field(default_factory=dict)
    ensemble: dict[str, Any] = Field(default_factory=dict)
    feature_availability: dict[str, bool] = Field(default_factory=dict)
    feature_masks: dict[str, bool] = Field(default_factory=dict)
    feature_schema_version: str | None = None
    runtime_metrics: dict[str, Any] = Field(default_factory=dict)
    wall_clock_seconds: float | None = None
    record_type: str
    provenance: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class SimulationFeatureOut(BaseModel):
    run_id: str
    schema_version: str | None = None
    record_type: str = "computational_prediction"
    features: dict[str, Any] = Field(default_factory=dict)
    ensemble: dict[str, Any] = Field(default_factory=dict)
    availability: dict[str, bool] = Field(default_factory=dict)
    masks: dict[str, bool] = Field(default_factory=dict)
    artifact_checksums: dict[str, str] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)


__all__ = ["SimulationFeatureOut", "SimulationRunOut", "SimulationRunRequest"]
