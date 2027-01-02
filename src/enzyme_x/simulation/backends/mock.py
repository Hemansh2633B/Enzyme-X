"""CPU-only backend used for deterministic tests and dry-run integration tests."""

from __future__ import annotations

from enzyme_x.simulation.backends.base import SimulationBackend
from enzyme_x.simulation.schemas import SimulationConfig, SimulationResult


class MockBackend(SimulationBackend):
    name = "mock"
    extra = "none (test adapter)"

    def available(self) -> bool:
        return True

    def validate(self, config: SimulationConfig) -> None:
        self.require_input(config)

    def run(self, config: SimulationConfig) -> SimulationResult:
        self.validate(config)
        if config.dry_run:
            return self.dry_run(config)
        result = SimulationResult(
            engine=self.name,
            status="completed",
            config=config,
            cache_key=config.cache_key,
            versions={"mock": "1.0"},
            features={"mock_completed": True},
            feature_availability={"mock_completed": True},
            feature_masks={"mock_completed": False},
            runtime_metrics={"mock": True},
        )
        return result


__all__ = ["MockBackend"]
