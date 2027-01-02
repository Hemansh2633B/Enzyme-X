"""Protocol/ABC contract implemented by simulation backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from enzyme_x.simulation.errors import SimulationDependencyMissing, SimulationValidationError
from enzyme_x.simulation.schemas import SimulationConfig, SimulationResult


class SimulationBackend(ABC):
    """A lazy, deterministic adapter for one simulation engine."""

    name: str
    extra: str

    @abstractmethod
    def available(self) -> bool:
        """Whether the backend can run (without importing heavy dependencies)."""

    @abstractmethod
    def validate(self, config: SimulationConfig) -> None:
        """Validate a request, raising an actionable simulation error."""

    @abstractmethod
    def run(self, config: SimulationConfig) -> SimulationResult:
        """Execute or explicitly dry-run a request."""

    def dry_run(self, config: SimulationConfig) -> SimulationResult:
        """Validate and describe a run without loading the engine."""

        requested = config.model_copy(update={"dry_run": True})
        self.validate(requested)
        return SimulationResult(
            engine=self.name,
            status="dry_run",
            dry_run=True,
            config=requested,
            cache_key=requested.cache_key,
            warnings=["dry run: no simulation engine was executed"],
            runtime_metrics={"planned": True},
        )

    def require_dependency(self, package: str, *, executable: bool = False) -> None:
        if self.available():
            return
        kind = "executable" if executable else "Python package"
        raise SimulationDependencyMissing(
            f"{self.name} requires {package} ({kind}); install `{self.extra}` or provision it"
        )

    def require_input(self, config: SimulationConfig) -> None:
        if config.structure_path is None and config.sequence is None:
            raise SimulationValidationError(
                f"{self.name} requires a structure_path or an amino-acid sequence"
            )


class BackendRegistry:
    """Small registry allowing applications/tests to inject CPU-safe adapters."""

    def __init__(self) -> None:
        self._backends: dict[str, SimulationBackend] = {}

    def register(self, backend: SimulationBackend) -> None:
        self._backends[backend.name.lower()] = backend

    def get(self, name: str) -> SimulationBackend:
        key = name.lower()
        if key not in self._backends:
            # Imports are intentionally inside the lookup: a lightweight install
            # does not import OpenMM/BioEmu just to inspect the registry.
            self._load_builtin(key)
        try:
            return self._backends[key]
        except KeyError as exc:
            raise SimulationValidationError(
                f"unknown simulation backend {name!r}; known backends: {', '.join(self.names())}"
            ) from exc

    def _load_builtin(self, name: str) -> None:
        if name == "openmm":
            from enzyme_x.simulation.backends.openmm import OpenMMBackend

            self.register(OpenMMBackend())
        elif name == "bioemu":
            from enzyme_x.simulation.backends.bioemu import BioEmuBackend

            self.register(BioEmuBackend())
        elif name == "vina":
            from enzyme_x.simulation.backends.docking import DockingBackend

            self.register(DockingBackend(name))
        elif name == "gromacs":
            from enzyme_x.simulation.backends.gromacs import GromacsBackend

            self.register(GromacsBackend())
        elif name == "mock":
            from enzyme_x.simulation.backends.mock import MockBackend

            self.register(MockBackend())

    def names(self) -> list[str]:
        for name in ("openmm", "bioemu", "vina", "gromacs"):
            if name not in self._backends:
                try:
                    self._load_builtin(name)
                except Exception:  # noqa: BLE001 - registry inspection stays total
                    continue
        if "mock" not in self._backends:
            self._load_builtin("mock")
        return sorted(self._backends)

    def items(self) -> list[tuple[str, SimulationBackend]]:
        return [(name, self.get(name)) for name in self.names()]


_DEFAULT_REGISTRY = BackendRegistry()


def register_backend(backend: SimulationBackend) -> None:
    _DEFAULT_REGISTRY.register(backend)


def get_backend(name: str) -> SimulationBackend:
    return _DEFAULT_REGISTRY.get(name)


def list_backends() -> list[dict[str, Any]]:
    items = []
    for name, backend in _DEFAULT_REGISTRY.items():
        try:
            available = backend.available()
            reason = None
        except Exception as exc:  # noqa: BLE001 - availability is a diagnostic
            available = False
            reason = f"{type(exc).__name__}: {exc}"
        items.append(
            {
                "name": name,
                "extra": backend.extra,
                "available": available,
                "reason": reason,
            }
        )
    return items


__all__ = [
    "BackendRegistry",
    "SimulationBackend",
    "get_backend",
    "list_backends",
    "register_backend",
]
