"""Lazy backend registry for simulation engines."""

from __future__ import annotations

from enzyme_x.simulation.backends.base import (
    BackendRegistry,
    SimulationBackend,
    get_backend,
    list_backends,
    register_backend,
)

__all__ = [
    "BackendRegistry",
    "SimulationBackend",
    "get_backend",
    "list_backends",
    "register_backend",
]
