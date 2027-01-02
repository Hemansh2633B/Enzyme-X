"""Errors raised by the simulation adapters.

The simulation package is importable without loading engine libraries.  These
exceptions are deliberately part of the core package: callers can distinguish
a missing dependency from an invalid scientific request without importing
OpenMM, BioEmu or a docking executable.
"""

from __future__ import annotations

from enzyme_x.core.exceptions import DataValidationError, EnzymeXError


class SimulationError(EnzymeXError):
    """Base class for simulation failures."""

    code = "simulation_error"


class SimulationDependencyMissing(SimulationError):
    """A Python package or executable needed by a backend is absent."""

    code = "simulation_dependency_missing"
    exit_code = 3
    hint = "Install the default simulation dependencies or provision the external executable."


class SimulationValidationError(DataValidationError):
    """A simulation request is scientifically or structurally invalid."""

    code = "simulation_validation_error"


class ArtifactChecksumError(SimulationError):
    """An artifact does not match the checksum recorded for a run."""

    code = "artifact_checksum_mismatch"


__all__ = [
    "ArtifactChecksumError",
    "SimulationDependencyMissing",
    "SimulationError",
    "SimulationValidationError",
]
