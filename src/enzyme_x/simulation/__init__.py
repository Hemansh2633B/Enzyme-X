"""Default protein simulation and biophysics layer.

Importing :mod:`enzyme_x.simulation` is lightweight.  Engine imports happen only
when a backend is selected or executed.
"""

from enzyme_x.simulation.schemas import (
    PROVENANCE_RECORD_TYPE,
    SimulationConfig,
    SimulationResult,
)

__all__ = ["PROVENANCE_RECORD_TYPE", "SimulationConfig", "SimulationResult"]
