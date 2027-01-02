"""Optional GROMACS HPC export target (no Python-wheel dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from enzyme_x.simulation.gromacs import GROMACS_LICENSE, export_gromacs_bundle, gromacs_available
from enzyme_x.simulation.schemas import SimulationConfig


def export_gromacs_job(
    config: SimulationConfig, output_dir: str | Path, **kwargs: Any
) -> dict[str, Any]:
    """Public HPC-facing wrapper around the deterministic bundle exporter."""

    return export_gromacs_bundle(config, output_dir=output_dir, **kwargs)


__all__ = ["GROMACS_LICENSE", "export_gromacs_bundle", "export_gromacs_job", "gromacs_available"]
