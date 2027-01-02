"""Prepared-ligand validation helpers.

Automatic SMILES parameterization is intentionally not bundled.  In particular,
this module does not download OpenFF force fields, invoke Open Babel, or invoke
AMBER ``pmemd``.  Docking callers must supply validated PDBQT coordinates.
"""

from __future__ import annotations

from pathlib import Path

from enzyme_x.simulation.errors import SimulationValidationError
from enzyme_x.simulation.schemas import SimulationConfig


def prepare_ligand_pdbqt(config: SimulationConfig, work_dir: str | Path) -> Path:
    """Return an existing prepared ligand, or explain the required input.

    ``work_dir`` is retained for API compatibility with earlier callers; no
    files are generated and no external chemistry engine is invoked.
    """

    del work_dir
    if config.ligand_path:
        path = Path(config.ligand_path).expanduser()
        if path.is_file() and path.suffix.lower() == ".pdbqt":
            return path.resolve()
        raise SimulationValidationError("ligand_path must be an existing prepared PDBQT file")
    raise SimulationValidationError(
        "automatic ligand parameterization is not included under the license policy; "
        "provide a validated PDBQT file"
    )


__all__ = ["prepare_ligand_pdbqt"]
