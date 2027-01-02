"""GROMACS export backend (the HPC executable is never required for export)."""

from __future__ import annotations

from pathlib import Path

from enzyme_x.simulation.backends.base import SimulationBackend
from enzyme_x.simulation.errors import SimulationValidationError
from enzyme_x.simulation.gromacs import export_gromacs_bundle, gromacs_available
from enzyme_x.simulation.schemas import SimulationConfig, SimulationResult


class GromacsBackend(SimulationBackend):
    name = "gromacs"
    extra = "optional external GROMACS (LGPL-2.1)"

    def available(self) -> bool:
        # Export remains available without the executable; this flag describes
        # whether a local production run can be launched directly.
        return gromacs_available()

    def validate(self, config: SimulationConfig) -> None:
        if config.engine.lower() != self.name:
            raise SimulationValidationError("config engine must be gromacs")
        if not config.structure_path:
            raise SimulationValidationError("GROMACS export requires structure_path")
        path = Path(config.structure_path).expanduser()
        if not path.is_file():
            raise SimulationValidationError(f"structure file does not exist: {path}")
        if path.suffix.lower() not in {".pdb", ".ent"}:
            raise SimulationValidationError(
                "automatic GROMACS export accepts PDB input; GRO requires a site-specific topology"
            )

    def run(self, config: SimulationConfig) -> SimulationResult:
        self.validate(config)
        if config.dry_run:
            return self.dry_run(config)
        exported = export_gromacs_bundle(
            config,
            output_dir=config.output_dir,
            nodes=int(config.metadata.get("nodes", 1)),
            ranks_per_node=int(config.metadata.get("ranks_per_node", 1)),
            threads_per_rank=int(config.metadata.get("threads_per_rank", 1)),
        )
        result = SimulationResult(
            engine=self.name,
            status="completed",
            config=config,
            cache_key=config.cache_key,
            versions={"gromacs": "external-export"},
            warnings=[
                "GROMACS bundle exported; the exporter did not execute GROMACS",
                "complex systems require validated topology and ligand parameters",
            ],
            runtime_metrics={"execution": "export_only", **exported["checksums"]},
        )
        for kind, path in exported["artifacts"].items():
            result.add_artifact(kind, path)
        return result


__all__ = ["GromacsBackend"]
