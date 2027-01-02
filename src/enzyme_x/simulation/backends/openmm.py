"""Optional OpenMM structure preparation and NVT/NPT equilibration.

OpenMM is imported only during a real run.  The adapter prepares protein
coordinates, solvates them, minimizes, and runs the requested ensemble.  It
accepts prepared protein structures only: automatic small-molecule
parameterization is deliberately not bundled under the project's license
policy.  Every output is labelled ``computational_prediction`` and hashed.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

from enzyme_x.config import get_settings
from enzyme_x.simulation.backends.base import SimulationBackend
from enzyme_x.simulation.errors import (
    ArtifactChecksumError,
    SimulationDependencyMissing,
    SimulationValidationError,
)
from enzyme_x.simulation.hardware import detect_platform
from enzyme_x.simulation.schemas import SimulationConfig, SimulationResult, sha256_file


class OpenMMBackend(SimulationBackend):
    name = "openmm"
    extra = "sim-openmm"

    def available(self) -> bool:
        try:
            return importlib.util.find_spec("openmm") is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    @staticmethod
    def _modules() -> tuple[Any, Any, Any]:
        try:
            openmm = importlib.import_module("openmm")
            app = importlib.import_module("openmm.app")
            unit = importlib.import_module("openmm.unit")
        except ImportError as exc:
            raise SimulationDependencyMissing(
                "OpenMM is not installed; install enzyme_x[sim-openmm]"
            ) from exc
        return openmm, app, unit

    def validate(self, config: SimulationConfig) -> None:
        if config.engine.lower() != self.name:
            raise SimulationValidationError("config engine must be openmm")
        if not config.structure_path:
            raise SimulationValidationError("OpenMM requires a PDB or mmCIF structure_path")
        path = Path(config.structure_path).expanduser()
        if not path.is_file():
            raise SimulationValidationError(f"structure file does not exist: {path}")
        if path.suffix.lower() not in {".pdb", ".ent", ".cif", ".mmcif", ".pdbx"}:
            raise SimulationValidationError("OpenMM input must be PDB, PDBx/mmCIF, or CIF")
        if config.ligand_smiles or config.ligand_path or config.ligand_identifier:
            raise SimulationValidationError(
                "this OpenMM adapter accepts prepared protein structures only; "
                "use a validated prepared complex or the Vina docking adapter"
            )
        if config.ensemble == "NPT" and config.barostat != "MonteCarlo":
            raise SimulationValidationError(
                "this OpenMM adapter supports the MonteCarlo barostat; "
                "choose another engine for a different barostat"
            )
        protein_xml = self._protein_xml(config.force_field)
        self._solvent_xml(config, protein_xml)
        if not config.dry_run and config.steps == 0 and config.simulation_length_ns == 0:
            raise SimulationValidationError("set steps or simulation_length_ns for an MD run")
        if not config.dry_run and not self.available():
            raise SimulationDependencyMissing(
                "OpenMM is not installed; install enzyme_x[sim-openmm] or use --dry-run"
            )

    @staticmethod
    def _protein_xml(force_field: str) -> str:
        normalized = force_field.strip().lower().replace("_", "").replace("-", "")
        if normalized in {"amber", "amber14", "amber14/protein.ff14sb", "ff14sb"}:
            return "amber14/protein.ff14SB.xml"
        if normalized in {"amber99sb", "amber99sb-ildn", "amber99sbildn"}:
            return "amber99sb-ildn.xml"
        if normalized in {"charmm", "charmm36", "charmm36m"}:
            return "charmm36.xml"
        candidate = Path(force_field).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        raise SimulationValidationError(
            f"unsupported protein force field {force_field!r}; use AMBER, CHARMM, or an XML path"
        )

    @staticmethod
    def _solvent_xml(config: SimulationConfig, protein_xml: str) -> list[str]:
        if config.solvent_model != "none" and not protein_xml.startswith("amber14/"):
            raise SimulationValidationError(
                "automatic solvation in this adapter requires AMBER14 XML templates; "
                "use solvent_model='none' with a prepared CHARMM/custom system"
            )
        if config.solvent_model == "none":
            return [protein_xml]
        water = {
            "TIP3P": "amber14/tip3p.xml",
            "TIP4PEW": "amber14/tip4pew.xml",
            "SPCE": "amber14/spce.xml",
        }.get(config.solvent_model.upper())
        if water is None:
            raise SimulationValidationError(
                f"unsupported AMBER solvent model {config.solvent_model!r}; "
                "use TIP3P, TIP4PEW, SPCE, or none"
            )
        # The ion templates are needed for neutralization and 0.15 M salt.
        return [protein_xml, water, "amber14/ions1lm126.xml"]

    def _select_platform(self, openmm: Any, config: SimulationConfig) -> tuple[Any, str, list[str]]:
        available = []
        for index in range(openmm.Platform.getNumPlatforms()):
            platform = openmm.Platform.getPlatform(index)
            available.append((platform.getName().lower(), platform))
        requested_setting = config.platform.strip() if config.platform else None
        requested = detect_platform(requested_setting).lower()
        explicit_platform = bool(
            requested_setting and requested_setting.lower() not in {"", "auto"}
        )
        aliases = {
            "cuda": ("cuda",),
            "opencl": ("opencl",),
            "apple": ("apple", "metal"),
            "cpu": ("cpu",),
        }
        names = aliases.get(requested, (requested,))
        for name in names:
            for available_name, platform in available:
                if name in available_name:
                    return platform, available_name, []
        if explicit_platform:
            names_available = ", ".join(name for name, _platform in available) or "none"
            raise SimulationValidationError(
                f"requested OpenMM platform {config.platform!r} is unavailable; "
                f"available platforms: {names_available}"
            )
        for available_name, platform in available:
            if "cpu" in available_name:
                return (
                    platform,
                    available_name,
                    [f"requested platform {requested!r} unavailable; using CPU"],
                )
        if available:
            available_name, platform = available[0]
            return platform, available_name, ["no CPU platform; using first OpenMM platform"]
        return None, "none", ["OpenMM reported no platforms"]

    @staticmethod
    def _load_structure(app: Any, path: Path) -> tuple[Any, Any]:
        if path.suffix.lower() in {".pdb", ".ent"}:
            structure = app.PDBFile(str(path))
        else:
            structure = app.PDBxFile(str(path))
        return structure.topology, structure.positions

    def _clean_structure(
        self, config: SimulationConfig, app: Any, force_field: Any, warnings: list[str]
    ) -> tuple[Any, Any]:
        assert config.structure_path is not None  # validated by ``validate``
        path = Path(config.structure_path)
        try:
            from pdbfixer import PDBFixer
        except ImportError:
            PDBFixer = None
        if PDBFixer is not None:
            try:
                fixer = PDBFixer(filename=str(path))
                fixer.findMissingResidues()
                fixer.findNonstandardResidues()
                fixer.findMissingAtoms()
                fixer.addMissingAtoms()
                fixer.addMissingHydrogens(force_field)
                return fixer.topology, fixer.positions
            except Exception as exc:  # noqa: BLE001 - preparation must not be incomplete
                raise SimulationValidationError(f"PDBFixer preparation failed: {exc}") from exc
        topology, positions = self._load_structure(app, path)
        modeller = app.Modeller(topology, positions)
        try:
            modeller.addMissingHydrogens(force_field)
        except Exception as exc:  # noqa: BLE001 - fail rather than simulate incomplete atoms
            raise SimulationValidationError(
                f"OpenMM could not complete hydrogen/atom preparation: {exc}"
            ) from exc
        warnings.append(
            "PDBFixer is not installed; OpenMM Modeller performed hydrogen addition, "
            "but missing-sidechain repair is limited"
        )
        return modeller.topology, modeller.positions

    def _prepare(
        self, config: SimulationConfig, output: Path
    ) -> tuple[Any, Any, Any, Any, Any, list[str], list[str]]:
        openmm, app, unit = self._modules()
        warnings: list[str] = []
        protein_xml = self._protein_xml(config.force_field)
        force_field_files = self._solvent_xml(config, protein_xml)
        protein_ff = app.ForceField(*force_field_files)
        topology, positions = self._clean_structure(config, app, protein_ff, warnings)
        modeller = app.Modeller(topology, positions)
        if config.solvent_model != "none":
            try:
                modeller.addSolvent(
                    protein_ff,
                    model=config.solvent_model,
                    padding=10 * unit.angstrom,
                    positiveIon="Na+",
                    negativeIon="Cl-",
                    ionicStrength=0.15 * unit.molar,
                    neutralize=True,
                )
            except Exception as exc:  # noqa: BLE001
                raise SimulationValidationError(
                    f"solvation/ion neutralization failed: {exc}"
                ) from exc
        else:
            warnings.append("solvent_model=none: no solvent box or neutralizing ions were added")
        prepared_path = output / "prepared.pdb"
        with prepared_path.open("w", encoding="utf-8") as handle:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)
        system_kwargs: dict[str, Any] = {
            "constraints": app.HBonds,
            "rigidWater": True,
            "removeCMMotion": True,
        }
        if config.solvent_model == "none":
            system_kwargs["nonbondedMethod"] = app.NoCutoff
        else:
            system_kwargs.update(
                nonbondedMethod=app.PME,
                nonbondedCutoff=1.0 * unit.nanometer,
            )
        system = protein_ff.createSystem(modeller.topology, **system_kwargs)
        return openmm, app, unit, modeller, system, force_field_files, warnings

    def _load_cached(self, directory: Path, expected_key: str) -> SimulationResult | None:
        manifest = directory / "result.json"
        if not manifest.is_file():
            return None
        try:
            result = SimulationResult.model_validate_json(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ArtifactChecksumError(f"invalid simulation cache manifest: {manifest}") from exc
        if result.cache_key != expected_key or result.engine != self.name:
            raise ArtifactChecksumError(f"cached result does not match cache key: {manifest}")
        for artifact in result.artifacts:
            path = Path(artifact.path)
            if not path.is_file() or sha256_file(path) != artifact.sha256:
                raise ArtifactChecksumError(f"cached artifact checksum mismatch: {path}")
        result.cache_hit = True
        return result

    def run(self, config: SimulationConfig) -> SimulationResult:
        self.validate(config)
        if config.dry_run:
            return self.dry_run(config)
        config = config.with_resolved_hashes()
        settings = get_settings()
        cache_root = Path(config.cache_dir or (settings.derived_dir / "simulation" / "cache"))
        cache_root = cache_root.expanduser().resolve()
        cache_dir = cache_root / config.cache_key
        cached = self._load_cached(cache_dir, config.cache_key)
        if cached is not None:
            if config.run_id:
                cached.run_id = config.run_id
                if cached.config is not None:
                    cached.config = cached.config.model_copy(update={"run_id": config.run_id})
            return cached
        output = Path(config.output_dir or (cache_dir / "run")).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        openmm, app, unit, modeller, system, force_field_files, warnings = self._prepare(
            config, output
        )
        platform, platform_name, platform_warnings = self._select_platform(openmm, config)
        warnings.extend(platform_warnings)
        temperature = config.temperature_k * unit.kelvin
        integrator = openmm.LangevinMiddleIntegrator(
            temperature, 1.0 / unit.picosecond, config.timestep_fs * unit.femtoseconds
        )
        if config.ensemble == "NPT":
            if config.barostat is None:
                raise SimulationValidationError("NPT requires a barostat")
            system.addForce(
                openmm.MonteCarloBarostat(config.pressure_bar * unit.bar, temperature, 25)
            )
        if platform is None:
            context = openmm.Context(system, integrator)
        else:
            context = openmm.Context(system, integrator, platform)
        # A Context does not inherit Modeller coordinates automatically.
        context.setPositions(modeller.positions)
        context.setVelocitiesToTemperature(temperature)
        if config.deterministic:
            context.setRandomNumberSeed(config.seed)
        openmm.LocalEnergyMinimizer.minimize(
            context,
            tolerance=10 * unit.kilojoules_per_mole / unit.nanometer,
            maxIterations=config.minimization_steps,
        )
        minimized = context.getState(getPositions=True)
        minimized_path = output / "minimized.pdb"
        with minimized_path.open("w", encoding="utf-8") as handle:
            app.PDBFile.writeFile(modeller.topology, minimized.getPositions(), handle)
        steps = config.steps or int(config.simulation_length_ns * 1_000_000 / config.timestep_fs)
        if steps <= 0:
            raise SimulationValidationError("equilibration step count must be positive")
        context.step(steps)
        state = context.getState(getPositions=True, getVelocities=True, getEnergy=True)
        final_path = output / "equilibrated.pdb"
        with final_path.open("w", encoding="utf-8") as handle:
            app.PDBFile.writeFile(modeller.topology, state.getPositions(), handle)
        checkpoint_path = output / "checkpoint.xml"
        checkpoint_path.write_text(openmm.XmlSerializer.serialize(state), encoding="utf-8")
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        if not math.isfinite(energy):
            raise SimulationValidationError("OpenMM produced a non-finite potential energy")
        result = SimulationResult(
            engine=self.name,
            status="completed",
            config=config,
            cache_key=config.cache_key,
            versions={"openmm": str(getattr(openmm, "__version__", "unknown"))},
            engine_version=str(getattr(openmm, "__version__", "unknown")),
            force_field_version=config.force_field,
            features={
                "md.final_potential_energy_kj_mol": float(energy),
                "md.completed_steps": int(steps),
            },
            feature_schema_version="simulation.openmm/1",
            feature_availability={
                "md.final_potential_energy_kj_mol": True,
                "md.completed_steps": True,
            },
            feature_masks={
                "md.final_potential_energy_kj_mol": False,
                "md.completed_steps": False,
            },
            warnings=warnings,
            runtime_metrics={
                "steps": int(steps),
                "platform": platform_name,
                "ensemble": config.ensemble,
                "seed": config.seed if config.deterministic else None,
                "force_field_files": force_field_files,
            },
        )
        for kind, path in (
            ("prepared", output / "prepared.pdb"),
            ("minimized", minimized_path),
            ("final_structure", final_path),
            ("checkpoint", checkpoint_path),
        ):
            result.add_artifact(kind, path)
        result.wall_clock_seconds = time.perf_counter() - started
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "result.json").write_text(
            json.dumps(result.as_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        return result


__all__ = ["OpenMMBackend"]
