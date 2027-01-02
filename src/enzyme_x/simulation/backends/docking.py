"""Optional AutoDock Vina adapter for prepared receptor/ligand PDBQT files.

The PyPI ``vina`` distribution provides the Python API, not a command-line
entry point.  Use that API by default; an explicitly configured Vina executable
can still be used through fixed argv.  Automatic SMILES parameterization is
deliberately not bundled: callers must provide validated PDBQT coordinates and
a docking box.  Outputs are labelled ``computational_prediction`` and hashed.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import io
import json
import math
import re
import shutil
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from enzyme_x.config import get_settings
from enzyme_x.simulation.backends.base import SimulationBackend
from enzyme_x.simulation.errors import SimulationDependencyMissing, SimulationValidationError
from enzyme_x.simulation.schemas import SimulationConfig, SimulationResult

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
# Vina's stdout table is: rank, affinity, RMSD(lb), RMSD(ub).  Requiring all
# four columns avoids mistaking unrelated numeric log lines for affinities.
_SCORE_ROW = re.compile(
    rf"^\s*([1-9]\d*)\s+({_NUMBER})(?:\s+kcal/mol)?\s+"
    rf"{_NUMBER}\s+{_NUMBER}(?:\s+.*)?$"
)


class DockingBackend(SimulationBackend):
    def __init__(self, name: str = "vina") -> None:
        self.name = name.lower()
        if self.name != "vina":
            raise SimulationValidationError(
                "only the Apache-2.0 Vina docking adapter is included; provide a prepared "
                "Vina workflow for any other engine"
            )
        self.extra = "sim-docking"

    @staticmethod
    def _configured_executable(config: SimulationConfig) -> str | None:
        return config.executable or getattr(get_settings(), "vina_path", None)

    def _executable(self, config: SimulationConfig) -> str | None:
        configured = self._configured_executable(config)
        return shutil.which(configured) if configured else shutil.which(self.name)

    @staticmethod
    def _python_available() -> bool:
        try:
            return importlib.util.find_spec("vina") is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def available(self) -> bool:
        return (
            self._executable(SimulationConfig(engine=self.name)) is not None
            or self._python_available()
        )

    def validate(self, config: SimulationConfig) -> None:
        if config.engine.lower() != self.name:
            raise SimulationValidationError("config engine must be vina")
        if not config.structure_path or not Path(config.structure_path).is_file():
            raise SimulationValidationError("docking requires an existing receptor PDBQT file")
        if Path(config.structure_path).suffix.lower() != ".pdbqt":
            raise SimulationValidationError("Vina receptor input must be prepared PDBQT")
        if config.ligand_smiles or config.ligand_identifier:
            raise SimulationValidationError(
                "SMILES and named-ligand parameterization are not bundled; provide a "
                "validated ligand PDBQT file"
            )
        if not config.ligand_path or not Path(config.ligand_path).is_file():
            raise SimulationValidationError("docking requires an existing ligand PDBQT file")
        if Path(config.ligand_path).suffix.lower() != ".pdbqt":
            raise SimulationValidationError("Vina ligand input must be prepared PDBQT")
        if not config.docking_center or not config.docking_size:
            raise SimulationValidationError(
                "Vina requires docking_center and docking_size (three values each)"
            )
        if config.dry_run:
            return
        configured = self._configured_executable(config)
        executable = self._executable(config)
        if configured and executable is None:
            raise SimulationDependencyMissing(
                f"configured Vina executable was not found: {configured}"
            )
        if executable is None and not self._python_available():
            raise SimulationDependencyMissing(
                "Vina is not installed; install enzyme_x[sim-docking] for the Python API "
                "or provide a Vina executable"
            )

    @staticmethod
    def _positive_int(
        config: SimulationConfig, key: str, default: int, *, allow_zero: bool = False
    ) -> int:
        value = config.metadata.get(key, default)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < (0 if allow_zero else 1)
        ):
            qualifier = "non-negative" if allow_zero else "positive"
            raise SimulationValidationError(f"Vina {key} must be a {qualifier} integer")
        return value

    @staticmethod
    def _positive_float(config: SimulationConfig, key: str, default: float) -> float:
        value = config.metadata.get(key, default)
        if isinstance(value, bool):
            raise SimulationValidationError(f"Vina {key} must be a positive finite number")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise SimulationValidationError(f"Vina {key} must be a positive finite number") from exc
        if not math.isfinite(number) or number <= 0:
            raise SimulationValidationError(f"Vina {key} must be a positive finite number")
        return number

    def _run_python(self, config: SimulationConfig, output: Path) -> SimulationResult:
        """Run the API shipped by the ``vina`` wheel without a shell command."""

        assert config.structure_path is not None and config.ligand_path is not None
        receptor = Path(config.structure_path).resolve()
        ligand = Path(config.ligand_path).resolve()
        pose_path = output / "vina_out.pdbqt"
        try:
            module = importlib.import_module("vina")
            vina_class = getattr(module, "Vina")  # noqa: B009 - optional dynamic module
        except (ImportError, AttributeError) as exc:
            raise SimulationDependencyMissing(
                "the installed vina package does not expose vina.Vina"
            ) from exc
        cpu = self._positive_int(config, "cpu", 0, allow_zero=True)
        exhaustiveness = self._positive_int(config, "exhaustiveness", 8)
        n_poses = self._positive_int(config, "n_poses", 20)
        max_evals = self._positive_int(config, "max_evals", 0, allow_zero=True)
        min_rmsd = self._positive_float(config, "min_rmsd", 1.0)
        energy_range = self._positive_float(config, "energy_range", 3.0)
        stdout = io.StringIO()
        stderr = io.StringIO()
        try:
            engine = vina_class(sf_name="vina", cpu=cpu, seed=config.seed, verbosity=1)
            with redirect_stdout(stdout), redirect_stderr(stderr):
                engine.set_receptor(rigid_pdbqt_filename=str(receptor))
                engine.set_ligand_from_file(str(ligand))
                engine.compute_vina_maps(
                    center=list(config.docking_center), box_size=list(config.docking_size)
                )
                engine.dock(
                    exhaustiveness=exhaustiveness,
                    n_poses=n_poses,
                    min_rmsd=min_rmsd,
                    max_evals=max_evals,
                )
                energy_rows = engine.energies(n_poses=n_poses, energy_range=energy_range)
                scores: list[float] = []
                for row in energy_rows:
                    value = float(row[0])
                    if not math.isfinite(value):
                        raise SimulationValidationError("Vina returned a non-finite affinity")
                    scores.append(value)
                if not scores:
                    raise SimulationValidationError("Vina returned no docking poses")
                engine.write_poses(
                    pdbqt_filename=str(pose_path),
                    n_poses=len(scores),
                    energy_range=energy_range,
                    overwrite=True,
                )
        except SimulationValidationError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize optional binding failures
            raise SimulationValidationError(f"Vina Python docking failed: {exc}") from exc
        if not pose_path.is_file():
            raise SimulationValidationError(f"Vina did not write {pose_path}")
        (output / "stdout.txt").write_text(stdout.getvalue(), encoding="utf-8")
        (output / "stderr.txt").write_text(stderr.getvalue(), encoding="utf-8")
        try:
            version = importlib.metadata.version("vina")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        return self._make_result(
            config,
            output,
            pose_path,
            scores,
            execution="python-api",
            version=version,
            extra_metrics={
                "box_center": list(config.docking_center),
                "box_size": list(config.docking_size),
                "exhaustiveness": exhaustiveness,
            },
        )

    def _run_executable(
        self, config: SimulationConfig, output: Path, executable: str
    ) -> SimulationResult:
        assert config.structure_path is not None and config.ligand_path is not None
        receptor = Path(config.structure_path).resolve()
        ligand = Path(config.ligand_path).resolve()
        pose_path = output / "vina_out.pdbqt"
        argv = [executable, "--receptor", str(receptor), "--ligand", str(ligand)]
        for axis, center, size in zip(
            "xyz", config.docking_center, config.docking_size, strict=True
        ):
            argv += [f"--center_{axis}", str(center), f"--size_{axis}", str(size)]
        argv += ["--out", str(pose_path), "--seed", str(config.seed)]
        try:
            completed = subprocess.run(
                argv,
                cwd=output,
                capture_output=True,
                text=True,
                timeout=float(config.metadata.get("timeout_seconds", 3600)),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SimulationValidationError(f"vina could not be executed: {exc}") from exc
        (output / "stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
        (output / "stderr.txt").write_text(completed.stderr or "", encoding="utf-8")
        if completed.returncode != 0:
            raise SimulationValidationError(
                f"vina failed with exit code {completed.returncode}: "
                + (completed.stderr or completed.stdout or "")[-500:]
            )
        if not pose_path.is_file():
            raise SimulationValidationError(f"vina did not write {pose_path}")
        scores = _parse_scores(completed.stdout or "")
        return self._make_result(
            config,
            output,
            pose_path,
            scores,
            execution="executable",
            version="external",
            extra_metrics={"returncode": completed.returncode},
        )

    def _make_result(
        self,
        config: SimulationConfig,
        output: Path,
        pose_path: Path,
        scores: list[float],
        *,
        execution: str,
        version: str,
        extra_metrics: dict[str, Any],
    ) -> SimulationResult:
        result = SimulationResult(
            engine=self.name,
            status="completed",
            config=config,
            cache_key=config.cache_key,
            versions={self.name: version},
            engine_version=version,
            features={"pose.score": scores[0] if scores else None, "pose.count": len(scores)},
            feature_availability={"pose.score": bool(scores), "pose.count": True},
            feature_masks={"pose.score": not bool(scores), "pose.count": False},
            warnings=["docking scores are computational predictions, not measured binding"],
            runtime_metrics={
                "execution": execution,
                "docking_center": config.docking_center,
                "docking_size": config.docking_size,
                **extra_metrics,
            },
        )
        result.add_artifact("poses", pose_path)
        result.add_artifact("stdout", output / "stdout.txt")
        result.add_artifact("stderr", output / "stderr.txt")
        manifest = output / "result.json"
        manifest.write_text(
            json.dumps(result.as_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        result.add_artifact("result", manifest)
        return result

    def run(self, config: SimulationConfig) -> SimulationResult:
        self.validate(config)
        if config.dry_run:
            return self.dry_run(config)
        if config.output_dir:
            output = Path(config.output_dir).expanduser().resolve() / "vina-poses"
        else:
            settings = get_settings()
            cache_root = (
                Path(config.cache_dir or (settings.derived_dir / "simulation" / "cache"))
                .expanduser()
                .resolve()
            )
            output = cache_root / config.cache_key / "vina-poses"
        output.mkdir(parents=True, exist_ok=True)
        executable = self._executable(config)
        if executable is None:
            return self._run_python(config, output)
        return self._run_executable(config, output, executable)


def _parse_scores(text: str) -> list[float]:
    """Parse only Vina's ranked ``affinity, RMSD(lb), RMSD(ub)`` rows."""

    scores: list[float] = []
    expected_rank = 1
    for line in text.splitlines():
        match = _SCORE_ROW.match(line)
        if match is None or int(match.group(1)) != expected_rank:
            continue
        value = float(match.group(2))
        if math.isfinite(value):
            scores.append(value)
            expected_rank += 1
    return scores


__all__ = ["DockingBackend"]
