"""BioEmu monomer ensemble backend.

The published BioEmu 1.4 API exposes ``bioemu.sample.main``; it writes PDB/XTC
artifacts and does not itself report a stability free energy.  This adapter uses
that API directly, records the actual filtered ensemble size, and leaves missing
stability/RMSF values explicitly masked.  Heavy imports are local to execution
so lightweight imports never load torch or BioEmu.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import re
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np

from enzyme_x.config import get_settings
from enzyme_x.simulation.backends.base import SimulationBackend
from enzyme_x.simulation.ensemble import ensemble_schema_v2
from enzyme_x.simulation.errors import SimulationDependencyMissing, SimulationValidationError
from enzyme_x.simulation.features import rmsf as coordinate_rmsf
from enzyme_x.simulation.schemas import SimulationConfig, SimulationResult

_SUPPORTED_VERSION_PREFIXES = ("1.4.",)
_DEFAULT_REQUIREMENT = "bioemu>=1.4.1,<1.5"


def _supported_version(version: str) -> bool:
    return version != "unknown" and version.startswith(_SUPPORTED_VERSION_PREFIXES)


class BioEmuBackend(SimulationBackend):
    name = "bioemu"
    extra = "sim-bioemu"

    def available(self) -> bool:
        try:
            if importlib.util.find_spec("bioemu") is None:
                return False
        except (ImportError, ModuleNotFoundError, ValueError):
            return False
        return _supported_version(self._version())

    def validate(self, config: SimulationConfig) -> None:
        if config.engine.lower() != self.name:
            raise SimulationValidationError("config engine must be bioemu")
        if config.num_samples < 1:
            raise SimulationValidationError("num_samples must be at least one")
        if not config.sequence:
            raise SimulationValidationError("BioEmu requires one monomer amino-acid sequence")
        self._guard_monomer(config)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", config.checkpoint):
            raise SimulationValidationError(
                "BioEmu checkpoint must be a named model (for example bioemu-v1.0); "
                "custom checkpoint paths are not accepted by this adapter"
            )
        if config.steering_flags:
            raise SimulationValidationError(
                "this adapter does not map steering_flags; configure the BioEmu denoiser "
                "settings through a version-specific integration instead"
            )
        if config.relaxation and config.relaxation_steps != 1000:
            raise SimulationValidationError(
                "BioEmu relaxation uses its published fixed protocol; relaxation_steps "
                "cannot be changed through this adapter"
            )
        if not config.dry_run:
            installed_version = self._version()
            if installed_version != "unknown" and not _supported_version(installed_version):
                raise SimulationDependencyMissing(
                    f"BioEmu {installed_version} is incompatible; install {_DEFAULT_REQUIREMENT} "
                    "or provision a supported 1.4 API environment"
                )
            if not self.available():
                raise SimulationDependencyMissing(
                    "a supported BioEmu 1.4 API is not installed; install "
                    f"{_DEFAULT_REQUIREMENT} and a supported checkpoint"
                )

    @staticmethod
    def _protein_chains(path: Path) -> set[str]:
        from enzyme_x.simulation.complex_adapter import _chains

        return set(_chains(path))

    @classmethod
    def _guard_monomer(cls, config: SimulationConfig) -> None:
        """Reject multi-chain input before importing or loading a model."""

        chains = {str(chain) for chain in config.chain_ids if str(chain).strip()}
        if config.structure_path:
            chains.update(cls._protein_chains(Path(config.structure_path)))
        chain_sequences = config.metadata.get("chain_sequences") or {}
        if isinstance(chain_sequences, dict) and len(chain_sequences) > 1:
            chains.update(str(key) for key in chain_sequences)
        if len(chains) > 1:
            raise SimulationValidationError(
                "BioEmu supports monomers only; multi-chain input was rejected "
                f"(chains: {', '.join(sorted(chains))})"
            )
        sequence = (config.sequence or "").strip().upper()
        if not sequence or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+", sequence):
            raise SimulationValidationError(
                "BioEmu accepts exactly one standard amino-acid sequence (X is the only "
                "allowed ambiguity code); separators and multiple chains are not supported"
            )

    def _sample_ensemble(self, sequence: str, config: SimulationConfig, output: Path) -> str:
        """Call ``bioemu.sample.main`` and return its seed policy."""

        try:
            module = importlib.import_module("bioemu.sample")
        except ImportError as exc:
            raise SimulationDependencyMissing(
                f"BioEmu is not installed; install {_DEFAULT_REQUIREMENT}"
            ) from exc
        sample = getattr(module, "main", None)
        if not callable(sample):
            raise SimulationDependencyMissing(
                "the installed bioemu package does not expose bioemu.sample.main"
            )
        kwargs: dict[str, Any] = {
            "sequence": sequence,
            "num_samples": config.num_samples,
            "output_dir": str(output),
            "model_name": config.checkpoint,
            "filter_samples": True,
        }
        batch_size = config.metadata.get("batch_size_100")
        if batch_size is not None:
            if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
                raise SimulationValidationError("batch_size_100 must be a positive integer")
            kwargs["batch_size_100"] = batch_size
        parameters: dict[str, Any]
        try:
            parameters = dict(inspect.signature(sample).parameters)
        except (TypeError, ValueError):
            parameters = {}
        # BioEmu 1.4 exposes base_seed; other call shapes use their native policy.
        # Signature detection also works through decorators and test doubles.
        supports_base_seed = "base_seed" in parameters or self._version().startswith("1.4.")
        if supports_base_seed and config.deterministic:
            kwargs["base_seed"] = config.seed
            seed_policy = "base_seed"
        elif supports_base_seed:
            seed_policy = "random"
        else:
            seed_policy = "bioemu-batch-index"
        sample(**kwargs)
        return seed_policy

    @staticmethod
    def _relax_ensemble(config: SimulationConfig, output: Path) -> tuple[Path, Path]:
        """Run BioEmu's optional side-chain/MD relaxation CLI without a shell."""

        xtc = output / "samples.xtc"
        topology = output / "topology.pdb"
        argv = [
            sys.executable,
            "-m",
            "bioemu.sidechain_relax",
            "--xtc-path",
            str(xtc),
            "--pdb-path",
            str(topology),
            "--md-protocol",
            "md_equil",
            "--outpath",
            str(output),
            "--prefix",
            "relaxed",
        ]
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
            raise SimulationValidationError(
                f"BioEmu relaxation could not be executed: {exc}"
            ) from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "")[-1000:]
            raise SimulationValidationError(
                "BioEmu relaxation failed; install the optional bioemu[md] environment "
                f"and its documented side-chain dependencies: {detail}"
            )
        relaxed_xtc = output / "relaxed_md_equil.xtc"
        relaxed_topology = output / "relaxed_md_equil.pdb"
        if not relaxed_xtc.is_file() or not relaxed_topology.is_file():
            raise SimulationValidationError("BioEmu relaxation did not write its PDB/XTC outputs")
        return relaxed_topology, relaxed_xtc

    @staticmethod
    def _read_coordinates(topology: Path, trajectory: Path) -> tuple[np.ndarray | None, int]:
        """Return CA coordinates in Angstrom and the actual frame count."""

        try:
            import mdtraj
        except ImportError as exc:
            raise SimulationDependencyMissing(
                "reading BioEmu XTC ensembles requires mdtraj (installed with bioemu)"
            ) from exc
        try:
            ensemble = mdtraj.load_xtc(str(trajectory), top=str(topology))
        except Exception as exc:  # noqa: BLE001 - normalize optional reader failures
            raise SimulationValidationError(
                f"could not read BioEmu PDB/XTC ensemble: {exc}"
            ) from exc
        if ensemble.n_frames < 1:
            raise SimulationValidationError("BioEmu filtered out every requested sample")
        ca_indices = ensemble.topology.select("name CA")
        if ca_indices.size == 0:
            return None, int(ensemble.n_frames)
        # mdtraj stores nanometres; mechanistic features use Angstrom.
        coordinates = np.asarray(ensemble.xyz[:, ca_indices, :] * 10.0, dtype=float)
        if not np.all(np.isfinite(coordinates)):
            return None, int(ensemble.n_frames)
        return coordinates, int(ensemble.n_frames)

    @staticmethod
    def _version() -> str:
        try:
            return importlib_metadata.version("bioemu")
        except importlib_metadata.PackageNotFoundError:
            return "unknown"

    def run(self, config: SimulationConfig) -> SimulationResult:
        self.validate(config)
        if config.dry_run:
            return self.dry_run(config)
        assert config.sequence is not None  # validated above
        sequence = config.sequence.strip().upper()
        settings = get_settings()
        if config.output_dir:
            output = Path(config.output_dir).expanduser().resolve()
        else:
            cache_root = (
                Path(config.cache_dir or (settings.derived_dir / "simulation" / "cache"))
                .expanduser()
                .resolve()
            )
            output = cache_root / config.cache_key / "bioemu"
        output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        seed_policy = self._sample_ensemble(sequence, config, output)
        if seed_policy == "base_seed":
            seed_warning = "BioEmu 1.4 base_seed forwarding makes the configured seed explicit"
        elif seed_policy == "random":
            seed_warning = "deterministic=false; BioEmu 1.4 uses its random seed policy"
        else:
            seed_warning = "BioEmu uses native batch-index seeds; config.seed is recorded"
        warnings = [seed_warning]
        topology = output / "topology.pdb"
        trajectory = output / "samples.xtc"
        if not topology.is_file() or not trajectory.is_file():
            raise SimulationValidationError("BioEmu did not write topology.pdb and samples.xtc")
        if config.relaxation:
            topology, trajectory = self._relax_ensemble(config, output)
        coordinates, frame_count = self._read_coordinates(topology, trajectory)
        residue_rmsf = None
        if coordinates is not None and coordinates.shape[0] > 1:
            residue_rmsf = coordinate_rmsf(coordinates, reference=coordinates[0])
        loop_indices = config.loop_residues or config.active_site_residues
        loop_value = None
        if residue_rmsf is not None and loop_indices:
            valid = [index for index in loop_indices if 0 <= index < len(residue_rmsf)]
            if len(valid) == len(loop_indices) and valid:
                candidate = float(np.mean(residue_rmsf[valid]))
                loop_value = candidate if np.isfinite(candidate) else None
        # BioEmu's sampling API does not emit delta_g.  If a future/backend
        # metrics sidecar explicitly supplies one, retain it; never infer it
        # from structural fluctuations.
        delta_g = None
        metrics_path = output / "bioemu_metrics.json"
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                metric_value = metrics.get("delta_g") if isinstance(metrics, dict) else None
                if (
                    isinstance(metric_value, (int, float))
                    and not isinstance(metric_value, bool)
                    and np.isfinite(metric_value)
                ):
                    delta_g = float(metric_value)
            except (OSError, ValueError, TypeError) as exc:
                raise SimulationValidationError(f"invalid BioEmu metrics sidecar: {exc}") from exc
        ensemble_observations: dict[str, list[float]] = {
            "num_samples": [float(frame_count)]
        }
        displacement_summary: dict[str, Any] | None = None
        if coordinates is not None and coordinates.shape[0] > 0 and coordinates.shape[1] > 0:
            reference = coordinates[0]
            displacement = [
                float(np.mean(np.linalg.norm(frame - reference, axis=1)))
                for frame in coordinates
            ]
            displacement = [value for value in displacement if np.isfinite(value)]
            if displacement:
                ensemble_observations["mean_ca_displacement_angstrom"] = displacement
        ensemble_payload = (
            ensemble_schema_v2(ensemble_observations) if ensemble_observations else {}
        )
        if ensemble_payload:
            ensemble_payload["metadata"].update(
                {
                    "source": "bioemu_coordinate_frames",
                    "coordinate_reference": "first_frame",
                    "actual_samples": int(frame_count),
                }
            )
            ensemble_payload["provenance"].update(
                {
                    "source": "bioemu_coordinate_frames",
                    "coordinate_reference": "first_frame",
                    "actual_samples": int(frame_count),
                }
            )
        if "mean_ca_displacement_angstrom" in ensemble_payload.get("features", {}):
            displacement_summary = ensemble_payload["features"][
                "mean_ca_displacement_angstrom"
            ]
        mean_displacement = (
            displacement_summary.get("mean") if displacement_summary is not None else None
        )
        features: dict[str, Any] = {
            "stability.delta_g": delta_g,
            "flexibility.pseudo_rmsf_mean": (
                float(np.mean(residue_rmsf))
                if residue_rmsf is not None and residue_rmsf.size
                else None
            ),
            "flexibility.loop_rmsf_angstrom": loop_value,
            "ensemble.num_samples": int(frame_count),
        }
        availability = {
            "stability.delta_g": delta_g is not None,
            "flexibility.pseudo_rmsf_mean": residue_rmsf is not None and residue_rmsf.size > 0,
            "flexibility.loop_rmsf_angstrom": loop_value is not None,
            "ensemble.num_samples": True,
        }
        if delta_g is None:
            warnings.append("delta_g was not emitted; stability is unavailable, not zero")
        if residue_rmsf is None:
            warnings.append("no aligned multi-frame CA ensemble; pseudo-RMSF is unavailable")
        if mean_displacement is None:
            warnings.append("CA ensemble displacement is unavailable; dispersion is not zero")
        if loop_value is None:
            warnings.append("active-site loop flexibility requires valid zero-based loop indices")
        result = SimulationResult(
            engine=self.name,
            status="completed",
            config=config,
            cache_key=config.cache_key,
            versions={"bioemu": self._version(), "checkpoint": config.checkpoint},
            checkpoint_version=config.checkpoint,
            features=features,
            ensemble=ensemble_payload,
            feature_availability=availability,
            feature_masks={key: not value for key, value in availability.items()},
            warnings=warnings,
            runtime_metrics={
                "requested_samples": int(config.num_samples),
                "actual_samples": int(frame_count),
                "filtered_samples": int(config.num_samples - frame_count),
                "relaxation": config.relaxation,
                "native_seed_policy": seed_policy,
            },
        )
        result.add_artifact("topology", topology)
        result.add_artifact("ensemble", trajectory)
        fasta = output / "sequence.fasta"
        if fasta.is_file():
            result.add_artifact("sequence", fasta)
        if metrics_path.is_file():
            result.add_artifact("metrics", metrics_path)
        feature_path = output / "features.json"
        feature_path.write_text(
            json.dumps(
                {
                    "record_type": result.record_type,
                    "schema_version": "simulation.bioemu/1",
                    "features": features,
                    "ensemble": ensemble_payload,
                    "availability": availability,
                    "masks": result.feature_masks,
                    "run_id": result.run_id,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        result.add_artifact("features", feature_path)
        result.wall_clock_seconds = time.perf_counter() - started
        return result


__all__ = ["BioEmuBackend"]
