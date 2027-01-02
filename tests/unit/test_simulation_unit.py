"""CPU-only tests for the simulation layer (no engine downloads)."""

from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from enzyme_x.mcp.registry import ServerOptions, build_registry
from enzyme_x.prediction.features.matrix import assemble_matrix
from enzyme_x.simulation.backends.bioemu import BioEmuBackend
from enzyme_x.simulation.backends.docking import DockingBackend, _parse_scores
from enzyme_x.simulation.backends.openmm import OpenMMBackend
from enzyme_x.simulation.errors import SimulationDependencyMissing, SimulationValidationError
from enzyme_x.simulation.features import (
    FEATURE_NAMES,
    FeatureExtractionConfig,
    attach_simulation_to_row,
    catalytic_triad_features,
    extract_mechanistic_features,
    load_trajectory,
    rmsd,
    validate_simulation_split,
)
from enzyme_x.simulation.gromacs import export_gromacs_bundle
from enzyme_x.simulation.schemas import (
    SimulationConfig,
    SimulationResult,
    canonical_json,
)


def _pdb(path: Path) -> Path:
    path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
        encoding="utf-8",
    )
    return path


def test_simulation_engines_are_opt_in_dependencies() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    dependencies = pyproject["project"]["dependencies"]
    assert not any(item.startswith(("openmm", "bioemu", "vina")) for item in dependencies)
    extras = pyproject["project"]["optional-dependencies"]
    assert "openmm>=8.1,<9.0" in extras["sim-openmm"]
    assert "bioemu>=1.4.1,<1.5" in extras["sim-bioemu"]
    assert "vina>=1.2,<2.0" in extras["sim-docking"]
    assert set(extras["sim-all"]) == {
        "openmm>=8.1,<9.0",
        "bioemu>=1.4.1,<1.5",
        "vina>=1.2,<2.0",
    }


def test_cache_identity_uses_structure_ligand_and_scientific_config(tmp_path: Path) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    first = SimulationConfig(
        engine="openmm",
        structure_path=str(structure),
        ligand_smiles="C C O",
        output_dir="one",
        seed=7,
    )
    second = first.model_copy(update={"output_dir": "two", "dry_run": True})
    assert first.config_hash == second.config_hash
    assert first.cache_key == second.cache_key
    expected = hashlib.sha256(
        canonical_json(
            [first.structure_fingerprint(), first.ligand_fingerprint(), first.config_hash]
        ).encode("utf-8")
    ).hexdigest()
    assert first.cache_key == expected
    assert first.model_copy(update={"seed": 8}).cache_key != first.cache_key


def test_input_hash_cannot_override_file_content(tmp_path: Path) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    config = SimulationConfig(
        engine="openmm", structure_path=str(structure), structure_hash="0" * 64
    )
    with pytest.raises(SimulationValidationError, match="does not match"):
        config.structure_fingerprint()
    resolved = SimulationConfig(
        engine="openmm", structure_path=str(structure)
    ).with_resolved_hashes()
    structure.write_text(structure.read_text(encoding="utf-8") + "; changed\n", encoding="utf-8")
    with pytest.raises(SimulationValidationError, match="does not match"):
        resolved.structure_fingerprint()


def test_provenance_cannot_be_experimental() -> None:
    with pytest.raises(ValidationError):
        SimulationResult(engine="mock", record_type="experimental")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SimulationResult(
            engine="mock",
            provenance={"record_type": "experimental"},  # type: ignore[arg-type]
        )
    result = SimulationResult(engine="mock")
    assert result.record_type == "computational_prediction"
    assert result.provenance.experimental_validation is False


def test_openmm_dry_run_does_not_require_openmm(tmp_path: Path, monkeypatch) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    backend = OpenMMBackend()
    monkeypatch.setattr(backend, "available", lambda: False)
    result = backend.run(
        SimulationConfig(engine="openmm", structure_path=str(structure), steps=10, dry_run=True)
    )
    assert result.status == "dry_run"
    assert result.dry_run is True
    with pytest.raises(SimulationDependencyMissing):
        backend.run(SimulationConfig(engine="openmm", structure_path=str(structure), steps=10))


def test_openmm_explicit_unavailable_platform_does_not_fall_back() -> None:
    platform = SimpleNamespace(getName=lambda: "CPU")
    openmm = SimpleNamespace(
        Platform=SimpleNamespace(getNumPlatforms=lambda: 1, getPlatform=lambda index: platform)
    )
    backend = OpenMMBackend()
    with pytest.raises(SimulationValidationError, match="requested OpenMM platform"):
        backend._select_platform(openmm, SimulationConfig(engine="openmm", platform="CUDA"))


def test_openmm_rejects_unsupported_barostat_and_solvation(tmp_path: Path) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    backend = OpenMMBackend()
    with pytest.raises(SimulationValidationError, match="MonteCarlo"):
        backend.validate(
            SimulationConfig(engine="openmm", structure_path=str(structure), barostat="Berendsen")
        )
    with pytest.raises(SimulationValidationError, match="AMBER14"):
        backend.validate(
            SimulationConfig(engine="openmm", structure_path=str(structure), force_field="charmm36")
        )


def test_vina_doctor_detects_python_binding_without_executable(monkeypatch) -> None:
    from enzyme_x.simulation import hardware

    monkeypatch.setattr(hardware, "_package_present", lambda name: name == "vina")
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)
    assert hardware.executable_availability()["vina"]["available"] is True


def test_bioemu_multi_chain_guard_precedes_model_loading() -> None:
    backend = BioEmuBackend()
    with pytest.raises(SimulationValidationError, match="monomers only"):
        backend.validate(
            SimulationConfig(engine="bioemu", sequence="ACDE", chain_ids=["A", "B"], dry_run=True)
        )


def test_bioemu_mock_ensemble_and_missing_outputs(tmp_path: Path, monkeypatch) -> None:
    backend = BioEmuBackend()
    monkeypatch.setattr(backend, "available", lambda: True)

    def fake_sample(sequence, config, output):
        assert sequence == "ACDE"
        assert config.num_samples == 3
        (output / "topology.pdb").write_text("topology", encoding="utf-8")
        (output / "samples.xtc").write_bytes(b"xtc")
        (output / "sequence.fasta").write_text(">monomer\nACDE\n", encoding="utf-8")
        return "bioemu-batch-index"

    coordinates = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        ]
    )
    monkeypatch.setattr(backend, "_sample_ensemble", fake_sample)
    monkeypatch.setattr(backend, "_read_coordinates", lambda topology, trajectory: (coordinates, 3))
    result = backend.run(
        SimulationConfig(
            engine="bioemu",
            sequence="ACDE",
            num_samples=3,
            seed=11,
            loop_residues=[1],
            run_id="persistent-bioemu-run",
            output_dir=str(tmp_path),
        )
    )
    # BioEmu sampling does not emit a stability free energy; it must be masked.
    assert result.features["stability.delta_g"] is None
    assert result.feature_availability["stability.delta_g"] is False
    assert result.feature_masks["stability.delta_g"] is True
    assert result.features["flexibility.loop_rmsf_angstrom"] is not None
    assert result.feature_availability["flexibility.pseudo_rmsf_mean"] is True
    assert result.features["ensemble.num_samples"] == 3
    assert result.artifact_checksums["ensemble"]
    feature_artifact = json.loads(
        Path(result.artifact_paths["features"]).read_text(encoding="utf-8")
    )
    assert feature_artifact["run_id"] == "persistent-bioemu-run"


def test_bioemu_uses_published_sample_api(tmp_path: Path, monkeypatch) -> None:
    calls = {}

    def fake_main(**kwargs):
        calls.update(kwargs)

    monkeypatch.setattr(
        "enzyme_x.simulation.backends.bioemu.importlib.import_module",
        lambda name: SimpleNamespace(main=fake_main),
    )
    backend = BioEmuBackend()
    backend._sample_ensemble(
        "ACDE", SimulationConfig(engine="bioemu", sequence="ACDE", num_samples=2), tmp_path
    )
    assert calls["sequence"] == "ACDE"
    assert calls["num_samples"] == 2
    assert calls["model_name"] == "bioemu-v1.0"
    assert "seed" not in calls


def test_bioemu_14_forwards_configured_base_seed(tmp_path: Path, monkeypatch) -> None:
    calls = {}

    def fake_main(
        *,
        sequence,
        num_samples,
        output_dir,
        model_name,
        filter_samples,
        base_seed=None,
    ):
        calls.update(locals())

    monkeypatch.setattr(
        "enzyme_x.simulation.backends.bioemu.importlib.import_module",
        lambda name: SimpleNamespace(main=fake_main),
    )
    backend = BioEmuBackend()
    seed_policy = backend._sample_ensemble(
        "ACDE",
        SimulationConfig(engine="bioemu", sequence="ACDE", num_samples=2, seed=37),
        tmp_path,
    )
    assert seed_policy == "base_seed"
    assert calls["base_seed"] == 37
    calls.clear()
    seed_policy = backend._sample_ensemble(
        "ACDE",
        SimulationConfig(
            engine="bioemu", sequence="ACDE", num_samples=2, seed=37, deterministic=False
        ),
        tmp_path,
    )
    assert seed_policy == "random"
    assert calls["base_seed"] is None


def test_bioemu_14_version_guard(monkeypatch) -> None:
    backend = BioEmuBackend()
    monkeypatch.setattr(backend, "_version", lambda: "1.4.1")
    monkeypatch.setattr(backend, "available", lambda: True)
    backend.validate(SimulationConfig(engine="bioemu", sequence="ACDE"))
    monkeypatch.setattr(backend, "_version", lambda: "1.3.1")
    with pytest.raises(SimulationDependencyMissing, match="incompatible"):
        backend.validate(SimulationConfig(engine="bioemu", sequence="ACDE"))


def test_rmsd_is_alignment_invariant() -> None:
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    angle = 0.7
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    mobile = reference @ rotation + np.array([4.0, -2.0, 3.0])
    assert rmsd(reference, np.array([mobile, mobile])) == pytest.approx(0.0, abs=1e-10)


def _frames() -> list[dict]:
    return [
        {
            "coordinates": {
                "A:SER:42:OG": [0.0, 0.0, 0.0],
                "A:HIS:43:NE2": [2.8, 0.0, 0.0],
                "A:ASP:44:OD2": [2.8, 2.9, 0.0],
                "A:ALA:1:CA": [0.0, 0.0, 0.0],
                "A:ALA:1:N": [1.0, 0.0, 0.0],
                "A:ALA:1:C": [0.0, 1.0, 0.0],
            }
        }
        for _ in range(2)
    ]


def _extraction() -> dict:
    return extract_mechanistic_features(
        _frames(),
        config=FeatureExtractionConfig(
            ser_og="SER:42:OG",
            his_ne2="HIS:43:NE2",
            asp_od2="ASP:44:OD2",
            backbone_atoms=["ALA:1:CA", "ALA:1:N", "ALA:1:C"],
        ),
        stability_delta_g=-2.0,
        residue_rmsf=[0.1, 0.3],
        engine="synthetic",
    )


def test_mechanistic_feature_math_and_masks() -> None:
    extraction = _extraction()
    # Configure loop indices through the public config as well.
    extraction = extract_mechanistic_features(
        _frames(),
        config=FeatureExtractionConfig(
            ser_og="SER:42:OG",
            his_ne2="HIS:43:NE2",
            asp_od2="ASP:44:OD2",
            backbone_atoms=["ALA:1:CA", "ALA:1:N", "ALA:1:C"],
            loop_residues=[1],
        ),
        stability_delta_g=-2.0,
        residue_rmsf=[0.1, 0.3],
    )
    features = extraction["features"]
    assert features["catalytic_triad.ser_his_distance_angstrom"] == pytest.approx(2.8)
    assert features["catalytic_triad.hbond_persistence"] == 1.0
    assert features["backbone.rmsd_angstrom"] == pytest.approx(0.0, abs=1e-10)
    assert features["flexibility.loop_rmsf_angstrom"] == pytest.approx(0.3)
    assert extraction["record_type"] == "computational_prediction"
    assert extraction["masks"]["pose.score"] is True
    empty = extract_mechanistic_features([])
    assert all(value is None for value in empty["features"].values())
    assert all(empty["masks"].values())


def test_incomplete_trajectory_and_missing_contacts_are_masked() -> None:
    frames = [*_frames(), {"coordinates": {}}]
    extraction = extract_mechanistic_features(
        frames,
        config=FeatureExtractionConfig(
            ser_og="SER:42:OG",
            his_ne2="HIS:43:NE2",
            asp_od2="ASP:44:OD2",
            backbone_atoms=["ALA:1:CA", "ALA:1:N", "ALA:1:C"],
            loop_residues=[1, 99],
        ),
        residue_rmsf=[0.1, 0.2],
        pose_contacts=[True, None],
    )
    assert extraction["features"]["catalytic_triad.ser_his_distance_angstrom"] is None
    assert extraction["availability"]["catalytic_triad.ser_his_distance_angstrom"] is False
    assert extraction["masks"]["catalytic_triad.ser_his_distance_angstrom"] is True
    assert extraction["features"]["backbone.rmsd_angstrom"] is None
    assert extraction["features"]["flexibility.loop_rmsf_angstrom"] is None
    assert extraction["features"]["pose.contact_persistence"] is None
    assert extraction["availability"]["pose.contact_persistence"] is False


def test_fully_qualified_atom_selector_respects_chain() -> None:
    frame = {
        "coordinates": {
            "A:SER:42:OG": [0.0, 0.0, 0.0],
            "A:HIS:43:NE2": [2.0, 0.0, 0.0],
            "A:ASP:44:OD2": [2.0, 2.0, 0.0],
            "B:SER:42:OG": [0.0, 0.0, 0.0],
            "B:HIS:43:NE2": [9.0, 0.0, 0.0],
            "B:ASP:44:OD2": [9.0, 9.0, 0.0],
        }
    }
    result = catalytic_triad_features(
        [frame], ser_og="A:SER:42:OG", his_ne2="A:HIS:43:NE2", asp_od2="A:ASP:44:OD2"
    )
    assert result["catalytic_triad.ser_his_distance_angstrom"] == pytest.approx(2.0)


def test_phase3_simulation_block_preserves_missing_and_zero() -> None:
    extraction = _extraction()
    extraction["features"]["stability.delta_g"] = 0.0
    extraction["availability"]["stability.delta_g"] = True
    extraction["masks"]["stability.delta_g"] = False
    row = attach_simulation_to_row({}, extraction)
    matrix, columns = assemble_matrix([row], blocks=["simulation"])
    assert "simulation" in columns
    assert matrix["sim_stability.delta_g"].iloc[0] == 0.0
    assert pd.isna(matrix["sim_pose.score"].iloc[0])
    # Masks remain canonical row metadata, not additional model inputs.
    assert row["simulation"]["sim_available_stability.delta_g"] is True
    assert row["simulation"]["sim_missing_stability.delta_g"] is False
    assert row["simulation"]["sim_available_pose.score"] is False
    assert row["simulation"]["sim_missing_pose.score"] is True
    assert not any(column.startswith(("sim_available_", "sim_missing_")) for column in matrix)
    assert set(FEATURE_NAMES).issubset(
        {name.removeprefix("sim_") for name in matrix.columns if name.startswith("sim_")}
    )


def test_simulation_split_audit_rejects_group_and_publication_leakage() -> None:
    rows = [
        {"cluster_key": "cluster-a", "publication_id": "pub-a"},
        {"cluster_key": "cluster-b", "publication_id": "pub-a"},
    ]
    with pytest.raises(SimulationValidationError, match="leakage"):
        validate_simulation_split(rows, [0], [1], strategy="combined_strict")
    unknown = [{"publication_id": None}, {"publication_id": None}]
    with pytest.raises(SimulationValidationError, match="leakage"):
        validate_simulation_split(unknown, [0], [1], strategy="publication")


def test_gromacs_export_is_checksummed_and_mpi_aware(tmp_path: Path) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    config = SimulationConfig(
        engine="gromacs", structure_path=str(structure), steps=100, simulation_length_ns=1
    )
    bundle = export_gromacs_bundle(
        config, output_dir=tmp_path / "bundle", nodes=2, ranks_per_node=4
    )
    assert Path(bundle["manifest"]).is_file()
    assert "production.mdp" in Path(bundle["run_script"]).read_text(encoding="utf-8")
    script = Path(bundle["run_script"]).read_text(encoding="utf-8")
    assert "mpirun" in script
    assert "srun" in script
    dag = json.loads(Path(bundle["dag"]).read_text(encoding="utf-8"))
    assert dag["mpi"]["total_ranks"] == 8
    assert dag["record_type"] == "computational_prediction"
    manifest = json.loads(Path(bundle["manifest"]).read_text(encoding="utf-8"))
    assert manifest["artifacts"]["input.pdb"] == hashlib.sha256(structure.read_bytes()).hexdigest()
    assert (
        manifest["config"]["structure_hash"] == hashlib.sha256(structure.read_bytes()).hexdigest()
    )


def test_docking_adapter_uses_fixed_argv_and_checksums(tmp_path: Path, monkeypatch) -> None:
    receptor = tmp_path / "receptor.pdbqt"
    ligand = tmp_path / "ligand.pdbqt"
    receptor.write_text("receptor", encoding="utf-8")
    ligand.write_text("ligand", encoding="utf-8")
    backend = DockingBackend("vina")
    monkeypatch.setattr(backend, "_executable", lambda config: "vina")

    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        output = Path(argv[argv.index("--out") + 1])
        output.write_text("pose", encoding="utf-8")
        return type(
            "Completed", (), {"returncode": 0, "stdout": "1 -7.5 0.0 0.0\n", "stderr": ""}
        )()

    monkeypatch.setattr("enzyme_x.simulation.backends.docking.subprocess.run", fake_run)
    result = backend.run(
        SimulationConfig(
            engine="vina",
            structure_path=str(receptor),
            ligand_path=str(ligand),
            docking_center=[1.0, 2.0, 3.0],
            docking_size=[10.0, 11.0, 12.0],
            output_dir=str(tmp_path / "dock"),
        )
    )
    assert result.record_type == "computational_prediction"
    assert result.artifact_checksums["poses"]
    assert result.features["pose.score"] == -7.5
    assert "--center_x" in calls[0]
    assert calls[0][calls[0].index("--center_x") + 1] == "1.0"
    assert calls[0][calls[0].index("--size_z") + 1] == "12.0"


def test_docking_default_output_uses_simulation_cache(tmp_path: Path, monkeypatch) -> None:
    receptor = tmp_path / "receptor.pdbqt"
    ligand = tmp_path / "ligand.pdbqt"
    receptor.write_text("receptor", encoding="utf-8")
    ligand.write_text("ligand", encoding="utf-8")
    backend = DockingBackend("vina")
    monkeypatch.setattr(backend, "_executable", lambda config: "vina")
    monkeypatch.setattr(
        "enzyme_x.simulation.backends.docking.get_settings",
        lambda: SimpleNamespace(derived_dir=tmp_path / "derived", vina_path=None),
    )
    captured: dict[str, Path] = {}

    def fake_executable_run(config, output: Path, executable: str):
        captured["output"] = output
        return SimpleNamespace(output=output)

    monkeypatch.setattr(backend, "_run_executable", fake_executable_run)
    config = SimulationConfig(
        engine="vina",
        structure_path=str(receptor),
        ligand_path=str(ligand),
        docking_center=[1.0, 2.0, 3.0],
        docking_size=[10.0, 11.0, 12.0],
    )
    backend.run(config)
    assert captured["output"] == (
        tmp_path / "derived" / "simulation" / "cache" / config.cache_key / "vina-poses"
    )


def test_mcp_simulation_registration_and_compute_gate() -> None:
    read_registry = build_registry()
    assert "protein.check_simulation_backends" in read_registry.tool_names()
    assert "protein.run_bioemu_ensemble" not in read_registry.tool_names()
    compute_registry = build_registry(ServerOptions(include_compute_tools=True))
    expected = {
        "protein.run_bioemu_ensemble",
        "protein.run_openmm_equilibration",
        "protein.extract_active_site_features",
        "hpc.export_gromacs_job",
    }
    assert expected.issubset(compute_registry.tool_names())
    assert compute_registry.verify_bindings() == []


def test_persistent_run_id_is_inherited_without_changing_cache_identity() -> None:
    config = SimulationConfig(engine="mock", sequence="ACDE", run_id="persistent-run")
    other = config.model_copy(update={"run_id": "another-run"})
    assert config.cache_key == other.cache_key
    assert config.config_hash == other.config_hash
    from enzyme_x.simulation.backends.mock import MockBackend

    result = MockBackend().run(config)
    assert result.run_id == "persistent-run"


def test_gromacs_export_requires_a_positive_run_length(tmp_path: Path) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    with pytest.raises(SimulationValidationError, match="requires steps"):
        export_gromacs_bundle(
            SimulationConfig(engine="gromacs", structure_path=str(structure)),
            output_dir=tmp_path / "empty",
        )


def test_gromacs_default_export_uses_simulation_cache(tmp_path: Path, monkeypatch) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    monkeypatch.setattr(
        "enzyme_x.config.get_settings",
        lambda: SimpleNamespace(derived_dir=tmp_path / "derived"),
    )
    config = SimulationConfig(
        engine="gromacs", structure_path=str(structure), simulation_length_ns=1
    )
    bundle = export_gromacs_bundle(config)
    assert Path(bundle["manifest"]).parent == (
        tmp_path / "derived" / "simulation" / "cache" / config.cache_key / "gromacs"
    )


def test_gromacs_nvt_export_has_no_npt_stage(tmp_path: Path) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    config = SimulationConfig(
        engine="gromacs",
        structure_path=str(structure),
        ensemble="NVT",
        steps=100,
        simulation_length_ns=1,
    )
    bundle = export_gromacs_bundle(config, output_dir=tmp_path / "nvt")
    script = Path(bundle["run_script"]).read_text(encoding="utf-8")
    assert "npt.mdp" not in script
    assert "run_mpi npt" not in script
    assert "-c nvt.gro -p topol.top -o production.tpr" in script
    assert "npt" not in {
        node["id"] for node in json.loads(Path(bundle["dag"]).read_text())["nodes"]
    }
    assert "npt" not in bundle["mdp"]
    production = Path(bundle["mdp"]["production"]).read_text(encoding="utf-8")
    assert "nsteps = 100" in production
    assert "pcoupl = no" in production


def test_gromacs_npt_export_uses_npt_checkpoint_and_pressure_coupling(tmp_path: Path) -> None:
    structure = _pdb(tmp_path / "input.pdb")
    config = SimulationConfig(
        engine="gromacs",
        structure_path=str(structure),
        ensemble="NPT",
        steps=100,
        simulation_length_ns=1,
    )
    bundle = export_gromacs_bundle(config, output_dir=tmp_path / "npt")
    script = Path(bundle["run_script"]).read_text(encoding="utf-8")
    assert "grompp -f npt.mdp -c nvt.gro" in script
    assert "run_mpi npt" in script
    assert "-c npt.gro -p topol.top -o production.tpr" in script
    npt = Path(bundle["mdp"]["npt"]).read_text(encoding="utf-8")
    production = Path(bundle["mdp"]["production"]).read_text(encoding="utf-8")
    assert "pcoupl = C-rescale" in npt
    assert "pcoupltype = isotropic" in npt
    assert "nsteps = 100" in production
    dag = json.loads(Path(bundle["dag"]).read_text(encoding="utf-8"))
    production_node = next(node for node in dag["nodes"] if node["id"] == "production")
    assert production_node["depends_on"] == ["npt"]


def test_vina_score_parser_reads_affinity_not_rmsd_or_log_numbers() -> None:
    text = """
    Vina log with unrelated numbers: 2027 -99.0 0.0 0.0
       1     -7.5      0.000      0.000
       2     -6.25     1.000      2.000
       3     not-a-score 0.0 0.0
    """
    assert _parse_scores(text) == [-7.5, -6.25]
    assert _parse_scores("1 -7.5\n") == []
    assert _parse_scores("1 -7.5 0.0 0.0\n2 -6.0 1.0 2.0\n") == [-7.5, -6.0]


def test_vina_python_api_uses_prepared_inputs_and_explicit_box(tmp_path: Path, monkeypatch) -> None:
    receptor = tmp_path / "receptor.pdbqt"
    ligand = tmp_path / "ligand.pdbqt"
    receptor.write_text("receptor", encoding="utf-8")
    ligand.write_text("ligand", encoding="utf-8")
    calls: dict[str, Any] = {}

    class FakeVina:
        def __init__(self, **kwargs: Any) -> None:
            calls["init"] = kwargs

        def set_receptor(self, **kwargs: Any) -> None:
            calls["receptor"] = kwargs

        def set_ligand_from_file(self, path: str) -> None:
            calls["ligand"] = path

        def compute_vina_maps(self, **kwargs: Any) -> None:
            calls["box"] = kwargs

        def dock(self, **kwargs: Any) -> None:
            calls["dock"] = kwargs

        def energies(self, **kwargs: Any) -> list[list[float]]:
            calls["energies"] = kwargs
            return [[-8.25, -7.0, 0.0, 0.0, 0.0], [-7.0, -6.0, 0.0, 0.0, 0.0]]

        def write_poses(self, **kwargs: Any) -> None:
            calls["write"] = kwargs
            Path(kwargs["pdbqt_filename"]).write_text("pose", encoding="utf-8")

    backend = DockingBackend()
    monkeypatch.setattr(backend, "_executable", lambda config: None)
    monkeypatch.setattr(backend, "_python_available", lambda: True)
    monkeypatch.setattr(
        "enzyme_x.simulation.backends.docking.importlib.import_module",
        lambda name: SimpleNamespace(Vina=FakeVina),
    )
    result = backend.run(
        SimulationConfig(
            engine="vina",
            structure_path=str(receptor),
            ligand_path=str(ligand),
            docking_center=[1.0, 2.0, 3.0],
            docking_size=[10.0, 11.0, 12.0],
            output_dir=str(tmp_path / "python-dock"),
            metadata={"n_poses": 2, "exhaustiveness": 4},
        )
    )
    assert calls["box"] == {"center": [1.0, 2.0, 3.0], "box_size": [10.0, 11.0, 12.0]}
    assert calls["dock"]["exhaustiveness"] == 4
    assert calls["dock"]["n_poses"] == 2
    assert calls["write"]["n_poses"] == 2
    assert result.features["pose.score"] == -8.25
    assert result.features["pose.count"] == 2
    assert result.runtime_metrics["execution"] == "python-api"
    assert result.artifact_checksums["poses"]


def test_docking_box_requires_three_finite_positive_dimensions() -> None:
    with pytest.raises(ValidationError):
        SimulationConfig(docking_center=[1.0, 2.0], docking_size=[10.0, 10.0, 10.0])
    with pytest.raises(ValidationError):
        SimulationConfig(docking_center=[1.0, 2.0, 3.0], docking_size=[10.0, 0.0, 10.0])
    with pytest.raises(ValidationError):
        SimulationConfig(docking_center=[1.0, float("nan"), 3.0], docking_size=[10.0, 10.0, 10.0])


def test_xtc_loader_converts_nanometres_and_qualified_atom_names(
    tmp_path: Path, monkeypatch
) -> None:
    trajectory = tmp_path / "samples.xtc"
    trajectory.write_bytes(b"fake-xtc")
    (tmp_path / "topology.pdb").write_text("topology", encoding="utf-8")
    chain = SimpleNamespace(chain_id="A", index=0)
    residue = SimpleNamespace(chain=chain, name="ALA", resSeq=42)
    atom = SimpleNamespace(residue=residue, name="CA")
    ensemble = SimpleNamespace(
        n_frames=2,
        xyz=np.asarray([[[0.1, 0.2, 0.3]], [[0.4, 0.5, 0.6]]]),
        topology=SimpleNamespace(atoms=lambda: [atom]),
    )
    monkeypatch.setitem(
        sys.modules, "mdtraj", SimpleNamespace(load_xtc=lambda *args, **kwargs: ensemble)
    )
    frames, names = load_trajectory(trajectory)
    assert names == ["A:ALA:42:CA"]
    assert frames[0]["atom_names"] == names
    assert frames[0]["coordinates"][0].tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert frames[1]["coordinates"][0].tolist() == pytest.approx([4.0, 5.0, 6.0])


def test_mcp_feature_input_requires_exactly_one_source() -> None:
    from enzyme_x.mcp.services_simulation import ActiveSiteFeatureArgs

    with pytest.raises(ValueError):
        ActiveSiteFeatureArgs()
    with pytest.raises(ValueError):
        ActiveSiteFeatureArgs(run_id="run", trajectory="trajectory.xtc")
    assert ActiveSiteFeatureArgs(run_id="run").run_id == "run"
    assert ActiveSiteFeatureArgs(trajectory="trajectory.xtc").trajectory == "trajectory.xtc"
