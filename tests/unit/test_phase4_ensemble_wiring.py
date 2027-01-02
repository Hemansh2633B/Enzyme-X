"""Phase 4 WP3: ensemble fixture through CLI, service, persistence and datasets."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from enzyme_x.cli import sim as sim_cli
from enzyme_x.database.models import Experiment, Publication, Substrate
from enzyme_x.database.prediction_models import DatasetObservation, PredictionDataset
from enzyme_x.database.simulation_models import SimulationFeatureSet, SimulationRun
from enzyme_x.prediction.data.builder import load_dataset_rows
from enzyme_x.prediction.features.matrix import assemble_matrix
from enzyme_x.prediction.service import PredictionService
from enzyme_x.simulation.backends.base import BackendRegistry
from enzyme_x.simulation.backends.mock import MockBackend
from enzyme_x.simulation.ensemble import ensemble_schema_v2, validate_ensemble_payload
from enzyme_x.simulation.schemas import SimulationConfig, sha256_file
from enzyme_x.simulation.service import SimulationService


def _seed_synthetic(db, make_protein):
    proteins = [
        make_protein(
            accession=f"PH4E{index:02d}",
            sequence=("AAAAS" + "A" * 115) if index == 0 else "ACDEFGHIKLMNPQRSTVWY" * (5 + index),
            name=f"Phase 4 ensemble fixture {index}",
            source="synthetic_test",
        )
        for index in range(3)
    ]
    substrate = Substrate(
        name="PET film (Phase 4 ensemble fixture)",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    publication = Publication(doi="10.0000/phase4-ensemble", source="synthetic_test")
    db.add_all([substrate, publication])
    db.flush()
    for index, protein in enumerate(proteins):
        db.add(
            Experiment(
                protein_id=protein.id,
                publication_id=publication.id,
                substrate_id=substrate.id,
                material_name="PET film",
                material_category="polymer",
                endpoint="TPA_concentration",
                value=0.2 + index * 0.1,
                unit="mM",
                temperature_c=50.0,
                ph=8.0,
                duration_value=24.0,
                duration_unit="h",
                source="synthetic_test",
                source_record_id=f"phase4-ensemble-experiment-{index}",
                evidence_status="experimental",
                evidence_type="experimental",
            )
        )
    db.commit()
    return proteins


def test_ensemble_cli_service_persistence_builder_and_matrix(
    db, session_factory, settings, monkeypatch, tmp_path, make_protein
) -> None:
    proteins = _seed_synthetic(db, make_protein)
    registry = BackendRegistry()
    registry.register(MockBackend())
    service = SimulationService(db, settings, registry=registry)
    run_row = service.submit(
        SimulationConfig(engine="mock", sequence=proteins[0].sequence),
        protein_identifier=proteins[0].id,
        check_dependencies=False,
    )
    service.execute(run_row.id)

    input_path = tmp_path / "ensemble-input.json"
    input_path.write_text(
        json.dumps(
            {
                "observations": {
                    "mean_ca_displacement_angstrom": [1.0, 3.0, None],
                    "num_samples": [3],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sim_cli, "_settings", lambda: settings)
    monkeypatch.setattr(
        sim_cli,
        "_service",
        lambda: (SimulationService(None, settings), session_factory),
    )
    result = CliRunner().invoke(
        sim_cli.app,
        [
            "ensemble",
            "--input",
            str(input_path),
            "--output-dir",
            str(tmp_path / "ensemble-output"),
            "--protein",
            proteins[0].id,
            "--run-id",
            run_row.id,
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "simulation.ensemble/2" in result.output

    db.expire_all()
    stored_run = db.get(SimulationRun, run_row.id)
    assert stored_run is not None
    assert stored_run.status == "completed"
    assert stored_run.runtime_metrics["ensemble_fixture"] is True
    assert stored_run.features["mock_completed"] is True
    assert stored_run.ensemble["schema_version"] == "simulation.ensemble/2"
    assert stored_run.ensemble["record_type"] == "computational_prediction"
    assert stored_run.ensemble["metadata"]["experimental_validation"] is False
    assert stored_run.artifact_checksums["ensemble"]
    feature_rows = (
        db.query(SimulationFeatureSet)
        .filter(SimulationFeatureSet.protein_id == proteins[0].id)
        .all()
    )
    assert len(feature_rows) == 1
    assert feature_rows[0].run_id == run_row.id
    assert feature_rows[0].metadata_["ensemble"]["schema_version"] == "simulation.ensemble/2"
    assert feature_rows[0].metadata_["features"]["mock_completed"] is True
    assert feature_rows[0].metadata_["provenance"]["source"] == "explicit_ensemble_fixture"
    assert stored_run.provenance["source"] == "explicit_ensemble_fixture"
    assert stored_run.ensemble["provenance"]["sequence_sha256"] == feature_rows[0].sequence_sha256
    assert sha256_file(feature_rows[0].artifact_path) == feature_rows[0].artifact_checksum
    artifact_document = json.loads(
        Path(feature_rows[0].artifact_path).read_text(encoding="utf-8")
    )
    assert artifact_document["ensemble"]["provenance"]["sequence_sha256"] == (
        feature_rows[0].sequence_sha256
    )

    # A newer ensemble row for another sequence digest must not be joined to
    # this protein, even when its protein id matches.
    SimulationService(db, settings).ensemble_fixture(
        {"distance": [99.0, 99.0]},
        output_dir=tmp_path / "wrong-digest",
        protein_identifier=proteins[1].id,
    )
    wrong_digest_row = (
        db.query(SimulationFeatureSet).filter_by(protein_id=proteins[1].id).one()
    )
    wrong_digest_row.sequence_sha256 = "0" * 64
    db.commit()

    summary = PredictionService(db, settings=settings).build_dataset("tpa_release")
    dataset = db.get(PredictionDataset, summary["id"])
    rows = load_dataset_rows(db, settings, dataset)
    by_protein = {row["protein_id"]: row for row in rows}
    matched = by_protein[proteins[0].id]
    ensemble = matched["ensemble"]
    assert ensemble["ensemble_mean_ca_displacement_angstrom.mean"] == pytest.approx(2.0)
    assert ensemble["ensemble_mean_ca_displacement_angstrom.sd"] == pytest.approx(math.sqrt(2))
    assert ensemble["ensemble_mean_ca_displacement_angstrom.sample_count"] == 2
    assert ensemble["ensemble_mean_ca_displacement_angstrom.missing_count"] == 1
    assert ensemble["ensemble_num_samples.mean"] == 3.0
    assert ensemble["ensemble_num_samples.sd"] is None
    assert ensemble["ensemble_missing_num_samples.sd"] is True
    assert ensemble["ensemble_provenance"]["status"] == "loaded"
    assert ensemble["ensemble_record_type"] == "computational_prediction"
    assert by_protein[proteins[1].id]["ensemble"]["ensemble_feature_names"] == []

    observations = (
        db.query(DatasetObservation)
        .filter(DatasetObservation.dataset_id == dataset.id)
        .all()
    )
    stored_row = next(row for row in observations if row.protein_id == proteins[0].id)
    assert stored_row.simulation_features["ensemble"]["features"][
        "mean_ca_displacement_angstrom"
    ]["mean"] == 2.0

    # DB fallback with the ensemble payload still present must retain the same
    # values; only an old/empty payload is allowed to remain missing.
    artifact_path = dataset.artifact_path
    dataset.artifact_path = None
    db.commit()
    fallback_rows = load_dataset_rows(db, settings, dataset)
    fallback = next(
        row for row in fallback_rows if row["protein_id"] == proteins[0].id
    )
    assert fallback["ensemble"]["ensemble_mean_ca_displacement_angstrom.mean"] == 2.0
    assert fallback["ensemble"]["ensemble_mean_ca_displacement_angstrom.sd"] == pytest.approx(
        math.sqrt(2)
    )
    assert fallback["ensemble_provenance"]["feature_set_id"] == feature_rows[0].id
    dataset.artifact_path = artifact_path
    db.commit()

    matrix, columns = assemble_matrix(rows, blocks=["ensemble"])
    assert "ensemble" in columns
    matched_index = next(
        index for index, row in enumerate(rows) if row["protein_id"] == proteins[0].id
    )
    assert matrix["ens_mean_ca_displacement_angstrom.mean"].iloc[matched_index] == 2.0
    assert matrix["ens_mean_ca_displacement_angstrom.sd"].iloc[matched_index] == pytest.approx(
        math.sqrt(2)
    )
    # num_samples is an audit count, not a dispersion model input.
    assert ensemble["ensemble_num_samples.sample_count"] == 1
    assert not any("num_samples" in column or "sample_count" in column for column in matrix.columns)
    simulation_matrix, _ = assemble_matrix(rows, blocks=["simulation"])
    assert not any("ensemble" in column for column in simulation_matrix.columns)
    assert pd.isna(matrix["ens_mean_ca_displacement_angstrom.mean"].iloc[1])
    assert not any("available" in column or "missing" in column for column in matrix.columns)

    # Old artifact/DB rows must remain missing, never backfilled from the new
    # feature set selected by a future builder version.
    dataset.artifact_path = None
    for observation in observations:
        observation.simulation_features = {}
    db.commit()
    old_rows = load_dataset_rows(db, settings, dataset)
    assert all(row["ensemble"]["ensemble_feature_names"] == [] for row in old_rows)
    assert all(
        row["ensemble"]["ensemble_provenance"]["status"] == "missing" for row in old_rows
    )


def test_runless_fixture_artifacts_are_content_addressed(
    db, settings, make_protein, tmp_path
) -> None:
    protein = make_protein(accession="PH4-REPEAT", sequence="ACDEFGHIKLMNPQRSTVWY")
    service = SimulationService(db, settings)
    first = service.ensemble_fixture(
        {"distance": [1.0, 2.0]},
        output_dir=tmp_path,
        protein_identifier=protein.id,
    )
    second = service.ensemble_fixture(
        {"distance": [2.0, 4.0]},
        output_dir=tmp_path,
        protein_identifier=protein.id,
    )
    first_path = Path(first["artifact"]["path"])
    second_path = Path(second["artifact"]["path"])
    assert first_path != second_path
    assert first_path.is_file() and second_path.is_file()
    assert sha256_file(first_path) == first["artifact"]["sha256"]
    assert sha256_file(second_path) == second["artifact"]["sha256"]
    rows = db.query(SimulationFeatureSet).filter_by(protein_id=protein.id).all()
    assert len(rows) == 2


def test_ensemble_validation_rejects_experimental_and_inconsistent_counts() -> None:
    payload = ensemble_schema_v2({"distance": [1.0, 3.0]})
    validate_ensemble_payload(payload)

    experimental = ensemble_schema_v2({"distance": [1.0, 3.0]})
    experimental["provenance"]["experimental_validation"] = True
    with pytest.raises(ValueError, match="experimentally"):
        validate_ensemble_payload(experimental)

    inconsistent = ensemble_schema_v2({"distance": [1.0, 3.0]})
    inconsistent["features"]["distance"]["sample_count"] = 1
    with pytest.raises(ValueError, match="SD"):
        validate_ensemble_payload(inconsistent)

    contradictory = ensemble_schema_v2({"distance": [1.0, 3.0]})
    contradictory["masks"]["distance"] = True
    with pytest.raises(ValueError, match="contradictory"):
        validate_ensemble_payload(contradictory)

    malformed = ensemble_schema_v2({"distance": [1.0, 3.0]})
    malformed["features"] = []
    with pytest.raises(ValueError, match="objects"):
        validate_ensemble_payload(malformed)
