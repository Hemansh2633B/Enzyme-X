"""Phase 4 WP2: explicit static fixtures through CLI, persistence and datasets."""

from __future__ import annotations

import json
import random

import pandas as pd
import pytest
from typer.testing import CliRunner

from enzyme_x.cli import main as cli_main
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.database.prediction_models import DatasetObservation, PredictionDataset
from enzyme_x.database.protein_models import ProteinFeatureSet
from enzyme_x.prediction.data.builder import load_dataset_rows
from enzyme_x.prediction.features.matrix import assemble_matrix
from enzyme_x.prediction.service import PredictionService
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
)

AA = "ACDEFGHIKLMNPQRSTVWY"


def _digest(sequence: str) -> str:
    return sequence_sha256(normalize_sequence_for_analysis(sequence))


def _seed_synthetic(db) -> list[Protein]:
    """Create an explicitly synthetic corpus; never use it as scientific evidence."""

    rng = random.Random(404)
    substrate = Substrate(
        name="PET film (Phase 4 static fixture)",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    db.add(substrate)
    publications = [
        Publication(doi=f"10.0000/phase4-static-{index}", source="synthetic_test")
        for index in range(3)
    ]
    db.add_all(publications)
    db.flush()
    proteins = []
    for index in range(3):
        sequence = "".join(rng.choice(AA) for _ in range(90 + index))
        if index == 0:
            # The first fixture has known AA and CC motif counts without using
            # any real accession or biological claim.
            sequence = "AAAAS" + "A" * 115
        protein = Protein(
            name=f"Phase 4 synthetic PETase {index}",
            uniprot_accession=f"PH4{index:05d}",
            sequence=sequence,
            sequence_length=len(sequence),
            source="synthetic_test",
            source_id=f"phase4-static-{index}",
        )
        db.add(protein)
        db.flush()
        db.add(
            Experiment(
                protein_id=protein.id,
                publication_id=publications[index].id,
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
                source_record_id=f"phase4-static-experiment-{index}",
                evidence_status="experimental",
                evidence_type="experimental",
            )
        )
        proteins.append(protein)
    db.commit()
    return proteins


def test_static_cli_persistence_builder_and_matrix(
    db, session_factory, settings, monkeypatch, tmp_path
) -> None:
    proteins = _seed_synthetic(db)
    sequence = proteins[0].sequence
    fixture = {
        "coordinates": {
            "A:SER:42:OG": [0.0, 0.0, 0.0],
            "A:HIS:43:NE2": [3.0, 4.0, 0.0],
            "A:ASP:44:OD2": [3.0, 4.0, 2.0],
        },
        "atom_selection": {
            "ser_og": "A:SER:42:OG",
            "his_ne2": "A:HIS:43:NE2",
            "asp_od2": "A:ASP:44:OD2",
        },
        "motifs": {"pair": "AA", "absent": "CC"},
        # A reference match is metadata only; it is not a family label.
        "references": {"fixture-parent": sequence},
        "metadata": {"fixture": "synthetic-not-a-real-structure"},
    }
    fixture_path = tmp_path / "static-fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    monkeypatch.setattr(cli_main, "_settings", lambda: settings)
    monkeypatch.setattr(
        cli_main, "_session_factory", lambda settings=None: (None, session_factory)
    )
    result = CliRunner().invoke(
        cli_main.app,
        ["features", "static", proteins[0].id, "--fixture", str(fixture_path), "--json"],
    )
    assert result.exit_code == 0, result.output
    assert "computational_prediction" in result.output

    stored = (
        db.query(ProteinFeatureSet)
        .filter(ProteinFeatureSet.protein_id == proteins[0].id)
        .all()
    )
    assert len(stored) == 1
    assert stored[0].artifact_checksum
    assert stored[0].metadata_["record_type"] == "computational_prediction"
    assert stored[0].metadata_["experimental_validation"] is False

    summary = PredictionService(db, settings=settings).build_dataset("tpa_release")
    dataset = db.get(PredictionDataset, summary["id"])
    rows = load_dataset_rows(db, settings, dataset)
    by_protein = {row["protein_id"]: row for row in rows}
    matched = by_protein[proteins[0].id]["structure"]
    assert matched["static_geometry.ser_his_distance_angstrom"] == pytest.approx(5.0)
    expected_pair_count = sum(
        sequence[index : index + 2] == "AA" for index in range(len(sequence) - 1)
    )
    assert matched["static_motif.pair.count"] == float(expected_pair_count)
    assert matched["static_motif.absent.count"] == 0.0
    assert matched["static_available_geometry.ser_his_distance_angstrom"] is True
    assert matched["static_missing_geometry.ser_his_distance_angstrom"] is False
    assert matched["static_provenance"]["feature_set_id"] == stored[0].id
    assert matched["static_provenance"]["record_type"] == "computational_prediction"
    assert matched["static_provenance"]["experimental_validation"] is False
    assert matched["static_feature_names"]
    assert by_protein[proteins[1].id]["structure"]["static_feature_names"] == []

    observations = (
        db.query(DatasetObservation)
        .filter(DatasetObservation.dataset_id == dataset.id)
        .all()
    )
    stored_row = next(row for row in observations if row.protein_id == proteins[0].id)
    assert stored_row.structure_features["static_geometry.ser_his_distance_angstrom"] == 5.0
    assert stored_row.structure_features["static_provenance"]["feature_set_id"] == stored[0].id

    matrix, columns = assemble_matrix(rows, blocks=["structure"])
    assert "structure" in columns
    assert matrix["struct_static_geometry.ser_his_distance_angstrom"].iloc[0] == 5.0
    assert matrix["struct_static_motif.absent.count"].iloc[0] == 0.0
    assert pd.isna(matrix["struct_static_geometry.ser_his_distance_angstrom"].iloc[1])
    assert not any("available" in column or "missing" in column for column in matrix.columns)
    assert _digest(sequence) == stored[0].sequence_sha256
