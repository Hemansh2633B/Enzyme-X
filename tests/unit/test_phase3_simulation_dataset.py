"""Phase 3 simulation snapshot tests using an explicitly synthetic corpus."""

from __future__ import annotations

import random

import pytest

from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.database.prediction_models import DatasetObservation, PredictionDataset
from enzyme_x.prediction.data.builder import load_dataset_rows
from enzyme_x.prediction.service import PredictionService
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
)
from enzyme_x.simulation.features import FEATURE_NAMES, write_phase2_features

AA = "ACDEFGHIKLMNPQRSTVWY"


def _digest(sequence: str) -> str:
    return sequence_sha256(normalize_sequence_for_analysis(sequence))


def _seed_synthetic(db) -> list[Protein]:
    """Create a small corpus; no result here is real-corpus evidence."""

    rng = random.Random(31)
    substrate = Substrate(
        name="PET film (Phase 3 fixture)",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    db.add(substrate)
    publications = [
        Publication(doi=f"10.0000/phase3-{index}", source="synthetic_test") for index in range(3)
    ]
    db.add_all(publications)
    db.flush()
    proteins: list[Protein] = []
    for index in range(3):
        sequence = "".join(rng.choice(AA) for _ in range(120 + index))
        protein = Protein(
            name=f"Phase 3 synthetic PETase {index}",
            uniprot_accession=f"PH3{index:05d}",
            sequence=sequence,
            sequence_length=len(sequence),
            source="synthetic_test",
            source_id=f"phase3-{index}",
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
                source_record_id=f"phase3-experiment-{index}",
                evidence_status="experimental",
                evidence_type="experimental",
            )
        )
        proteins.append(protein)
    db.commit()
    return proteins


def _extraction(value: float | None) -> dict:
    features = dict.fromkeys(FEATURE_NAMES)
    availability = dict.fromkeys(FEATURE_NAMES, False)
    masks = dict.fromkeys(FEATURE_NAMES, True)
    if value is not None:
        features["stability.delta_g"] = value
        availability["stability.delta_g"] = True
        masks["stability.delta_g"] = False
    return {
        "features": features,
        "availability": availability,
        "masks": masks,
        "metadata": {"engine": "fixture", "frame_count": 0},
        "warnings": [],
    }


def _build(db, settings):
    return PredictionService(db, settings=settings).build_dataset("tpa_release")


def test_digest_matched_simulation_snapshot_provenance_and_coverage(db, settings) -> None:
    proteins = _seed_synthetic(db)
    matching = write_phase2_features(
        db,
        protein_id=proteins[0].id,
        sequence_sha256=_digest(proteins[0].sequence),
        extraction=_extraction(0.0),
        engine="fixture",
    )
    # A different digest for the same protein must never be joined.
    write_phase2_features(
        db,
        protein_id=proteins[1].id,
        sequence_sha256="0" * 64,
        extraction=_extraction(99.0),
        engine="fixture",
    )
    # A computational row cannot smuggle in experimental provenance.
    rejected = write_phase2_features(
        db,
        protein_id=proteins[2].id,
        sequence_sha256=_digest(proteins[2].sequence),
        extraction=_extraction(7.0),
        engine="fixture",
    )
    rejected.metadata_ = {**rejected.metadata_, "record_type": "experimental"}
    db.commit()

    summary = _build(db, settings)
    assert summary["simulation_coverage"] == pytest.approx(1 / 3)
    assert summary["summary"]["simulation"]["rows_with_values"] == 1
    assert summary["summary"]["simulation"]["rejected_feature_sets"] == 1
    assert summary["summary"]["simulation"]["experimental_validation"] is False

    dataset = db.get(PredictionDataset, summary["id"])
    rows = load_dataset_rows(db, settings, dataset)
    by_protein = {row["protein_id"]: row for row in rows}
    matched = by_protein[proteins[0].id]
    assert matched["simulation"]["sim_stability.delta_g"] == 0.0
    assert matched["simulation"]["sim_available_stability.delta_g"] is True
    assert matched["simulation"]["sim_missing_stability.delta_g"] is False
    assert matched["simulation_provenance"]["feature_set_id"] == matching.id
    assert matched["simulation_provenance"]["feature_set_sequence_sha256"] == _digest(
        proteins[0].sequence
    )
    for protein in proteins[1:]:
        row = by_protein[protein.id]
        assert all(row["simulation"].get(f"sim_{name}") is None for name in FEATURE_NAMES)
        assert row["simulation_provenance"]["feature_set_id"] is None
    assert by_protein[proteins[2].id]["simulation_provenance"]["status"] == "invalid"

    observations = (
        db.query(DatasetObservation).filter(DatasetObservation.dataset_id == dataset.id).all()
    )
    stored = next(obs for obs in observations if obs.protein_id == proteins[0].id)
    assert stored.simulation_features["provenance"]["feature_set_id"] == matching.id
    assert stored.simulation_features["features"]["stability.delta_g"] == 0.0


def test_pre_wp1_observation_is_all_missing_not_backfilled(db, settings) -> None:
    proteins = _seed_synthetic(db)
    write_phase2_features(
        db,
        protein_id=proteins[0].id,
        sequence_sha256=_digest(proteins[0].sequence),
        extraction=_extraction(3.0),
        engine="fixture",
    )
    summary = _build(db, settings)
    dataset = db.get(PredictionDataset, summary["id"])
    # Simulate an old database fallback row and remove the artifact preference.
    dataset.artifact_path = None
    for observation in dataset.observations:
        observation.simulation_features = {}
    db.commit()

    rows = load_dataset_rows(db, settings, dataset)
    assert len(rows) == 3
    for row in rows:
        assert all(row["simulation"].get(f"sim_{name}") is None for name in FEATURE_NAMES)
        assert not row["simulation_provenance"].get("feature_set_id")
