"""WP1: a dataset as versioned, checksummed files — and tamper-evident on the way back in.

Synthetic corpus (``source="synthetic_test"``), so nothing here is a scientific result: the point
is that the artifacts are complete, honest about what they lack, and refusable when altered.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.protein_intelligence.service import ProteinIntelligenceService
from enzyme_x.reproducibility.artifacts import (
    ArtifactError,
    export_dataset_artifacts,
    load_artifacts,
    pyarrow_problem,
    verify_artifacts,
)

AA = "ACDEFGHIKLMNPQRSTVWY"
N_PROTEINS = 16

# pyarrow ships in the optional ``artifacts`` extra, so the default parquet table only exists when
# it is installed *and* usable (pyarrow needs NumPy >= 2). These tests exercise what this
# environment can actually write instead of assuming it.
HAVE_PYARROW = pyarrow_problem() is None
TABLE_FORMAT = "parquet" if HAVE_PYARROW else "csv"
TABLE_NAME = f"observations.{TABLE_FORMAT}"


def _sequence(seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(AA) for _ in range(100 + seed % 40))


@pytest.fixture()
def synthetic_dataset(db, settings):
    """Seed a small labelled-synthetic corpus and build one ``tpa_release`` dataset."""
    from enzyme_x.prediction.service import PredictionService

    substrate = Substrate(
        name="PET film (synthetic)",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    db.add(substrate)
    publications = [
        Publication(
            doi=f"10.0000/wp1.{i}", title=f"Synthetic WP1 study {i}", source="synthetic_test"
        )
        for i in range(3)
    ]
    db.add_all(publications)
    db.flush()

    proteins = [
        Protein(
            name=f"SynthWP1_{i}",
            sequence=_sequence(900 + i),
            uniprot_accession=f"WP1{i:05d}",
            source="synthetic_test",
            source_id=f"WP1{i:05d}",
        )
        for i in range(N_PROTEINS)
    ]
    db.add_all(proteins)
    db.flush()

    service = ProteinIntelligenceService(db, settings=settings)
    rng = random.Random(31)
    counter = 0
    for index, protein in enumerate(proteins):
        publication = publications[index % len(publications)]
        base = 0.4 + (index % 5) * 0.3
        for temperature, ph, duration in ((30.0, 7.0, 24.0), (55.0, 8.0, 48.0)):
            counter += 1
            value = base + 0.02 * (temperature - 30.0) + 0.2 * (ph - 7.0) + rng.uniform(-0.02, 0.02)
            db.add(
                Experiment(
                    protein_id=protein.id,
                    publication_id=publication.id,
                    substrate_id=substrate.id,
                    endpoint="TPA_concentration",
                    value=value,
                    unit="mM",
                    material_name="PET film",
                    material_category="polymer",
                    temperature_c=temperature,
                    ph=ph,
                    duration_value=duration,
                    duration_unit="h",
                    enzyme_concentration_value=0.5,
                    enzyme_concentration_unit="mg/mL",
                    conditions={"assay_method": "HPLC"},
                    assay_method="HPLC",
                    source="synthetic_test",
                    source_record_id=f"wp1-{counter}",
                    evidence_status="experimental",
                    evidence_type="experimental",
                )
            )
        service.analyze_protein(protein.uniprot_accession)
    db.commit()

    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
    from enzyme_x.protein_intelligence.embeddings.fixture import FixtureEmbeddingModel

    config = EmbeddingModelConfig(
        model_name="fixture-test",
        model_id="enzyme-x/fixture-test-v0",
        device="cpu",
        local_files_only=True,
    )
    for protein in proteins:
        service.generate_embedding(
            protein.uniprot_accession, model=FixtureEmbeddingModel(), config=config
        )
    db.commit()

    summary = PredictionService(db, settings=settings).build_dataset(
        "tpa_release", aggregation="median", embedding_model_name="fixture-test"
    )
    assert summary["status"] == "ready"
    return summary


def test_export_writes_four_checksummed_files(synthetic_dataset, db, settings, tmp_path) -> None:
    bundle = tmp_path / "bundle"
    manifest = export_dataset_artifacts(
        db, settings, synthetic_dataset["id"], bundle, table_format=TABLE_FORMAT
    )

    names = {path.name for path in bundle.iterdir()}
    assert names == {"dataset.npz", TABLE_NAME, "manifest.json", "datasheet.md"}
    assert manifest["schema"] == "enzyme-x.dataset-artifacts/1"
    assert manifest["table_format"] == TABLE_FORMAT
    assert manifest["counts"]["observations"] == synthetic_dataset["observation_count"]
    assert {entry["name"] for entry in manifest["files"]} == names - {"manifest.json"}
    for entry in manifest["files"]:
        assert len(entry["sha256"]) == 64 and entry["bytes"] > 0
    assert verify_artifacts(bundle)["ok"] is True


def test_the_npz_round_trips_without_pickle(synthetic_dataset, db, settings, tmp_path) -> None:
    bundle = tmp_path / "bundle"
    export_dataset_artifacts(
        db, settings, synthetic_dataset["id"], bundle, table_format=TABLE_FORMAT
    )
    payload = load_artifacts(bundle)
    arrays = payload["npz"]
    assert arrays["y"].dtype == np.float64
    assert arrays["conditions_numeric"].shape == (synthetic_dataset["observation_count"], 5)
    assert arrays["descriptors"].dtype == np.float64
    assert arrays["embeddings"].dtype == np.float32
    assert arrays["embeddings"].shape[1] == synthetic_dataset["embedding_dim"]
    assert not np.isnan(arrays["y"]).any()
    # The table and the matrix describe the same rows.
    assert len(payload["table"]) == arrays["y"].shape[0]
    for row, value in zip(payload["table"], arrays["y"], strict=True):
        assert float(row["y"]) == pytest.approx(float(value))


def test_the_datasheet_says_synthetic_and_names_the_gates(
    synthetic_dataset, db, settings, tmp_path
) -> None:
    bundle = tmp_path / "bundle"
    manifest = export_dataset_artifacts(
        db, settings, synthetic_dataset["id"], bundle, table_format=TABLE_FORMAT
    )
    text = (bundle / "datasheet.md").read_text(encoding="utf-8")
    assert "SYNTHETIC — not a scientific dataset" in text
    assert manifest["scientific_use"] is False
    assert "Gates were **not** relaxed for this export." in text
    assert "locked-test partition" in text
    assert manifest["dataset"]["eligibility"]["thresholds"]["min_sequence_clusters"] == 3


def test_tampering_is_detected_and_loading_refuses(
    synthetic_dataset, db, settings, tmp_path
) -> None:
    bundle = tmp_path / "bundle"
    export_dataset_artifacts(
        db, settings, synthetic_dataset["id"], bundle, table_format=TABLE_FORMAT
    )
    target = bundle / TABLE_NAME
    target.write_bytes(target.read_bytes() + b"\x00")
    report = verify_artifacts(bundle)
    assert report["ok"] is False
    assert any(f"checksum mismatch for {TABLE_NAME}" in issue for issue in report["issues"])
    with pytest.raises(ArtifactError, match="failed verification"):
        load_artifacts(bundle)


def test_a_pickled_npz_is_rejected(synthetic_dataset, db, settings, tmp_path) -> None:
    bundle = tmp_path / "bundle"
    export_dataset_artifacts(
        db, settings, synthetic_dataset["id"], bundle, table_format=TABLE_FORMAT
    )
    # Re-write the NPZ with an object array, then update the manifest so only the pickle is wrong.
    np.savez_compressed(
        bundle / "dataset.npz", y=np.array([{"a": 1}], dtype=object), row_index=np.array([0])
    )
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    import hashlib

    digest = hashlib.sha256((bundle / "dataset.npz").read_bytes()).hexdigest()
    for entry in manifest["files"]:
        if entry["name"] == "dataset.npz":
            entry["sha256"] = digest
            entry["bytes"] = (bundle / "dataset.npz").stat().st_size
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = verify_artifacts(bundle)
    assert report["ok"] is False
    assert any("not loadable without pickle" in issue for issue in report["issues"])


@pytest.mark.skipif(HAVE_PYARROW, reason="pyarrow is installed, so the refusal cannot be exercised")
def test_parquet_without_pyarrow_names_the_extra_instead_of_writing_something_else(
    synthetic_dataset, db, settings, tmp_path
) -> None:
    bundle = tmp_path / "bundle"
    with pytest.raises(ArtifactError, match=r"pyarrow cannot be used here.*artifacts"):
        export_dataset_artifacts(
            db, settings, synthetic_dataset["id"], bundle, table_format="parquet"
        )
    assert not (bundle / "observations.parquet").exists(), "no half-written table on refusal"


def test_csv_fallback_is_declared_not_hidden(synthetic_dataset, db, settings, tmp_path) -> None:
    bundle = tmp_path / "bundle"
    manifest = export_dataset_artifacts(
        db, settings, synthetic_dataset["id"], bundle, table_format="csv"
    )
    assert manifest["table_format"] == "csv"
    assert (bundle / "observations.csv").exists()
    assert "`observations.csv`" in (bundle / "datasheet.md").read_text(encoding="utf-8")
    assert verify_artifacts(bundle)["ok"] is True
    assert len(load_artifacts(bundle)["table"]) == manifest["counts"]["observations"]


def test_an_unknown_dataset_is_an_error(db, settings, tmp_path) -> None:
    with pytest.raises(ArtifactError, match="unknown dataset id"):
        export_dataset_artifacts(db, settings, "no-such-dataset", Path(tmp_path / "b"))
