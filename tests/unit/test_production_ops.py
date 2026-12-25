"""Phase 7 operations tests: integrity checks, backup/restore round-trip,
reproducibility bundles, version single-sourcing, packaging metadata."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest
from sqlalchemy import text

import enzyme_x
from enzyme_x.config import Settings
from enzyme_x.database.backup import backup_database, restore_database
from enzyme_x.database.integrity import run_integrity_checks
from enzyme_x.database.models import Base, Experiment, Protein
from enzyme_x.database.prediction_models import (
    DatasetObservation,
    PredictionDataset,
    PredictionTarget,
    TrainingRun,
)
from enzyme_x.database.session import create_engine_and_sessionmaker
from enzyme_x.reproducibility.bundle import build_run_bundle, verify_run_bundle

ROOT = Path(__file__).resolve().parents[2]
AA = "ACDEFGHIKLMNPQRSTVWY"


def _protein(accession: str = "P80001") -> Protein:
    return Protein(
        name=f"Ops {accession}",
        uniprot_accession=accession,
        sequence=AA * 8,
        sequence_length=len(AA) * 8,
        source="synthetic_test",
        source_id=f"ops-{accession}",
    )


# -- integrity -------------------------------------------------------------------


def test_integrity_clean_database(db, settings) -> None:
    report = run_integrity_checks(db, settings.data_dir)
    assert report["status"] == "ok", report
    assert report["checks_run"] >= 15


def test_integrity_detects_orphan_experiment(db, settings) -> None:
    db.execute(text("PRAGMA foreign_keys=OFF"))
    db.add(
        Experiment(
            protein_id="missing-protein-id",
            endpoint="TPA_concentration",
            value=1.0,
            unit="mM",
            material_category="polymer",
            source="synthetic_test",
            source_record_id="orphan-1",
            evidence_type="experimental",
        )
    )
    db.commit()
    db.execute(text("PRAGMA foreign_keys=ON"))
    report = run_integrity_checks(db, settings.data_dir)
    assert report["status"] == "issues_found"
    failed = {c["name"] for c in report["checks"] if not c["ok"]}
    assert "orphans:experiments.protein_id" in failed


# -- backup / restore ---------------------------------------------------------------


@pytest.fixture()
def ops_settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="test",
        data_dir=tmp_path / "opsdata",
        database_url=f"sqlite:///{tmp_path / 'ops.db'}",
    )


def test_backup_restore_roundtrip(ops_settings, tmp_path) -> None:
    engine, factory = create_engine_and_sessionmaker(ops_settings)
    Base.metadata.create_all(engine)
    with factory() as session:
        session.add(_protein())
        session.commit()
        manifest = backup_database(
            ops_settings, tmp_path / "backups" / "enzyme.db", session=session
        )
    assert (
        manifest["sha256"]
        == hashlib.sha256((tmp_path / "backups" / "enzyme.db").read_bytes()).hexdigest()
    )
    assert (tmp_path / "backups" / "enzyme.db.manifest.json").exists()

    with factory() as session:
        session.query(Protein).delete()
        session.commit()
        assert session.query(Protein).count() == 0

    engine.dispose()  # restore replaces the file; drop pooled connections first
    engine2, factory2 = create_engine_and_sessionmaker(ops_settings)
    report = restore_database(
        ops_settings, tmp_path / "backups" / "enzyme.db", session_factory=factory2
    )
    engine2.dispose()
    assert report["smoke_check"]["proteins"] == 1
    assert report["safety_copy"] is not None
    assert Path(report["safety_copy"]).exists()


def test_restore_rejects_tampered_backup(ops_settings, tmp_path) -> None:
    engine, factory = create_engine_and_sessionmaker(ops_settings)
    Base.metadata.create_all(engine)
    with factory() as session:
        session.add(_protein("P80002"))
        session.commit()
        backup_database(ops_settings, tmp_path / "b.db", session=session)
    tampered = tmp_path / "b.db"
    data = tampered.read_bytes()
    tampered.write_bytes(data[:100] + b"X" + data[101:])
    with pytest.raises(Exception, match="checksum"):
        restore_database(ops_settings, tampered, session_factory=factory)
    engine.dispose()


# -- reproducibility bundle ------------------------------------------------------------


@pytest.fixture()
def bundle_run(db, settings):
    db.add(
        PredictionTarget(
            target_key="tpa_release",
            name="TPA release",
            dimension="tpa_concentration",
            canonical_unit="mM",
        )
    )
    db.flush()
    dataset = PredictionDataset(target_key="tpa_release", version=3, status="ready")
    db.add(dataset)
    db.flush()
    protein = _protein("P80003")
    db.add(protein)
    db.flush()
    db.add(
        DatasetObservation(
            dataset_id=dataset.id,
            row_index=0,
            protein_id=protein.id,
            replicate_group_key="g1",
            value_normalized=0.5,
            unit_canonical="mM",
            aggregation="mean",
        )
    )
    run = TrainingRun(
        run_key="run-bundle-1",
        target_key="tpa_release",
        dataset_id=dataset.id,
        model_key="rf-bundle",
        feature_config_id="feat-v1",
        split_strategy="group_kfold",
        seed=7,
        status="completed",
    )
    db.add(run)
    db.commit()
    return run


def test_bundle_build_and_verify(db, settings, bundle_run) -> None:
    bundle = build_run_bundle(db, settings, bundle_run.id)
    assert bundle["schema"] == "enzyme-x/research-bundle@1"
    assert bundle["run"]["seed"] == 7
    assert bundle["run"]["feature_config_id"] == "feat-v1"
    assert bundle["dataset"]["version"] == 3
    assert bundle["enzyme_x_version"] == enzyme_x.__version__
    assert "packages" in bundle["environment"]

    report = verify_run_bundle(db, settings, bundle)
    assert report["replayable"] is True, report
    assert report["exact"] is False  # honest: numerically similar, not bit-exact

    tampered = json.loads(json.dumps(bundle))
    tampered["dataset"]["artifact_checksum"] = "f" * 64
    bad = verify_run_bundle(db, settings, tampered)
    assert bad["replayable"] is False
    assert any("checksum" in i or "drift" in i for i in bad["issues"])


# -- version single-sourcing + packaging ----------------------------------------------


def test_version_single_source() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    frontend = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert project["version"] == frontend["version"] == enzyme_x.get_version()
    assert enzyme_x._FALLBACK_VERSION == project["version"]


def test_packaging_metadata_and_extras() -> None:
    raw = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = raw["project"]
    assert project["name"] == "enzyme-x"
    assert raw["build-system"]["build-backend"] == "hatchling.build"
    assert project["scripts"]["enzyme-x"] == "enzyme_x.cli.main:app"
    extras = project["optional-dependencies"]
    for profile in (
        "protein",
        "structure",
        "prediction",
        "modeling",
        "research",
        "dashboard",
        "postgres",
        "all",
        "full",
        "dev",
    ):
        assert profile in extras, f"missing extra: {profile}"
    # `all` must be a superset of the specialised profiles' headline deps.
    all_text = " ".join(extras["all"])
    assert "torch" in all_text and "scikit-learn" in all_text and "catboost" in all_text
