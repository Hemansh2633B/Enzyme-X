"""Integration tests: Phase 3 end-to-end on clearly-labelled SYNTHETIC data.

The synthetic experiments use ``source="synthetic_test"`` and are never
mixed with real datasets (dataset manifests flag ``is_synthetic``).
Values are generated from a known function of protein + conditions so a
real regressor should beat the dummy baseline under sequence-cluster CV.
"""

from __future__ import annotations

import random

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import enzyme_x.database.prediction_models  # noqa: F401
from enzyme_x.api.main import create_app
from enzyme_x.cli.main import app as cli_app
from enzyme_x.config import reset_settings_cache
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.prediction.service import PredictionService

pytest.importorskip("sklearn", reason="scikit-learn not installed (prediction extra)")

AA = "ACDEFGHIKLMNPQRSTVWY"
N_PROTEINS = 16


def _sequence(seed: int) -> str:
    rng = random.Random(seed)
    length = 100 + (seed % 50)
    return "".join(rng.choice(AA) for _ in range(length))


@pytest.fixture()
def synthetic(db, settings):
    """Seed synthetic proteins/publications/experiments + Phase 2 features."""
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    substrate = Substrate(
        name="PET film (synthetic)",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    db.add(substrate)
    publications = []
    for i in range(4):
        pub = Publication(
            doi=f"10.0000/synth.{i}", title=f"Synthetic study {i}", source="synthetic_test"
        )
        db.add(pub)
        publications.append(pub)
    db.flush()

    proteins = []
    counter = 0

    def add_experiment(protein, pub, **kw):
        nonlocal counter
        counter += 1
        defaults = {
            "endpoint": "TPA_concentration",
            "unit": "mM",
            "material_name": "PET film",
            "material_category": "polymer",
            "substrate_id": substrate.id,
            "publication_id": pub.id,
            "source": "synthetic_test",
            "source_record_id": f"synth-{counter}",
            "evidence_status": "experimental",
            "evidence_type": "experimental",
        }
        defaults.update(kw)
        exp = Experiment(protein_id=protein.id, **defaults)
        db.add(exp)
        return exp

    for i in range(N_PROTEINS):
        protein = Protein(
            name=f"SynthPETase{i}",
            sequence=_sequence(4242 + i),
            uniprot_accession=f"SYN{i:06d}",
            source="synthetic_test",
            source_id=f"SYN{i:06d}",
        )
        db.add(protein)
        proteins.append(protein)
    db.flush()

    service = ProteinIntelligenceService(db, settings=settings)
    rng = random.Random(777)
    for i, protein in enumerate(proteins):
        pub = publications[i % 4]
        base = 0.4 + (i % 8) * 0.35
        for temp, ph, dur in ((30.0, 7.0, 24.0), (50.0, 8.0, 48.0)):
            value = base + 0.05 * (temp - 30.0) + 0.3 * (ph - 7.0) + rng.uniform(-0.03, 0.03)
            add_experiment(
                protein,
                pub,
                value=value,
                temperature_c=temp,
                ph=ph,
                duration_value=dur,
                duration_unit="h",
                enzyme_concentration_value=0.5,
                enzyme_concentration_unit="mg/mL",
                conditions={"assay_method": "HPLC"},
                assay_method="HPLC",
            )
        service.analyze_protein(protein.uniprot_accession)
    # Exact replicate of protein 0 / condition A (must be aggregated, n=2).
    add_experiment(
        proteins[0],
        publications[0],
        value=0.45,
        temperature_c=30.0,
        ph=7.0,
        duration_value=24.0,
        duration_unit="h",
        enzyme_concentration_value=0.5,
        enzyme_concentration_unit="mg/mL",
        conditions={"assay_method": "HPLC"},
        assay_method="HPLC",
    )
    # Exclusion probes.
    add_experiment(
        proteins[0], publications[0], endpoint="mass_loss_percent", value=12.0, unit="furlongs"
    )
    add_experiment(
        proteins[0],
        publications[0],
        endpoint="MHET_concentration",
        value=0.3,
        material_category="oligomer",
        material_name="MHET solution",
    )
    add_experiment(proteins[0], publications[0], value=150.0, unit="mg/L")
    add_experiment(proteins[0], publications[0], value=None, value_text="<0.1")
    db.commit()

    # Fixture embeddings (offline) for every synthetic protein.
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
    from enzyme_x.protein_intelligence.embeddings.fixture import FixtureEmbeddingModel

    cfg = EmbeddingModelConfig(
        model_name="fixture-test",
        model_id="enzyme-x/fixture-test-v0",
        device="cpu",
        local_files_only=True,
    )
    for protein in proteins:
        service.generate_embedding(
            protein.uniprot_accession, model=FixtureEmbeddingModel(), config=cfg
        )
    db.commit()
    return {"proteins": proteins, "publications": publications}


@pytest.fixture()
def prediction_service(db, settings, synthetic):
    return PredictionService(db, settings=settings)


# -- dataset engine -------------------------------------------------------------------


def test_build_dataset_eligibility_aggregation_and_exclusions(prediction_service) -> None:
    summary = prediction_service.build_dataset(
        "tpa_release", aggregation="median", embedding_model_name="fixture-test"
    )
    assert summary["status"] == "ready"
    assert summary["is_synthetic"] is True
    # 16 proteins x 2 conditions = 32 aggregated rows (replicate merged).
    assert summary["observation_count"] == 32
    assert summary["protein_count"] == 16
    assert summary["publication_count"] == 4
    assert summary["cluster_count"] == 16
    assert summary["embedding_coverage"] == pytest.approx(1.0)
    reasons = summary["summary"]["exclusion_reasons"]
    assert reasons.get("dimension_mismatch") == 1  # mg/L TPA row
    assert reasons.get("non_numeric_or_missing_value") == 1  # "<0.1" row
    assert reasons.get("material_category_ineligible") == 1  # oligomer MHET row


def test_build_mass_loss_dataset_reports_unknown_unit_exclusion(prediction_service) -> None:
    summary = prediction_service.build_dataset("pet_mass_loss")
    assert summary["status"] == "not_eligible"
    assert summary["summary"]["exclusion_reasons"].get("unknown_unit") == 1


# -- training + registry ----------------------------------------------------------------


def _train_small(service, **overrides):
    kwargs = {
        "target_key": "tpa_release",
        "model_keys": ["dummy_mean", "ridge", "random_forest"],
        "feature_config_ids": [
            "B_descriptors_only",
            "C_embedding_only",
            "E_descriptors_conditions",
        ],
        "split_strategy": "sequence_cluster",
    }
    kwargs.update(overrides)
    return service.train_runs(**kwargs)


def test_training_beats_dummy_and_retains_runs(prediction_service) -> None:
    prediction_service.build_dataset(
        "tpa_release", aggregation="median", embedding_model_name="fixture-test"
    )
    result = _train_small(prediction_service)
    assert result["status"] == "completed"
    runs = result["runs"]
    assert len(runs) == 9
    assert all(r["status"] == "completed" for r in runs)
    dummy_rmse = min(r["oof_metrics"]["rmse"] for r in runs if r["model_key"] == "dummy_mean")
    learned_rmse = min(
        r["oof_metrics"]["rmse"] for r in runs if r["model_key"] in {"ridge", "random_forest"}
    )
    assert learned_rmse < dummy_rmse


def test_locked_test_never_used_for_selection(prediction_service) -> None:
    prediction_service.build_dataset(
        "tpa_release", aggregation="median", embedding_model_name="fixture-test"
    )
    result = prediction_service.train_runs(
        target_key="tpa_release",
        model_keys=["ridge"],
        feature_config_ids=["E_descriptors_conditions"],
        split_strategy="sequence_cluster",
        locked_test_fraction=0.25,
        evaluate_locked_test=True,
    )
    assert result["status"] == "completed"
    run = result["runs"][0]
    assert run["status"] == "completed"
    # Locked metrics are reported (post-training) but flagged unused for selection.
    assert run["locked_test_metrics"] is not None
    champion = prediction_service.select_champion("tpa_release", metric="rmse")
    assert champion["selection"]["locked_test_used"] is False


def test_random_split_runs_cannot_be_registered(prediction_service) -> None:
    prediction_service.build_dataset(
        "tpa_release", aggregation="median", embedding_model_name="fixture-test"
    )
    result = prediction_service.train_runs(
        target_key="tpa_release",
        model_keys=["ridge"],
        feature_config_ids=["E_descriptors_conditions"],
        split_strategy="random",
    )
    assert result["warnings"]  # diagnostic warning present
    run_id = result["runs"][0]["id"]
    with pytest.raises(EnzymeXError):
        prediction_service.register_model_from_run(run_id)


def test_champion_lifecycle_and_prediction(prediction_service) -> None:
    prediction_service.build_dataset(
        "tpa_release", aggregation="median", embedding_model_name="fixture-test"
    )
    _train_small(prediction_service)
    champion = prediction_service.select_champion("tpa_release", metric="rmse")
    assert champion["status"] == "champion" and champion["version"] == 1
    first_key = champion["model_key"]

    second = prediction_service.select_champion("tpa_release", metric="mae")
    assert second["status"] == "champion" and second["version"] == 2
    models = {m["model_key"]: m["status"] for m in prediction_service.list_models("tpa_release")}
    assert models[first_key] == "archived"  # history retained, not deleted

    result = prediction_service.predict(
        protein_id="SYN000002",
        target_key="tpa_release",
        conditions={
            "temperature_c": 30.0,
            "ph": 7.0,
            "duration_hours": 24.0,
            "assay_method": "HPLC",
            "material_category": "polymer",
        },
    )
    assert result["unit"] == "mM"
    assert result["interval"]["lower"] <= result["prediction"] <= result["interval"]["upper"]
    assert result["domain"]["status"] in {
        "in_domain",
        "borderline",
        "out_of_domain",
        "insufficient_data",
    }


# -- API + CLI -----------------------------------------------------------------------------


@pytest.fixture()
def api_client(db, session_factory, settings, synthetic):
    app = create_app(settings=settings, session_factory=session_factory)
    return TestClient(app)


def test_api_prediction_flow(api_client) -> None:
    resp = api_client.get("/api/v1/prediction/targets")
    assert resp.status_code == 200
    assert {t["target_key"] for t in resp.json()} >= {"tpa_release"}

    resp = api_client.post(
        "/api/v1/prediction/datasets/build",
        json={"target_key": "tpa_release", "embedding_model_name": "fixture-test"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "ready"

    resp = api_client.post(
        "/api/v1/prediction/training-runs",
        json={
            "target_key": "tpa_release",
            "model_keys": ["dummy_mean", "ridge"],
            "feature_config_ids": ["E_descriptors_conditions"],
            "split_strategy": "sequence_cluster",
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["runs"]) == 2

    resp = api_client.post(
        "/api/v1/prediction/models/champion",
        json={"target_key": "tpa_release", "metric": "rmse"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "champion"

    resp = api_client.post(
        "/api/v1/prediction/predict",
        json={
            "protein_id": "SYN000001",
            "target_key": "tpa_release",
            "conditions": {"temperature_c": 30.0, "ph": 7.0},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["unit"] == "mM" and "prediction" in body and "domain" in body


@pytest.fixture()
def cli_env(monkeypatch, settings, synthetic):
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", str(settings.database_url))
    monkeypatch.setenv("ENZYME_X_ENVIRONMENT", "test")
    reset_settings_cache()
    yield settings
    reset_settings_cache()


def test_cli_prediction_targets_and_audit(cli_env) -> None:
    runner = CliRunner()
    result = runner.invoke(cli_app, ["prediction", "targets"])
    assert result.exit_code == 0, result.output
    assert "tpa_release" in result.output
    result = runner.invoke(cli_app, ["prediction", "audit"])
    assert result.exit_code == 0, result.output
    assert "total_experiments" in result.output
