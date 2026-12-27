"""Sprint 5 scientific-ML tests: advanced catalogue, multitask, fusion
configurations, chronological splits, leakage audit, conformal audit
methods, applicability-domain signals, Optuna (optional), experiment
manifests/comparison, service + CLI + API integration.

All DB content is SYNTHETIC software-test data (source="synthetic_test")
with relaxed eligibility gates — plumbing evidence only, never science.
"""

from __future__ import annotations

import importlib.util
import random

import numpy as np
import pandas as pd
import pytest

from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.prediction.domain.applicability import assess_domain, build_domain_reference
from enzyme_x.prediction.evaluation.leakage import audit_leakage, audit_rows
from enzyme_x.prediction.features.groups import describe_configuration
from enzyme_x.prediction.models.blending import BlendingRegressor, oof_blend_diagnostics
from enzyme_x.prediction.models.catalog import create_estimator, list_model_specs
from enzyme_x.prediction.models.multitask import MultiTaskHeads
from enzyme_x.prediction.splits.strategies import (
    make_chronological_splits,
    make_holdout_split,
)
from enzyme_x.prediction.uncertainty.conformal import (
    conformal_half_width,
    coverage_report,
    cross_conformal_half_widths,
    group_disjoint_calibration,
)

requires_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn not installed"
)
requires_optuna = pytest.mark.skipif(
    importlib.util.find_spec("optuna") is None, reason="optuna not installed (optuna extra)"
)

AA = "ACDEFGHIKLMNPQRSTVWY"


def _seed_synthetic_dataset(db, *, n_proteins: int = 8, n_pubs: int = 3, tag: str = "45") -> None:
    rng = random.Random(11)
    substrate = Substrate(
        name=f"PET film {tag}",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    db.add(substrate)
    pubs = []
    for i in range(n_pubs):
        pub = Publication(
            doi=f"10.1/sprint45-{tag}-{i}",
            source="synthetic_test",
            publication_year=2019 + i,
        )
        db.add(pub)
        pubs.append(pub)
    db.flush()
    for p in range(n_proteins):
        sequence = "".join(rng.choice(AA) for _ in range(120))
        protein = Protein(
            name=f"Synthetic PETase {p}",
            uniprot_accession=f"SYN45{tag}{p:04d}",
            sequence=sequence,
            sequence_length=len(sequence),
            source="synthetic_test",
            source_id=f"synth45-{tag}-{p}",
        )
        db.add(protein)
        db.flush()
        for j in range(2):
            db.add(
                Experiment(
                    protein_id=protein.id,
                    publication_id=pubs[(p + j) % n_pubs].id,
                    substrate_id=substrate.id,
                    material_name="PET film",
                    material_category="polymer",
                    endpoint="TPA_concentration",
                    value=0.1 * (p + 1) + 0.05 * j,
                    unit="mM",
                    temperature_c=50.0,
                    ph=8.0,
                    duration_value=24.0,
                    duration_unit="h",
                    enzyme_concentration_value=1.0,
                    enzyme_concentration_unit="uM",
                    substrate_properties={"crystallinity_percent": 8.0},
                    conditions={},
                    source="synthetic_test",
                    dataset_version="4.2",
                )
            )
    db.commit()


def _service(db, settings):
    from enzyme_x.prediction.service import PredictionService

    relaxed = settings.model_copy(
        update={
            "prediction_min_observations": 5,
            "prediction_min_proteins": 4,
            "prediction_min_publications": 2,
            "prediction_min_clusters": 3,
        }
    )
    service = PredictionService(db, settings=relaxed)
    service.register_targets()
    return service


# -- catalogue --------------------------------------------------------------------


@requires_sklearn
def test_new_catalogue_models_fit_and_predict() -> None:
    keys = {s.key for s in list_model_specs()}
    assert {
        "kernel_ridge",
        "huber",
        "gaussian_process_matern",
        "stacking_ensemble",
        "blending_ensemble",
        "multi_task_heads",
    } <= keys
    rng = np.random.default_rng(0)
    X = rng.normal(size=(48, 5))
    y = 2 * X[:, 0] + rng.normal(scale=0.2, size=48)
    for key in ("kernel_ridge", "huber", "gaussian_process_matern", "stacking_ensemble"):
        est = create_estimator(key)
        est.fit(X, y)
        assert est.predict(X[:3]).shape == (3,)


@requires_sklearn
def test_blending_oof_weights_and_diagnostics() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4))
    y = X[:, 0] - X[:, 1] + rng.normal(scale=0.2, size=60)
    est = create_estimator("blending_ensemble")
    assert isinstance(est, BlendingRegressor)
    est.fit(X, y)
    assert abs(float(np.sum(est.weights_)) - 1.0) < 1e-9
    assert (est.weights_ >= 0).all()
    diag = oof_blend_diagnostics(est, y)
    assert "oof_blend_mae" in diag and diag["n_oof"] == 60
    spread = est.prediction_spread(X[:5])
    assert spread.shape == (5,)


@requires_sklearn
def test_multi_task_heads_missing_labels_and_units() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 4))
    y_tpa = X[:, 0] * 3 + rng.normal(scale=0.1, size=40)
    y_mhet = X[:, 1] * -1 + rng.normal(scale=0.1, size=40)
    mask_mhet = np.zeros(40, dtype=bool)
    mask_mhet[:2] = True  # only 2 observed -> head must not fit
    mt = MultiTaskHeads({"tpa_release": "ridge", "mhet_release": "ridge"})
    mt.fit(
        X, {"tpa_release": (y_tpa, np.ones(40, dtype=bool)), "mhet_release": (y_mhet, mask_mhet)}
    )
    preds = mt.predict(X[:4])
    assert set(preds) == {"tpa_release"}
    assert mt.head_info_["mhet_release"]["status"] == "insufficient_data"
    assert mt.head_info_["tpa_release"]["unit"] == "umol_per_g_per_h"
    assert "never merged" in mt.summary()["note"]


# -- fusion configurations --------------------------------------------------------


def test_configuration_availability_and_embedding_family() -> None:
    rows = [
        {
            "conditions": {"temperature_c": 50.0},
            "descriptors": {"length": 300},
            "embedding": [0.1] * 16,
            "structure": {"structure_coverage": 0.9},
        }
    ]
    esmc_cfg = describe_configuration("cfg_esmc_only", rows, embedding_model_name="esm2-650m")
    assert esmc_cfg["available"] is False  # embedding spaces are never mixed
    esmc_ok = describe_configuration("cfg_esmc_only", rows, embedding_model_name="esmc-300m")
    assert esmc_ok["available"] is True and esmc_ok["embedding_dim"] == 16
    full = describe_configuration("cfg_full_multimodal", rows, embedding_model_name="esmc-300m")
    assert full["available"] is True
    assert full["block_coverage"]["structure"]["coverage_fraction"] == 1.0


# -- chronological splits -----------------------------------------------------------


def test_chronological_expanding_window() -> None:
    years = np.array([2018, 2019, 2020, 2021, 2021, 2022, -1])
    splits, meta = make_chronological_splits(years)
    assert meta["estimable"] is True and meta["n_unknown_year_rows"] == 1
    for train_idx, test_idx in splits:
        assert max(years[train_idx]) < min(years[test_idx])
        assert -1 not in years[test_idx]
    few, few_meta = make_chronological_splits(np.array([2020, 2021, 2021]))
    assert few == [] and few_meta["estimable"] is False

    holdout, hold_meta = make_holdout_split(7, years, strategy="chronological")
    assert holdout is not None
    assert set(years[holdout[1]].tolist()) == {2022}
    assert hold_meta["holdout_year"] == 2022


# -- leakage audit ---------------------------------------------------------------------


def _row(**kw):
    base = {
        "sequence_sha256": "s1",
        "protein_id": "p1",
        "publication_id": "pub1",
        "cluster_key": "c1",
        "replicate_group_key": "r1",
        "publication_year": 2020,
        "conditions": {},
        "descriptors": {},
    }
    base.update(kw)
    return base


def test_leakage_audit_detects_straddles_and_target_columns() -> None:
    rows = [
        _row(),
        _row(
            sequence_sha256="s2",
            protein_id="p2",
            publication_id="pub2",
            cluster_key="c2",
            replicate_group_key="r2",
        ),
    ]
    clean = audit_leakage(rows, [(np.array([0]), np.array([1]))], strategy="sequence_cluster")
    assert clean["verdict"] == "no_critical_leakage"

    dirty_row = _row(protein_id="p3")  # shares sequence s1 + replicate r1 with train row
    dirty = audit_leakage(
        [rows[0], dirty_row],
        [(np.array([0]), np.array([1]))],
        strategy="sequence_cluster",
        feature_columns=["temperature_c", "value_raw"],
    )
    assert dirty["verdict"] == "leakage_detected"
    checks = {f["check"] for f in dirty["findings"]}
    assert any("sequence" in c and "straddle" in c for c in checks)
    assert "target_leakage_columns" in checks

    dup = audit_rows([_row(), _row(sequence_sha256="s9")])
    assert any(f["check"] == "duplicate_replicate_groups" for f in dup["findings"])


# -- conformal audit methods -----------------------------------------------------------


@requires_sklearn
def test_group_disjoint_conformal_calibration() -> None:
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(3)
    groups = np.array([f"g{i % 8}" for i in range(80)])
    X = rng.normal(size=(80, 4))
    y = X[:, 0] + rng.normal(scale=0.2, size=80)
    res = group_disjoint_calibration(lambda: Ridge(alpha=1.0), X, y, groups, alpha=0.2)
    assert res["estimable"] is True
    assert res["half_width"] is not None and res["half_width"] > 0
    # Corrected-quantile coverage on the calibration set is >= nominal by construction.
    assert res["empirical_coverage_on_calibration"] >= 0.8 - 1e-9

    few = group_disjoint_calibration(lambda: Ridge(), X[:12], y[:12], np.array(["only"] * 12))
    assert few["estimable"] is False


@requires_sklearn
def test_cross_conformal_and_coverage_report() -> None:
    rng = np.random.default_rng(4)
    y = rng.normal(size=90)
    pred = y + rng.normal(scale=0.3, size=90)
    folds = np.array([i % 5 for i in range(90)])
    cross = cross_conformal_half_widths(y, pred, folds, alpha=0.1)
    assert cross["mean_half_width"] is not None and cross["mean_half_width"] > 0
    groups = np.array([f"c{i // 30}" for i in range(90)])
    report = coverage_report(y, pred, cross["mean_half_width"], groups={"cluster": groups})
    assert report["empirical_coverage"] is not None
    assert set(report["per_group"]["cluster"]) == {"c0", "c1", "c2"}
    legacy = conformal_half_width(y, pred, alpha=0.1)
    assert "NOT guaranteed" in legacy["validity_note"]


# -- applicability domain signals --------------------------------------------------------


def test_applicability_domain_new_signals() -> None:
    rng = np.random.default_rng(5)
    emb_cols = [f"emb_{i}" for i in range(12)]
    X = pd.DataFrame(rng.normal(size=(60, 12)), columns=emb_cols)
    X["temperature_c"] = rng.normal(50, 2, size=60)
    y = rng.normal(size=60)
    reference = build_domain_reference(X, embedding_cols=emb_cols, y=y)
    assert reference["embedding"]["mahalanobis"] is not None
    assert reference["embedding"]["knn_reference"] is not None
    centroid_row = {c: float(X[c].mean()) for c in X.columns}
    centroid_row["__embedding__"] = X[emb_cols].mean().tolist()
    assessed = assess_domain(centroid_row, reference)
    assert assessed["status"] == "in_domain"
    assert "mahalanobis_distance" in assessed["embedding"]
    assert "knn_distance" in assessed["embedding"]


# -- optuna --------------------------------------------------------------------------


@requires_sklearn
@requires_optuna
def test_optuna_study_records_trials() -> None:
    from enzyme_x.prediction.models.optuna_search import run_optuna_study

    rng = np.random.default_rng(6)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=["a", "b", "c", "d"])
    y = 2 * X["a"].to_numpy() + rng.normal(scale=0.3, size=60)
    groups = np.array([f"c{i // 10}" for i in range(60)])
    res = run_optuna_study("ridge", X, y, groups, n_trials=5, seed=42)
    assert res["status"] == "completed"
    assert res["best"] is not None and "alpha" in res["best"]["params"]
    assert res["n_trials_recorded"] == 5
    assert any("selection" in w for w in res["warnings"])


@requires_sklearn
@requires_optuna
def test_nested_evaluation_small_data_honest() -> None:
    from enzyme_x.prediction.models.optuna_search import nested_group_evaluation

    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=["a", "b", "c"])
    y = rng.normal(size=30)
    groups = np.array([f"c{i // 10}" for i in range(30)])  # 3 groups
    res = nested_group_evaluation("ridge", X, y, groups, n_trials_inner=2)
    assert res["status"] == "insufficient_data"


# -- service-level integration (synthetic) ----------------------------------------------


@requires_sklearn
def test_service_leakage_benchmark_compare_uncertainty(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    audit = service.leakage_audit("tpa_release")
    assert audit["status"] == "ready"
    assert "verdict" in audit

    bench = service.benchmark_models("tpa_release", n_splits=3)
    assert bench["status"] == "ready"
    evaluated = [b for b in bench["benchmarks"] if b["status"] == "evaluated"]
    assert any(b["model_key"] == "ridge" for b in evaluated)

    trained = service.train_runs(
        target_key="tpa_release",
        model_keys=["ridge"],
        feature_config_ids=["E_descriptors_conditions"],
        split_strategy="sequence_cluster",
        n_splits=3,
    )
    run_id = trained["runs"][0]["id"]
    manifest = service.experiment_manifest(run_id)
    assert manifest["manifest_sha256"]
    assert manifest["config"]["model_key"] == "ridge"
    assert manifest["dataset"]["dataset_checksum"]

    trained2 = service.train_runs(
        target_key="tpa_release",
        model_keys=["ridge"],
        feature_config_ids=["A_conditions_only"],
        split_strategy="sequence_cluster",
        n_splits=3,
        seed=7,
    )
    run2_id = trained2["runs"][0]["id"]
    same = service.compare_runs(run_id, run_id)
    assert same["comparable"] is True and same["champion_promotion_allowed"] is True
    diff = service.compare_runs(run_id, run2_id)
    assert diff["comparable"] is False
    assert "feature_config_id" in diff["differences"]
    assert diff["champion_promotion_allowed"] is False

    uncertainty = service.uncertainty_audit(run_id)
    assert uncertainty["status"] == "ready"
    assert uncertainty["coverage_report"]["empirical_coverage"] is not None


@requires_sklearn
def test_service_chronological_leakage_audit(db, settings) -> None:
    _seed_synthetic_dataset(db, tag="chrono")
    service = _service(db, settings)
    audit = service.leakage_audit("tpa_release", strategy="chronological")
    assert audit["status"] == "ready"
    assert audit["split_metadata"]["strategy"] == "chronological"


# -- CLI + API ------------------------------------------------------------------------------


def test_prediction_cli_sprint5_surface(db, settings, session_factory) -> None:
    from typer.testing import CliRunner

    from enzyme_x.cli.main import app

    runner = CliRunner()
    import os

    env = {
        **os.environ,
        "ENZYME_X_DATA_DIR": str(settings.data_dir),
        "ENZYME_X_DATABASE_URL": str(settings.database_url),
        "ENZYME_X_ENVIRONMENT": "test",
        "PYTHONPATH": "src",
    }
    for argv in (
        ["prediction", "leakage-audit", "--target", "tpa_release"],
        ["prediction", "benchmark", "--target", "tpa_release"],
        ["experiments", "list"],
        ["experiments", "compare", "--help"],
    ):
        result = runner.invoke(app, argv, env=env)
        assert result.exit_code == 0, (argv, result.output[-800:])
    leakage = runner.invoke(
        app, ["prediction", "leakage-audit", "--target", "tpa_release"], env=env
    )
    assert "not_eligible" in leakage.output or "audited" in leakage.output


def test_prediction_api_sprint5_endpoints(session_factory, settings) -> None:
    from fastapi.testclient import TestClient

    from enzyme_x.api.main import create_app

    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    r = client.get("/api/v1/prediction/uncertainty/methods")
    assert r.status_code == 200
    assert any(m["key"] == "group_disjoint_split_conformal" for m in r.json()["methods"])
    r = client.get("/api/v1/prediction/experiments")
    assert r.status_code == 200 and r.json() == []
    r = client.post("/api/v1/prediction/comparisons", json={"run_a": "x", "run_b": "y"})
    assert r.status_code == 404
    r = client.get("/api/v1/prediction/uncertainty/runs/missing")
    assert r.status_code == 404
