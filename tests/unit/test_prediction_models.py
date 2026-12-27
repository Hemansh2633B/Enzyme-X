"""Unit tests: model catalog, pipelines, metrics, conformal, domain (Phase 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from enzyme_x.prediction.domain.applicability import (
    BORDERLINE,
    IN_DOMAIN,
    INSUFFICIENT,
    OUT_OF_DOMAIN,
    assess_domain,
    build_domain_reference,
)
from enzyme_x.prediction.evaluation.metrics import (
    per_group_metrics,
    regression_metrics,
    residual_analysis,
)
from enzyme_x.prediction.features.matrix import assemble_matrix, split_columns
from enzyme_x.prediction.models.catalog import create_estimator, list_model_specs
from enzyme_x.prediction.models.pipelines import build_pipeline, safe_pca_components
from enzyme_x.prediction.uncertainty.conformal import (
    apply_interval,
    conformal_half_width,
    per_group_coverage,
)

requires_sklearn = pytest.mark.skipif(
    __import__("importlib").util.find_spec("sklearn") is None,
    reason="scikit-learn not installed (prediction extra)",
)


@requires_sklearn
def test_catalog_core_models_available() -> None:
    keys = {s.key for s in list_model_specs()}
    assert {
        "dummy_mean",
        "dummy_median",
        "ridge",
        "elastic_net",
        "random_forest",
        "extra_trees",
        "svr",
        "hist_gradient_boosting",
        "gaussian_process",
    } <= keys
    assert create_estimator("ridge").__class__.__name__ == "Ridge"


def test_unknown_model_rejected() -> None:
    with pytest.raises(Exception) as excinfo:  # noqa: B017 - EnzymeXError family
        create_estimator("definitely_not_a_model")
    assert "unknown model" in str(excinfo.value)


@requires_sklearn
def test_pipeline_imputes_and_encodes_unseen_categories() -> None:
    X = pd.DataFrame(
        {
            "cond_temperature_c": [30.0, np.nan, 50.0, 40.0],
            "cond_assay_method": ["HPLC", "UV", None, "HPLC"],
        }
    )
    y = np.array([1.0, 2.0, 3.0, 2.5])
    pipeline = build_pipeline(
        "ridge",
        numeric_cols=["cond_temperature_c"],
        categorical_cols=["cond_assay_method"],
        seed=1,
    )
    pipeline.fit(X, y)
    # Unseen category + missing numeric must not crash (handle_unknown=ignore).
    pred = pipeline.predict(
        pd.DataFrame({"cond_temperature_c": [np.nan], "cond_assay_method": ["NEVER_SEEN"]})
    )
    assert np.isfinite(pred[0])


@requires_sklearn
def test_preprocessing_statistics_come_from_training_fold_only() -> None:
    """Imputer median must equal the *training* median, not the full-data one."""
    train = pd.DataFrame({"desc_a": [0.0, 10.0, np.nan]})
    pipeline = build_pipeline("ridge", numeric_cols=["desc_a"], categorical_cols=[], seed=1)
    pipeline.fit(train, np.array([0.0, 1.0, 0.5]))
    imputer = pipeline.named_steps["preprocess"].named_transformers_["num"].named_steps["imputer"]
    assert imputer.statistics_[0] == pytest.approx(5.0)  # train median, not global


def test_safe_pca_components_bounds() -> None:
    assert safe_pca_components(1280, 100) == 32
    assert safe_pca_components(16, 100) is None
    assert safe_pca_components(1280, 3) == 2
    assert safe_pca_components(1280, 2) is None


def test_assemble_matrix_blocks_and_split() -> None:
    rows = [
        {
            "conditions": {"temperature_c": 30.0, "assay_method": "HPLC"},
            "descriptors": {"molecular_weight": 100.0, "phobic_fraction": None},
            "embedding": np.array([0.1, 0.2, 0.3]),
            "structure": {"structure_coverage": 0.9},
        },
        {
            "conditions": {"temperature_c": 50.0, "assay_method": "UV"},
            "descriptors": {"molecular_weight": 200.0, "phobic_fraction": 0.4},
            "embedding": None,
            "structure": {},
        },
    ]
    X, blocks = assemble_matrix(
        rows,
        blocks=["conditions", "descriptors", "embedding", "structure"],
        descriptor_names=["molecular_weight"],
        embedding_dim=3,
    )
    assert "cond_temperature_c" in X.columns
    assert "desc_molecular_weight" in X.columns
    assert blocks["embedding"] == ["emb_0", "emb_1", "emb_2"]
    assert np.isnan(X.loc[1, "emb_0"])  # missing embedding stays missing (NaN)
    cols = split_columns(blocks)
    assert "cond_assay_method" in cols["categorical"]
    assert "cond_temperature_c" in cols["numeric"]


def test_regression_metrics_known_values() -> None:
    metrics = regression_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 5.0])
    assert metrics["n"] == 4
    assert metrics["mae"] == pytest.approx(0.25)
    assert metrics["rmse"] == pytest.approx(0.5)
    assert metrics["bias"] == pytest.approx(0.25)
    assert metrics["spearman"] == pytest.approx(1.0)
    assert metrics["r2"] == pytest.approx(0.8)


def test_metrics_constant_target_r2_is_none() -> None:
    metrics = regression_metrics([2.0, 2.0, 2.0], [2.0, 2.0, 2.0])
    assert metrics["r2"] is None  # undefined, never faked as 0/1


def test_per_group_and_residuals() -> None:
    groups = ["a", "a", "b", "b"]
    per = per_group_metrics([1, 2, 3, 4], [1, 2, 3, 6], groups)
    assert per["a"]["mae"] == pytest.approx(0.0)
    assert per["b"]["mae"] == pytest.approx(1.0)
    res = residual_analysis([1.0, 2.0, 3.0], [1.5, 2.0, 2.0])
    assert res["n"] == 3 and res["median"] == pytest.approx(0.0)


def test_conformal_half_width_and_coverage() -> None:
    y_true = np.arange(20, dtype=float)
    y_pred = y_true + 0.1  # constant |residual| = 0.1
    result = conformal_half_width(y_true, y_pred, alpha=0.1)
    assert result["half_width"] == pytest.approx(0.1, abs=1e-9)
    assert result["empirical_coverage_at_q"] == pytest.approx(1.0)
    lower, upper = apply_interval(5.0, result["half_width"])
    assert lower == pytest.approx(4.9) and upper == pytest.approx(5.1)
    coverage = per_group_coverage(y_true, y_pred, ["g"] * 20, result["half_width"])
    assert coverage["g"]["coverage"] == pytest.approx(1.0)


def test_domain_assessment_statuses() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "desc_a": rng.normal(0, 1, 50),
            "emb_0": rng.normal(0, 1, 50),
            "emb_1": rng.normal(0, 1, 50),
        }
    )
    reference = build_domain_reference(
        X, embedding_cols=["emb_0", "emb_1"], y=X["desc_a"].to_numpy()
    )
    base = {"desc_a": 0.0, "__embedding__": np.array([0.0, 0.0])}
    assert assess_domain(base, reference, expected_numeric=["desc_a"])["status"] == IN_DOMAIN
    far = {"desc_a": 0.0, "__embedding__": np.array([50.0, 50.0])}
    assert assess_domain(far, reference, expected_numeric=["desc_a"])["status"] == OUT_OF_DOMAIN
    edge = {"desc_a": float(X["desc_a"].max()) * 1.05, "__embedding__": np.array([0.0, 0.0])}
    assert assess_domain(edge, reference, expected_numeric=["desc_a"])["status"] in (
        BORDERLINE,
        OUT_OF_DOMAIN,
    )
    # No embedding and no observed numeric features -> insufficient, never in_domain.
    empty = {"desc_a": None, "__embedding__": None}
    assert assess_domain(empty, reference, expected_numeric=["desc_a"])["status"] == INSUFFICIENT


def test_split_columns_classifies_all_categorical_conditions() -> None:
    """Regression (Kaggle Stage 4): cond_material_form='amorphous' was
    classified numeric because the legacy suffix list missed
    morphology/material_form, crashing the median imputer."""
    from enzyme_x.prediction.data.conditions import CONDITION_CATEGORICAL_FEATURES

    rows = [
        {
            "conditions": {
                "temperature_c": 30.0,
                "material_form": "amorphous",
                "morphology": "powder",
                "assay_method": "HPLC",
            },
            "descriptors": {},
            "embedding": None,
            "structure": {},
        }
    ]
    X, blocks = assemble_matrix(rows, blocks=["conditions"])
    cols = split_columns(blocks)
    for name in CONDITION_CATEGORICAL_FEATURES:
        assert f"cond_{name}" in cols["categorical"], name
        assert f"cond_{name}" not in cols["numeric"], name
    assert "cond_temperature_c" in cols["numeric"]
    # And the numeric bucket must contain no string values.
    for col in cols["numeric"]:
        assert not any(isinstance(v, str) for v in X[col].tolist())
