"""Phase 5/6 tests: new regressors, reproducible search, Pareto acquisition."""

from __future__ import annotations

import numpy as np
import pytest

from enzyme_x.active_learning.acquisition.functions import rank_candidates
from enzyme_x.active_learning.acquisition.pareto import pareto_layers, select_pareto_batch
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.prediction.models.catalog import create_estimator, list_model_specs
from enzyme_x.prediction.models.search import run_randomized_search


def test_new_regressors_in_catalog_and_fit() -> None:
    keys = {s.key for s in list_model_specs()}
    assert {"bayesian_ridge", "mlp_regressor", "voting_ensemble"} <= keys
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    y = x[:, 0] * 2 - x[:, 1]
    for key in ("bayesian_ridge", "voting_ensemble"):
        est = create_estimator(key, seed=0)
        est.fit(x, y)
        assert est.predict(x[:3]).shape == (3,)


def test_randomized_search_is_reproducible_and_records_trials() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(80, 3))
    y = x[:, 0] + 0.1 * rng.normal(size=80)
    first = run_randomized_search("ridge", x, y, n_iter=4, seed=7, cv=3)
    second = run_randomized_search("ridge", x, y, n_iter=4, seed=7, cv=3)
    assert first["best_params"] == second["best_params"]
    assert first["best_score"] == second["best_score"]
    assert len(first["trials"]) == 4
    assert first["n_train"] == 80


def test_search_rejects_unregistered_space() -> None:
    with pytest.raises(EnzymeXError):
        run_randomized_search("svr", np.zeros((5, 2)), np.zeros(5), n_iter=1)


def test_pareto_layers_orders_dominance() -> None:
    objectives = {
        "a": {"u": 1.0, "n": 1.0},
        "b": {"u": 0.5, "n": 0.5},
        "c": {"u": 1.0, "n": 0.2},
    }
    layers = pareto_layers(objectives, keys=["u", "n"])
    assert layers[0] == ["a", "c"] or layers[0] == ["a"]
    assert "b" not in layers[0]
    selected, details = select_pareto_batch(objectives, batch_size=2, keys=["u", "n"])
    assert selected[0] == "a"
    assert details["front_ranks"]["a"] == 0
    assert details["front_ranks"]["b"] > 0


def test_rank_candidates_pareto_strategy() -> None:
    candidates = [
        {
            "protein_id": "p1",
            "components": {
                "uncertainty": 0.9,
                "novelty": 0.1,
                "disagreement": 0.5,
                "scarcity": 0.5,
                "gap_relevance": 0.5,
            },
            "combined_score": 0.5,
        },
        {
            "protein_id": "p2",
            "components": {
                "uncertainty": 0.1,
                "novelty": 0.9,
                "disagreement": 0.5,
                "scarcity": 0.5,
                "gap_relevance": 0.5,
            },
            "combined_score": 0.5,
        },
        {
            "protein_id": "p3",
            "components": {
                "uncertainty": 0.1,
                "novelty": 0.1,
                "disagreement": 0.1,
                "scarcity": 0.1,
                "gap_relevance": 0.1,
            },
            "combined_score": 0.1,
        },
    ]
    selected = rank_candidates(candidates, strategy="pareto", batch_size=2)
    assert {c["protein_id"] for c in selected} == {"p1", "p2"}
    assert all("pareto_rank" in c for c in selected)
