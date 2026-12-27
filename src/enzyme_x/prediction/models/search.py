"""Reproducible hyperparameter search (Phase 5).

Search runs **only** on training data supplied by the caller (typically
inside a cross-validation protocol); it must never be pointed at a locked
test set. Every trial is recorded so the search itself is auditable and
replayable. Optuna is intentionally not a hard dependency: this wrapper
uses scikit-learn's ``RandomizedSearchCV`` with fixed seeds and explicit
budgets (`n_iter`), which satisfies the reproducibility requirement
without adding a heavy dependency to the core package. If Optuna is
installed later it can drive the same SEARCH_SPACES with pruning; the
recorded trial history format stays compatible.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.prediction.models.catalog import create_estimator

# Discrete, documented search spaces (small data => small budgets).
SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "ridge": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
    "elastic_net": {
        "alpha": [0.001, 0.01, 0.05, 0.1, 0.5],
        "l1_ratio": [0.1, 0.3, 0.5, 0.8, 0.95],
    },
    "random_forest": {
        "n_estimators": [200, 400],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": [0.3, 0.6, 1.0],
    },
    "extra_trees": {
        "n_estimators": [200, 400],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": [0.3, 0.6, 1.0],
    },
    "hist_gradient_boosting": {
        "learning_rate": [0.03, 0.06, 0.1],
        "max_leaf_nodes": [7, 15, 31],
        "min_samples_leaf": [5, 10, 20],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    "bayesian_ridge": {"alpha_1": [1e-8, 1e-6, 1e-4], "alpha_2": [1e-8, 1e-6, 1e-4]},
}


def run_randomized_search(
    model_key: str,
    x_train: Any,
    y_train: Any,
    *,
    n_iter: int = 12,
    seed: int = 42,
    cv: int = 3,
    scoring: str = "neg_mean_absolute_error",
) -> dict[str, Any]:
    """Run a seeded randomized search on TRAINING data only.

    Returns the best parameters, best CV score, and the complete trial
    history (parameters + CV score per trial). Deterministic for a fixed
    seed and dataset.
    """
    if model_key not in SEARCH_SPACES:
        raise EnzymeXError(
            f"no search space registered for {model_key!r}; choose from {sorted(SEARCH_SPACES)}"
        )
    if n_iter < 1:
        raise EnzymeXError("n_iter must be >= 1")
    from sklearn.model_selection import RandomizedSearchCV

    estimator = create_estimator(model_key, seed=seed)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=SEARCH_SPACES[model_key],
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=seed,
        n_jobs=1,  # bounded: HPC parallelism is orchestrated above this layer
        refit=True,
    )
    search.fit(np.asarray(x_train), np.asarray(y_train))
    results = search.cv_results_
    trials = [
        {
            "trial": int(i),
            "params": {
                k: (float(v) if isinstance(v, float) else v)
                for k, v in results["params"][i].items()
            },
            "mean_test_score": float(results["mean_test_score"][i]),
            "rank": int(results["rank_test_score"][i]),
        }
        for i in range(len(results["params"]))
        if not np.isnan(results["mean_test_score"][i])
    ]
    return {
        "model_key": model_key,
        "seed": seed,
        "n_iter": n_iter,
        "cv": cv,
        "scoring": scoring,
        "best_params": {
            k: (float(v) if isinstance(v, float) else v) for k, v in search.best_params_.items()
        },
        "best_score": float(search.best_score_),
        "trials": trials,
        "n_train": int(len(y_train)),
        "note": (
            "Search was run on training data only; the locked test set must "
            "not be used for model selection."
        ),
    }
