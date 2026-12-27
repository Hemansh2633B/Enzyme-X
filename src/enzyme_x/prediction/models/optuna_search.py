"""Optuna hyperparameter optimisation (Sprint 5C, §20).

Rules enforced by construction:
- The objective scores **group-aware CV on training rows only**. Callers
  pass the modelling rows *after* any locked-test separation; this module
  never sees locked test data.
- Pipelines are rebuilt per fold via ``build_pipeline`` — all learned
  preprocessing stays inside the training fold.
- Trials are seeded (TPE sampler with fixed seed), budgeted
  (``n_trials``/``timeout_seconds``), and recorded verbatim, failures
  included. Intermediate fold scores feed Optuna pruning.
- Optimum-of-CV is *selection*, not unbiased performance estimation:
  :func:`nested_group_evaluation` exists for the honest estimate, and
  small datasets report insufficient-data instead of pretending.

Optuna is an optional dependency (``optuna`` extra). Absence raises a
guided error; the sklearn randomized-search path in ``search.py`` remains
the dependency-free fallback.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.prediction.models.catalog import create_estimator
from enzyme_x.prediction.models.pipelines import build_pipeline, safe_pca_components
from enzyme_x.prediction.splits.strategies import make_cv_splits

# Continuous/discrete search spaces. Kept deliberately small: enormous
# spaces on tiny grouped datasets manufacture selection overfitting.
OPTUNA_SPACES: dict[str, dict[str, Any]] = {
    "ridge": {"alpha": ("loguniform", 1e-3, 1e3)},
    "elastic_net": {
        "alpha": ("loguniform", 1e-4, 1.0),
        "l1_ratio": ("uniform", 0.05, 0.95),
    },
    "random_forest": {
        "n_estimators": ("int", 100, 400),
        "min_samples_leaf": ("int", 1, 8),
        "max_features": ("categorical", [0.3, 0.6, 1.0]),
    },
    "extra_trees": {
        "n_estimators": ("int", 100, 400),
        "min_samples_leaf": ("int", 1, 8),
        "max_features": ("categorical", [0.3, 0.6, 1.0]),
    },
    "hist_gradient_boosting": {
        "learning_rate": ("loguniform", 0.01, 0.3),
        "max_leaf_nodes": ("int", 7, 63),
        "min_samples_leaf": ("int", 3, 30),
        "l2_regularization": ("loguniform", 1e-4, 10.0),
    },
    "bayesian_ridge": {
        "alpha_1": ("loguniform", 1e-9, 1e-3),
        "alpha_2": ("loguniform", 1e-9, 1e-3),
    },
    "mlp_regressor": {
        "alpha": ("loguniform", 1e-4, 10.0),
        "learning_rate_init": ("loguniform", 1e-4, 1e-1),
    },
    "kernel_ridge": {
        "alpha": ("loguniform", 1e-3, 1e2),
        "gamma": ("loguniform", 1e-5, 1.0),
    },
}


def _import_optuna() -> Any:
    try:
        import optuna
    except ImportError as exc:
        raise EnzymeXError(
            "optuna is not installed; install the 'optuna' extra "
            "(uv sync --extra optuna) or use the sklearn randomized search "
            "(enzyme_x.prediction.models.search)"
        ) from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna


def _suggest(trial: Any, model_key: str) -> dict[str, Any]:
    space = OPTUNA_SPACES[model_key]
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "loguniform":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif kind == "uniform":
            params[name] = trial.suggest_float(name, spec[1], spec[2])
        elif kind == "int":
            params[name] = trial.suggest_int(name, int(spec[1]), int(spec[2]))
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec[1]))
    return params


def _estimator_with_params(model_key: str, params: dict[str, Any], seed: int) -> Any:
    estimator = create_estimator(model_key, seed=seed)
    if hasattr(estimator, "set_params"):
        estimator.set_params(**params)
    return estimator


def _fold_mae(
    model_key: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    numeric_cols: list[str],
    categorical_cols: list[str],
    embedding_cols: list[str],
    seed: int,
    trial: Any | None = None,
) -> float:
    from enzyme_x.prediction.models.catalog import MODEL_CATALOG

    spec = MODEL_CATALOG[model_key]
    maes: list[float] = []
    for fold_index, (train_idx, test_idx) in enumerate(splits):
        pca = None
        if embedding_cols and spec.family not in {"tree_ensemble", "boosting"}:
            pca = safe_pca_components(len(embedding_cols), int(len(train_idx)))
        pipeline = build_pipeline(
            model_key,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            embedding_cols=embedding_cols,
            seed=seed,
            pca_components=pca,
        )
        # Swap in the trial-parameterised estimator via set_params so the
        # preprocessing steps stay exactly as the factory built them.
        tuned = _estimator_with_params(model_key, params, seed)
        pipeline = pipeline.set_params(model=tuned)
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        pred = np.asarray(pipeline.predict(X.iloc[test_idx]), dtype=float)
        mae = float(np.mean(np.abs(y[test_idx] - pred)))
        maes.append(mae)
        if trial is not None:
            trial.report(mae, step=fold_index)
            if trial.should_prune():
                raise _Pruned()
    return float(np.mean(maes)) if maes else float("inf")


class _Pruned(Exception):
    pass


def run_optuna_study(
    model_key: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    embedding_cols: list[str] | None = None,
    n_trials: int = 12,
    seed: int = 42,
    timeout_seconds: float | None = None,
    storage: str | None = None,
    strategy: str = "sequence_cluster",
    n_splits: int = 3,
    prune: bool = True,
) -> dict[str, Any]:
    """Run a seeded TPE study scored by group-aware CV MAE on TRAINING rows.

    Returns best params + full trial records (failures included). This is
    a *selection* procedure; the CV optimum is optimistically biased as a
    performance estimate (see :func:`nested_group_evaluation`).
    """
    if model_key not in OPTUNA_SPACES:
        raise EnzymeXError(
            f"no Optuna search space for {model_key!r}; available: {sorted(OPTUNA_SPACES)}"
        )
    optuna = _import_optuna()
    numeric_cols = list(numeric_cols or X.columns.tolist())
    categorical_cols = list(categorical_cols or [])
    embedding_cols = list(embedding_cols or [])
    splits, meta = make_cv_splits(
        len(y), np.asarray(groups), strategy=strategy, n_splits=n_splits, seed=seed
    )
    if not splits:
        return {
            "status": "not_estimable",
            "reason": meta.get("reason") or "no group-aware folds could be formed",
            "split_metadata": meta,
            "trials": [],
        }
    sampler = optuna.samplers.TPESampler(seed=int(seed), multivariate=True)
    study_name = f"enzyme-x-{model_key}-{strategy}-seed{seed}"
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name=study_name,
        storage=storage,
        load_if_exists=bool(storage),
    )
    started = time.perf_counter()

    def objective(trial: Any) -> float:
        params = _suggest(trial, model_key)
        try:
            score = _fold_mae(
                model_key,
                params,
                X,
                np.asarray(y, dtype=float),
                splits,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
                embedding_cols=embedding_cols,
                seed=seed,
                trial=trial if prune else None,
            )
        except _Pruned:
            raise optuna.TrialPruned() from None
        return score

    failures: list[dict[str, Any]] = []
    try:
        study.optimize(
            objective,
            n_trials=int(n_trials),
            timeout=timeout_seconds,
            show_progress_bar=False,
        )
    except Exception as exc:  # noqa: BLE001 - record, then report what completed
        failures.append({"error": f"{type(exc).__name__}: {exc}"})
    runtime = time.perf_counter() - started
    trials: list[dict[str, Any]] = []
    for t in study.trials:
        trials.append(
            {
                "number": int(t.number),
                "state": str(t.state).split(".")[-1],
                "value": float(t.value) if t.value is not None else None,
                "params": dict(t.params),
            }
        )
    best = None
    if study.best_trial is not None and study.best_trial.value is not None:
        best = {"params": dict(study.best_trial.params), "value": float(study.best_trial.value)}
    return {
        "status": "completed" if best else "failed",
        "model_key": model_key,
        "strategy": strategy,
        "seed": int(seed),
        "n_trials_requested": int(n_trials),
        "n_trials_recorded": len(trials),
        "runtime_seconds": round(runtime, 3),
        "best": best,
        "trials": trials,
        "study_failures": failures,
        "split_metadata": meta,
        "storage": storage,
        "warnings": [
            "CV optimum is a selection statistic, not an unbiased performance "
            "estimate; use nested evaluation for honest estimates"
        ],
    }


def nested_group_evaluation(
    model_key: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    embedding_cols: list[str] | None = None,
    n_trials_inner: int = 6,
    seed: int = 42,
    n_outer: int = 3,
    strategy: str = "sequence_cluster",
) -> dict[str, Any]:
    """Outer group folds × inner Optuna: honest performance estimation.

    Each outer training partition gets its own small study; the outer
    test fold is touched only for final scoring with that fold's best
    configuration. Requires >= 6 independent groups; smaller data
    reports insufficient-data rather than a biased number.
    """
    _import_optuna()
    y_arr = np.asarray(y, dtype=float)
    groups_arr = np.asarray(groups)
    unique_groups = sorted(set(groups_arr.tolist()))
    if len(unique_groups) < 6:
        return {
            "status": "insufficient_data",
            "reason": (
                f"nested evaluation needs >= 6 independent groups (found "
                f"{len(unique_groups)}); with this little data, report tuning-CV "
                "results as selection statistics only"
            ),
            "n_groups": len(unique_groups),
        }
    numeric_cols = list(numeric_cols or X.columns.tolist())
    categorical_cols = list(categorical_cols or [])
    embedding_cols = list(embedding_cols or [])
    outer_splits, meta = make_cv_splits(
        len(y_arr), groups_arr, strategy=strategy, n_splits=n_outer, seed=seed
    )
    if not outer_splits:
        return {"status": "not_estimable", "reason": meta.get("reason"), "split_metadata": meta}
    from enzyme_x.prediction.models.catalog import MODEL_CATALOG

    spec = MODEL_CATALOG[model_key]
    fold_results: list[dict[str, Any]] = []
    for fold_index, (train_idx, test_idx) in enumerate(outer_splits):
        X_train = X.iloc[train_idx]
        y_train = y_arr[train_idx]
        groups_train = groups_arr[train_idx]
        study = run_optuna_study(
            model_key,
            X_train,
            y_train,
            groups_train,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            embedding_cols=embedding_cols,
            n_trials=n_trials_inner,
            seed=seed + fold_index,
            strategy=strategy,
            n_splits=3,
            prune=False,
        )
        best_params = (study.get("best") or {}).get("params") or {}
        pca = None
        if embedding_cols and spec.family not in {"tree_ensemble", "boosting"}:
            pca = safe_pca_components(len(embedding_cols), int(len(train_idx)))
        pipeline = build_pipeline(
            model_key,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            embedding_cols=embedding_cols,
            seed=seed,
            pca_components=pca,
        )
        tuned = _estimator_with_params(model_key, best_params, seed)
        pipeline = pipeline.set_params(model=tuned)
        pipeline.fit(X_train, y_train)
        pred = np.asarray(pipeline.predict(X.iloc[test_idx]), dtype=float)
        fold_results.append(
            {
                "fold": fold_index,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "mae": float(np.mean(np.abs(y_arr[test_idx] - pred))),
                "best_inner_params": best_params,
                "inner_best_cv_mae": (study.get("best") or {}).get("value"),
            }
        )
    maes = [r["mae"] for r in fold_results]
    return {
        "status": "evaluated",
        "model_key": model_key,
        "strategy": strategy,
        "n_outer_folds": len(fold_results),
        "outer_mae_mean": float(np.mean(maes)),
        "outer_mae_std": float(np.std(maes)) if len(maes) > 1 else 0.0,
        "folds": fold_results,
        "split_metadata": meta,
        "note": (
            "outer folds never participated in inner selection; this is the "
            "honest generalization estimate for the tuned configuration"
        ),
    }
