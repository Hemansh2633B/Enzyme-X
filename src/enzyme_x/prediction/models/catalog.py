"""Regressor catalog (Phase 3 §8).

Every estimator is created fresh per fold by a factory so preprocessing is
always fit inside the training fold (§7.6). Optional gradient-boosting
libraries (CatBoost / XGBoost) are only imported when requested; their
absence is reported, never silently substituted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str  # baseline | linear | svm_kernel | tree_ensemble | boosting | gaussian_process
    optional: bool = False
    requires_scaling: bool = False
    description: str = ""


MODEL_CATALOG: dict[str, ModelSpec] = {
    "dummy_mean": ModelSpec(
        "dummy_mean",
        "Dummy (mean)",
        "baseline",
        description="Always predicts the training-fold target mean.",
    ),
    "dummy_median": ModelSpec(
        "dummy_median",
        "Dummy (median)",
        "baseline",
        description="Always predicts the training-fold target median.",
    ),
    "ridge": ModelSpec(
        "ridge",
        "Ridge regression",
        "linear",
        requires_scaling=True,
        description="L2-regularized linear regression.",
    ),
    "elastic_net": ModelSpec(
        "elastic_net",
        "ElasticNet",
        "linear",
        requires_scaling=True,
        description="L1+L2 regularized linear regression.",
    ),
    "random_forest": ModelSpec(
        "random_forest",
        "Random Forest",
        "tree_ensemble",
        description="Bagged randomized decision trees.",
    ),
    "extra_trees": ModelSpec(
        "extra_trees",
        "Extra Trees",
        "tree_ensemble",
        description="Extremely randomized trees.",
    ),
    "svr": ModelSpec(
        "svr",
        "Support Vector Regression (RBF)",
        "svm_kernel",
        requires_scaling=True,
        description=(
            "Epsilon-insensitive SVR with RBF kernel; scales poorly beyond a few thousand rows."
        ),
    ),
    "hist_gradient_boosting": ModelSpec(
        "hist_gradient_boosting",
        "HistGradientBoosting",
        "boosting",
        description="Histogram gradient boosting (scikit-learn).",
    ),
    "catboost": ModelSpec(
        "catboost",
        "CatBoost",
        "boosting",
        optional=True,
        description="CatBoost gradient boosting (optional dependency).",
    ),
    "xgboost": ModelSpec(
        "xgboost",
        "XGBoost",
        "boosting",
        optional=True,
        description="XGBoost gradient boosting (optional dependency).",
    ),
    "bayesian_ridge": ModelSpec(
        "bayesian_ridge",
        "Bayesian Ridge",
        "linear",
        requires_scaling=True,
        description=(
            "Bayesian linear regression with evidence-based regularization; "
            "useful small-data probabilistic baseline."
        ),
    ),
    "mlp_regressor": ModelSpec(
        "mlp_regressor",
        "MLP neural regression",
        "neural",
        requires_scaling=True,
        description=(
            "Scikit-learn MLP regressor on frozen representations. Only "
            "justified when the eligible observation count is adequate; "
            "early stopping uses an internal validation split, never the test set."
        ),
    ),
    "voting_ensemble": ModelSpec(
        "voting_ensemble",
        "Voting ensemble (Ridge + ExtraTrees + HistGB)",
        "ensemble",
        requires_scaling=True,
        description=(
            "Soft-voting ensemble across genuinely different model families; "
            "member disagreement is an uncertainty signal, not a label."
        ),
    ),
    "gaussian_process": ModelSpec(
        "gaussian_process",
        "Gaussian Process",
        "gaussian_process",
        requires_scaling=True,
        description="GP regression with RBF + white-noise kernel; O(n³) in training rows.",
    ),
}

TREE_FAMILIES = {"tree_ensemble", "boosting"}


def list_model_specs(*, available_only: bool = False) -> list[ModelSpec]:
    specs = list(MODEL_CATALOG.values())
    if available_only:
        specs = [s for s in specs if is_available(s.key)]
    return specs


def is_available(model_key: str) -> bool:
    spec = MODEL_CATALOG.get(model_key)
    if spec is None:
        return False
    if model_key == "catboost":
        try:
            import catboost  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
    if model_key == "xgboost":
        try:
            import xgboost  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
    return True


def create_estimator(model_key: str, *, seed: int = 42) -> Any:
    """Create a fresh (unfitted) estimator for ``model_key``."""
    if model_key not in MODEL_CATALOG:
        raise EnzymeXError(f"unknown model {model_key!r}; choose from {sorted(MODEL_CATALOG)}")
    if not is_available(model_key):
        raise EnzymeXError(
            f"optional model {model_key!r} is not installed; "
            "install the 'modeling' extra (uv sync --extra modeling)"
        )
    if model_key == "dummy_mean":
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="mean")
    if model_key == "dummy_median":
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="median")
    if model_key == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=1.0)
    if model_key == "elastic_net":
        from sklearn.linear_model import ElasticNet

        return ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=seed)
    if model_key == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
    if model_key == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor

        return ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
    if model_key == "svr":
        from sklearn.svm import SVR

        return SVR(kernel="rbf", C=1.0, epsilon=0.1)
    if model_key == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=5,
            early_stopping=False,
            random_state=seed,
        )
    if model_key == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=400,
            depth=6,
            learning_rate=0.05,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
    if model_key == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
    if model_key == "bayesian_ridge":
        from sklearn.linear_model import BayesianRidge

        return BayesianRidge()
    if model_key == "mlp_regressor":
        from sklearn.neural_network import MLPRegressor

        return MLPRegressor(
            hidden_layer_sizes=(128, 32),
            alpha=1.0,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=seed,
        )
    if model_key == "voting_ensemble":
        from sklearn.ensemble import (
            ExtraTreesRegressor,
            HistGradientBoostingRegressor,
            VotingRegressor,
        )
        from sklearn.linear_model import Ridge

        return VotingRegressor(
            estimators=[
                ("ridge", Ridge(alpha=1.0)),
                (
                    "extra_trees",
                    ExtraTreesRegressor(
                        n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=-1
                    ),
                ),
                (
                    "hist_gb",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        learning_rate=0.06,
                        max_leaf_nodes=15,
                        min_samples_leaf=5,
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_key == "gaussian_process":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e2)
        ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-10, 1e1))
        return GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=0, random_state=seed
        )
    raise EnzymeXError(f"unhandled model {model_key!r}")  # pragma: no cover
