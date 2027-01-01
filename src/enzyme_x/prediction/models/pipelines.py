"""Fold-safe preprocessing pipelines (Phase 3 §7.6).

All learned preprocessing (imputation, scaling, one-hot encoding, PCA) is
inside the sklearn Pipeline and therefore fit **only** on training-fold
data. The pipeline factory receives the training-fold size so PCA
dimensionality can be bounded safely per fold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from enzyme_x.prediction.models.catalog import MODEL_CATALOG, create_estimator


def _numeric_block(*, scale: bool, embedding: bool = False, pca_components: int | None = None):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    if embedding and pca_components is not None and pca_components >= 2:
        from sklearn.decomposition import PCA

        steps.append(("pca", PCA(n_components=pca_components, random_state=42)))
    return Pipeline(steps)


def _categorical_block():
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )


def inverse_transform_predictions(
    predictions: Any, target_transform: str = "identity"
) -> np.ndarray:
    """Return predictions on the original target scale.

    Log1p targets are concentrations/rates and therefore non-negative.  A
    negative ``expm1`` prediction is clipped to zero; this is an explicit
    prediction constraint, not a target-value imputation.  Identity predictions
    are returned unchanged.
    """

    values = np.asarray(predictions, dtype=float)
    if target_transform == "identity":
        return values
    if target_transform == "log1p":
        return np.maximum(np.expm1(values), 0.0)
    raise ValueError(f"unsupported target_transform {target_transform!r}")


def _inverse_log1p(values: Any) -> np.ndarray:
    # Top-level function keeps the fitted pipeline pickleable.
    return inverse_transform_predictions(values, "log1p")


def predict_original_scale(
    pipeline: Any, X: Any, *, target_transform: str = "identity"
) -> np.ndarray:
    """Predict in original units without double-inverting TTR pipelines."""

    predictions = np.asarray(pipeline.predict(X), dtype=float)
    if predictions.ndim > 1 and predictions.shape[1] == 1:
        predictions = predictions[:, 0]
    if target_transform == "log1p":
        try:
            from sklearn.compose import TransformedTargetRegressor
        except ImportError:  # pragma: no cover - sklearn is required for fitting
            transformed = False
        else:
            transformed = isinstance(pipeline, TransformedTargetRegressor)
        if not transformed:
            predictions = inverse_transform_predictions(predictions, "log1p")
    elif target_transform != "identity":
        raise ValueError(f"unsupported target_transform {target_transform!r}")
    return predictions


def build_pipeline(
    model_key: str,
    *,
    numeric_cols: list[str],
    categorical_cols: list[str],
    embedding_cols: list[str] | None = None,
    seed: int = 42,
    target_transform: str = "identity",
    pca_components: int | None = None,
) -> Any:
    """Build an unfitted leakage-safe pipeline for ``model_key``."""
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import Pipeline

    spec = MODEL_CATALOG[model_key]
    scale = spec.requires_scaling
    embedding_cols = list(embedding_cols or [])
    plain_numeric = [c for c in numeric_cols if c not in embedding_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if plain_numeric:
        transformers.append(("num", _numeric_block(scale=scale), plain_numeric))
    if embedding_cols:
        transformers.append(
            (
                "emb",
                _numeric_block(
                    scale=scale,
                    embedding=True,
                    pca_components=pca_components
                    if len(embedding_cols) > (pca_components or 10**9)
                    else None,
                ),
                embedding_cols,
            )
        )
    if categorical_cols:
        transformers.append(("cat", _categorical_block(), categorical_cols))
    if not transformers:
        raise ValueError("pipeline requires at least one feature column")

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    estimator = create_estimator(model_key, seed=seed)
    pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    if target_transform == "identity":
        return pipeline
    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=_inverse_log1p,
            check_inverse=False,
        )
    raise ValueError(f"unsupported target_transform {target_transform!r}")


def safe_pca_components(embedding_dim: int, n_train: int, *, cap: int = 32) -> int | None:
    """PCA components that are always fittable on ``n_train`` rows."""
    if embedding_dim <= cap:
        return None
    components = min(cap, embedding_dim, max(0, n_train - 1))
    return components if components >= 2 else None


def fit_predict_fold(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    *,
    target_transform: str = "identity",
) -> np.ndarray:
    pipeline.fit(X_train, y_train)
    return predict_original_scale(pipeline, X_test, target_transform=target_transform)
