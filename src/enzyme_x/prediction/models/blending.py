"""Out-of-fold weighted blending ensemble (Sprint 5A, §17E).

Blend weights are estimated from out-of-fold predictions *inside* the
training data handed to ``fit`` — the locked test set is never touched,
and when this estimator sits inside a pipeline fold, the outer fold's
test rows remain unseen by construction. Weights solve a non-negative
least-squares problem against OOF predictions, then members refit on the
full training set. Member disagreement is exposed via
:meth:`prediction_spread` as an uncertainty signal (never a label).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold


class BlendingRegressor(BaseEstimator, RegressorMixin):
    """Convex (non-negative, sum-to-one) blend of member estimators.

    Parameters mirror sklearn conventions so ``clone`` works:
    ``member_factories`` is a tuple of ``(name, estimator)`` pairs with
    *unfitted* estimator prototypes (cloned internally per use).
    """

    def __init__(
        self,
        member_factories: tuple[tuple[str, Any], ...] = (),
        n_splits: int = 3,
        seed: int = 42,
    ) -> None:
        self.member_factories = member_factories
        self.n_splits = n_splits
        self.seed = seed

    # -- fitted attributes prefixed with underscore (sklearn convention)
    def fit(self, X: Any, y: Any) -> BlendingRegressor:
        if not self.member_factories:
            raise ValueError("BlendingRegressor requires at least one member estimator")
        y_arr = np.asarray(y, dtype=float)
        n = len(y_arr)
        splits = max(2, min(int(self.n_splits), n))
        kf = KFold(n_splits=splits, shuffle=True, random_state=int(self.seed))
        oof = np.full((n, len(self.member_factories)), np.nan)
        for train_idx, test_idx in kf.split(X):
            X_train = X.iloc[train_idx] if hasattr(X, "iloc") else np.asarray(X)[train_idx]
            X_test = X.iloc[test_idx] if hasattr(X, "iloc") else np.asarray(X)[test_idx]
            for j, (_name, prototype) in enumerate(self.member_factories):
                member = clone(prototype)
                member.fit(X_train, y_arr[train_idx])
                oof[test_idx, j] = np.asarray(member.predict(X_test), dtype=float)
        observed = np.isfinite(oof).all(axis=1)
        if observed.sum() < splits:
            raise ValueError("too few complete OOF predictions to estimate blend weights")
        weights = _nnls_weights(oof[observed], y_arr[observed])
        self.weights_ = weights
        self.oof_predictions_ = oof
        self.member_names_ = [name for name, _ in self.member_factories]
        self.members_ = []
        for _name, prototype in self.member_factories:
            member = clone(prototype)
            member.fit(X, y_arr)
            self.members_.append(member)
        return self

    def _member_predictions(self, X: Any) -> np.ndarray:
        columns = [np.asarray(member.predict(X), dtype=float) for member in self.members_]
        return np.column_stack(columns)

    def predict(self, X: Any) -> np.ndarray:
        return self._member_predictions(X) @ self.weights_

    def prediction_spread(self, X: Any) -> np.ndarray:
        """Per-row std across member predictions (disagreement signal)."""
        return np.std(self._member_predictions(X), axis=1)


def _nnls_weights(oof: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-negative least squares weights, normalised to sum to 1."""
    from scipy.optimize import nnls

    weights, _ = nnls(oof, y)
    total = float(weights.sum())
    if total <= 0:
        # Fall back to inverse-MAE weighting rather than failing the fit.
        maes = np.mean(np.abs(oof - y[:, None]), axis=0)
        inv = 1.0 / np.maximum(maes, 1e-12)
        return inv / inv.sum()
    return weights / total


def oof_blend_diagnostics(estimator: BlendingRegressor, y: Any) -> dict[str, Any]:
    """Per-member OOF MAE + fitted blend weights (audit trail)."""
    y_arr = np.asarray(y, dtype=float)
    oof = estimator.oof_predictions_
    members: dict[str, Any] = {}
    for j, name in enumerate(estimator.member_names_):
        mask = np.isfinite(oof[:, j])
        members[name] = {
            "oof_mae": float(np.mean(np.abs(y_arr[mask] - oof[mask, j]))),
            "weight": float(estimator.weights_[j]),
        }
    blended = oof @ estimator.weights_
    mask = np.isfinite(blended)
    return {
        "members": members,
        "oof_blend_mae": float(np.mean(np.abs(y_arr[mask] - blended[mask]))),
        "n_oof": int(mask.sum()),
        "note": (
            "weights from OOF predictions inside training data only; "
            "locked test rows were never used"
        ),
    }


def frame_or_array(X: Any, idx: Any) -> Any:
    if isinstance(X, pd.DataFrame):
        return X.iloc[idx]
    return np.asarray(X)[idx]
