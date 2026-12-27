"""Multi-task heads over a shared representation (Sprint 5A, §17D).

PET mass loss, TPA release and MHET release are **scientifically
distinct endpoints with different units** — they are never merged into
one target. This container optionally shares the *representation* (the
same frozen feature matrix) while keeping one independent regression
head per endpoint, each trained only on rows where that endpoint was
actually measured (missing labels are excluded per head, never imputed
as zeros or negatives).

Governance: a multi-task model may only be promoted on per-target
group-aware evaluation, never on an averaged score across targets, and
the container refuses to emit cross-target composite predictions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.prediction.models.catalog import create_estimator

# Canonical unit per registered target (kept in sync with targets registry;
# duplicated here so this module stays importable without DB/target wiring).
TARGET_UNITS = {
    "pet_mass_loss": "fraction",
    "tpa_release": "umol_per_g_per_h",
    "mhet_release": "umol_per_g_per_h",
}


class MultiTaskHeads:
    """One catalogue estimator per target over a shared feature matrix."""

    def __init__(
        self,
        target_models: dict[str, str] | None = None,
        *,
        default_model: str = "ridge",
        seed: int = 42,
    ) -> None:
        self.target_models = dict(target_models or {})
        self.default_model = default_model
        self.seed = int(seed)
        self.heads_: dict[str, Any] = {}
        self.head_info_: dict[str, dict[str, Any]] = {}

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        targets: dict[str, tuple[Any, Any]],
        *,
        make_estimator: Callable[[str], Any] | None = None,
    ) -> MultiTaskHeads:
        """Fit per-target heads. ``targets[target] = (y, observed_mask)``.

        ``make_estimator(model_key)`` may supply pipeline factories
        (fold-safe preprocessing); by default catalogue estimators are
        used directly on the (already encoded) matrix.
        """
        if not targets:
            raise EnzymeXError("MultiTaskHeads.fit requires at least one target")
        for target_key, (y, mask) in targets.items():
            y_arr = np.asarray(y, dtype=float)
            mask_arr = np.asarray(mask, dtype=bool)
            if y_arr.shape[0] != mask_arr.shape[0]:
                raise EnzymeXError(f"target {target_key!r}: y/mask length mismatch")
            n_obs = int(mask_arr.sum())
            if n_obs < 3:
                self.head_info_[target_key] = {
                    "status": "insufficient_data",
                    "n_observed": n_obs,
                    "reason": "fewer than 3 observed labels for this endpoint; head not fitted",
                }
                continue
            model_key = self.target_models.get(target_key, self.default_model)
            estimator = (
                make_estimator(model_key)
                if make_estimator
                else create_estimator(model_key, seed=self.seed)
            )
            X_obs = X.iloc[mask_arr] if isinstance(X, pd.DataFrame) else np.asarray(X)[mask_arr]
            estimator.fit(X_obs, y_arr[mask_arr])
            self.heads_[target_key] = estimator
            self.head_info_[target_key] = {
                "status": "fitted",
                "model_key": model_key,
                "n_observed": n_obs,
                "unit": TARGET_UNITS.get(target_key),
            }
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> dict[str, np.ndarray]:
        """Per-target predictions. Targets without fitted heads are absent."""
        out: dict[str, np.ndarray] = {}
        for target_key, head in self.heads_.items():
            out[target_key] = np.asarray(head.predict(X), dtype=float)
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "heads": self.head_info_,
            "fitted_targets": sorted(self.heads_),
            "note": (
                "endpoints modelled independently over a shared representation; "
                "values/units are never merged across targets and no composite "
                "score is produced"
            ),
        }
