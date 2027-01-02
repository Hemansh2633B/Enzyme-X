"""Feature-matrix assembly (Phase 3 §6).

Pure assembly from already-joined per-row blocks; all learned preprocessing
(imputation/scaling/PCA/encoding) happens later inside sklearn Pipelines
fit on training folds only (§7.6). Missing blocks stay NaN — the pipeline
imputes within folds, and eligibility gates check availability upstream.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from enzyme_x.prediction.data.conditions import (
    CONDITION_CATEGORICAL_FEATURES,
    CONDITION_NUMERIC_FEATURES,
    canonicalize_conditions,
)
from enzyme_x.prediction.features.derived import DERIVED_FEATURE_NAMES, derive_features
from enzyme_x.prediction.features.groups import (
    BLOCK_CONDITIONS,
    BLOCK_DESCRIPTORS,
    BLOCK_EMBEDDING,
    BLOCK_ENSEMBLE,
    BLOCK_SIMULATION,
    BLOCK_STRUCTURE,
    SIMULATION_FEATURE_NAMES,
    STRUCTURE_FEATURES,
)
from enzyme_x.protein_intelligence.features.static import static_feature_names
from enzyme_x.simulation.ensemble import ensemble_feature_names


def assemble_matrix(
    rows: list[dict[str, Any]],
    *,
    blocks: list[str],
    descriptor_names: list[str] | None = None,
    embedding_dim: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build X for ``rows`` (each: conditions/descriptors/embedding/structure).

    Returns (DataFrame, block_columns) where block_columns maps block name
    → column list, for pipeline construction.
    """
    columns: dict[str, list[str]] = {}
    data: dict[str, list[Any]] = {}

    if BLOCK_CONDITIONS in blocks:
        condition_rows = [canonicalize_conditions(r.get("conditions") or {}) for r in rows]
        derived_rows = [
            derive_features(conditions, r.get("descriptors") or {})
            for conditions, r in zip(condition_rows, rows, strict=True)
        ]
        cols = []
        for name in CONDITION_NUMERIC_FEATURES:
            col = f"cond_{name}"
            cols.append(col)
            data[col] = [conditions.get(name) for conditions in condition_rows]
        for name in DERIVED_FEATURE_NAMES:
            col = f"cond_derived_{name}"
            cols.append(col)
            data[col] = [derived[name] for derived in derived_rows]
        for name in CONDITION_CATEGORICAL_FEATURES:
            col = f"cond_{name}"
            cols.append(col)
            data[col] = [conditions.get(name) for conditions in condition_rows]
        columns[BLOCK_CONDITIONS] = cols

    if BLOCK_DESCRIPTORS in blocks:
        names = descriptor_names or _infer_descriptor_names(rows)
        cols = [f"desc_{n}" for n in names]
        for name, col in zip(names, cols, strict=True):
            data[col] = [_descriptor_value(r, name) for r in rows]
        columns[BLOCK_DESCRIPTORS] = cols

    if BLOCK_EMBEDDING in blocks:
        dim = embedding_dim or _infer_embedding_dim(rows)
        if dim is None:
            raise ValueError(
                "embedding block requested but no row carries an embedding "
                "and no embedding_dim was supplied"
            )
        cols = [f"emb_{i}" for i in range(dim)]
        matrix: np.ndarray = np.full((len(rows), dim), np.nan, dtype=float)
        for i, row in enumerate(rows):
            vec = row.get("embedding")
            if vec is not None:
                arr = np.asarray(vec, dtype=float)
                if arr.shape[0] != dim:
                    raise ValueError(
                        f"embedding dimension mismatch at row {i}: "
                        f"expected {dim}, got {arr.shape[0]}"
                    )
                matrix[i] = arr
        for j, col in enumerate(cols):
            data[col] = matrix[:, j].tolist()
        columns[BLOCK_EMBEDDING] = cols

    if BLOCK_STRUCTURE in blocks:
        static_names = static_feature_names(rows)
        structure_names = [*STRUCTURE_FEATURES, *static_names]
        cols = [
            f"struct_{name}" if name in STRUCTURE_FEATURES else f"struct_static_{name}"
            for name in structure_names
        ]
        for name, col in zip(
            STRUCTURE_FEATURES, cols[: len(STRUCTURE_FEATURES)], strict=True
        ):
            data[col] = [(r.get("structure") or {}).get(name) for r in rows]
        for name, col in zip(static_names, cols[len(STRUCTURE_FEATURES) :], strict=True):
            static_values: list[float | None] = []
            for row in rows:
                structure = row.get("structure") or {}
                value = structure.get(f"static_{name}")
                available = structure.get(f"static_available_{name}", value is not None)
                missing = structure.get(f"static_missing_{name}", not available)
                if (
                    available is True
                    and missing is False
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and np.isfinite(value)
                ):
                    static_values.append(float(value))
                else:
                    static_values.append(None)
            data[col] = static_values
        columns[BLOCK_STRUCTURE] = cols

    if BLOCK_SIMULATION in blocks:
        # Model inputs are simulation values only.  Availability/missing flags
        # remain in row/artifact metadata so they are not silently turned into
        # additional learned features.  Missing values stay NaN after the
        # DataFrame is constructed; zero remains a real computational value.
        value_cols = [f"sim_{name}" for name in SIMULATION_FEATURE_NAMES]
        for name, value_col in zip(SIMULATION_FEATURE_NAMES, value_cols, strict=True):
            values: list[float | None] = []
            for row in rows:
                simulation = row.get("simulation") or {}
                # ``structure_features`` is accepted only as a legacy input
                # alias; new simulation rows stay in their own provenance block.
                legacy = row.get("structure_features") or {}
                key = f"sim_{name}"
                available_key = f"sim_available_{name}"
                missing_key = f"sim_missing_{name}"
                value = simulation.get(key, legacy.get(key))
                available = bool(simulation.get(available_key, legacy.get(available_key, False)))
                is_missing = bool(
                    simulation.get(missing_key, legacy.get(missing_key, not available))
                )
                if (
                    available
                    and not is_missing
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and np.isfinite(value)
                ):
                    values.append(float(value))
                else:
                    values.append(None)
            data[value_col] = values
        columns[BLOCK_SIMULATION] = value_cols

    if BLOCK_ENSEMBLE in blocks:
        names = ensemble_feature_names(rows)
        stats = ("mean", "sd")
        value_cols = [f"ens_{name}.{stat}" for name in names for stat in stats]
        for name in names:
            for stat in stats:
                row_key = f"ensemble_{name}.{stat}"
                available_key = f"ensemble_available_{name}.{stat}"
                missing_key = f"ensemble_missing_{name}.{stat}"
                col = f"ens_{name}.{stat}"
                ensemble_values: list[float | None] = []
                for row in rows:
                    ensemble = row.get("ensemble") or {}
                    value = ensemble.get(row_key)
                    available = ensemble.get(available_key, value is not None)
                    missing = ensemble.get(missing_key, not available)
                    if (
                        available is True
                        and missing is False
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and np.isfinite(value)
                    ):
                        ensemble_values.append(float(value))
                    else:
                        ensemble_values.append(None)
                data[col] = ensemble_values
        columns[BLOCK_ENSEMBLE] = value_cols

    frame = pd.DataFrame(data)
    return frame, columns


def _descriptor_value(row: dict[str, Any], name: str) -> float | None:
    descriptors = row.get("descriptors") or {}
    value = descriptors.get(name)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _infer_descriptor_names(rows: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for row in rows:
        for key, value in (row.get("descriptors") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                names.add(key)
    return sorted(names)


def _infer_embedding_dim(rows: list[dict[str, Any]]) -> int | None:
    for row in rows:
        vec = row.get("embedding")
        if vec is not None:
            return int(np.asarray(vec).shape[0])
    return None


def split_columns(
    block_columns: dict[str, list[str]],
    *,
    categorical_suffixes: tuple[str, ...] | None = None,
) -> dict[str, list[str]]:
    """Partition assembled columns into numeric/categorical for pipelines.

    Defaults to ``CONDITION_CATEGORICAL_FEATURES`` so the partition can
    never drift from the condition extractor: a categorical condition
    (e.g. ``material_form='amorphous'``) mistakenly classified numeric
    crashes the median imputer on real data. Column names are
    ``cond_<feature>``, so suffix matching on the feature name is exact.
    """
    suffixes = (
        tuple(CONDITION_CATEGORICAL_FEATURES)
        if categorical_suffixes is None
        else categorical_suffixes
    )
    numeric: list[str] = []
    categorical: list[str] = []
    for cols in block_columns.values():
        for col in cols:
            if any(col.endswith(s) for s in suffixes):
                categorical.append(col)
            else:
                numeric.append(col)
    return {"numeric": numeric, "categorical": categorical}
