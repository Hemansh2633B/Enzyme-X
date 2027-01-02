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
    BLOCK_SIMULATION,
    BLOCK_STRUCTURE,
    SIMULATION_FEATURE_NAMES,
    SIMULATION_MISSING_FEATURES,
    STRUCTURE_FEATURES,
)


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
        matrix = np.full((len(rows), dim), np.nan, dtype=float)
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
        cols = [f"struct_{n}" for n in STRUCTURE_FEATURES]
        for name, col in zip(STRUCTURE_FEATURES, cols, strict=True):
            data[col] = [(r.get("structure") or {}).get(name) for r in rows]
        columns[BLOCK_STRUCTURE] = cols

    if BLOCK_SIMULATION in blocks:
        value_cols = [f"sim_{name}" for name in SIMULATION_FEATURE_NAMES]
        availability_cols = [f"sim_available_{name}" for name in SIMULATION_FEATURE_NAMES]
        missing_cols = SIMULATION_MISSING_FEATURES
        for name, value_col, availability_col, missing_col in zip(
            SIMULATION_FEATURE_NAMES,
            value_cols,
            availability_cols,
            missing_cols,
            strict=True,
        ):
            values = []
            availability = []
            missing = []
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
                # A value enters the matrix only when every provenance flag
                # agrees.  In particular, zero is retained when it is real.
                present = available and not is_missing and value is not None
                values.append(value if present else None)
                availability.append(present)
                missing.append(not present)
            data[value_col] = values
            data[availability_col] = availability
            data[missing_col] = missing
        columns[BLOCK_SIMULATION] = value_cols + availability_cols + missing_cols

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
