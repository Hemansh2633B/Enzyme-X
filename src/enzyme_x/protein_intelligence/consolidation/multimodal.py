"""Multimodal protein profiles + explicit feature fusion (Phase I).

A multimodal profile preserves every modality as a labelled group with
its own provenance:

- ``sequence_descriptors`` (computed from sequence),
- ``embeddings`` keyed by model key (different checkpoints are different
  spaces and are never merged),
- ``structural_features`` keyed by structure (experimental vs predicted
  kept apart, confidence namespaces separate),
- ``interaction_hypotheses`` (computational, never measurements),

plus experimental annotations when present. Fusion is an explicit,
recorded operation: :func:`fuse_groups` returns a dict of named arrays
(or, only when ``strategy="concat_with_manifest"`` is requested, a single
matrix *plus* a manifest recording group boundaries/order/dimensions so
the concatenation can be undone). Naive silent concatenation — the failure
mode this module exists to prevent — is impossible here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MULTIMODAL_PROFILE_VERSION = "multimodal-profile-v1"

_EVIDENCE_CLASSES = {
    "sequence_descriptors": "computational_from_sequence",
    "embeddings": "computational_prediction",
    "structural_features": "computational_from_coordinates",
    "interaction_hypotheses": "computational_prediction",
    "experimental_annotations": "experimental",
}


def assemble_multimodal_profile(
    *,
    protein: dict[str, Any],
    sequence_descriptors: list[dict[str, Any]] | None = None,
    embeddings_by_model: dict[str, list[dict[str, Any]]] | None = None,
    structural_features: list[dict[str, Any]] | None = None,
    interaction_hypotheses: list[dict[str, Any]] | None = None,
    experimental_annotations: list[dict[str, Any]] | None = None,
    sequence_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble a grouped multimodal profile (no vector ever merged silently)."""
    groups: dict[str, Any] = {
        "sequence_descriptors": list(sequence_descriptors or []),
        "embeddings": {str(k): list(v) for k, v in sorted((embeddings_by_model or {}).items())},
        "structural_features": list(structural_features or []),
        "interaction_hypotheses": list(interaction_hypotheses or []),
        "experimental_annotations": list(experimental_annotations or []),
    }
    present = {name: _group_present(value) for name, value in groups.items()}
    manifest = {
        "profile_version": MULTIMODAL_PROFILE_VERSION,
        "sequence_sha256": sequence_sha256,
        "groups": {
            name: {
                "present": present[name],
                "evidence_class": _EVIDENCE_CLASSES[name],
                "count": (
                    sum(len(v) for v in value.values()) if isinstance(value, dict) else len(value)
                ),
            }
            for name, value in groups.items()
        },
        "fusion_policy": (
            "groups stay separate by default; embedding spaces of different "
            "checkpoints are never concatenated; any fusion must go through "
            "fuse_groups() and record a manifest"
        ),
    }
    return {
        "profile_version": MULTIMODAL_PROFILE_VERSION,
        "protein": protein,
        "groups": groups,
        "fusion_manifest": manifest,
        "scientific_notes": [
            "Embeddings from different checkpoints live in different spaces and are never mixed.",
            (
                "Predicted-structure descriptors and experimental-structure "
                "descriptors are kept distinct."
            ),
            (
                "Interaction hypotheses are computational predictions, "
                "not measured binding or degradation."
            ),
            (
                "Missing modalities are reported as absent, "
                "never imputed or treated as negative evidence."
            ),
        ],
    }


def _group_present(value: Any) -> bool:
    if isinstance(value, dict):
        return any(len(v) > 0 for v in value.values())
    return len(value) > 0


def fuse_groups(
    groups: dict[str, np.ndarray],
    *,
    strategy: str = "separate",
) -> dict[str, Any]:
    """Fuse named feature groups under an explicit, recorded strategy.

    ``strategy="separate"`` (default) returns the groups unchanged keyed
    by name. ``strategy="concat_with_manifest"`` concatenates in sorted
    group-name order and returns the column blocks so the result remains
    auditable/reversible. Unknown strategies raise ValueError.
    """
    if strategy not in {"separate", "concat_with_manifest"}:
        raise ValueError(
            f"unknown fusion strategy {strategy!r}; choose 'separate' or 'concat_with_manifest'"
        )
    validated: dict[str, np.ndarray] = {}
    for name, values in groups.items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"group {name!r} must be 2-D (samples x features), got {arr.shape}")
        validated[name] = arr
    row_counts = {arr.shape[0] for arr in validated.values()}
    if len(row_counts) > 1:
        raise ValueError(f"group row counts disagree: {sorted(row_counts)}")
    if strategy == "separate":
        return {
            "strategy": strategy,
            "matrix": None,
            "groups": validated,
            "manifest": {
                name: {"shape": list(arr.shape), "columns": [0, int(arr.shape[1])]}
                for name, arr in sorted(validated.items())
            },
        }
    names = sorted(validated)
    blocks: dict[str, list[int]] = {}
    start = 0
    for name in names:
        width = int(validated[name].shape[1])
        blocks[name] = [start, start + width]
        start += width
    matrix = (
        np.concatenate([validated[n] for n in names], axis=1)
        if names
        else np.zeros((0, 0), dtype=np.float64)
    )
    return {
        "strategy": strategy,
        "matrix": matrix,
        "groups": None,
        "manifest": blocks,
    }


__all__ = [
    "MULTIMODAL_PROFILE_VERSION",
    "assemble_multimodal_profile",
    "fuse_groups",
]
