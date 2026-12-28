"""The operation envelope and artefact store, reused from the M6 layer.

There is exactly one envelope implementation in Enzyme-X. The ML layer imports it
rather than defining a second shape, so an agent sees the same fields — status,
claim class, artefacts, parameters, software, warnings, limitations, source ids,
provenance — whether it is calling a protein tool or a training tool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from enzyme_x.protein_intelligence.operations.artifacts import (
    ArtifactError,
    ArtifactHandle,
    OperationArtifactStore,
)
from enzyme_x.protein_intelligence.operations.results import (
    OperationOutcome,
    OperationStatus,
    detect_software_version,
    failed,
    outcome,
    unavailable,
)
from enzyme_x.protein_intelligence.operations.semantics import ClaimClass

ML_ARTIFACT_KIND = "ml"


def default_ml_store(settings: Any) -> OperationArtifactStore:
    """Artefact root for ML reports and bundles.

    ``ml_operations_path`` (data-dir derived) unless an operator overrides the directory.
    """
    configured = getattr(settings, "ml_operations_path", None)
    root = (
        Path(configured) if configured else Path(settings.data_dir) / "artifacts" / "ml_operations"
    )
    return OperationArtifactStore(root)


__all__ = [
    "ML_ARTIFACT_KIND",
    "ArtifactError",
    "ArtifactHandle",
    "ClaimClass",
    "OperationArtifactStore",
    "OperationOutcome",
    "OperationStatus",
    "default_ml_store",
    "detect_software_version",
    "failed",
    "outcome",
    "unavailable",
]
