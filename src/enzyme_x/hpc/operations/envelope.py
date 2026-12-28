"""The operation envelope and artefact store, shared with the other tool layers.

The HPC layer returns exactly the same envelope as the protein and ML layers —
status, claim class, artefacts, checksums, parameters, software versions, warnings,
limitations, source ids, provenance — because an agent should not have to learn a
second result shape to read a job record.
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

HPC_ARTIFACT_KIND = "hpc"


def default_hpc_store(settings: Any) -> OperationArtifactStore:
    """Artefact root for job manifests and exported reproducibility bundles."""
    configured = getattr(settings, "hpc_operations_path", None)
    root = Path(configured) if configured else Path(settings.data_dir) / "hpc" / "operations"
    return OperationArtifactStore(root)


__all__ = [
    "HPC_ARTIFACT_KIND",
    "ArtifactError",
    "ArtifactHandle",
    "ClaimClass",
    "OperationArtifactStore",
    "OperationOutcome",
    "OperationStatus",
    "default_hpc_store",
    "detect_software_version",
    "failed",
    "outcome",
    "unavailable",
]
