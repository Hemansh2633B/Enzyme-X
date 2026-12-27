"""Typed interface shared by all structure-prediction adapters.

Every adapter turns a :class:`StructurePredictionRequest` into a
:class:`StructurePredictionResult` carrying coordinates plus whatever
confidence/provenance the upstream model exposes. Adapters are *pure
inference* (no database access); persistence and registration live in
:mod:`enzyme_x.protein_intelligence.structure_prediction`, which wraps
these adapters and the existing OpenFold3 runner uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StructurePredictionRequest:
    """One structure-prediction job (single chain or complex)."""

    sequences: list[dict[str, Any]]  # {"id","kind","sequence"|"ccd"|"smiles"}
    seeds: tuple[int, ...] = (1,)
    num_diffusion_samples: int = 1
    num_loops: int = 20
    num_sampling_steps: int = 100
    msa_path: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class StructurePredictionResult:
    """Coordinates + confidence + provenance for one prediction."""

    coordinates: str  # mmCIF (or PDB) text
    format: str = "mmcif"
    model_key: str = ""
    model_id: str | None = None
    model_revision: str | None = None
    plddt: list[float] | None = None
    ptm: float | None = None
    iptm: float | None = None
    confidence: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    classification: str = "predicted"


class StructurePredictionAdapter(ABC):
    """Lazy structure adapter; ``load()`` must fail loudly when unavailable."""

    model_key: str = ""

    @abstractmethod
    def load(self) -> dict[str, Any]:
        """Load the model (or verify the external runner); return info dict."""
        raise NotImplementedError

    @abstractmethod
    def predict(
        self, request: StructurePredictionRequest, **kwargs: Any
    ) -> StructurePredictionResult:
        """Run one prediction. Outputs are computational predictions.

        Keyword arguments are adapter-specific (subprocess runners accept
        e.g. ``work_dir``); in-process adapters ignore unknown options by
        rejecting them rather than silently dropping them.
        """
        raise NotImplementedError

    def model_info(self) -> dict[str, Any]:
        return {"model_key": self.model_key}

    def close(self) -> None:
        return None
