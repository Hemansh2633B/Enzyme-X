"""Structure-prediction adapters (ESMFold2, AlphaFold 3 external runner)."""

from enzyme_x.model_zoo.structure.alphafold3 import (
    AlphaFold3Adapter,
    build_af3_input,
    parse_af3_outputs,
    resolve_af3_runner,
)
from enzyme_x.model_zoo.structure.base import (
    StructurePredictionAdapter,
    StructurePredictionRequest,
    StructurePredictionResult,
)
from enzyme_x.model_zoo.structure.esmfold2 import ESMFOLD2_VARIANTS, ESMFold2Adapter

__all__ = [
    "ESMFOLD2_VARIANTS",
    "AlphaFold3Adapter",
    "ESMFold2Adapter",
    "StructurePredictionAdapter",
    "StructurePredictionRequest",
    "StructurePredictionResult",
    "build_af3_input",
    "parse_af3_outputs",
    "resolve_af3_runner",
]
