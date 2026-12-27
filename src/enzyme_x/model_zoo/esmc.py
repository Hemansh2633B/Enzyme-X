"""Backwards-compatible re-export.

The ESMC adapter now lives in :mod:`enzyme_x.model_zoo.embeddings.esmc`
(part of the Sprint 2/3 model-zoo layout); this module preserves the
pre-existing import path ``enzyme_x.model_zoo.esmc``.
"""

from __future__ import annotations

from enzyme_x.model_zoo.embeddings.esmc import (
    CONTEXT_LENGTH,
    ESMC_VARIANTS,
    ESMCAdapter,
)

__all__ = ["CONTEXT_LENGTH", "ESMC_VARIANTS", "ESMCAdapter"]
