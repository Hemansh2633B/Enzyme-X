"""Unified model registry (Phase 3): representation/structure/design cards.

Existing ESM-2/ProtT5/SaProt adapters stay in ``protein_intelligence``;
this package cards every model (implemented, gated, or evaluated) with
licence status and honest availability, and provides the ESMC adapter.
"""

from enzyme_x.model_zoo.registry import (
    MODEL_REGISTRY,
    ModelCard,
    create_adapter,
    get_model_card,
    list_model_cards,
    probe_all_models,
    probe_model,
)

__all__ = [
    "MODEL_REGISTRY",
    "ModelCard",
    "create_adapter",
    "get_model_card",
    "list_model_cards",
    "probe_all_models",
    "probe_model",
]
