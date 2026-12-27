"""Unified model zoo (Sprint 2/3): representation/structure/interaction/
design/provider/tool registry and adapters.

Layout (Part A of the Sprint 2+3 directive)::

    model_zoo/
      registry.py        typed ModelCards + probes + create_adapter
      provenance.py      complete per-run provenance records
      embeddings/        ESMC adapter (Biohub esm package)
      design/            ESM3-open adapter (generative hypotheses only)
      structure/         ESMFold2 + AlphaFold3(external checkout) adapters
      interaction/       Chai-1 adapter (Boltz-2 runner stays in protein_intelligence)
      providers/         BioNeMo NIM provider (env-based auth)
      storage/           content-addressed cache keys + atomic writes

Existing ESM-2/ProtT5/SaProt adapters remain in ``protein_intelligence``;
this package cards every model (implemented, gated, api-only, or
evaluated) with separate code/weight licences and honest availability.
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
