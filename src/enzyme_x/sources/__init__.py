"""External scientific source adapters (PAZy, UniProt, Europe PMC).

Adapters are isolated from application business logic: they fetch and
normalize source payloads into ``enzyme_x.core.schemas`` records and never
touch the database directly.
"""

from enzyme_x.sources.base import BaseSourceAdapter, HttpSourceClient

__all__ = ["BaseSourceAdapter", "HttpSourceClient"]
