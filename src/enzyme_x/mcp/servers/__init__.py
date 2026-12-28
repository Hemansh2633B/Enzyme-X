"""First-party Enzyme-X MCP servers.

Each module owns one scientific domain, registers its exposures with the shared
registry, and delegates every operation to the canonical Enzyme-X service named
in its metadata. Registering is metadata only — no science lives here.
"""

from __future__ import annotations

from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.servers import (
    evidence,
    hpc,
    literature,
    ml,
    models,
    protein,
    protein_ops,
    web,
    workforce,
)

SERVER_MODULES = (
    literature,
    web,
    protein,
    protein_ops,
    models,
    ml,
    hpc,
    evidence,
    workforce,
)

SERVER_NAMES: tuple[str, ...] = tuple(module.SERVER.name for module in SERVER_MODULES)


def register_all(registry: McpRegistry) -> McpRegistry:
    """Register every first-party server, in a stable order."""
    for module in SERVER_MODULES:
        module.register(registry)
    return registry


__all__ = ["SERVER_MODULES", "SERVER_NAMES", "register_all"]
