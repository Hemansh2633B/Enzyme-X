"""Optional MCP adapter over the Enzyme-X harness tools.

See :mod:`enzyme_x.mcp_adapter.server` for the safety posture. Importing this
package never requires the ``mcp`` extra.
"""

from __future__ import annotations

__all__ = [
    "McpConfig",
    "build_policy",
    "build_server",
    "dispatch_tool",
    "exposed_tools",
    "mcp_tool_name",
]

from typing import Any


def __getattr__(name: str) -> Any:
    from enzyme_x.mcp_adapter import server as server_module

    return getattr(server_module, name)
