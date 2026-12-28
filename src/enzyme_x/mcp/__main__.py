"""``python -m enzyme_x.mcp <server>`` — serve one MCP server over stdio.

This is the entry point a desktop host (Claude Desktop, Cursor, ...) launches:
a local subprocess, read-only by default, with no HTTP surface at all.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from enzyme_x.config import get_settings
from enzyme_x.mcp.executor import ToolExecutor
from enzyme_x.mcp.policy import AccessContext
from enzyme_x.mcp.registry import registry_from_settings
from enzyme_x.mcp.transport import run_stdio


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m enzyme_x.mcp")
    parser.add_argument("server", help="Server name, e.g. literature")
    parser.add_argument(
        "--role",
        default=None,
        help="Agent role for this session (default from ENZYME_X_MCP_DEFAULT_ROLE).",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    from enzyme_x.database.session import create_engine_and_sessionmaker

    _, factory = create_engine_and_sessionmaker(settings)
    registry = registry_from_settings(settings)
    executor = ToolExecutor.from_settings(registry, settings, session_factory=factory)
    access = AccessContext(
        actor="stdio-client",
        role=args.role or settings.mcp_default_role,
        transport="stdio",
    )
    run_stdio(args.server, registry=registry, executor=executor, access=access)
    return 0


if __name__ == "__main__":  # pragma: no cover - process entry point
    sys.exit(main())
