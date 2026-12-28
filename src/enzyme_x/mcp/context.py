"""The explicit dependency bundle handed to every MCP service function.

Services never reach for global state: a database session, the settings object,
the caller's access context and the execution identity are all passed in. That
is what lets the same service be called from the native wrapper, an in-memory
MCP test and a real HTTP request with an authenticated principal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.mcp.policy import AccessContext


class McpServiceError(EnzymeXError):
    """A service was called without a dependency it declared."""


@dataclass
class McpCallContext:
    """Everything a service function is allowed to use."""

    settings: Settings
    db: Session | None = None
    access: AccessContext = field(default_factory=AccessContext)
    server: str = ""
    transport: str = "stdio"
    execution_id: str = ""
    session_id: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def require_db(self) -> Session:
        if self.db is None:
            raise McpServiceError("this service needs a database session but none was provided")
        return self.db

    def fetcher(self) -> Any:
        """Injected network fetcher (tests) or ``None`` for the real client."""
        return self.extras.get("fetcher")

    def resolver(self) -> Any:
        return self.extras.get("resolver")


__all__ = ["McpCallContext", "McpServiceError"]
