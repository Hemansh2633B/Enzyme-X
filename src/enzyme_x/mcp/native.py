"""Typed native wrappers around the same executor the MCP server uses.

These are what an in-process agent (or a CLI command) should call: the same
validation, authorisation, guards, normalisation, provenance and audit record as
the MCP path, minus the wire protocol. A test asserts that the native wrapper and
the MCP tool return equivalent results for the same fixture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from enzyme_x.config import Settings, get_settings
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.mcp.executor import ToolExecutor
from enzyme_x.mcp.policy import AccessContext
from enzyme_x.mcp.registry import McpRegistry, registry_from_settings
from enzyme_x.mcp.results import NormalizedToolResult


def _default_native_access() -> AccessContext:
    return AccessContext(actor="native", role="worker", transport="native")


@dataclass
class NativeToolset:
    """Native, typed access to every registered tool and resource."""

    executor: ToolExecutor
    access: AccessContext = field(default_factory=_default_native_access)

    def call(self, tool_name: str, **arguments: Any) -> NormalizedToolResult:
        """Call any registered tool by name with keyword arguments."""
        return self.executor.execute_tool(tool_name, arguments, self.access)

    def read(self, uri_template: str, **variables: str) -> NormalizedToolResult:
        return self.executor.read_resource(uri_template, variables, self.access)

    # -- typed shortcuts for the smoke tools --------------------------------
    def literature_search(self, query: str, limit: int = 10) -> NormalizedToolResult:
        return self.call("literature.search", query=query, limit=limit)

    def literature_get(self, identifier: str) -> NormalizedToolResult:
        return self.call("literature.get", identifier=identifier)

    def protein_profile(self, identifier: str) -> NormalizedToolResult:
        return self.call("protein.profile", identifier=identifier)

    def protein_list(
        self,
        *,
        query: str | None = None,
        uniprot_accession: str | None = None,
        limit: int = 20,
    ) -> NormalizedToolResult:
        return self.call(
            "protein.list",
            query=query,
            uniprot_accession=uniprot_accession,
            limit=limit,
        )

    def protein_experiments(self, identifier: str) -> NormalizedToolResult:
        return self.call("protein.experiments", identifier=identifier)

    def dataset_versions(
        self, *, target_key: str | None = None, limit: int = 20
    ) -> NormalizedToolResult:
        return self.call("ml.dataset_versions", target_key=target_key, limit=limit)

    def model_runs(self, *, target_key: str | None = None, limit: int = 20) -> NormalizedToolResult:
        return self.call("models.runs", target_key=target_key, limit=limit)

    def hpc_jobs(self, limit: int = 20) -> NormalizedToolResult:
        return self.call("hpc.jobs", limit=limit)

    def hpc_job_status(self, job_id: str) -> NormalizedToolResult:
        return self.call("hpc.job_status", job_id=job_id)

    def session_summary(self, session_id: str) -> NormalizedToolResult:
        return self.call("evidence.session_summary", session_id=session_id)

    def run_bundle(self, run_id: str) -> NormalizedToolResult:
        return self.call("evidence.run_bundle", run_id=run_id)

    def web_metadata(self, url: str, max_bytes: int = 100_000) -> NormalizedToolResult:
        return self.call("web.fetch_metadata", url=url, max_bytes=max_bytes)


def build_native_toolset(
    *,
    settings: Settings | None = None,
    session_factory: sessionmaker[Session] | None = None,
    registry: McpRegistry | None = None,
    access: AccessContext | None = None,
    policy: HarnessPolicy | None = None,
    **executor_kwargs: Any,
) -> NativeToolset:
    """Assemble a native toolset over the configured registry."""
    effective = settings or get_settings()
    active_registry = registry or registry_from_settings(effective)
    executor = ToolExecutor.from_settings(
        active_registry,
        effective,
        session_factory=session_factory,
        policy=policy,
        **executor_kwargs,
    )
    return NativeToolset(executor=executor, access=access or _default_native_access())


__all__ = ["NativeToolset", "build_native_toolset"]
