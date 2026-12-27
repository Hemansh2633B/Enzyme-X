"""MCP adapters: same registry, read-only default, no self-approval.

Skipped when the optional ``mcp`` extra is absent.
"""

from __future__ import annotations

import asyncio
import importlib.util

import pytest

from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp_adapter.server import (
    McpConfig,
    build_policy,
    build_server,
    dispatch_tool,
    exposed_tools,
    mcp_tool_name,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mcp") is None,
    reason="mcp not installed (mcp extra)",
)


def _config(egir_session) -> McpConfig:
    return McpConfig(session_id=egir_session.id, actor="mcp_test")


def test_policy_defaults_to_read_only() -> None:
    read_only = build_policy(McpConfig(session_id="s"))
    assert read_only.allowed_risks == frozenset({ToolRisk.READ_ONLY})
    writes = build_policy(McpConfig(session_id="s", allow_writes=True))
    assert ToolRisk.STAGED_WRITE in writes.allowed_risks
    assert ToolRisk.GOVERNANCE_GATED not in writes.allowed_risks
    assert ToolRisk.GOVERNANCE_GATED in writes.approval_risks


def test_exposed_tools_are_read_only_and_importable(egir_session) -> None:
    descriptors = exposed_tools(_config(egir_session))
    assert descriptors
    assert all(descriptor.risk is ToolRisk.READ_ONLY for descriptor in descriptors)
    assert all(not descriptor.requires for descriptor in descriptors)
    names = {mcp_tool_name(descriptor.name) for descriptor in descriptors}
    assert "enzyme_x_research_session_overview" in names


def test_dispatch_executes_read_tool_with_provenance(db, settings, egir_session) -> None:
    result = dispatch_tool(
        "enzyme_x_research_session_overview",
        {},
        db=db,
        settings=settings,
        config=_config(egir_session),
    )
    assert result["status"] == "completed"
    assert result["provenance"] is not None
    assert result["provenance"]["service"].endswith("session_summary")
    assert result["output"]["session_id"] == egir_session.id


def test_dispatch_blocks_governance_and_writes(db, settings, egir_session) -> None:
    config = _config(egir_session)
    governance = dispatch_tool(
        "enzyme_x_evidence_apply_claim",
        {"claim_id": "unknown"},
        db=db,
        settings=settings,
        config=config,
    )
    assert governance["status"] == "awaiting_approval"
    staged_write = dispatch_tool(
        "enzyme_x_research_detect_gaps", {}, db=db, settings=settings, config=config
    )
    assert staged_write["status"] == "blocked"
    assert "not_in_allowlist" in (staged_write["error"] or "") or "denied" in (
        staged_write["error"] or ""
    )


def test_canonical_tool_names_are_accepted(db, settings, egir_session) -> None:
    result = dispatch_tool(
        "research.session_overview",
        {},
        db=db,
        settings=settings,
        config=_config(egir_session),
    )
    assert result["status"] == "completed"


def test_server_lists_tools_with_input_schemas(session_factory, settings, egir_session) -> None:
    server = build_server(
        session_factory=session_factory, settings=settings, config=_config(egir_session)
    )
    tools = asyncio.run(server.list_tools())
    assert tools
    names = {tool.name for tool in tools}
    assert names == {
        mcp_tool_name(descriptor.name) for descriptor in exposed_tools(_config(egir_session))
    }
    identifier_tool = next(tool for tool in tools if tool.name == "enzyme_x_protein_describe")
    assert identifier_tool.input_schema["required"] == ["identifier"]
    assert identifier_tool.description


def test_server_call_round_trips(session_factory, settings, egir_session) -> None:
    server = build_server(
        session_factory=session_factory, settings=settings, config=_config(egir_session)
    )
    result = asyncio.run(server.call_tool("enzyme_x_research_list_open_gaps", {"limit": 5}))
    text = result.content[0].text  # type: ignore[union-attr]
    assert '"status":"completed"' in text.replace(" ", "")
