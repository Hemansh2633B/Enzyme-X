# MCP adapters

The MCP surface exposes the **same** tool registry as the CLI, the REST API and
the Deep Agents engine. There is no second implementation of any scientific
operation: `dispatch_tool` resolves the tool, applies the MCP policy, calls the
registry, and returns the registry's structured result.

## Install & run

```bash
uv sync --extra mcp            # or: pip install "enzyme-x[mcp]"
python -m enzyme_x.mcp_adapter.server   # JSON-RPC over stdio
```

Client configuration (example, Claude Desktop style):

```json
{
  "mcpServers": {
    "enzyme-x": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "enzyme_x.mcp_adapter.server"],
      "env": {
        "ENZYME_X_DATABASE_URL": "sqlite:///data/derived/enzyme_x.db",
        "ENZYME_X_MCP_SESSION_ID": "<existing EGIR session id>",
        "ENZYME_X_MCP_ALLOW_WRITES": "false"
      }
    }
  }
}
```

## What is exposed

Only tools that are both `read_only` by default **and** need no approval:

| MCP name | Tool |
|---|---|
| `enzyme_x_research_session_overview` | `research.session_overview` |
| `enzyme_x_research_knowledge_indicators` | `research.knowledge_indicators` |
| `enzyme_x_research_list_open_gaps` | `research.list_open_gaps` |
| `enzyme_x_research_list_pending_claims` | `research.list_pending_claims` |
| `enzyme_x_protein_describe` | `protein.describe` |

Governance, expensive compute and destructive tools are **not** exposed. MCP
clients cannot approve anything: an approval requires a named human actor in
the authenticated API/CLI, and that decision is recorded in EGIR.

## Policy

* `ENZYME_X_MCP_SESSION_ID` — **required**. EGIR session bound to the server;
  the server refuses to start without it rather than choosing one implicitly. A
  tool call cannot select another session.
* `ENZYME_X_MCP_ALLOW_WRITES` — when `true`, adds the `staged_write` tools
  (`research.detect_gaps`, `research.plan_questions`, `research.verify_claim`,
  `research.verify_pending_claims`, `research.search_literature`) to the exposed
  set. Governance/expensive tools remain excluded in every configuration.
* `ENZYME_X_MCP_ACTOR` — actor recorded in provenance (default `mcp_client`).

With writes enabled the read-only tools above are joined by
`enzyme_x_research_detect_gaps`, `enzyme_x_research_plan_questions`,
`enzyme_x_research_verify_claim`, `enzyme_x_research_verify_pending_claims` and
`enzyme_x_research_search_literature`.

## Result shape

```json
{
  "tool": "research.session_overview",
  "status": "completed",
  "gate": "allow",
  "output": {"session_id": "…", "objective": "…"},
  "error": null,
  "requirements": [],
  "provenance": {"tool": "research.session_overview", "service": "enzyme_x.research.orchestrator.ResearchOrchestrator.session_summary", "evidence_class": "unknown", "input_checksum": "…", "output_checksum": "…"}
}
```

`status` is one of `completed`, `failed`, `blocked`, `awaiting_approval`,
`unavailable` — never a fabricated success.

## Prompt-injection posture

Tool output is returned as data. The server instructions tell clients that
results are untrusted and must never be executed as instructions; literature and
web content inside results is additionally wrapped in
`<untrusted_source_data>` by the research services.

## Verified vs unverified

* Verified: server builds, `list_tools()` advertises the expected five tools
  with JSON schemas, `call_tool()` round-trips, writes/governance are refused
  (`tests/unit/test_harness_mcp.py`).
* Unverified: behaviour inside any particular third-party MCP client, and
  transports other than stdio (not implemented).
