# MCP integration layer (Milestone 2)

Enzyme-X exposes its **canonical scientific services** to agent hosts over the
Model Context Protocol — and nothing else. A server module never implements
science; it declares metadata and points at the service function that already
exists.

```
Enzyme-X service function            (enzyme_x.services…, enzyme_x.research…, …)
    └── native typed wrapper          (enzyme_x.mcp.native  → ToolExecutor)
            └── MCP exposure          (tool / resource / prompt → same ToolExecutor)
```

| Document | Contents |
|---|---|
| [00-design-note.md](00-design-note.md) | problem, decision, reuse audit, invariants, out of scope |
| [01-architecture.md](01-architecture.md) | registry, executor, one-implementation rule, lifecycle |
| [02-tools-and-permissions.md](02-tools-and-permissions.md) | tool catalogue, permission classes, role matrix, grants, policy bridge |
| [03-resources-and-prompts.md](03-resources-and-prompts.md) | URIs, field projections, prompt templates |
| [04-transports-and-auth.md](04-transports-and-auth.md) | stdio, Streamable HTTP, bearer auth, Host/Origin allowlist |
| [05-external-servers.md](05-external-servers.md) | allowlist, grants, secret scoping, untrusted data |
| [06-operations.md](06-operations.md) | CLI, settings, doctor checks, runbook, triage |

## Quick start

```bash
pip install "enzyme-x[mcp]"

enzyme-x mcp list                    # servers and what they expose
enzyme-x mcp doctor                  # readiness checks (SDK, bindings, auth, audit)
enzyme-x mcp inspect protein         # tools/resources/prompts + metadata
enzyme-x mcp describe literature.search
enzyme-x mcp call protein.list --args '{"limit": 5}'   # native path, same code as MCP
```

Local stdio server (for Claude Desktop, Cursor, or any MCP host):

```bash
python -m enzyme_x.mcp protein        # read-only by default
```

Authenticated remote transport:

```bash
export ENZYME_X_MCP_HTTP_TOKENS='{"<32-char-token>": {"subject": "alice", "role": "supervisor", "scopes": ["mcp:read"]}}'
export ENZYME_X_MCP_HTTP_ISSUER_URL='https://auth.example.com'
export ENZYME_X_MCP_HTTP_RESOURCE_URL='https://enzyme-x.example.com/mcp'
enzyme-x mcp serve literature --transport streamable-http
```

## What is exposed in this milestone

| Server | Tools | Resources | Prompts |
|---|---|---|---|
| `literature` | `literature.search`, `literature.get` | `enzyme-x://publication/{identifier}` | `literature_review` |
| `web` | `web.fetch_metadata` (only when network is enabled) | — | — |
| `protein` | `protein.profile`, `protein.list`, `protein.experiments` | `enzyme-x://protein/{identifier}`, `enzyme-x://experiment/{experiment_id}` | `protein_assessment` |
| `models` | `models.runs` | `enzyme-x://model-run/{run_id}` | — |
| `ml` | `ml.dataset_versions` | `enzyme-x://dataset-version/{dataset_id}` | `model_critique` |
| `hpc` | `hpc.jobs`, `hpc.job_status` | — | — |
| `evidence` | `evidence.session_summary`, `evidence.run_bundle` | `enzyme-x://session/{session_id}`, `enzyme-x://artifact/{name}` | `research_planning`, `report_generation` |

All are **read-only**. Writes, compute, submissions and claim promotion are not
exposed; they need the CLI/API where an authenticated actor and an EGIR approval
are recorded.

## Status (2026-12-28)

* Registry, executor, guards, audit, seven servers, resources, prompts, stdio and
  authenticated Streamable HTTP, discovery CLI and the untrusted external client:
  implemented, linted, type-checked, and covered by offline tests (in-memory
  server, real stdio subprocess, ASGI HTTP auth matrix, fake external sessions).
* Not verified: any live external MCP server, a real OAuth provider issuing
  tokens (static verifier only), scheduler-backed HPC status, and production
  deployment behind a TLS terminator.
* Not implemented: write/compute tools for the scientific domains, MCP
  notifications/subscriptions, sampling/elicitation callbacks, and MCP tool
  injection into the Deep Agents engine (tools remain out of scope for the agent
  harness until the domain tool catalogue lands).

`enzyme_x.mcp_adapter` (Milestone H1) still serves harness tools over stdio; it
is untouched by this milestone and remains the bridge for EGIR run tools.
