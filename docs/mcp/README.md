# MCP integration layer (Milestones 2 and 4)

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
| [07-literature-intelligence.md](07-literature-intelligence.md) | live literature tools, egress profiles, staged claim writes |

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
| `literature` | `literature.search`, `literature.get`, `literature.search_literature`, `literature.get_publication`, `literature.get_open_access_full_text`, `literature.get_references`, `literature.get_citations`, `literature.get_publication_versions`, `literature.compare_publication_versions`, `literature.extract_candidate_claims`, `literature.get_claim_evidence_spans` | `enzyme-x://publication/{identifier}` | `literature_review`, `evidence_dossier` |
| `web` | `web.fetch_metadata` (only when network is enabled) | — | — |
| `protein` | `protein.profile`, `protein.list`, `protein.experiments` | `enzyme-x://protein/{identifier}`, `enzyme-x://experiment/{experiment_id}` | `protein_assessment` |
| `models` | `models.runs` | `enzyme-x://model-run/{run_id}` | — |
| `ml` | `ml.dataset_versions`, `ml.dataset_eligibility`, `ml.dataset_version`, `ml.training_catalogue`, `ml.runs`, `ml.run`, `ml.leakage_audit`, `ml.uncertainty`, `ml.domain`, `ml.compare`, `ml.planner`, `ml.research_loop`, `ml.champion`, `ml.strategy_compare`, `ml.acquisition_history`, `ml.budget` (+9 compute-tier tools: matrix, ablations, training plan/execute, locked-test freeze, replay, report export, AL benchmark, prioritise) | `enzyme-x://dataset-version/{dataset_id}` | `model_critique`, `experiment_plan_review` |
| `hpc` | `hpc.jobs`, `hpc.job_status`, `hpc.inspect_hardware`, `hpc.inspect_readiness`, `hpc.inspect_available_tools`, `hpc.estimate_resources`, `hpc.estimate_storage`, `hpc.plan_workflow`, `hpc.stream_or_retrieve_logs`, `hpc.list_artifacts`, `hpc.retrieve_artifact`, `hpc.verify_artifact_checksum` (+4 compute-tier tools: submit, cancel, resume, reproducibility export) | — | — |
| `evidence` | `evidence.session_summary`, `evidence.run_bundle` | `enzyme-x://session/{session_id}`, `enzyme-x://artifact/{name}` | `research_planning`, `report_generation` |
| `workforce` | `workforce.roles`, `workforce.plan`, `workforce.status`, `workforce.runs`, `workforce.reports`, `workforce.synthesis`, `workforce.critique`, `workforce.memory_search`, `workforce.contradictions`, `workforce.skills` (+6 compute-tier tools: run, resume, cancel, propose/approve memory, approve job) | — | `workforce_synthesis_review` |

The `ml` server's compute tier follows the `protein_ops` tier: it is registered only
with `ENZYME_X_MCP_ENABLE_COMPUTE_TOOLS` (or write tools) and covers matrix
construction, ablations, training planning/execution, locked-test protocol freezing,
replay, report export and the retrospective active-learning tools. Training goes
through the prediction service — no raw database writes — and cannot change a target
definition, an eligibility threshold or the locked-test switch. See
`../ml/AGENT_OPERATIONS.md`.

The `hpc` server's compute tier submits to the *existing* local or Slurm scheduler after
per-user/per-session budgets and a recorded human approval; only registered workloads with
fixed-argument builders can run, and artifacts are checksum-verified. See
`../hpc/AGENT_OPERATIONS.md`.

The `workforce` server's compute tier executes and governs a workforce run: a run needs a
named human approver, memory approval needs an approver who is not the record's producer, and
job approval is recorded before a submission is attempted. Its read tier is the roster, plan,
run views, reports, synthesis, critique, memory search and playbooks. See
`../workforce/AGENT_WORKFORCE.md`.

Everything outside the `ml`, `hpc` and `workforce` compute tiers is **read-only**. That one
tool is a *staged write*: it lands unverified candidates and their evidence spans,
and promotion still needs the CLI/API path where an authenticated actor and an
EGIR approval are recorded. Writes to trusted tables, compute and submissions are
not exposed at all.

`literature.*_literature`, `get_publication*`, `get_open_access_full_text`,
`get_references`, `get_citations` and `compare_publication_versions` are
`pinned_upstream` egress: fixed official hosts, no caller-supplied URL. See
[07-literature-intelligence.md](07-literature-intelligence.md).

## Status (2026-12-28)

* Registry, executor, guards, audit, eight servers (read and gated compute
  tiers), resources, prompts, stdio and authenticated Streamable HTTP, discovery CLI
  and the untrusted
  external client: implemented, linted, type-checked, and covered by offline tests
  (in-memory server, real stdio subprocess, ASGI HTTP auth matrix, fake external
  sessions).
* Milestone 4 adds live literature access with `pinned_upstream` egress and one
  staged-write tool. Its adapters are tested against recorded provider shapes; no
  test makes a live provider call.
* Not verified: any live external MCP server, a real OAuth provider issuing
  tokens (static verifier only), scheduler-backed HPC status, live bibliographic
  APIs (rate limits, drift, outages) and production deployment behind a TLS
  terminator.
* Not implemented: write/compute tools for the other scientific domains, MCP
  notifications/subscriptions, sampling/elicitation callbacks, and MCP tool
  injection into the Deep Agents engine (tools remain out of scope for the agent
  harness until the domain tool catalogue lands).

`enzyme_x.mcp_adapter` (Milestone H1) still serves harness tools over stdio; it
is untouched by this milestone and remains the bridge for EGIR run tools.
