# 00 — Design note

## Problem

Enzyme-X already has one implementation of each scientific operation: service
functions over a normalized SQLAlchemy schema, an EGIR orchestrator, a typed
harness tool registry, and an execution harness that gates every tool call.
Agents (in this repo or in a host application) need to reach those operations.

The obvious approach — write MCP servers that "do the work" — fails three ways:

1. **Duplicated science.** A server that queries the database itself can drift
   from the service the CLI and harness use.
2. **Unaccountable authority.** MCP is a remote-capable protocol; a server that
   exposes writes without a policy gate is an incident, not a feature.
3. **Prompt-injection by design.** Remote MCP servers return model-readable
   text; anything that treats remote output as instructions inherits whatever
   authority the agent had.

## Decision

Build a **thin exposure platform**, not a second implementation:

* One registry of exposures (tools, resources, prompts), each declaring metadata
  an operator can audit: version, schemas, service binding, permission class,
  intensity, timeout, data classification, provenance, approval requirement and
  allowed agent roles.
* One executor that validates, authorises, guards, times out, normalises, records
  provenance and writes an audit record — for the native wrapper *and* for every
  MCP handler.
* Exposure modules contain **no science**: they resolve the registry's `service`
  dotted path at call time. A test asserts every path resolves and that native
  and MCP results are equal for the same fixture.
* Network egress, writes and compute are off by default even though the code
  paths exist; enabling them needs operator configuration plus explicit grants.
  Milestone 4 refined this into an **egress profile**: a caller-supplied URL
  (`arbitrary_url`) still needs the network policy, while a fixed official
  upstream (`pinned_upstream`, hosts declared in the manifest) may run with the
  network policy off but never without authentication, a grant and the declared
  host list.
* Remote MCP servers are disabled by default, allowlisted, per-tool granted, and
  their output is wrapped as untrusted data.

## Reuse audit (what already existed)

| Need | Reused | Not rebuilt |
|---|---|---|
| SSRF guard | `enzyme_x.core.security.validate_external_url` | a second URL checker |
| policy gate | `enzyme_x.harness.policy.HarnessPolicy` (`ToolRisk`, approvals) | a parallel permission engine |
| argument/output redaction | `harness.serialization.sanitize_payload`, `bounded_text`, `sha256_hex`; `core.security.redact_secrets` | new redaction rules |
| untrusted wrapping | `harness.tools.wrap_untrusted` | a new envelope format |
| strict argument models | `harness.tools.ArgsModel` (extra="forbid") | looser ad-hoc parsing |
| provenance/checksums | `harness` serialization helpers | ad-hoc hashing |
| H1 MCP server | `enzyme_x.mcp_adapter` (harness tools, stdio) | left untouched |

## Invariants

1. `enzyme_x.mcp` imports no MCP SDK at package import; the core install works
   without the extra (proved in a subprocess with a meta-path blocker).
2. No server module contains a scientific calculation, a SQL query or a network
   call of its own.
3. No unauthenticated remote transport can be built; `build_streamable_http_app`
   raises without a verifier and OAuth settings.
4. Every call — allowed, denied, invalid, timed out — produces an audit record
   with a redacted argument summary and no secret values.
5. Remote MCP output is data. It cannot grant a tool, change a role or relax a
   policy, and a test proves the injected "grant" text stays inside the data
   envelope.
6. Defaults are the safe ones: no network tools, no write tools, no external
   servers, read-only stdio.

## Out of scope (deliberately)

* Domain-complete tool catalogues for protein, model, ML and HPC work. The
  literature catalogue was extended in Milestone 4 (see
  [07-literature-intelligence.md](07-literature-intelligence.md)); the other
  domains still have only their read-only surface.
* Write/compute/submission tools for the other domains (the gate exists; the
  tools do not). The one shipped write is the literature *staged* write, which
  cannot touch a trusted table.
* Live OAuth flows (introspection/JWT verifiers) — the `verify_token` seam is
  there, the static verifier proves the wiring.
* MCP into the Deep Agents engine (Milestone 1 deliberately shipped with no
  tools; wiring tools is the next milestone, not a quiet addition to this one).
* Notifications, subscriptions, sampling and elicitation callbacks.
