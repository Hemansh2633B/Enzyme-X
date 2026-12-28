# Harness — Unsupported and unverified features

This page exists so that nobody has to infer the boundary from marketing prose. It lists what this
milestone **did not** build and what it **did not** exercise. If a claim is not here and not covered
by a test, it is unverified by definition.

## Not implemented

| Area | What is missing | Consequence |
|---|---|---|
| Approval routing | no per-role approval assignment, no email/Slack delivery, no escalation timers | the queue is pull-based: a human runs `harness approvals` or opens the dashboard |
| MCP writes | claim promotion and step approvals are **not** exposed over MCP | an MCP client can read EGIR, never decide |
| Artefact storage | local filesystem only; no S3/GCS backend | a distributed deployment must share the data volume |
| Artefact downloads | 64 MiB per HTTP request, no range/resume | larger artefacts must be read on the host |
| Engine metering | token/cost accounting exists only where an engine reports it | the deterministic engine shows "not metered", never `0` |
| Multi-tenant isolation | one deployment = one trust boundary; API keys map to roles, not tenants | do not share a deployment across mutually untrusted organisations |
| Reports | Markdown only; no PDF, no signed bundle | a signed bundle can be assembled from the artefacts' checksums, not by the harness |
| Run migration | a checkpoint from an incompatible version fails closed; no automatic migration | start a new run after a contract change |
| Agent self-approval | refused by policy, permanently | approval is a human action by design |

## Implemented but not verified in this environment

These paths are wired and unit-tested at their boundaries, but **no GPU, Slurm cluster or external
model provider was available here**. They must not be reported as passing until someone runs them on
the real system and records the result.

| Feature | What *was* tested | What was **not** run |
|---|---|---|
| Local GPU profile | resource planning and job records against the local scheduler abstraction; determinism of the non-GPU path | actual CUDA execution, GPU telemetry on real hardware, VRAM limits |
| Slurm profile | job plan/record/cancel shapes and the `sbatch` command construction | submission to a real controller, queue times, array jobs, `srun` interactivity |
| `langgraph` engine | considered installed? (guarded) and the deterministic engine's equivalence tests | a real LangGraph run against a provider in CI |
| `deep_agent` engine | not installed, reported as missing | any execution |
| Provider-backed models | catalogue, env-var-name reporting, `not configured` states | live calls to OpenAI/Anthropic/NVIDIA endpoints; token accounting against a real bill |
| Remote MCP servers | trust-list validation, refusal of untrusted servers, secret redaction | a real remote MCP handshake over the internet |
| PostgreSQL | URL handling and migrations path in tests with SQLite | a running PostgreSQL server end-to-end |
| Offline profile | deterministic demo with `network_mode: none` in the compose file (configuration validated) | a container run inside this sandbox (Docker is not available here) |

Anything in that table is *documented*, not *demonstrated*. The evaluation report and the PR body say
so explicitly, and the acceptance criteria for this milestone only allow those checks to be marked
passed when they were executed on the corresponding system.

## Explicit non-claims

- A completed harness run means the tools ran and their outputs were recorded. It does **not** mean
  the science is right, the literature is complete, or a claim is true.
- `evidence_class` labels describe the *origin* of a number (experimental record, literature
  assertion, computation, hypothesis). They are not confidence scores.
- The dashboard never renders a model-generated sentence as a verified fact, and the report repeats
  that disclaimer. Removing it from a quoted report misrepresents the artefact.
- `harness doctor` reporting `degraded` on a stock offline install is correct, not a bug: no provider
  is configured and the MCP extra is absent.
