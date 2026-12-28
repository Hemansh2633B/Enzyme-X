# Harness — Deployment profiles

Four profiles, in increasing order of trust and hardware. Pick the smallest one that does the job;
everything above it is optional and reported as *not installed* rather than assumed.

| Profile | Needs | Installs | Runs | Network |
|---|---|---|---|---|
| **Core / CPU-local** | Python 3.11+, 2 GB RAM | `enzyme-x` (no extras) | deterministic engine, tools, policy, checkpoints, API, dashboard | none for a deterministic run |
| **Harness (agent)** | + `harness` extra (LangGraph), optionally `mcp` | `pip install "enzyme-x[harness,mcp]"` | LangGraph engine, MCP servers, agent engines | egress to the provider you configure |
| **Local GPU** | + a CUDA-capable GPU and the `protein` extra | `pip install "enzyme-x[protein,prediction]"` | structure/prediction tools | model weights are downloaded once, then optional |
| **Slurm / HPC** | + a reachable cluster and a `sbatch` submission path | core + `hpc` usage (no extra package) | job submission for expensive compute | cluster login node |

The **offline** profile is not a fifth row: it is the core profile with egress removed, used to prove
that a demonstration needs nothing external.

```bash
# 1. core, local development
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
enzyme-x init && enzyme-x harness demo

# 2. harness profile (optional engine + MCP)
pip install -e ".[harness,mcp]"
enzyme-x harness doctor

# 3. docker compose variants
docker compose -f compose/compose.yaml up --build                       # api + web (core)
docker compose -f compose/compose.yaml --profile harness run --rm harness enzyme-x harness demo
docker compose -f compose/compose.yaml --profile offline run --rm offline # network_mode: none
```

## Environment variables (names only)

Credentials are **never** written into configuration files: the config stores the *name* of an
environment variable and the process reads the value from its environment.

| Variable | Meaning |
|---|---|
| `ENZYME_X_DATA_DIR` | root for the database, checkpoints, artefacts, policy log |
| `ENZYME_X_DATABASE_URL` | SQLAlchemy URL; SQLite by default, PostgreSQL with the `postgres` extra |
| `ENZYME_X_ENVIRONMENT` | `development` / `test` / `production` (production warns if unauthenticated) |
| `ENZYME_X_API_KEYS_JSON` | `{"key": "role"}` map; roles are `reader`, `researcher`, `admin` |
| `ENZYME_X_CORS_ORIGINS` | comma-separated allowed origins for the browser client |
| `ENZYME_X_TRUSTED_PROXIES` | proxy CIDRs allowed to set the client IP for rate limiting |
| `ENZYME_X_HARNESS_ENABLED` | `true` to allow harness runs |
| `ENZYME_X_HARNESS_DEFAULT_ENGINE` | `deterministic` (default) / `langgraph` / `deep_agent` |
| `ENZYME_X_AGENT_HARNESS_PROVIDERS` | JSON list of provider declarations, each naming its `*_env` variables |
| `ENZYME_X_AGENT_HARNESS_MODELS` | JSON list of model aliases per provider |
| `ENZYME_X_AGENT_HARNESS_ROLES` | JSON object mapping agent role → provider/model |
| `ENZYME_X_AGENT_HARNESS_TELEMETRY` | `events` (default) / `events+otel` / `off` |
| `ENZYME_X_MCP_NETWORK_ENABLED` | allow MCP tools that reach the network |
| `ENZYME_X_MCP_ENABLE_WRITE_TOOLS` | allow MCP tools that write |
| `ENZYME_X_MCP_EXTERNAL_SERVERS` | JSON list of trusted remote MCP servers (see `docs/mcp/05-external-servers.md`) |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `NVIDIA_NIM_API_KEY`, … | referenced *by name* from a provider declaration; the value stays in the process environment |

`enzyme-x harness models` prints which of these are present, as booleans, and never prints a value.
`enzyme-x harness doctor` says which of them a *working* profile would still need.

## Docker profiles

`compose/compose.yaml` contains:

| Service | Profile | Notes |
|---|---|---|
| `api` | default | uvicorn + harness enabled, `INSTALL_HARNESS_EXTRAS=1` adds the optional extras |
| `web` | default | nginx-served dashboard, proxies `/api` |
| `postgres` | `postgres` | opt-in database; requires `POSTGRES_PASSWORD` |
| `worker` | `worker` | one-off CLI shell (`… run --rm worker enzyme-x …`) |
| `harness` | `harness` | one-off harness shell with the agent extras installed |
| `offline` | `offline` | `network_mode: none`, deterministic engine, its own data volume |

The `offline` service is the honest demonstration: with no network namespace, a deterministic run
succeeds and a provider-backed one cannot. That is the difference between “we did not test it” and
“it needs no network”.

## Trusted server deployment

1. **TLS terminates in front of the API.** Use the bundled nginx (`docker/nginx.conf`) or your own
   proxy; never expose uvicorn directly to the internet.
2. **Authentication is required.** Set `ENZYME_X_API_KEYS_JSON`; the API refuses `POST` for the
   `reader` role. `ENZYME_X_ENVIRONMENT=production` logs a warning when no key is configured.
3. **Set `ENZYME_X_TRUSTED_PROXIES`** to the proxy CIDR so rate limiting sees the real client IP.
4. **Run as a non-root user** (`docker/Dockerfile.api` creates `enzyme`), with `/data` as the only
   writable volume.
5. **Egress policy.** The default posture is: harness runs need no egress; MCP network tools are
   off; provider calls happen only for engines you configured. If your environment has an egress
   proxy, point the provider `base_url` at it and keep `ENZYME_X_MCP_NETWORK_ENABLED=false` unless
   an MCP tool genuinely needs the internet.
6. **Remote MCP servers are trusted explicitly.** An external server is called only if it is listed
   in `ENZYME_X_MCP_EXTERNAL_SERVERS` with its trust level; an untrusted server is never invoked.
7. **Artefact downloads are served from the data volume only** and capped at 64 MiB per request.

## Storage and backups

| Path | Contents | Backup? |
|---|---|---|
| `$ENZYME_X_DATA_DIR/enzyme_x.db` (or PostgreSQL) | EGIR sessions, harness runs/steps/invocations, evidence | **yes** — the system of record |
| `$ENZYME_X_DATA_DIR/derived/harness/checkpoints/` | one directory per run, pruned to `harness_max_checkpoints_per_run` | optional: needed only to resume a paused run |
| `$ENZYME_X_DATA_DIR/derived/harness/artifacts/` | tool artefacts (checksummed) | yes, if you need the files |
| `$ENZYME_X_DATA_DIR/derived/policy/decisions.jsonl` | append-only, hash-chained policy log | **yes** — never edit or truncate |
| `$ENZYME_X_DATA_DIR/evaluation/` | stored evaluation runs and reports | yes |

```bash
enzyme-x database backup --out backups/enzyme-x-$(date +%F).dump
enzyme-x database integrity          # verifies the database and the policy chain
```

Restore into an empty data directory (`enzyme-x database restore --from …`), then run
`enzyme-x harness doctor` and `GET /health/ready` before re-opening the service. Checkpoints are
only meaningful for the database they were written against: after a restore, resume is safe but the
run's history must be the restored one.

## What never leaves the deployment

By default nothing content-bearing is exported:

- `/metrics` exports counters only (runs by state, tool calls, pending approvals, readiness);
- structured logs record paths, statuses, latencies, request ids — not bodies;
- `ENZYME_X_AGENT_HARNESS_TELEMETRY=events` stays in-process; `events+otel` is opt-in and must be
  pointed at a collector you control;
- paper full text, sequences and credentials are never attached to a metric or a log line.

If you enable `events+otel`, treat the collector as an extension of the trust boundary: it can see
model-route metadata (provider alias, role, token counts) even when it cannot see content.

## Known limits of these profiles

- The GPU and Slurm profiles are documented and wired (resource planning, job records, cancellation)
  but **not exercised in CI**; see `docs/harness/11-unsupported-and-unverified.md` for exactly what
  was and was not run.
- The `deep_agent` engine requires the `deepagents` extra; it is not part of any default profile.
- PostgreSQL is optional; SQLite is the default and the only database used in CI.
