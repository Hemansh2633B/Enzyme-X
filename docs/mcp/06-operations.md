# 06 — Operations

## Install

```bash
pip install "enzyme-x[mcp]"        # the only extra this layer needs
```

Core installs without it: importing `enzyme_x.mcp` pulls no SDK code, and
`enzyme-x mcp list` still works (it reports `sdk: fail` in `doctor`).

## CLI

| Command | Purpose |
|---|---|
| `enzyme-x mcp list [--json]` | servers, transports, tool/resource/prompt counts, network/database flags |
| `enzyme-x mcp doctor [--json]` | SDK, service bindings, write/network exposure, HTTP auth, audit path, external servers |
| `enzyme-x mcp inspect <server> [--no-schemas]` | full manifest of one server |
| `enzyme-x mcp describe <tool>` | one tool: schema, service, permission, roles, timeout |
| `enzyme-x mcp call <tool> --args '{…}' [--role] [--actor]` | native execution path (same code as MCP) |
| `enzyme-x mcp serve <server> --transport stdio\|streamable-http` | run a server |
| `enzyme-x mcp audit [--limit] [--json]` | recent audit records |
| `enzyme-x mcp external [--probe NAME]` | allowlist; `--probe` lists one enabled server's tools |

`doctor` exits non-zero only on `fail` checks; `warn` (e.g. "remote transport
disabled: set …") is informational.

## Settings

| Variable | Default | Effect |
|---|---|---|
| `ENZYME_X_MCP_NETWORK_ENABLED` | `false` | registers `web.fetch_metadata`; still needs a grant + `mcp:network` |
| `ENZYME_X_MCP_ENABLE_WRITE_TOOLS` | `false` | registers write tools (and, as a side effect, compute tools) |
| `ENZYME_X_MCP_ENABLE_COMPUTE_TOOLS` | `false` | registers the heavy/external-tool surface: DSSP, FreeSASA, HMMER, InterProScan, MMseqs2, Foldseek, NIM inference and design planning (`protein_ops` compute tier; see `../protein-intelligence/agent-operations.md`), ML matrix construction, ablations, training plan/execute, locked-test freezing, replay, report export and retrospective active-learning tools (`ml` compute tier; see `../ml/AGENT_OPERATIONS.md`), and HPC submit/cancel/resume/manifest export (`hpc` compute tier; see `../hpc/AGENT_OPERATIONS.md`) |
| `ENZYME_X_MCP_DEFAULT_ROLE` | `worker` | role for stdio sessions |
| `ENZYME_X_MCP_TOOL_TIMEOUT_SECONDS` | `30` | global cap under each tool's own timeout |
| `ENZYME_X_MCP_MAX_OUTPUT_BYTES` | `128000` | normalised result cap (truncation is reported) |
| `ENZYME_X_MCP_MAX_ITEMS` | `100` | list items per result |
| `ENZYME_X_MCP_RATE_LIMIT_PER_MINUTE` | `120` | per caller+tool (0 disables) |
| `ENZYME_X_MCP_MAX_CONCURRENCY` | `4` | per tool; over the cap is a refusal, not a queue |
| `ENZYME_X_MCP_CIRCUIT_FAILURE_THRESHOLD` | `5` | consecutive failures before a tool fails fast |
| `ENZYME_X_MCP_CIRCUIT_COOLDOWN_SECONDS` | `30` | how long the breaker stays open |
| `ENZYME_X_MCP_AUDIT_PATH` | `<data>/derived/mcp/audit.jsonl` | append-only JSONL |
| `ENZYME_X_MCP_HTTP_*` | loopback, port 8000, `/mcp` | remote transport (see 04) |
| `ENZYME_X_ML_MAX_RUNS_PER_REQUEST` | `12` | runs one ML request may execute |
| `ENZYME_X_ML_MAX_MODELS_PER_REQUEST` | `6` | distinct model keys per ML request |
| `ENZYME_X_ML_MAX_FEATURE_CONFIGS_PER_REQUEST` | `6` | distinct feature configurations per ML request |
| `ENZYME_X_ML_MAX_SEEDS_PER_REQUEST` | `5` | seeds per ML request |
| `ENZYME_X_ML_MAX_FOLDS` | `5` | cross-validation folds per request |
| `ENZYME_X_ML_MAX_PLANNER_EXPERIMENTS` | `6` | proposals per planner call |
| `ENZYME_X_ML_MAX_RUNTIME_MINUTES` | `240` | estimated runtime ceiling per request |
| `ENZYME_X_ML_MAX_ARTIFACT_BYTES` | `50000000` | estimated artefact ceiling per request |
| `ENZYME_X_ML_REQUIRE_APPROVAL_ABOVE_RUNS` | `4` | run count above which an approval record is required |
| `ENZYME_X_ML_MIN_SEEDS_FOR_SELECTION` | `3` | seeds required before a selection claim |
| `ENZYME_X_ML_LOCKED_TEST_ENABLED` | `false` | operator switch for locked-test evaluation (never implied by a request) |
| `ENZYME_X_ML_OPERATIONS_DIR` | `<data>/artifacts/ml_operations` | ML report/artefact root |
| `ENZYME_X_WORKFORCE_OPERATIONS_DIR` | `<data>/workforce` | runs, DAGs, memory, ledger, skills and checkpoints |
| `ENZYME_X_WORKFORCE_REQUIRE_APPROVAL_FOR_RUN` | `true` | a worker run needs a named human approver |
| `ENZYME_X_WORKFORCE_MAX_TASKS` | `12` | hard cap on delegated tasks per run |
| `ENZYME_X_WORKFORCE_CONTEXT_MAX_BYTES` | `24000` | context budget for one worker task |
| `ENZYME_X_WORKFORCE_ALLOW_LLM` | `false` | allow an LLM-backed worker executor (off: deterministic workers) |
| `ENZYME_X_WORKFORCE_MEMORY_ALLOW_DELETE` | `false` | allow deleting memory records (off: supersede instead) |
| `ENZYME_X_WORKFORCE_MEMORY_REQUIRE_REASON` | `true` | a deletion needs a written reason |
| `ENZYME_X_WORKFORCE_MEMORY_RETENTION_DAYS` | unset | retention window for superseded records |
| `ENZYME_X_WORKFORCE_MEMORY_MAX_RECORDS` | `5000` | per-project memory cap (proposals are pruned first) |
| `ENZYME_X_WORKFORCE_MEMORY_CONFIDENCE_THRESHOLD` | `0.5` | below this, a model summary cannot be promoted |
| `ENZYME_X_HPC_AGENT_REQUIRE_APPROVAL` | `true` | a recorded human approver is required for expensive/GPU/queue submissions |
| `ENZYME_X_HPC_AGENT_AUTO_APPROVE_CPU_HOURS` | `0.5` | CPU-hours below which a small CPU-only run needs no approver |
| `ENZYME_X_HPC_AGENT_AUTO_APPROVE_GPU_WORKLOADS` | `false` | let GPU runs skip approval (not advised) |
| `ENZYME_X_HPC_AGENT_APPROVE_ABOVE_WALLTIME_MINUTES` | `240` | wall-clock minutes that always need approval |
| `ENZYME_X_HPC_AGENT_APPROVE_ABOVE_STORAGE_GB` | `50` | expected artifacts above which approval is required |
| `ENZYME_X_HPC_AGENT_APPROVE_QUEUE` | `true` | queue (Slurm) submissions always need approval |
| `ENZYME_X_HPC_AGENT_REFUSE_MULTI_GPU` | `true` | refuse multi-GPU requests (one task is one GPU) |
| `ENZYME_X_HPC_AGENT_BUDGET_ENFORCED` | `true` | enforce the budgets below |
| `ENZYME_X_HPC_AGENT_MAX_JOBS_PER_WINDOW` / `_WINDOW_HOURS` | `20` / `24` | rolling job-count budget |
| `ENZYME_X_HPC_AGENT_MAX_JOBS_PER_SESSION` | `10` | jobs per research session |
| `ENZYME_X_HPC_AGENT_MAX_CONCURRENT` | `4` | queued + running jobs from this deployment |
| `ENZYME_X_HPC_AGENT_MAX_CPU_HOURS` / `_GPU_HOURS` | `96` / `16` | hour budgets inside the window |
| `ENZYME_X_HPC_AGENT_MAX_WALLTIME_MINUTES` | `720` | per-job wall clock ceiling |
| `ENZYME_X_HPC_AGENT_MAX_STORAGE_GB` | `200` | recorded + planned artifact storage |
| `ENZYME_X_HPC_SLURM_PARTITION` / `_ACCOUNT` | empty | Slurm partition/account for submissions |
| `ENZYME_X_HPC_ENV_ALLOWLIST` | empty | extra environment names a job may inherit (never secrets) |
| `ENZYME_X_HPC_REMOTE_EXECUTOR` | empty | `<module>:<factory>` returning a remote executor; empty = no remote compute |
| `ENZYME_X_HPC_OPERATIONS_DIR` | `<data>/hpc/operations` | reproducibility manifest / artifact root |
| `ENZYME_X_MCP_EXTERNAL_SERVERS` | empty | external allowlist (see 05) |

Live literature tools need their own settings (see `.env.example` and
`docs/literature/README.md`): `ENZYME_X_LITERATURE_PROVIDERS` (default
`europe_pmc,crossref,openalex,pubmed`), `ENZYME_X_LITERATURE_OPTIONAL_PROVIDERS`,
`ENZYME_X_LITERATURE_CONTACT_EMAIL`, `ENZYME_X_NCBI_API_KEY`,
`ENZYME_X_UNPAYWALL_EMAIL`, `ENZYME_X_SEMANTIC_SCHOLAR_API_KEY` and the budgets
`ENZYME_X_LITERATURE_MAX_RESULTS`, `_TIMEOUT_SECONDS`, `_MAX_GRAPH_NODES`,
`_MAX_CLAIMS`. They do not change the MCP permission matrix: the tools still need
an authenticated caller, `mcp:network` (or a per-tool grant) and, for staging,
`mcp:write`.

## Audit record

```json
{
  "execution_id": "…", "tool": "protein.profile", "tool_version": "1.0.0",
  "server": "protein", "transport": "streamable-http", "actor": "alice",
  "role": "worker", "permission": "read", "decision": "allow",
  "decision_reason": "read-only exposure", "status": "ok", "duration_ms": 12,
  "arguments_summary": "{'identifier': 'P0DTD1'}", "output_checksum": "…",
  "requirements": [], "timestamp": "2026-12-28T…"
}
```

Denied, invalid, timed-out and rate-limited calls are recorded too — with
`decision`, `status` and `error_class`, and with arguments passed through the
project redactor.

## Runbook

**Start a local server for a desktop host**

```bash
ENZYME_X_DATA_DIR=/srv/enzyme-x python -m enzyme_x.mcp protein
```

**Expose a server to a trusted network**

1. `enzyme-x mcp doctor` — fix every `fail`.
2. Configure tokens, issuer, resource URL, required scopes and allowed hosts.
3. Put TLS in front (the SDK never terminates TLS).
4. Start `enzyme-x mcp serve evidence --transport streamable-http`.
5. Verify: an unauthenticated request must be `401`; a token missing a required
   scope must be `403`; a wrong Host must be `421`.

**Roll out a new tool** — `doctor` must show `service_bindings: ok`, the audit
log must record it on first use, and a worker role must not be able to call it if
it is a write.

## Triage

| Symptom | Likely cause | Fix |
|---|---|---|
| `doctor: sdk fail` | `mcp` extra not installed | `pip install "enzyme-x[mcp]"` |
| `doctor: service_bindings fail` | a spec points at a renamed function | fix the dotted path; run `pytest tests/unit/test_mcp_registry.py` |
| `401` on every remote request | tokens not configured / wrong token | check `ENZYME_X_MCP_HTTP_TOKENS` (32+ chars, JSON) |
| `403` with a valid token | token lacks a required scope | add the scope to the token entry or drop it from `MCP_HTTP_SCOPES` |
| `421 Misdirected Request` | Host not allowlisted | set `ENZYME_X_MCP_HTTP_ALLOWED_HOSTS` |
| `status: denied` in a tool result | role/grant/authentication missing, or the policy engine refused | read `decision_reason`; grants are `tool:<name>` |
| `status: approval_required` | compute/submission risk | use the CLI/API where an EGIR approval is recorded |
| `status: rate_limited` / `circuit_open` | caller burst / repeated failures | back off; inspect the audit log for the failure class |
| `truncation.truncated = true` | output or item cap | narrow the query, or raise the caps deliberately |
| `web.fetch_metadata` unknown | network tools disabled | `ENZYME_X_MCP_NETWORK_ENABLED=true` plus a grant and `mcp:network` |

## Tests worth running after a change

```bash
pytest tests/unit/test_mcp_registry.py \
       tests/unit/test_mcp_executor.py \
       tests/unit/test_mcp_transport.py \
       tests/unit/test_mcp_isolation.py -q
```

The transport file starts a real stdio subprocess and exercises the HTTP
401/403/421/200 matrix; the isolation file proves the core install still works
with the SDK blocked.
