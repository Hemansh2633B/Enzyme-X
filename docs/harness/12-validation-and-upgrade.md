# Harness — Validation, benchmarks and upgrade notes

## 1. What was validated, and how

Every item below was executed in the offline development environment (Python 3.11, SQLite, no
network egress, no GPU, no Slurm). Items that need those systems are listed in
`11-unsupported-and-unverified.md` and are **not** counted here.

| Check | How | Result |
|---|---|---|
| Unit + integration suite | `pytest` (whole repository, offline) | see the PR body for the exact counts of the commit under review |
| Harness production surface | `tests/unit/test_harness_production.py` (23) | health/readiness, model catalogue without secrets, MCP catalogue, timeline, approval queue, reject semantics, report rendering, artefacts, metrics lines, requirements |
| Harness API + CLI | `tests/integration/test_harness_production_api_cli.py` (7) | 12 routes and 10 commands: lifecycle, guards (`409`, `422`, `404`), approve **and** reject, report download, metrics, offline demo |
| Lint / format | `ruff check src tests`, `ruff format --check src tests` | clean |
| Types | `mypy src/enzyme_x` | clean |
| Dashboard build | `npx tsc -b`, `npm run build` | clean |
| CLI smoke | `enzyme-x harness doctor/models/demo/approvals/mcp/report/events` on a fresh data dir | all exit 0 |
| Package build | `python -m build` / `pip install -e ".[dev]"` | installs without the optional extras |
| Offline demo | `harness demo` with no network | completes 3 read-only steps, writes a report |
| Offline profile | compose `offline` service (`network_mode: none`) | configuration validated by YAML parse; not run in a container here |
| Security checks | secret redaction tests, artefact path confinement, policy refusal for agent review, hash-chained policy log verification | pass |

## 2. Benchmark snapshot (real data, unchanged by this milestone)

These numbers come from the stored evaluation runs in `data/evaluation/` and are quoted by the
operations board. They describe the deterministic research pipeline, **not** the harness:

| Metric | Value |
|---|---|
| Suite | 21 tasks (easy 5, medium 13, hard 3) |
| Task completion | 0.857 |
| Claim recall | 0.95 (Wilson 95% CI 0.764–0.991, n=20) |
| Claim precision | 0.8636 |
| Regression gate | `pass` |
| Reference review coverage | 0.0 → `comparisons_allowed: false` |
| Policy decisions | `{deny: 4, allow: 2}` |

The zero review coverage is the honest headline: without signed reference review the pipeline's
ranking cannot be compared, and the board says so instead of showing a ranking.

## 3. Upgrade notes (from Milestone H1 to this milestone)

- **No schema change.** Harness tables (`harness_runs`, `harness_steps`, `harness_invocations`) are
  unchanged, so `enzyme-x init` is a no-op migration and existing runs remain readable.
- **New configuration is optional.** `ENZYME_X_HARNESS_ENABLED` defaults to allowing runs;
  `ENZYME_X_MCP_NETWORK_ENABLED` / `ENZYME_X_MCP_ENABLE_WRITE_TOOLS` default to `false`. A deployment
  that sets none of the new variables keeps its previous behaviour.
- **`/metrics` grew.** If you scrape with a strict allow-list, add `enzyme_x_harness_*`. Counters are
  additive; nothing was renamed.
- **Behaviour change on reject.** A rejected step now moves its run to `paused` rather than leaving it
  in `awaiting_approval`. Automation that treated `awaiting_approval` as "still needs a human" should
  treat `paused` as "needs a human to cancel or restart"; the step itself is `blocked`.
- **New CLI commands only.** No existing command changed its arguments or output shape; `status`,
  `run`, `resume`, `cancel`, `approve`, `runs`, `tools`, `capabilities` behave as before.
- **Docker.** `docker/Dockerfile.api` gained `ARG INSTALL_HARNESS_EXTRAS=0`. Existing builds are
  unchanged; set it to `1` (or use the `harness` profile) to install the agent extras.
- **Dashboard.** A new tab appears after *Overview*. No existing tab changed route or behaviour.

## 4. Migration checklist for an operator

1. Back up the database and the policy log (`enzyme-x database backup`, copy `derived/policy/`).
2. Upgrade the package or image; run `enzyme-x init`.
3. Run `enzyme-x harness doctor` and `GET /health/ready`.
4. Check `harness approvals`: any run left `awaiting_approval` by the previous version is now either
   listed (a step is truly waiting) or `paused` (a step was decided); review the latter and
   `cancel` or `resume` deliberately.
5. Confirm the dashboard's *Research Harness* tab loads and `/metrics` shows the harness counters.
6. Read `11-unsupported-and-unverified.md` before promising GPU/Slurm/provider behaviour.

## 5. Rollback

Roll back the package/image; the database does not need a downgrade because the schema is unchanged.
Runs created by the new version remain readable by H1 as long as their plan uses registered tools;
the new event types (`harness_run_paused`, `harness_step_rejected`) are ignored by an H1 reader that
does not know them. Do not delete the policy log to "reset" anything — it is the audit trail.
