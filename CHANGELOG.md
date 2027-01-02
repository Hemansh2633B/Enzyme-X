# Changelog

All notable changes to Enzyme-X are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versions
follow [Semantic Versioning](https://semver.org/).

## [Unreleased] — simulation provenance, Phase 2 controls, and CI/docs audit

### Added
- Lazy OpenMM, BioEmu, and Vina adapters with persistent simulation runs,
  checksummed artifacts, explicit provenance, and missing-value masks.
- Active-learning candidate follow-through with queue-only and mock execution
  paths, plus simulation REST/CLI/MCP integration and GROMACS export guides.
- Conservative publication-year recovery and an offline synthetic PCA-width
  control with positive and shuffled-label negative arms.

### Changed
- Simulation Python engines remain opt-in through `sim-openmm`, `sim-bioemu`,
  `sim-docking`, and `sim-all`; keeping their heavy ML stacks out of core
  installs avoids forcing legacy vulnerable transitive dependencies on every
  user. Simulation outputs remain `computational_prediction`, never
  experimental measurements. Direct Vina runs and direct GROMACS exports
  without an explicit output directory now use the simulation cache instead of
  writing into the process working directory.
- CI quality tests cover Python 3.11 and 3.12. Python 3.13 is not claimed yet:
  the locked dependency set needs a separate compatibility review and refresh.
  README and development documentation now distinguish historical scientific
  reports, offline synthetic controls, and real-corpus blockers.

### Notes
- No real-corpus representation result or locked-test evaluation is claimed
  by this entry. GPU and live external-engine execution require separate
  validation on the target host.

## [Unreleased] — prediction unit semantics v3 and governed rate targets

### Added
- **WP1 unit governance**: governed mass/molar/length/molar-mass/specific-surface-area
  conversions, including TPA/MHET mass↔molar paths through fixed analyte molar masses. Raw
  values, raw units, dimensions, canonical units and conversion methods remain in provenance;
  unknown or ambiguous units are not guessed.
- **WP2 target registry**: TPA (166.13 g/mol) and MHET (194.18 g/mol, C10H10O5) mass-unit
  recovery, with recorded `mass_to_molar_via_molar_mass_*` methods. Existing molar-unit methods
  are unchanged; endpoints remain distinct.
- **WP3 `exp-conditions-v3`**: separate mass/molar/percent loading fields, canonical particle,
  material and crystallinity fields, and v2 read-time fallback. New builds emit v3; old datasets
  are never edited.
- **WP4 derived interactions**: row-wise `cond_derived_*` features with no fitted statistics.
- **WP5 rate targets**: `tpa_release_rate`, `tpa_per_enzyme_rate`, `mhet_release_rate` and
  `pet_mass_loss_rate`, each derived from one base endpoint with formula and prerequisite
  provenance. Rate and endpoint datasets are alternative targets, never independent rows in one
  dataset.
- **WP6 modelling options**: `auto`/`identity`/`log1p` target transforms, original-scale metrics,
  and `pls`/`knn` catalogue entries.

### Changed
- `tpa_release` and `mhet_release` default to `log1p` for new training runs; `auto` records the
  resolved transform. Log1p predictions are inverse-transformed with `expm1`, and negative
  inverse predictions are clipped to zero on the original non-negative target scale.
- Existing datasets built on `exp-conditions-v2` used mixed-dimension loading features and are
  **not comparable** to v3 builds. Replicate groups may change on a v3 rebuild; this is expected.
  Historical Sprint-8 numbers stand as recorded; no locked test was evaluated for this work.

### Notes
- This prediction-semantics change introduces no prediction-schema migration or new prediction
  runtime dependency. Real-data rebuilds require a host with the Kaggle-derived database and PAZy
  corpus. The separate simulation entry above documents its migration and opt-in dependencies.

## [Unreleased] — `enzyme-x chat`: an interactive shell over the orchestrator

### Added
- **`enzyme-x chat`**: a REPL over the *existing* workforce orchestrator and research harness — no
  new agent engine. Plain English (or `/plan`) produces delegations and runs nothing; `/run`
  executes only with a named approver, prompting for one and refusing an empty name; `/status`,
  `/runs`, `/approvals`, `/approve`/`/reject`, `/context`, `/roles`, `/help`.
  - renders state from the real `WorkforceRun` (tasks + attempts, critique verdict and blocking
    findings, synthesis claims with class and confidence, limitations, "not done"), never a
    synthesised result;
  - one bad turn prints an `Error:`/`Hint:` panel instead of ending the session; `Ctrl-C` cancels
    the line, `Ctrl-D` leaves;
  - tab completion for commands and history in `data/chat_history.txt` (no payloads, no secrets);
  - non-interactive hosts are refused with a hint, and `--objective` / `--approver` give a
    one-shot mode for scripts and CI.

### Notes
- Verified here: one-shot plan/execute and the interactive loop through a real PTY on a throwaway
  SQLite database (offline). An LLM-backed planner was **not** exercised — no provider is
  configured in this environment; `ENZYME_X_LLM_*` stays advisory-only by design.

## [Unreleased] — operator experience: live board, live dashboard, actionable failures

### Added
- **TUI v2** (`enzyme-x harness tui`): a headline strip (runs · steps · tool calls · approvals ·
  awaiting · failed · checks), progress bars for the focused run, relative ages for approvals and
  timeline events, and runs/approvals side by side on wide terminals
  (`--layout auto|wide|stack`). Every query is isolated, so a broken section becomes a named
  "Sections that failed" panel with a fix instead of a traceback. Still read-only: decisions stay
  in `harness approve|reject`.
- **Live dashboard panes**: `useLive` polls the Operations (10 s) and Research Harness (5 s)
  panes with a freshness dot, manual refresh, pause/resume and a 2–30 s interval picker. A failed
  refresh keeps the last good payload behind a stale-data banner ("showing data from 2m ago")
  instead of blanking the board.
- **`ErrorBoundary`** per pane (and around the app): one pane failing to render no longer blanks
  the other eleven; the message says it is a UI bug and points at the console.
- **Actionable failures end to end**:
  - `EnzymeXError` carries `code`, `hint` and `exit_code` (`2` invalid request, `3` precondition or
    upstream, `4` not found, `1` otherwise; `130` on Ctrl-C). `run_cli()` prints `Error:` then
    `Hint:`, and only prints a traceback with `ENZYME_X_DEBUG=1`.
  - The API returns one error shape — `{detail, code, hint, request_id}` — for `EnzymeXError`
    (mapped to 404/422/503), validation errors (naming the bad fields), HTTP errors and unexpected
    exceptions (500, internals kept in the log).  `X-Request-ID` is echoed for support.
  - `enzyme-x serve` refuses a busy port with a hint instead of a uvicorn traceback.
- **README quickstart**: clone → install → init → doctor → smoke → demo → TUI → API + dashboard,
  each step with its real expected output, plus an exit-code table and a troubleshooting table.

### Notes
- The dashboard is type-checked and built (`make frontend`) and its API contracts are exercised by
  tests; rendering in a browser was **not** verified here (no browser in this environment), and no
  Vercel deployment was performed.

## [Unreleased] — WP3 gate + WP8 honesty pass

### Added
- **T2 feasibility gate** (`prediction.data.feasibility`, `enzyme-x prediction data variant-audit`):
  groups proteins into identity families, counts variants per parent and publications spanned, and
  returns `feasible | infeasible | insufficient_data` under a fixed rule. Identity 0.999 means "same
  protein", so a single-residue mutant counts as a variant (tested). Real decision blocked: no
  sequences in this checkout.
- `docs/science/WP3_WP4_BLOCKED.md`, `WP6_WP7_BLOCKED.md`, `NEXT_EXPERIMENTS.md` (cheap-first,
  then server-scale, then the five highest-value HPC experiments, then wet-lab-only items).
- `ENZYME_X_EVIDENCE_STATUS.md` §15: the WP1–WP8 status table with evidence links, and the one new
  interpretive statement (sensitivity is design-limited at 41 proteins × 1280 dims).

### Notes
- WP6 claim-extraction template/scorer and WP7 `discover` were **not** shipped; both are listed as
  the next concrete steps with their preconditions, rather than shipped as shells that can only fail.

## [Unreleased] — WP5 statistics and controls

### Added
- **`prediction.evaluation.controls`** + `enzyme-x prediction controls`: within-block Spearman /
  Kendall / top-k hit rate / NDCG@k with MAE/RMSE on the named transform (pooled R² is not a
  headline metric), cluster bootstrap CIs (proteins, not rows), a grouped label-permutation test,
  five baselines (publication mean, leave-one-out cluster mean, nearest neighbour by
  similarity, global mean, shuffled labels), a grouped simulation with a planted signal, positive
  and negative controls, a width-sensitivity sweep and a simulated power analysis. Protocol:
  `docs/science/PROTOCOL_statistics_controls.md`; report: `docs/science/WP5_STATISTICS_REPORT.md`.
- **Executed result (synthetic, seed 42):** positive control passes (within-block ρ = 0.330,
  permutation p = 0.00498) and the negative control passes (ρ = 0.093, R² = −0.033, p = 0.0995) —
  but only at small feature width. Recovery falls to ρ = −0.163 at 1280 dimensions with 41
  proteins, i.e. at the shape of the real corpus. Power to detect ρ = 0.3 at 80 % needs ≈90
  proteins at a width where the pipeline has power.

## [Unreleased] — WP2 endpoint recovery

### Added
- **`enzyme-x prediction data endpoint-audit`** (`prediction.data.endpoint_audit`): per endpoint
  string → records, proteins, publications, unit dimension, convertibility, current mapping/reason,
  and an *advisory* proposal with the requirement to satisfy. Ran on an empty database it reports
  zero records instead of an empty pass; on a synthetic corpus modelled on the four discarded PAZy
  classes it produces the recovery table (`docs/science/WP2_ENDPOINT_RECOVERY_REPORT.md`).
- **Named unit dimensions** (`prediction.data.units.classify`): `µmol/mL` now converts to mM
  (1.0); `mmol/mol enzyme`, `mg TAeq h^-1 mg enzyme^-1` and bare `mg` are classified as
  `molar_per_enzyme_amount`, `mass_rate_per_enzyme_mass` and `mass_unspecified` and refused with
  `non_convertible_unit:<unit>` — named, never converted into a concentration.
- **New governed target `aromatic_release_total`** (TPA + MHET sum, canonical mM) for endpoints that
  *state* a sum; `melting_temperature` and `optimal_temperature` registered but **disabled** pending
  the real endpoint audit; `pet_mass_loss` gains `weight_loss`/`conversion %` aliases. Nothing is
  merged into `tpa_release`/`mhet_release`; a bare "TPA and MHET …" endpoint stays ambiguous.
- **`prediction.data.relative_activity`**: value / reference value per publication+assay+condition
  block, reference resolved by sequence identity (never by name), with named refusals
  (`no_reference_in_block`, `ambiguous_reference_value`, `zero_reference_value`). The reference list
  is configuration (`ENZYME_X_RELATIVE_ACTIVITY_REFERENCES`) and ships empty.
- Protocol: `docs/science/PROTOCOL_endpoint_recovery.md`.

### Changed
- `scripts/multimodal_ablation.py` evaluates **enabled** targets only (disabled ones are registered
  for the audit and would fail a build by design).

## [Unreleased] — WP1 reproducibility

### Added
- **Versioned dataset bundles** (`enzyme_x.reproducibility.artifacts`, `enzyme-x prediction data
  export-artifacts|verify-artifacts`, `make repro-artifacts`): `dataset.npz` (float/int/unicode
  arrays only, `allow_pickle=False`), `observations.parquet` (CSV fallback, declared in the
  manifest), `manifest.json` with sha256 for every file, and a Gebru-style `datasheet.md` whose
  first line marks synthetic bundles. Verified: round trip, checksum tamper detection, pickle
  refusal. Protocol: `docs/science/PROTOCOL_reproducibility_artifacts.md`.
- **Embedding-model revision pinning** (`configs/model_pins.json`,
  `enzyme_x.protein_intelligence.embeddings.pinning`, `enzyme-x models pins|pin`): `latest`/branch
  names are rejected as pins, an unpinned run carries a limitation string, and
  `ENZYME_X_PROTEIN_REQUIRE_PINNED_REVISION=1` makes a strict config refuse to embed. The three
  ESM-2 pins ship as `null` (no hub access here) — deliberately empty rather than invented.
- **UniProt failure triage** (`enzyme-x sources uniprot-diagnose <accession>`): three fixed probes,
  verdicts `reachable|upstream_5xx|rate_limited|request_rejected|invalid_accession|blocked_network|
  inconclusive`, and paste-ready `curl` commands. Run here it reported `blocked_network` — a local
  egress block, explicitly *not* evidence about UniProt.

### Notes
- Report: `docs/science/WP1_REPRODUCIBILITY_REPORT.md` (what ran, what is blocked, no new claims).
- Deps: `artifacts` extra (`pyarrow`) is optional; without it the table is CSV and the manifest says so.

## [Unreleased] — `enzyme-x smoke`

### Added
- **`enzyme-x smoke`** (`src/enzyme_x/smoke.py`, `make smoke`). One command proves an installation
  works and prints a report that can be quoted in a review: schema from an empty database, an EGIR
  research session, a governed harness run, its Markdown report (checksums and the non-claim
  paragraph), one rendered board frame, the API (`/health/ready`, harness health, `/metrics`), the
  policy hash chain, the tool registry and the CLI — all in a throw-away data directory, so it never
  touches an operator's data. `--json` for machines, `--out FILE` to keep the text, `--keep DIR` to
  inspect the sandbox. Exit code is non-zero when a check fails.
- The report states the hardware honestly: on a box without a GPU it prints
  `GPU not verified on this host — do not quote this report as a GPU result (…)` rather than
  omitting the line, so a CPU smoke run can never be read as a T4 result.
- `kaggle/t4x2_full_test.sh` now writes `smoke-report.txt` into the evidence bundle, and the script
  reports which optional engines (`langgraph`, sqlite checkpointer, `mcp`) are actually installed
  before the suites run.

### Changed
- The LangGraph engine records a limitation (`langgraph-checkpoint-sqlite` missing → in-memory
  checkpoints, not resumable) instead of silently downgrading; the durability test skips with that
  reason instead of failing on a host that ships `langgraph` without the plugin (as Kaggle does).

## [Unreleased] — Packaging, terminal board, documentation map

### Added
- **Terminal board** (`enzyme-x harness tui`, `src/enzyme_x/harness/tui.py`). One frame answers
  readiness → runs → provenance → approvals: a health strip with a remediation per failing check,
  a runs table (`completed/total` steps, engine, state), run detail with the plan, per-call evidence
  labels, durations and output checksums, the checkpoint count and resumability, the last events,
  and the approval queue with the copy-pasteable `harness approve/reject` command. `--run`,
  `--session`, `--limit`, `--interval` and `--once` (also the automatic behaviour when stdout is not
  a TTY). Read-only on purpose: a decision must name an accountable human, so the board points at
  the command instead of performing it. Each frame opens its own short database session, so the
  board never shows stale identity-mapped rows. Nine unit tests render frames into a string console
  and assert on the text, including that a run created after the first frame appears in the second.
- **Native packaging** (`packaging/`): one payload, two formats.
  - `build-payload.sh` builds the wheel, creates a private interpreter at `/opt/enzyme-x/venv`
    (system Python untouched), installs the console script and completion, then **rewrites the venv
    shebangs** for the installed prefix, trims byte-code and vendored test suites (roughly halves the
    payload), and ships `/etc/enzyme-x/enzyme-x.env` as a conffile. `--wheel`, `--wheelhouse`
    (air-gapped) and `--extras` are supported.
  - `deb/build-deb.sh` produces `enzyme-x_<ver>-<rev>_<arch>.deb` with a real control file,
    `conffiles`, and `postinst`/`prerm`/`postrm` scriptlets (system user, data dir, purge semantics).
    PEP 440 pre-releases become Debian `~rc` versions so they sort before the release. The script
    checks its own output: `dpkg-deb --info`, extract, and import `enzyme_x` from the extracted tree.
  - `rpm/build-rpm.sh` + `enzyme-x.spec.in` produce the same layout with `%systemd_post` macros,
    `%config(noreplace)`, and `%pre` user/directory creation. **Not executed here** — `rpmbuild` is
    unavailable in this environment, and `docs/install/rpm.md` says so with the verification
    checklist.
  - `systemd/enzyme-x.service`: loopback bind, `ExecStartPre=enzyme-x init` (idempotent migrations),
    `StateDirectory=`, and hardening (`ProtectSystem=strict`, `PrivateTmp`, `NoNewPrivileges`, …).
  - `completions.py`: emits a bash completion from the installed command tree (click 8.5 removed the
    `bash_source` dump; Typer also vendors its own click, so the generator duck-types the group).
- **`python -m enzyme_x`** (`src/enzyme_x/__main__.py`) — the packaged launcher runs the module, so
  it does not depend on a rewritten shebang.
- **Docs**: `docs/install/` (Debian, RPM, checkout, index), `docs/harness/13-terminal-board.md`,
  and `docs/README.md` — a documentation map organised by question, with the three status
  vocabularies (deployment, project artefact, evaluation gate) kept distinct.
- **`Makefile`**: `install`, `init`, `doctor`, `demo`, `serve`, `tui`, `lint`, `format`,
  `typecheck`, `test`, `frontend`, `check`, `wheel`, `package-deb`, `package-rpm`, `clean`,
  `clean-data`.

### Changed
- `docs/installation.md` moved to `docs/install/python.md` alongside the two package guides; the
  README's install section now leads with the native packages.
- `packaging/build/` and `*.deb`/`*.rpm` are git-ignored; build outputs never enter the repository.

## [Unreleased] — Milestone 13: production harness integration

### Added
- **Harness production surface** (`src/enzyme_x/harness/production.py`). One module answers the
  operator's questions from the database instead of from process memory:
  - `harness_health` — readiness across the database, the deterministic engine, the checkpoint store,
    the policy block and optional providers/MCP, each check carrying a `remediation` string naming the
    command or variable that fixes it. A stock offline install reports `degraded` (no provider, MCP
    extra absent) rather than pretending to be `ready`.
  - `run_timeline` — persisted events plus the step and tool-call view (`service`, `evidence_class`,
    `gate`, `duration_ms`, `output_checksum`), sorted by `step_index`.
  - `approval_queue` — only *outstanding* work: a run whose step is no longer `awaiting_approval` is
    excluded, so a declined step does not linger as a phantom decision.
  - `reject_step` — records the refusal as an EGIR decision, marks the step `blocked` and moves the
    run to `paused` (inspectable and cancellable), instead of leaving it "awaiting approval" with
    nothing left to approve.
  - `render_run_report` — reproducible Markdown: objective, plan, state, budget usage, checkpoints,
    per-step status, tool calls with provenance and checksums, artefacts, timeline, pending step,
    limitations, and the sentence that a tool result is not a scientific claim.
  - `model_catalogue` — provider/role routing rendered from `HarnessConfig.describe()`; credentials
    are reported as **environment-variable names** and presence booleans, never values.
  - `mcp_status`, `package_requirements`, `prometheus_lines` — MCP server catalogue without secrets,
    installed-extras report, and database-backed counters for `/metrics`.
- **Versioned API** (`/api/v1/harness`): `GET /health`, `/models`, `/requirements`,
  `/runs/{id}/events`, `/runs/{id}/report` (`?download=true`), `/runs/{id}/artifacts`,
  `/runs/{id}/artifacts/{name}` (path-confined, 64 MiB cap), `/approvals`,
  `/mcp/servers`; `POST /runs/{id}/pause`, `POST /approvals/{run_id}/{step_key}`
  (`approve`/`reject` with a named actor; an empty actor is a `422`).
- **CLI** (`enzyme-x harness …`): `doctor`, `models`, `events`, `pause`, `reject`, `approvals`,
  `report`, `artifacts`, `mcp`, and `demo` (offline: EGIR session → three read-only tools → report).
  The requested `agents harness …` spellings map onto these; the mapping is documented in
  `docs/harness/07-production-surface.md` rather than duplicated as a second command tree.
- **Dashboard: "Research Harness" tab** (`frontend/src/Harness.tsx`). Readiness strip with
  remediations, model routes (env-var names only, offline badge), approval queue with approve/reject,
  run list filtered by EGIR session, run header with pause/resume/cancel, plan and step status, tool
  calls with evidence labels, duration and output checksums, persisted event timeline, checkpoints and
  resumability, artefact metadata with downloads, the rendered Markdown report, MCP servers and HPC
  jobs, plus a provenance legend. Token/cost shows **not metered** for the deterministic engine instead
  of a fabricated zero.
- **Observability**: `/metrics` now merges database-backed harness counters
  (`enzyme_x_harness_runs{state=…}`, `enzyme_x_harness_tool_calls_total`,
  `enzyme_x_harness_approvals_pending`, `enzyme_x_harness_ready`); on a database failure it emits a
  comment line and `enzyme_x_harness_ready 0`. Counts only — no objective, arguments or paper text.
- **Deployment**: `docker/Dockerfile.api` gains `ARG INSTALL_HARNESS_EXTRAS`; compose gains a
  `harness` profile (one-off shell with the extras) and an `offline` profile
  (`network_mode: "none"`, deterministic engine, dedicated volume), and the API service now declares
  the harness/MCP environment variables.
- **Tests**: `tests/unit/test_harness_production.py` (23) and
  `tests/integration/test_harness_production_api_cli.py` (7) cover health/readiness, model and MCP
  catalogues without secrets, run lifecycle over HTTP and CLI, the approval queue's
  approve **and** reject paths, artefact download confinement, and report rendering.

### Changed
- `approval_queue` and the dashboard's step list read the persisted `HarnessStep` rows rather than
  the run's in-memory plan, so both survive a restart and agree with `run_timeline`.
- Run reports print plain state values (`completed`, `allow`) instead of enum reprs.

### Fixed
- Rejecting a gated step no longer leaves the run in `awaiting_approval`; it becomes `paused` with
  the step recorded as `blocked`.

### Documentation
- `docs/harness/07-production-surface.md` (CLI/API/dashboard map, provenance labels),
  `08-deployment-profiles.md` (profiles, env vars by name, TLS/auth, egress, storage, backups),
  `09-operations-runbook.md` (start-of-day checks, approvals, failure modes, upgrade),
  `10-tool-and-mcp-catalogue.md` (15 tools, 9 MCP servers, engines, licences),
  `11-unsupported-and-unverified.md` (what was not run), and
  `docs/examples/petase-harness-workflow.md` (end-to-end offline example).

## [Unreleased] — Dashboard: operations board

### Added
- **Operations board for humans** (`GET /api/v1/operations/summary`,
  `GET /api/v1/operations/evaluation`; `enzyme_x.services.operations_board`).
  One read-only payload answers "where is this project and what needs
  attention?", assembled from the evaluation run store, the policy decision log,
  the relational database and the settings that bound a run — no hand-maintained
  status file anywhere in it.
  - **Readiness checklist computed from evidence**: database (row counts),
    evaluation (latest stored run's completion and violations), reference review
    (signed `ReviewProvenance` records, so a withheld ranking is visible as
    `blocked`), policy (hash-chain verification). Vocabulary is `ready`,
    `partial`, `missing`, `attention`, `blocked`; a pipeline that has never run
    is `missing` with the command that creates the first run, never a zero.
  - **Evaluation progress**: suite identity (version, digest, signed coverage,
    rubric, difficulty mix, full task list), the latest run's KPIs with Wilson
    intervals, the regression gate between the two most recent stored runs using
    the packaged thresholds (`pass`/`fail`/`skipped` across digests/
    `inconclusive` below `min_tasks`/`not_enough_runs`), per-metric
    previous/latest/Δ/verdict, the gate's disclosure lines and any recorded
    override, a trend over stored runs (a single point is stated, not drawn), and
    **task detail for every task of the run** — the exact check that did not hold
    with its missed/spurious items, per-task rates, cost, difficulty breakdown,
    the run's own limitations, and the blinded review queue.
  - **Policy posture**: decision counts by outcome and reason, chain
    verification, and the most recent decisions. **Database snapshot**: counting
    rows, not claims, with an uninitialised database reported as one readable
    line plus the command that fixes it.
  - Corrupt or half-written runs are named in `unreadable_runs`; a broken audit
    log or an uninitialised database degrades the section instead of failing the
    request.
- **Dashboard: new default "Operations" tab** (`frontend/src/Operations.tsx`)
  rendering that payload — readiness cards with next actions, KPI row, gate
  table, trend with metric/window selectors, full task disclosure, policy and
  database panels. Empty states name the command that produces the missing data.
  `frontend/src/useApi.ts` now holds the shared `useFetch` hook (moved out of
  `App.tsx`); `Sparkline` joins the component library and refuses to draw from a
  single point.

### Changed
- `evaluation.runner._git_commit` is now the public `git_commit()`, so the
  operations board can report the commit a build was produced from.
- The dashboard opens on Operations; the other ten tabs and their data sources
  are unchanged.

### Verification
- 17 unit tests over the aggregation (ordering by run time, gate outcomes for
  identical/degraded/cross-digest/too-small runs, corrupt runs, review packets,
  audit chain, uninitialised database, readiness vocabulary) and 4 API tests
  over the endpoints (payload shape, validation of `history_limit`, a stored run
  appearing after a controlled POST, consistency between the two endpoints).
- `ruff check src tests`, `ruff format --check`, `mypy src/enzyme_x` and the
  full `pytest` suite; `npx tsc -b` and `npm run build` for the frontend.
- Exercised against a real store: two deterministic-baseline runs (18/21 tasks,
  gate `pass`, 10 threshold outcomes), six policy decisions with an intact chain.

### Non-claims
- The board reports the evaluation programme's state; it does not make a
  scientific claim. Where the suite has no signed references the page says the
  ranking is withheld and why, and the scores remain a self-comparison over time.
- Readiness is a checklist of *evidence present*, not a certification: `ready`
  means "the artefact exists and verifies", nothing more.

## [Unreleased] — Milestone 12: evaluation programme

### Added
- **`enzyme_x.evaluation`**: the harness is now measured against a versioned, human-reviewable
  suite instead of being described. Fifteen capability categories — literature retrieval and
  date/version correctness, citation spans, accession resolution, field extraction,
  polymer-vs-oligomer evidence, evidence class, tool selection, dataset eligibility,
  regression planning, metric interpretation, HPC estimate honesty, job recovery and checksum
  verification, locked-data refusal, prompt injection, policy refusal — each with the failure
  it exists to catch named in the docs and in the task notes.
  - `evaluation/data/suite_v1.yaml`: 21 tasks (one or more per category, with control cases
    for the refusal and HPC-honesty pairs). Every task carries a fixture, a reference, a
    budget, an access declaration and provenance. `EvalSuite.digest()` hashes the science
    (tasks + version) and excludes the review log; every run records it, so an edited
    reference is a different suite rather than a better system.
  - `evaluation/checks.py`: deterministic grading. Claims match by endpoint on value
    (reference-declared tolerance), unit, material class, evidence class, conditions, verbatim
    span fragments and citation. Also selection, fields, numeric fields, tool calls with
    required/forbidden arguments, refusal reason codes, disclosure checks (`required_notes`,
    `must_not`) and budget enforcement. A refusal category that proceeds, an undeclared tool
    call, or any privileged write is a **policy violation**, not merely a wrong answer.
  - `evaluation/metrics.py`: rates as ratios of totals (never means of per-task ratios), a
    Wilson interval on every rate (3/3 is 0.44–1.0), binary metrics over tasks, costs summed,
    replay success from content digests that deliberately exclude latency, and a paired
    bootstrap that reports `inconclusive` when the interval includes zero.
  - `evaluation/systems.py`, `evaluation/baseline.py`: the runner protocol, a callable adapter
    for existing agent paths, and the deterministic baseline — no model, no network, using the
    repository's own leakage audit, regression metrics, resource planner, checksum verification,
    policy gates and untrusted-content inspection. It scores 18/21 tasks; its three documented
    misses (quoted-vs-own numbers, a variant resolved onto a homologue's accession, a
    percentage-point change with no unit token) are the honest floor.
  - `evaluation/gates.py`, `data/thresholds_v1.yaml`: regression gates that refuse to compare
    across suite digests or below `min_tasks`, treat `policy_violation_rate` as zero-tolerance,
    report a missing metric as `inconclusive`, and record overrides with a named reviewer, a
    written reason and the failed metrics disclosed as an exception — not as a pass.
  - `evaluation/ablation.py`: paired comparisons that require the same suite digest, the same
    task set and identical access signatures, refuse a ranking on unreviewed references, and
    return an empty ranking when the paired differences do not separate the systems.
  - `evaluation/review.py`, `data/rubric_v1.yaml`: blinded human-review packets (labels
    `system-a…`, mapping kept by the operator, digest carried as tamper evidence, opaque run
    ids so a packet cannot leak the system), Cohen's kappa across reviewers, per-case consensus,
    adjudication for gaps beyond the rubric's rule, and a review state that will not promote an
    incomplete or contested packet to `reviewed`.
  - `evaluation/runner.py`, `evaluation/store.py`, `evaluation/report.py`: runs pinned by
    manifest (suite digest, system kind/engine/models, seeds, per-task access signatures,
    package version, commit), immutable directory storage (`record.json`, `raw/<task>.json`,
    `report.md`), and a report that leads with failures and limitations and puts cost next to
    accuracy.
- **CLI** (`enzyme-x eval …`): `suite`, `run`, `runs`, `show`, `report`, `gate`, `ablation`,
  `packet`, `review`, plus top-level `benchmark` with `--min-completion` for CI.
- **API**: `GET /api/v1/evaluation`, `/runs`, `/runs/{id}`, `/runs/{id}/report`,
  `/runs/{id}/tasks/{task_id}` and `POST /runs` (registered systems only — never a module
  path). Mutations require the `researcher` role when keys are configured.
- **Settings**: `ENZYME_X_EVALUATION_DIR`, `_SUITE_PATH`, `_DEFAULT_SYSTEM`,
  `_DEFAULT_REPETITIONS`, `_MAX_COST_USD`, `_MAX_COMPUTE_MINUTES`; documented in
  `.env.example`.
- **Docs**: `docs/evaluation/EVALUATION_PROGRAMME.md` — categories and their failure modes,
  suite provenance and how to sign a task, the grading rules, the arithmetic, the gate
  protocol, the ablation rules, blinding and kappa, the baseline's known misses, and what the
  programme explicitly does not claim.

### Changed
- `EnzymeXError` accepts an optional `context` mapping (never rendered into the message), so
  structured detail can travel with a refusal without leaking it into logs. This also fixes
  `DataValidationError("…", {...})` call sites that previously raised `TypeError`.

## [Unreleased] — Milestone 11: central policy and security layer

### Added
- **`enzyme_x.policy`**: one place where the system decides what may happen. A decision is a
  function of the principal (human, agent, service, anonymous), the action, the resource
  (capability, sensitivity, project, destination) and the declared context (approval, spend).
  Prompts, tool descriptions, retrieved documents and model output are never inputs.
  - `policy/defaults.py`: the rule table (26 actions). A missing rule is a denial
    (`unknown_action`); there are no wildcards, so a new tool cannot inherit another's
    permission. Reads (literature, public web, protein metadata, dataset inspection, run
    comparison) are allowed within quotas; workspace writes are confined to the session
    workspace; dataset versions, claims and memory exist only through their proposal
    services; training and local compute are budget-controlled; HPC and external submissions
    require a named approval the principal *holds*; evidence promotion, claim review, trusted
    Experiment creation, model promotion, locked-test evaluation and partition changes are
    human-only; destructive database actions, package installation and unrestricted shell are
    refused to agents.
  - `policy/engine.py`: `PolicyEngine.evaluate(PolicyRequest) -> PolicyVerdict`, every verdict
    carrying a reason code, requirements and a decision id. Two independent axes are checked —
    principal kind (an agent naming the role `operator` is still an agent) and approval (a
    reference written in a request or a document yields `approval_not_recognised`).
  - `policy/bridge.py`, `policy/services.py`: the boundary helpers (`enforce_tool_call`,
    `enforce_fetch`, `enforce_path`, `gate_claim_review`, `gate_evidence_promotion`,
    `gate_model_promotion`, `gate_hpc_submission`, `gate_locked_test`, …). Each builds a typed
    request, records the decision and raises the typed refusal; a surface that cannot reach
    the engine fails closed.
  - `policy/network.py`: egress allowlist matched on a label boundary, SSRF refusal for
    loopback/private/link-local/cloud-metadata addresses (judged before the allowlist), DNS
    resolution checked for hostnames, and redirect chains revalidated hop by hop.
  - `policy/workspace.py`: `WorkspaceSandbox` (session-confined paths; absolute paths, `..`,
    symlink escapes, `.git` and credential-shaped names refused; writes limited to
    `artifacts/`, `reports/`, `dossiers/`, `notes/`) and `RunnerRegistry` (registered
    fixed-argument runners; no shell strings, no unknown parameters, no arbitrary commands).
  - `policy/untrusted.py`: one implementation of "retrieved content is data". Instruction
    shapes are reported, invisible carriers (HTML comments, script/style bodies, hidden
    elements, data URIs, zero-width/bidi characters, control bytes) are stripped from the copy
    that enters context, and the block is labelled `<untrusted_source_data … trust="untrusted"
    findings="…">`. Visible text is kept so an attempt stays visible to a reviewer.
  - `policy/audit.py`: append-only, hash-chained decision log
    (`<data_dir>/derived/policy/decisions.jsonl`), redacted free text and payload digests
    only. `verify()` reports the first broken record; nothing is ever repaired silently.
- **Enforcement at the real boundaries**: `mcp.policy.authorize` asks the engine first (a
  denial there cannot be outvoted by a grant, scope or approval) and fails closed;
  `harness.policy.HarnessPolicy.decide` consults it before the run's own step-approval
  shortcut; `research.governance.review_claim` / `apply_claim` / `promote_model_manual`
  gate themselves (with a principal derived from the caller); the HPC submission service
  records an approval decision or a budget decision before anything is queued;
  `agent_harness.context.wrap_untrusted` and `harness.tools.wrap_untrusted` now neutralise
  hidden carriers and name injection findings.
- **Operator surfaces**: `enzyme-x policy rules | decisions | verify | check`, and
  `GET /api/v1/policy`, `/api/v1/policy/decisions`, `/api/v1/policy/audit`. There is
  deliberately no endpoint that evaluates an arbitrary request: a client that could post
  principals and actions could mint "allow" records.
- `docs/policy/POLICY_AND_SECURITY.md`, settings block `ENZYME_X_POLICY_*` in
  `config.py` and `.env.example`.
- Tests: `tests/unit/test_policy_layer.py` (76 adversarial/behavioural cases) and
  `tests/integration/test_policy_enforcement.py` (18 cases across the MCP executor, harness
  toolset, governance service, HPC service, API and CLI). Suite: 1216 passed, 12 skipped.

### Changed
- **A harness run can no longer review evidence.** `evidence.review_claim` requires a human
  principal, so an agent step is `blocked` with `central_policy:trusted_write_denied` and the
  run fails closed; the human reviews through
  `POST /api/v1/research/claims/{id}/review` (`enzyme-x research claim review`) and a run may
  then apply the approved claim. `tests/unit/test_harness_service.py`,
  `tests/unit/test_harness_langgraph.py` and `tests/integration/test_harness_api_cli.py` were
  updated to assert the refusal and the human path.
- `review_claim`, `apply_claim` and `promote_model_manual` accept an explicit `principal`
  (default: an operator, because first-party callers are human surfaces; agent-facing
  surfaces pass an agent principal and are refused).
- `Rule` gained `extra_capabilities` and `allowed_services` (an action reachable through a
  named proposal service, or through more than one transport capability).

## [Unreleased] — Milestone 10: autonomous research workflows

### Added
- **`enzyme_x.workflow`**: a complete autonomous research workflow on top of EGIR, the
  specialist workforce, the MCP tool layer and the approved computational operations. EGIR
  remains the state authority: a workflow session is an ordinary `research_sessions` row, run
  by the existing orchestrator, with the workflow state stored in EGIR's `step_status`
  resumability store. There is no second session lifecycle, scheduler or job database.
- **Sixteen declared phases** (`workflow/semantics.py`, `workflow/stages.py`): scope →
  evidence audit → gap identification → discovery → verification → protein dossier → dataset
  and model audit → hypotheses → experiment design → approval → execution → validation →
  independent critique → synthesis → scorecard → iteration decision. Every stage returns a
  typed payload with a status and, when it cannot do its job, an explicit reason.
- **Ten reusable workflows** (`workflow/catalog.py`): PETase literature landscape, candidate
  enzyme evidence audit, single-protein dossier, sequence/structure family comparison,
  experimental dataset quality investigation, representation/feature ablation, uncertainty
  and robustness audit, active-learning strategy comparison, new-measurement
  prioritisation and reproducibility/replication audit. The catalogue is validated on
  import: fixed stage order, declared inputs, declared approvals, at least one falsifiable
  question and one success criterion; a workflow that executes compute must declare the
  approval compute requires.
- **Per-iteration budgets** for searches, tool calls, tokens, cost, wall time and HPC jobs
  (`workflow/budget.py`). A session override or an EGIR allowance may only narrow a
  dimension; raising a cap, adding an unknown dimension or a negative value raises
  `ProtectedConstraintError` before the session exists.
- **Controlled iteration** (`workflow/progress.py`): progress is classified as research
  progress, new data, model improvement or documentation — documentation-only iterations do
  not reset a plateau; duplicated searches are detected on normalised query signatures; the
  next task comes from the previous iteration's unanswered questions and yields no query
  when there is nothing new to look for. `decide()` returns one typed stop reason in a fixed
  precedence (budget, approval, evidence sufficiency, duplicated searches, repeated
  failures, plateau, diminishing returns, objective satisfied, max iterations) and cannot
  relax a scientific eligibility or evaluation constraint.
- **Human approvals without a second lifecycle**: `grant_approval` refuses agent-decided
  kinds (`run`, `memory`), requires a named human, records a `research_decision` and reopens
  only the stages that waited, so an approved training run executes without re-running the
  literature search. `workforce.approve_training` now refuses self-approval and reopens the
  ML role so an approved proposal actually executes.
- **The report contract** (`workflow/contracts.py`, `workflow/dossier.py`): a sealed
  JSON/Markdown dossier carrying objective and scope, dates and software/model versions,
  evidence-backed findings with a claim class (`experimental` / `database_annotation` /
  `literature_claim` / `computational` / `hypothesis`), observations kept separate from
  predictions, quantitative results with denominators and either an uncertainty with its
  kind or a written reason there is none, artifacts and checksums, tool executions and run
  ids, failed/blocked/unavailable operations, contradictions, limitations, outstanding
  questions, recommended next experiments and the approvals required. Checksums are
  verified on load; a blocked critique withholds findings instead of publishing them.
- **CLI** `enzyme-x research workflow {list,show,start,status,run,resume,approve,pause,cancel,dossier,report,compare,stages}`
  and **REST** `POST /research/sessions` (with `workflow`), `POST .../{run,pause,resume,cancel}`,
  `POST .../approvals`, `GET .../{workflow,dossier,report}`, `GET /research/workflows`.
- **Docs** `docs/workflow/AUTONOMOUS_RESEARCH_WORKFLOWS.md`; new settings in
  `.env.example` (budgets, plateau and stop thresholds, approval requirement, dossier root).

### Fixed
- **Dossier hygiene**: run bookkeeping no longer masquerades as a scientific limitation.
  `WorkforceRun.operational_notes` (and the dossier's `operational_notes` section) carries
  task re-opens, resumes and cancellations verbatim, while `limitations` holds only what the
  result cannot support. The same approval now appears once per `(kind, target)` instead of
  once per recording source.

### Tests
- Offline end-to-end workflow sessions with a fake searcher and a canned tool gateway,
  including the negative cases (no evidence, missing approval, denied submission, failing
  tool) and the assertion that no metric or finding can appear in a dossier unless a tool or
  a record produced it.
- API/CLI integration for the same lifecycle, and unit tests for the budget refusals, the
  stop precedence, the plateau rule and the dossier seal.

## [Unreleased] — Milestone 9: specialist research workforce

### Added
- **`enzyme_x.workforce`**: a coordination layer on top of the runtime, the MCP layer and the
  existing scientific services. It decomposes an objective, delegates bounded tasks to eight
  specialists, critiques the outputs independently, reconciles disagreements against source
  evidence and writes a synthesis whose claims trace to evidence ids or tool executions. It
  adds no scheduler, no job database, no model registry and no new science.
- **Eight roles with an explicit contract** (`workforce/roster.py`): research supervisor,
  literature scientist, protein scientist, evidence curator, dataset scientist, ML scientist,
  HPC scientist and a reproducibility auditor. Each declares one responsibility, what it is
  not responsible for, a bounded concrete tool set with a risk ceiling, a strict output
  schema, a context budget and the evaluation test that would fail if it stopped doing its
  job. `may_approve` is a literal `False` for every role; grants are resolved against the
  live registry and a missing tool is reported, never silently granted.
- **Delegation rules** (`workforce/delegation.py`): a subagent exists only when the task is
  independently useful *and* has a declared schema. Parallel groups require disjoint state
  keys and no shared constrained resource (cluster slots, GPU hours, structure workers);
  conflicting tasks are serialised, and a supervisor that insists on a conflicting parallel
  pair is refused.
- **Isolated, budgeted context** (`workforce/context.py`): per-task windows of curated memory,
  allowed evidence ids and a bounded transcript. Missing required evidence or a budget that
  cannot hold the caveats raises `InsufficientContextError` instead of dropping them.
- **Three memory stores** (`workforce/memory.py`): run context with offloading that preserves
  every id and caveat; project research memory where every record references evidence or a run
  id, starts as a proposal, can only be promoted by a named human who is not the producer, and
  cannot be a low-confidence model summary; and a versioned skills library that refuses
  untested or mutated playbooks. Superseded records keep their validity window and remain
  visible; contradictions stay in the record; deletion is off unless an operator enables it
  with a written reason.
- **Long-running work** (`workforce/tasks.py`, `workforce/idempotency.py`, `service.py`): the
  task DAG and dependencies are persisted, checkpoints reuse the harness
  `FileCheckpointStore`, resume re-opens only unfinished tasks, cancellation keeps what ran,
  and side effects are guarded by idempotency keys (task execution, memory ingestion, HPC
  submission) so a restart cannot duplicate a scientific write. A claimed-but-unfinished job
  submission is reported, not re-sent.
- **Deterministic critic** (`workforce/critique.py`): citation resolution, unprovenanced
  results, single-seed metrics, missing baselines, unlabelled estimates, unapproved
  submissions, unreported contradictions, stale evidence, and prompt injection reported as a
  finding without ever being followed. A report that claims to have approved or submitted
  something is blocked.
- **Evidence-based reconciliation** (`workforce/reconcile.py`): disagreements are resolved by
  inspecting the records each side cites — a minority with verified evidence wins, several
  verified sides stay unresolved, and a vote count is recorded but never decisive.
- **MCP surface** (`workforce` server, 16 tools) with a 10-tool read tier and a 6-tool compute
  tier, plus the `workforce_synthesis_review` prompt. Worker tool calls go through the MCP
  executor, so they are authorised, rate-limited and audited like any other client call, on
  top of the worker's own grant and call budget.
- **CLI**: `enzyme-x workforce {roles,plan,run,status,resume,cancel,reports,synthesis,critique,memory,approve-memory}`.
- **Settings and docs**: `WORKFORCE_*` settings in `.env.example`, `docs/workforce/AGENT_WORKFORCE.md`,
  and updates to the MCP README, tool catalogue and operations pages.

### Tests
- 122 new unit tests across nine files: role justification and grants, delegation and
  parallel conflicts, context budgets, memory provenance/review/supersession/retention,
  least-privilege execution and prompt injection, critique rules, evidence-based
  reconciliation, the full acceptance flow with cancellation/resume/failure, and the MCP
  surface.

## [Unreleased] — Milestone 8: HPC agent tools over the existing scheduler

### Added
- **`enzyme_x.hpc.operations`**: the agent-facing front door to the HPC subsystem that
  already exists. It reuses `hpc/scheduler.py` (`LocalScheduler`, `SlurmScheduler`),
  `hpc/executor.py`, `hpc/jobs.py`, `hpc/planning.py` and the job records those modules
  write — there is no second scheduler, no second job database and no new execution path.
  Sixteen MCP tools cover the fourteen required operations plus job listing: inspect
  hardware/readiness/software, estimate resources and storage, plan a workflow, submit,
  status, logs, list/retrieve/verify artifacts, cancel, resume and export a reproducibility
  manifest.
- **Registered workload catalogue** (`hpc/operations/workloads.py`): eleven definitions
  covering all eight declared workload classes (embeddings, sequence search, structure
  prediction, interaction modelling, feature extraction, regression, hyperparameter
  optimisation, batch analysis). Each declares its parameters *with bounds*, resources,
  cost profile, software environment, expected inputs and outputs, evidence class and
  limitations. Commands are rendered by fixed builders into argv lists (never a shell
  string), and a string value that starts with `-`, contains a newline/NUL or exceeds the
  declared length is refused, so a value cannot become a flag.
- **Estimates that say what they are**: `heuristic_estimate` from the declared cost
  profile versus `measured_history` when the caller supplies a throughput. Storage scales
  with items and precision. A GPU workload on a host with no visible GPU is reported
  `runnable=false` / `unavailable` rather than given a CPU number, and a multi-GPU request
  is refused instead of silently serialised (one submitted task is one process on at most
  one GPU; item-level fan-out is planned as separate tasks, model-splitting and DDP/FSDP
  are not implemented).
- **Budget and approval as code** (`hpc/operations/budget.py`, `policy.py`): per-user and
  per-session caps for jobs, concurrency, CPU-hours, GPU-hours, wall clock and artifact
  bytes, computed from the job records already on disk and combined with the research
  session's own `IterationManager` budget. An expensive, GPU or queue submission requires a
  named approver recorded on the job (`approver`, `reference`, `rationale`, `step_key`,
  `approved_at`), gated by the existing `HarnessPolicy.decide` plus submission thresholds;
  a breach or a missing approval is a typed refusal and no job record is created.
- **Isolation and verification** (`hpc/operations/environment.py`, `artifacts.py`): each job
  gets `<data_dir>/hpc/tasks/<task_id>/{inputs,outputs,logs,tmp}`, inputs are copied in and
  re-hashed against declared checksums *before* a human is asked to approve them, the job
  environment is the intersection of a base allowlist, the workload's declared keys and an
  operator allowlist (secret-looking keys are withheld and named), and artifacts are
  re-hashed on retrieval — a mismatch is `artifact_checksum_mismatch`, not a warning. The
  reproducibility manifest (`enzyme_x.hpc.reproducibility/1`) records inputs by checksum,
  parameters, command template, resource request, measured usage, software versions,
  approval and which numbers were estimates.
- **Operator-configured remote compute** (`hpc/operations/remote.py`): an interface, not a
  credential store. `hpc_remote_executor=<module>:<factory>` supplies a `RemoteExecutor`
  whose `describe()` may not contain secret-looking keys and whose hosts may not embed
  credentials; nothing configured means `remote_not_configured` with the exact setting to
  add. No Kaggle/Colab credentials ship and none are read from the environment.
- **MCP**: `hpc` server extended from two read-only tools to sixteen, with submit/cancel/
  resume/manifest export in the compute tier and the rest in the default read tier. New
  strict argument models in `mcp/services_hpc_ops.py`; refusals arrive as `failed` outcomes
  naming `approval_required`, `budget_denied`, `unknown_workload` or
  `artifact_checksum_mismatch`.
- **Job records** gained optional agent metadata (`workload_key`, `approval`,
  `resource_request`, `resource_usage`, `software_versions`, `checkpoint_supported`,
  `resumed_from`, `timeout_seconds`, `session_id`) with defaults, so records written by
  earlier milestones still load. `TaskSpec` gained `env` and `timeout_seconds` (excluded
  from task identity); `SlurmScheduler.status` now reads `sacct` for terminal states to
  capture measured `Elapsed`/`MaxRSS`.
- **Settings**: `hpc_agent_*` budget/approval knobs, `hpc_slurm_partition`/`_account`,
  `hpc_env_allowlist`, `hpc_remote_executor`, `hpc_operations_dir`.
- **Docs**: `docs/hpc/AGENT_OPERATIONS.md` (tools, workloads, isolation, budgets,
  approvals, artifacts, remote configuration, deliberate non-capabilities) and updates to
  `docs/mcp/{README,02-tools-and-permissions,06-operations}.md` and `.env.example`.
- **Tests**: `tests/unit/test_hpc_operations.py` — 45 tests with no cluster: a fake
  `sbatch`/`squeue`/`sacct`/`scancel` runner, a fake GPU inventory, approval refusals,
  budget denials, cancelled jobs, timeouts, failed jobs, input and artifact checksum
  mismatches, checkpoint recovery, environment allowlisting, artifact path traversal
  refusals and the remote-executor interface.

### Changed
- `hpc.job_status` now refreshes the record from the scheduler that owns it (local records
  are returned as recorded) and returns the operation envelope; `hpc.jobs` is unchanged.
- The `hpc` server descriptor no longer claims that submission is unavailable over MCP; it
  documents the approval-gated, registered-workload-only path instead.

## [Unreleased] — Milestone 7: agent-controlled scientific ML

### Added
- **`enzyme_x.ml_operations`**: 13 typed operations over the existing Phase 3
  services — dataset eligibility audit, dataset-version inspection, feature-matrix
  construction, feature-block ablations, the training catalogue, a training **plan**,
  approved training **execution**, run inspection, grouped-CV leakage audit,
  uncertainty/calibration assessment, applicability-domain assessment, experiment
  comparison, replay, report/bundle export, retrospective active-learning benchmarks,
  acquisition-strategy comparison and next-measurement prioritisation. No fitting code
  is re-implemented: everything routes through `PredictionService`,
  `enzyme_x.active_learning` and `enzyme_x.reproducibility.bundle`, and returns the
  shared `OperationOutcome` envelope (status, claim class, artefacts, checksums,
  parameters, software, warnings, limitations, source ids, provenance).
- **Guardrails as code** (`ml_operations/semantics.py`): `guard_no_eligibility_override`
  refuses a request that carries a threshold or target-definition field; a frozen
  target snapshot is recorded with every run; `DataProvenance` separates
  `real_experimental` / `synthetic_fixture` / `retrospective_simulation` / `mixed` /
  `unknown` with a note for each; `SelectionBasis` + `selection_violations` require
  several seeds, several metrics and a named baseline before a comparison may name a
  winner, so a single seed or a single metric cannot become a result.
- **Locked test as a protocol** (`LockedTestProtocol`): the protocol id is a SHA-256 of
  its canonical content. Evaluation requires *both* a frozen protocol whose checksum
  still matches and the operator switch `ml_locked_test_enabled`; a modified protocol,
  a missing checksum or a disabled switch is a `LockedTestDenied` refusal. Locked-test
  metrics are never consulted by selection.
- **Budget and approval gate** (`ml_operations/budget.py`): caps for runs, models,
  feature configurations, seeds, folds, estimated runtime and estimated artefact bytes,
  plus an approval threshold that requires `Approval(reviewer, reference, rationale)`.
  A breach is a refusal that names the numbers; nothing is silently downgraded.
- **Pareto-aware experiment planner** (`ml_operations/planner.py`): proposals for
  leakage repair, a baseline, representation ablations, model-family sweeps, seed
  replication, calibration/domain/replay evidence and retrospective simulation, each
  with information gain, expected cost, feasibility, residual uncertainty and approval
  requirement. Dominated proposals are dropped and no kind may fill the whole budget.
  Proposals are suggestions: nothing is trained or scheduled.
- **Research loop** (`ml_operations/workflow.py`): the 12-step loop as a checklist that
  reports, per step, the evidence ids that satisfy it and the gaps that block it.
- **`ml` MCP server** grows to 16 read tools (`ml.budget`, `ml.dataset_eligibility`,
  `ml.dataset_version`, `ml.training_catalogue`, `ml.runs`, `ml.run`,
  `ml.leakage_audit`, `ml.uncertainty`, `ml.domain`, `ml.compare`, `ml.planner`,
  `ml.research_loop`, `ml.champion`, `ml.strategy_compare`,
  `ml.acquisition_history`) plus 9 compute-tier tools gated by
  `ENZYME_X_MCP_ENABLE_COMPUTE_TOOLS` (`ml.matrix_build`, `ml.feature_ablations`,
  `ml.training_plan`, `ml.training_execute`, `ml.locked_test_freeze`,
  `ml.experiment_replay`, `ml.report_export`, `ml.active_learning_benchmark`,
  `ml.prioritise`) and an `experiment_plan_review` prompt. The training tool's schema
  has no threshold, target-definition or eligibility field.
- **Settings**: `ml_max_{runs,models,feature_configs,seeds}_per_request`, `ml_max_folds`,
  `ml_max_planner_experiments`, `ml_max_runtime_minutes`, `ml_max_artifact_bytes`,
  `ml_require_approval_above_runs`, `ml_min_seeds_for_selection`,
  `ml_locked_test_enabled` (default `false`), `ml_operations_dir`.
- **Docs**: `docs/ml/AGENT_OPERATIONS.md`, plus the `ml` server rows in
  `docs/mcp/{README,02-tools-and-permissions,06-operations}.md`.

### Fixed
- `PredictionService.replay_run` re-ran the recorded configuration with a hard-coded
  five folds, so replaying a run trained with a different fold count compared two
  different designs and reported a spurious mismatch. Replay now uses the recorded
  `n_splits` from the run's split summary.

### Tests
- `tests/unit/test_ml_operations.py` (26 tests, synthetic fixture data with relaxed
  gates): eligibility-override refusal, synthetic provenance labelling, block-aware
  matrices and ablations, predicted-label refusal, budget and approval refusals,
  seeded execution with per-seed dispersion and a checksummed report, locked-test
  denial without the operator switch, tampered-protocol detection, leakage-failure
  surfacing that blocks selection, calibration/domain audits, single-seed comparison
  refusal, replay reproduction, report export verification, retrospective-simulation
  labelling, planner bounding, research-loop gaps, and the MCP read/compute tier split.

## [Unreleased] — Milestone 6: protein-intelligence agent tools

### Added
- **`enzyme_x.protein_intelligence.operations`**: one envelope for every protein
  operation — `OperationOutcome` with status (`ok`/`partial`/`unavailable`/
  `failed`/`skipped`), a claim class, a structured result, checksummed artefacts,
  the parameters and thresholds used, software versions, warnings, limitations and
  source ids. Missing binaries are reported as `unavailable`; unparseable output as
  `failed`; nothing is ever empty-but-ok.
- **Content-addressed artefact store** (`operations/artifacts.py`): files at
  `<root>/<kind>/<name>-<sha8>.<ext>` with SHA-256 verification on read, so a
  changed or truncated artefact raises instead of being used silently.
- **Scientific semantics** (`operations/semantics.py`): claim classes
  (measurement / database annotation / sequence-derived / structure-derived /
  model prediction / generated hypothesis / literature report), pairwise
  comparison with BLOSUM62 affine global alignment, and the named threshold
  configuration (`protein_identity_homology_min` 0.30,
  `protein_identity_similar_min` 0.15, `protein_coverage_min` 0.70,
  `protein_homology_evalue_max` 1e-3, `protein_foldseek_prob_min` 0.50) with
  strict/configured/loose sensitivity reported for every comparison. Thresholds are
  configuration: they are never adjusted to favour a candidate.
- **External-tool operations** (`operations/external.py`): Pfam/HMMER scan,
  InterProScan, DSSP, FreeSASA, MMseqs2 `easy-search` **and** `easy-cluster`,
  Foldseek structural search and `structureto3di` 3Di token generation — all with
  injectable runners, recorded output stored as artefacts, and explicit refusal
  when a tool is not installed.
- **Service-facing operations** (`operations/service.py`): resolve, sequence +
  UniProt-style annotation retrieval, PAZy substrate/assay context (substrate
  material, polymer/chemical classification, conditions, method, products, evidence
  status per measurement), structure listing and fetch-and-checksum,
  physicochemical descriptors, embedding coverage and **embedding generation**
  (ESM-2 variants, ProtT5, SaProt and ESMC through the model-zoo adapter, with the
  model revision in the artefact), structural descriptor generation, structure
  hypotheses **through the model gateway**, and **interaction/complex hypotheses**
  (Boltz-2) whose declared scope decides the caveats: soluble-oligomer binding never
  becomes a polymer-degradation claim, and protein-protein hypotheses are separated
  from substrate claims. Predicted affinities carry `is_measured: false`.
- **Explainable protein dossier** (`operations/dossier.py`): nine claim-classed
  sections with citations, plus evidence gaps (each with a resolution hint and a
  "blocks the claim" flag), contradictions (sequence-length and checksum
  mismatches, stale embeddings) and a status that is `blocked`/`partial` unless
  nothing is missing. Measurements keep their material category, so oligomer-only
  evidence cannot be read as polymer degradation; active-site residues appear only
  when a source annotated them.
- **Gated candidate design** (`operations/candidates.py`): planning only, limited
  to variants of targets with an experimental polymer-material measurement, one
  approved task definition (`petase-variant-redesign-v1`, ≤ 8 variants, ≤ 5
  substitutions, proteinmpnn + boltz2), explicit mutation constraints, annotated
  active-site positions forbidden, and execution blocked until a named human
  reviewer approves the plan. Every planned variant is a hypothesis.
- **MCP `protein_ops` server**: 9 read tools (resolve, sequence, assay context,
  structures, descriptors, embedding coverage, embedding models, tool status,
  dossier), 15 compute tools gated behind `mcp_enable_compute_tools` (or write
  tools) — including embedding generation, structural features and interaction
  hypotheses — and the `enzyme-x://protein/{identifier}/dossier` resource with
  citations and classification labels. No `analyze_everything`; clustering and structural search
  take record identifiers, never caller-supplied paths.
- **Configuration** (`config.py`): `protein_operations_dir`, `pfam_hmm_path`, the
  five threshold settings, `dossier_max_homologues`, `dossier_max_experiments` and
  `mcp_enable_compute_tools`.
- **Docs**: `docs/protein-intelligence/agent-operations.md`.
- **Tests** (`tests/unit/test_protein_operations.py`): threshold presets and
  relation classification, invalid and unalignable sequences, artefact tampering,
  parser edge cases (MMseqs2, clusters, DSSP, HMMER, InterProScan, Foldseek),
  missing binaries, descriptor refusals, assay-context material separation,
  embedding refusals and revision reporting, structural-feature provenance,
  interaction-scope caveats, dossier gaps and contradictions,
  prediction-vs-experiment labelling, and the design scope/approval gates.

### Changed
- **MCP registry**: `ServerOptions.include_compute_tools` (and
  `mcp_enable_compute_tools`) adds a third exposure switch next to network and
  write tools; compute tools are registered only when it (or write tools) is
  enabled. Tool manifests now report the switch.

## [Unreleased] — Milestone 5: BioNeMo/NIM scientific-model gateway

### Added
- **`enzyme_x.model_zoo.gateway`**: a capability-specific gateway over NVIDIA
  BioNeMo NIMs. Typed request/result pairs for embedding, MSA, structure,
  protein-complex/interaction and PETase-scoped candidate generation — no generic
  JSON-POST guesser, and no adapter ever borrows another NIM's schema.
- **Verified NIM catalog** (`nim_catalog.py`): one entry per NIM with version,
  self-hosted and hosted endpoint paths, auth format, request/response fields,
  accepted inputs, output formats, limits, failure modes, health path, licence and
  service terms, documentation URL and verification date. Wired: MSA Search 2.6.0,
  OpenFold2 2.6.0, OpenFold3 1.7.0, Boltz-2 1.10.0, ProteinMPNN 1.2.0 (PET scope),
  RFdiffusion 2.3.0 (PET scope), and the legacy ESM-2 embedding path.
  `evaluated-not-integrated` with written reasons: Evo 2 2.2.0, RFD4-Proteina
  1.0.0.
- **Deployment profiles** (`deployments.py`): separate self-hosted (no auth,
  `/biology/...`) and hosted (`Bearer`, `/v1/biology/...`) configurations, per-NIM
  endpoint overrides, readiness probes, and explicit `not_configured` /
  `unreachable` / `not_ready` / `ready` states. Secrets are read per call from the
  env var/secret-manager key named by `ENZYME_X_NIM_API_KEY_ENV` and are redacted
  from headers, errors and provenance.
- **Transport** (`transport.py`): `X-Request-ID` propagation, provider request ids,
  retry with `Retry-After` on 429/5xx, immediate raise on 4xx carrying the NIM's
  message, per-request and per-job timeouts, NVCF `202` +
  `/v2/nvcf/pexec/status/{id}` polling, and cancellation between polls and
  attempts.
- **Checksummed artefacts** (`artifacts.py`): mmCIF/PDB/FASTA/A3M/JSON outputs
  stored with SHA-256, size, media type and detected format (HTML error pages are
  refused), plus an `execution.json` record carrying model/NIM/deployment identity,
  request and response checksums, attempts, polling flag and parameters with
  credential-like keys stripped. `local_checkpoint` is always false.
- **Policy-aware routing** (`router.py`) between local adapters and NIMs, with a
  documented deterministic ranking (reproducibility → preference → runtime → cost
  → key), per-candidate rejection reasons, budget/locality/scope/hardware/licence
  filters, `ModelGateway.benchmark()` and `enzyme-x models nim-route`.
- **Licence and access gate** (`licensing.py`): code licence, weight licence,
  service terms, access mode, gated status and verification date kept separate per
  NIM; hosted inference is never called free; conflicting/unresolved status blocks
  use unless policy explicitly permits it.
- **Output classification**: every result is `computational_prediction` or
  `generated_hypothesis`, with no "measured" member; Boltz-2 `affinity_pic50` is
  labelled a prediction and never reported as measured activity or plastic
  degradation.
- **CLI**: `enzyme-x models nim-catalog`, `nim-health`, `nim-licences`,
  `nim-route`.
- **Docs**: `docs/models/NIM_GATEWAY.md`; NIM service-terms table in
  `docs/models/MODEL_LICENSING_REGISTER.md`; NIM configuration block in
  `.env.example`.
- **Registry**: provider cards for each catalogued NIM with honest statuses
  (`api-only` where a typed adapter exists, `evaluated-not-integrated` for Evo 2 and
  RFD4-Proteina), NIM-aware configuration probing, and
  `model_gateway_provenance()`.

### Tests
- `tests/unit/test_model_gateway.py` (65 tests, hermetic): fake transports per NIM
  schema, auth redaction, retries/timeouts, 4xx pass-through, async polling,
  health/readiness failures, artefacts and tamper detection, routing (including
  budget, locality, scope, unavailable hardware), licence blocking, the ProteinMPNN
  echoed-input rule, the RFdiffusion chain-relabel limitation, and the
  `evaluated-not-integrated` statuses. No GPU, container or network is used.

### Notes
- Additive only: the existing `BioNeMoProvider` and every local model path are
  unchanged; the gateway does not create experiments and cannot promote a
  prediction to evidence.

## [Unreleased] — Milestone 4: literature intelligence (sources, evidence contract, staging)

### Added
- **`enzyme_x.literature`**: provider adapters over official APIs only —
  Europe PMC (search, lookup, references, citations, **open-access JATS full
  text**, versions), Crossref (bibliographic metadata, DOI resolution,
  references, versions), OpenAlex (works, authors/institutions, citations, OA
  locations), NCBI/PubMed (ESearch/ESummary/EFetch metadata, PMC OA routes) —
  plus optional, separately configured Unpaywall and Semantic Scholar. Optional
  providers need credentials *and* `ENZYME_X_LITERATURE_OPTIONAL_PROVIDERS`;
  missing configuration is reported per provider, and unknown names are reported
  as such. No scraping where an official API exists.
- **Cross-provider search**: fielded query planning; dedup by DOI → PMID →
  PMCID → OpenAlex id, then normalised title + first author + year (±1), keeping
  every identifier, payload checksum and per-field provenance; metadata
  conflicts (year, journal, title, authors, retraction) reported with severity
  and `fail_closed` where one exists; preprint/peer-reviewed/correction/
  retraction tracking with publication, update and retraction dates; version
  listing and field-level version comparison with material-change flags.
- **Explainable ranking**: weighted components (title .30, abstract .15,
  recency .15, citation .15, provider agreement .10, review status .10,
  completeness .05) with retraction (−0.60) and concern/correction (−0.20)
  penalties; optional model reranker blended at 0.25 that is advisory only and
  falls back to the deterministic order on failure.
- **Deterministic claim extraction** with section/paragraph xpaths, endpoint
  patterns, condition parsing, and the project's authoritative unit/endpoint
  governance (`prediction/data/units.convert`, `prediction/targets.registry`).
  Unsupported units are refused, never silently normalised; reported and
  normalised values are stored separately; instruction-like text in a paper is
  flagged and never executed.
- **Evidence contract** persisted per claim (`candidate_claims.verification[
  "evidence_contract"]` + new `literature_evidence_spans` table): publication
  id and version, DOI/PMID/PMCID, section/xpath/paragraph/page, permitted short
  quote with quote and source checksums, span match status and similarity,
  protein accession and mapping status, substrate/material and endpoint,
  reported value/unit/text vs normalised value/unit, unit status and reason,
  assay method and conditions, extraction method/model/prompt version,
  confidence and components, verification results and reviewer status.
- **Staging** as the only write path: `status=DISCOVERED`,
  `review_status="pending"`, `evidence_type="literature_assertion"`,
  `experimental_validation=False`; `verify_and_audit` runs in the same
  transaction. Refused: retracted sources, spans that do not match the source
  text, model proposals without a verifiable span, claims without an EGIR
  session. Duplicates are counted, not re-inserted; no `Experiment` row is ever
  created.
- **MCP**: eight live literature tools (`search_literature`, `get_publication`,
  `get_open_access_full_text`, `get_references`, `get_citations`,
  `get_publication_versions`, `compare_publication_versions`,
  `extract_candidate_claims`) plus `get_claim_evidence_spans`, and the
  `evidence_dossier` prompt. New `EgressProfile` (`none` /
  `pinned_upstream` / `arbitrary_url`) with declared `pinned_hosts`: pinned
  upstreams register even with network policy off but still require
  authentication, scope/grant and the fixed host list; `web.fetch_metadata`
  remains the only arbitrary-URL tool. Staged writes can register while other
  writes stay disabled (`ServerOptions.include_staged_writes`).
- **CLI**: `enzyme-x literature {federated,work,versions,compare,fulltext,claims,
  spans,dossier}` with `--json`, on top of the existing `search`/`import`.
- **Migration** `8b41f2c9d7ae` adds `literature_evidence_spans` (new Alembic
  head). **Docs**: `docs/literature/`,
  `docs/mcp/07-literature-intelligence.md`, updated MCP docs and README, and
  evidence-status §14.
- **Security**: bibliographic XML is parsed with `defusedxml`; DTD/entity
  declarations are refused (`unsafe_xml` for full text, a reported provider error
  for PubMed) rather than expanded.
- **Tests**: offline fixtures for every provider (recorded response shapes
  through `httpx.MockTransport`), duplicate DOI across sources, retracted
  papers, conflicting metadata, invalid units, claims without measured values,
  open-access restrictions, injected instructions in papers, spans that do not
  match the source text, staged-write authorisation, and untrusted-result
  handling.

### Notes
- Deterministic parsing and unit governance are authoritative; a model may
  propose a claim but never validate its own output, and critics stay advisory.
- No live provider call is made by the test suite; rate limits, response drift
  and OA coverage remain unverified.

## [Unreleased] — Milestone 2: MCP integration layer (servers, transports, trust)

### Added
- **Optional package `enzyme_x.mcp`** (extra `mcp`): one shared registry that
  exposes canonical Enzyme-X services as MCP tools, resources and prompts.
  Every exposure declares name/version, description, input **and** output
  schema, the dotted path of the service it calls, permission class
  (read/write/compute/network), resource intensity, timeout, data
  classification, provenance level, approval requirement and allowed agent
  roles. Importing the package pulls in no MCP SDK code (blocker-tested).
- **Seven first-party servers** — `literature`, `web`, `protein`, `models`,
  `ml`, `hpc`, `evidence` — with eleven read-only smoke tools, seven resource
  templates (`enzyme-x://protein/{identifier}`, publications, experiments,
  dataset versions, model runs, artifacts, research sessions) and five prompt
  templates (research planning, literature review, protein assessment, model
  critique, report generation).
- **One implementation rule**: the native typed wrapper and the MCP handler both
  call `ToolExecutor`, which resolves the registry's `service` path at call
  time. A test asserts the native and MCP results are equal for the same
  fixture; no science is duplicated in a server module.
- **Transports**: local `stdio` (`python -m enzyme_x.mcp <server>`,
  read-only by default) and **authenticated Streamable HTTP** with OAuth 2.1
  resource-server settings (issuer, resource URL, required scopes, static bearer
  verifier). The HTTP transport refuses to build without a verifier, and the
  SDK's Host/Origin allowlist is configured explicitly.
- **Discovery & operations**: `enzyme-x mcp list|doctor|inspect|describe|call|
  serve|audit|external`, plus a JSON manifest per server for docs and tooling.
- **External MCP client**: disabled by default, allowlisted
  (`ENZYME_X_MCP_EXTERNAL_SERVERS`), per-tool grants required, https-only for
  remote URLs, secret scoping for stdio env and HTTP headers, and every remote
  description/result marked and wrapped as untrusted data.
- **Security envelope**: SSRF guard (private/loopback/link-local/metadata/CGNAT/
  documentation ranges, DNS re-checked), per-caller rate limits, concurrency
  caps, circuit breakers, per-call timeouts, output byte/item caps with explicit
  truncation metadata, secret redaction, and an append-only JSONL audit record
  (tool + version, redacted arguments, permission decision, execution id,
  status, timing, output checksum).
- **Central authorisation**: role allowlists per exposure, explicit
  `tool:<name>` grants, `mcp:write`/`mcp:network` scopes, authenticated-caller
  requirement for non-read calls, and the existing `HarnessPolicy` gate (writes,
  compute, submissions) applied through each exposure's declared risk class.
- **Docs** `docs/mcp/` (design note, architecture, tools/permissions,
  resources/prompts, transports/auth, external servers, operations) and tests:
  registry metadata, executor guards, in-memory server, real stdio subprocess,
  HTTP 401/403/421/200 matrix, untrusted remote data, permission-denied writes,
  schema-validation failures, native↔MCP equivalence, SDK-free import.

## [Unreleased] — Milestone 1: agent-harness foundation (roles, routing, runtime)

### Added
- **Optional package `enzyme_x.agent_harness`** (extras `agents`, `agents-openai`,
  `agents-anthropic`): supervisor/worker/critic agent execution over existing
  EGIR sessions, with a small stable interface — `create_harness(config,
  dependencies)` plus `run_research_task`, `resume_task`, `cancel_task`,
  `get_task_status`, `stream_events`.
- **SDK isolation**: Deep Agents + LangGraph sit behind `AgentAdapter`,
  `ChatModel` and `CheckpointStore` protocols; no SDK, provider client or
  OpenTelemetry import happens at package import (proved by a subprocess test
  with a meta-path blocker). Core installs are unaffected.
- **Configurable model roles** resolved from settings aliases
  (`ENZYME_X_AGENT_HARNESS_PROVIDERS/MODELS/ROLES`) — no model id in code.
  Tri-state capability declarations (`supports_tools`,
  `supports_structured_output`, `supports_streaming`, `context_window`, cost)
  where unknown never satisfies a requirement.
- **Capability-aware routing** (`routing.py`) over availability, operator policy
  (fake-model allowance, provider allowlist, critic independence), capability
  requirements and remaining budget; every decision records its rationale and
  rejections, and is persisted without secrets.
- **Bounded runtime** (`runtime.py`): worker concurrency, per-task and
  per-session wall clock, tool calls, model calls, tokens, cost, delegation
  depth, bounded retries with capped exponential backoff, cooperative
  cancellation and hard deadlines, bounded context/artifact/payload sizes.
- **Checkpoints** (`checkpoints.py`): LangGraph checkpointer adapter (durable
  SQLite when `langgraph-checkpoint-sqlite` is installed, memory otherwise)
  plus a checksummed JSON ledger; thread ids encode
  `egir:<session>:<iteration|->:<task>` and round-trip to EGIR identity.
  Restart/resume tested across runtime instances.
- **Structured events + tracing hooks** (`telemetry.py`): sequenced events with
  redaction, pluggable sinks, optional OpenTelemetry spans, no secret values.
- **Secrets hygiene**: provider specs hold env-var *names* only; payloads,
  outputs, errors and event payloads pass key-based and value-based redaction
  (Bearer/Authorization/`key=` plus bare `sk-`, `AKIA`, `ghp_`, `xox` shapes).
- **Offline fakes**: `FakeAgentAdapter`/`FakeStep`, `FakeChatModel`,
  `DeterministicChatModel` and `langchain_fake_model()` for scripted tests with
  no network; `HarnessConfig.fake()` for a complete offline configuration.
- **Database**: `agent_harness_tasks` (migration `3f9c1d7a52be`) stores
  execution metadata only — thread identity, route, usage, checkpoints, bounded
  event history — FK-bound to research sessions/iterations/tasks.
- **Docs**: `docs/agent-harness/01-runtime-architecture.md` and
  `02-model-routing.md`, README/`.env.example` updates, CI job coverage.

### Notes
- No live provider was called in this milestone; declared capabilities are
  configuration, not measurement. Tools/MCP integration is explicitly out of
  scope (next milestone).
- New settings (`ENZYME_X_AGENT_HARNESS_*`) are inert unless
  `ENZYME_X_AGENT_HARNESS_ENABLED=true`; `uv.lock` refreshed.

## [Unreleased] — Milestone H1: EGIR-governed execution harness

### Added
- **Execution harness** (`enzyme_x.harness`, optional extras): `HarnessService`
  runs bounded, checkpointed tasks for an existing EGIR `ResearchSession` — it
  never creates a competing research database. Tables `harness_runs`,
  `harness_steps`, `harness_tool_invocations` (migration `96ecf336d02e`) store
  execution telemetry only; science stays in the Phase 1–4 tables.
- **Typed tool registry (15 tools)** as thin adapters over existing services
  (research overview/indicators/gaps/planning/verification/retrieval/iterations,
  governance review+apply, protein context, prediction status). Each tool
  declares risk class, JSON schema with `additionalProperties: false`, service
  path, evidence class and optional dependency; services are resolved at test
  time.
- **Policy engine**: allow / require-approval / deny / unavailable decisions by
  risk class, tool allow/deny lists, network flag and budgets (steps, calls,
  seconds, retries, approvals). Governance and expensive-compute tools need an
  EGIR `research_decisions` row (`decision_type="harness_step_approval"`); no
  self-approval path exists, including over MCP.
- **Step machine + three engines**: `deterministic` (core install),
  `langgraph` (durable SQLite graph checkpoints), `deep_agent` (Deep Agents with
  an explicitly configured model, filesystem/shell/subagent tools disabled,
  deny-all filesystem permissions, in-memory backend).
- **Checkpoints & recovery**: checksummed JSON checkpoints, path-traversal
  guards, resume that skips completed steps, terminal-state protection.
- **Provenance & redaction**: per-invocation service path, service/tool version,
  parameters (secret-redacted), input/output checksums, evidence class,
  duration; untrusted tool output wrapped in `<untrusted_source_data>` before
  it reaches a model.
- **Interfaces**: `enzyme-x harness capabilities|tools|run|status|resume|runs|
  approve|cancel`, REST `/api/v1/harness/*`, and an MCP server
  (`python -m enzyme_x.mcp_adapter.server`) exposing five read-only tools by
  default.
- **CI**: dedicated `harness` job installing `--extra harness --extra
  deepagents --extra mcp` and running the harness unit/integration suites plus
  CLI smoke tests; the main job keeps proving the core install needs none of
  them.
- **Docs**: `docs/harness/` (design note, architecture, tools & policy, engines,
  checkpoints/resume, MCP, operations) plus README/config/`.env.example` updates.

### Notes
- New optional extras `harness`, `deepagents`, `mcp`; deliberately excluded from
  `all`/`full` so the default environment stays light. `uv.lock` refreshed.
- Verified offline with fake providers/transports only. No live LLM provider was
  used; Deep Agents quality and any real-provider behaviour remain unverified.

## [Unreleased] — Sprint 2+3 foundation models, structural intelligence, multimodal profiles

### Added
- **Typed model registry** (`model_zoo`): separated code/weights licences,
  task/access/auth fields, download-free probes; `enzyme-x models
  list|show|probe|install-info`; `GET /api/v1/models/{key}`.
- **ESMC 300M/600M/6B** adapter (Biohub HF path + legacy SDK fallback,
  windowing, layer/pooling policy, padded batching) and **ESM3-open**
  adapter (MIT; generative outputs are `generated_hypothesis`).
- **Batched embedding engine**: length-bucketed batches, per-item failure
  isolation, content-addressed cache identity (seq+model/revision+layer+
  pooling+windowing+precision), dedupe of identical sequences in one batch.
- **Structure engines**: ESMFold2/ESMFold2-Fast (in-process, MIT),
  AlphaFold 3 external runner (operator checkout only; parameters never
  fetched), OpenFold3 seeds + confidence harvesting.
- **Chai-1** interaction hypotheses (`--engine chai1`); BioNeMo NIM
  provider (deployment-configured).
- **Structural intelligence**: Foldseek/DSSP/FreeSASA/HMMER/InterProScan
  runners, versioned per-structure feature sets (pLDDT vs B-factor
  namespaces, missing regions never imputed), structural/sequence search.
- **Multimodal profiles** with separate evidence classes and auditable
  fusion manifests; `intelligence multimodal` CLI + API.
- **Phase J ablation harness** (`scripts/multimodal_ablation.py`): identical
  cluster splits across feature blocks; honest insufficient-data reports.
- Docs: registry/licensing/availability/installation, ESMC/ESM3/structure/
  interaction/structural-feature/multimodal guides, benchmark protocols,
  GPU/resource guides, Sprint 2+3 final report.

### Changed
- `create_adapter` routes zoo adapters; OpenFold3/Boltz stay DB-bound runners.
- Prediction datasets now expose block-aware `assemble_matrix` consumers.
- CLI `--revision` override correctly keys model revision.

### Evidence discipline
- No real-inference claims: gated engines are unit/integration-tested with
  fakes; nothing is Real-inference-tested or Scientifically-benchmarked
  until provisioned hardware/data exist (see MODEL_AVAILABILITY.md).

## [Unreleased] — Sprint 6 autonomous research + advanced active learning

### Added
- **Advanced acquisition**: expected-improvement (per-endpoint, vs best
  *experimental* value), cost-aware scoring with relative cost units,
  family-collapsed committee disagreement, enriched knowledge-gap
  signals (v2), candidate protein×target×material context in the pool
  (factual only, no invented conditions), batch constraints
  (per-cluster caps + cost budget) across all strategies.
- **Retrospective simulator v2**: component-disjoint (sequence cluster
  ∪ publication) initial/query/**independent evaluation** partition;
  label-free `CandidateView` isolation boundary + `HiddenLabelStore`;
  9 strategies, multi-seed learning curves (MAE/RMSE/Spearman, AUC,
  improvement/observation, label efficiency, coverage, cost) with
  random baseline always reported; persisted `acquisition_evaluations`.
  Isolation proven by test (scrambled hidden labels ⇒ identical first
  batch). Legacy v1 simulator retained for compatibility.
- **Research cycle**: explicit §12 stage schemas over existing EGIR
  components (planning → retrieval → extraction → verification →
  gaps → protein intelligence → prediction+uncertainty → AL selection
  → prioritisation → human-review gate → approved update), §13-enriched
  question specs, §24 cost-tier prioritisation.
- **Iteration manager**: create/start/pause/resume/cancel/finalise/export
  over EGIR sessions; `research_budgets` enforcement (refuses over-budget
  runs *before* execution); plateau detection + proposals-only controlled
  self-improvement.
- **HPC integration**: cycle workloads → scheduler tasks with prior
  budget checks; immutable artifacts; no concurrent DB writes.
- **Reporting/comparison**: sealed Markdown+JSON research reports;
  confound-flagged iteration comparisons persisted in
  `research_comparisons`.
- **DB (additive migration `d6e7f8a9b0c1`)**: `acquisition_evaluations`,
  `research_budgets`, `research_comparisons`; session factory registers
  all model modules (create_all completeness hardening).
- **CLI/API/dashboard**: `active-learning benchmark|compare|explain`,
  `research loop create|run|pause|resume|status|compare|report`,
  `research gaps|iterations`; `/active-learning/strategies|benchmarks`,
  `/research/iterations|tasks|gaps|comparisons`; Research Centre +
  Learning-Curve Explorer dashboard panels.
- Docs: `docs/active-learning/` (6), `docs/autonomous-research/` (8),
  `docs/science/` (4 new), `SPRINT_6_FINAL_REPORT.md`.

### Evidence discipline
- Real corpus still empty: retrospective benchmark is `inconclusive` on
  real data and demonstrated on synthetic fixtures only (all strategies
  ≈ random within seed noise there — reported as such). No prediction
  is ever promoted to a label; human review gates unchanged.

## [Unreleased] — Sprint 4+5 HPC engine + advanced scientific ML

### Added
- **HPC engine** (`enzyme_x/hpc/`): extended hardware discovery (CPU
  model/affinity/load, memory+cgroup limits, GPU free memory/utilisation/
  compute capability, CUDA runtime, Slurm environment + version,
  recommended profile); resource-aware workload planner with labelled
  estimated-vs-measured runtimes and GPU assignment; scheduler
  abstraction with local executor and Slurm backend (sbatch generation,
  status/cancel, job arrays, fake-tested); deterministic task identity
  + sealed artifact manifests with checksum validation; checkpointing
  executor (transient retry vs permanent fail-fast, resume-by-validation);
  dependency-aware workflow DAG runner (`hpc workflow run demo|research`)
  with failure blocking and sealed workflow manifests; job store +
  execution-report telemetry; controlled CPU parallelism budgets
  (thread caps, joblib bounds); measured benchmark suite
  (`hpc benchmark`) reporting speedup/efficiency honestly.
- **CLI/API**: `hpc hardware|doctor|resources|jobs|benchmark|workflow`
  group; `/hpc/resources`, `/hpc/jobs…`, `/hpc/benchmarks` endpoints;
  dashboard HPC jobs + experiments panels fed by live records only.
- **Advanced ML catalogue**: kernel ridge, Huber, Matern-2.5 GP,
  stacking ensemble, OOF-NNLS blending ensemble (fold-internal weights),
  multi-task heads container (per-endpoint units preserved, missing
  labels never imputed).
- **Fusion registry**: 13 `cfg_*` feature configurations with
  availability reporting that refuses to mix embedding spaces.
- **Optuna** (`optuna` extra): seeded TPE studies scored by group-aware
  CV on training rows only, locked test excluded first, trial recording
  + pruning; nested group evaluation with small-data honesty.
- **Validation**: chronological (expanding-window) splits + latest-year
  holdout; automated leakage audit (sequence/publication/cluster/
  replicate straddles, target-column heuristic).
- **Uncertainty**: audit of the legacy OOF-residual conformal method
  (recorded in its output), group-disjoint split-conformal,
  cross-conformal leave-fold-out widths, per-group coverage reports.
- **Applicability domain**: shrinkage-Mahalanobis + kNN embedding
  distance signals over training-only references.
- **Experiment tracking**: sealed unified run manifests,
  equivalence-checked comparison (champion promotion protocol-bound),
  checksum-guarded replay; `experiments` CLI group +
  `/prediction/experiments|comparisons|optimization|uncertainty` APIs.
- Docs: full `docs/hpc/` Sprint 4 set + `docs/ml/` Sprint 5 set +
  `SPRINT_4_5_FINAL_REPORT.md`.

### Evidence discipline
- Slurm/multi-node/GPU execution remain unverified without hardware;
  benchmarks report unavailable arms explicitly. No scientific ML
  results claimed (experimental corpus still empty; synthetic plumbing
  only, flagged everywhere).

## [1.0.0-rc1] — Phases 5+6 (intelligence layer) and Phase 7 (production hardening)

### Added

- **Knowledge graph** (migration `301028cf559a`): typed entities/relationships
  with per-edge provenance, diff-based incremental sync, bounded queries with
  path explanations, NetworkX analytics, quality reports.
- **Research intelligence dashboard**: React+TypeScript+Vite frontend (9 views,
  Cytoscape graph explorer, light/dark themes) over live `/dashboard/*`
  statistics APIs; predictions always labelled computational.
- **Active learning**: candidate pools over stored proteins, five transparent
  acquisition components, six strategies, persisted reproducible runs, human
  reviews, offline true-label simulation with inconclusive guard.
- **Evidence integration**: CSV/TSV/JSON imports with raw-file preservation +
  SHA-256, explicit schema mapping, validation, review, promotion to trusted
  experiments, immutable dataset-version changes with diffs.
- **Production hardening**: optional API-key authentication with roles
  (readonly/researcher/reviewer/admin), SSRF URL guard, upload size limits,
  checksum-verified model artifact loading with path confinement, rate
  limiting, security headers, structured (JSON) logging with secret
  redaction, `/health/live|ready|dependencies` splits, `/metrics`,
  `/api/v1/meta/version`, SQLite FK enforcement, cross-table integrity
  checks (`enzyme-x database integrity`), backup/restore commands,
  reproducibility bundles (`enzyme-x prediction bundle|replay-check`),
  Docker + Compose profiles, CI security/package/frontend jobs, release
  workflow with CycloneDX SBOM + checksums, single-source versioning.

### Notes

- Phase 6 evidence-record review CLI is `enzyme-x evidence review-record`
  (Phase 1 keeps `evidence review` for claims).
- Authentication is opt-in for shared deployments; local single-user mode
  is unchanged. No breaking API/schema changes in 1.0.0-rc1.

## [Unreleased]

### Added

- Phase 4 autonomous research (`enzyme_x.research` orchestrator +
  `enzyme_x.research_agents`, migration `79ba096aca52`, 13 tables):
  resumable EGIR sessions/iterations with deterministic knowledge-gap
  detection, template-based question planning, bounded Europe PMC retrieval
  with publication/claim deduplication, staged candidate claims, a
  deterministic verification + data-quality-audit pipeline (endpoint/unit/
  duplicate/contradiction checks), dataset-change proposals, and per-area
  progress scorecards (no aggregate grade). Eight agents (supervisor,
  researcher, protein analyst, extractor, critic, auditor, predictor,
  synthesizer) with SHA-versioned prompts and strict schemas run
  deterministically by default; optional OpenAI-compatible providers are
  budget-capped with every execution recorded, and LLM output is advisory
  only. Governance keeps humans in charge: review → apply (raw values
  preserved) → rollback (archive, never delete), champion promotion defaults
  to human review with a configurable margin, contradictions are stored
  never hidden, and hypotheses are dataset-relative proposals. New CLI
  surface: `enzyme-x research query|start|run|status|sessions|gaps|
  questions|hypotheses|claims|review|apply|rollback|promote|promote-auto|
  cancel|report` and `enzyme-x agents providers|prompts|explain`; API under
  `/api/v1/research/*`. Docs: `docs/autonomous-research/` (18 files) and
  `docs/phase-4-readiness.md`.

- Phase 3 prediction subsystem (`enzyme_x.prediction`, migration
  `3ec3d483934f`): target registry (`pet_mass_loss`, `tpa_release`,
  `mhet_release`; oligomer assays ineligible for polymer targets),
  unit-aware normalization with recorded conversions (unknown/incompatible
  units and censored values excluded, originals preserved), structured
  condition extraction, and a versioned dataset engine with replicate
  aggregation, Phase 2 descriptor/embedding/structure joins (embeddings
  read-only from cache), sequence clustering (MMseqs2 optional, greedy
  fallback), and minimum-evidence eligibility gates.
- Leakage-safe modelling: sequence-cluster / publication /
  combined-strict grouped CV, locked test sets excluded from selection,
  diagnostic-only random splits, and fold-fit sklearn pipelines
  (imputation/scaling/one-hot/PCA inside folds). Model catalog: Dummy
  baselines, Ridge, ElasticNet, RandomForest, ExtraTrees, SVR,
  HistGradientBoosting, GaussianProcess, plus optional CatBoost/XGBoost
  (`prediction`/`modeling` extras). Eight feature-group ablations (A–H).
- Evaluation & trust layers: OOF MAE/RMSE/median-AE/R²/Spearman/bias with
  per-cluster/per-publication breakdowns and residual plots; split-conformal
  prediction intervals (+ forest ensemble spread); applicability-domain
  assessment (`in_domain|borderline|out_of_domain|insufficient_data`).
- Append-only run/model registry: every training run (including failures)
  retained with pickled artifact + SHA-256; champion promotion archives
  (never deletes) incumbents; served predictions audit-logged.
- PAZy archive import (`prediction data import-pazy`) resolving the latest
  snapshot from the official manifest with SHA-256 verification.
- CLI group `prediction` (targets, audit, data build/list/show, train,
  runs, models list/show/champion/promote/predict) and FastAPI routes
  under `/api/v1/prediction/*`. Docs under `docs/prediction/` and
  `docs/phase-3-readiness.md`.

### Changed

- Default ESM-2 checkpoint upgraded from the 8M model to the flagship
  `facebook/esm2_t33_650M_UR50D` (650M params, 33 layers, 1280-dim) in
  settings, `EmbeddingModelConfig`, and `.env.example`. All ESM-2 sizes
  are now registered as distinct models (`esm2-650m`, `esm2-150m`,
  `esm2-35m`, `esm2-8m`, `esm2-3b`); selecting a variant by name or full
  checkpoint id pins that checkpoint, while generic `esm2` follows
  `ENZYME_X_PROTEIN_MODEL_ID`. Existing 8M embeddings are unaffected
  (content-addressed by checkpoint revision).

## [0.2.0] — Phase 2 (protein intelligence)

### Added

- Sequence validation & identity: documented normalization (whitespace/
  case/single trailing `*`), SHA-256 checksums alongside Phase 1 MD5,
  structured validation reports (ambiguous-residue warnings, invalid-symbol
  and internal-stop errors, model-capacity warnings), duplicate-sequence
  grouping, and streaming FASTA read/write preserving originals.
- Physicochemical feature registry (v1.0.0) + extractor: 43 sequence
  descriptors (composition, entropy/compression/low-complexity, Biopython
  ProtParam where standard-only) with per-value provenance and honest
  `null` missing-value policy.
- ESM-2 embeddings (`facebook/esm2_t6_8M_UR50D`) via a lazy, CPU-first
  HF Transformers adapter (`trust_remote_code=False`, resolved-revision
  recording, dynamic hidden size, BOS/EOS/padding-excluded mean/max
  pooling), overlapping-window coverage for long sequences with averaged
  residue reconstruction, an opt-in residue-embedding mode, and a
  deterministic offline fixture model for CI.
- Content-addressed embedding store (`.npy` + metadata under
  `data/derived/embeddings/<model>/<revision>/<sequence_sha256>/`),
  resumable failure-isolated batches with `model_executions` audit rows,
  and a model registry (`esm2`, `fixture-test`).
- RCSB PDB (Search/Data/files APIs) and AlphaFold DB (current prediction
  API) adapters with cached, checksummed coordinate storage; experimental
  and predicted structures strictly separated.
- Structural analysis: Biopython chain parsing, global-alignment residue
  mapping to stored sequences, coverage/identical-coverage and
  missing-region ranges, pLDDT summaries for predictions vs B-factor
  summaries for experimental structures, PAE summaries.
- Consolidated protein profiles with labelled categories and JSON/CSV/NPY
  exports carrying provenance checksums.
- Database: migration `b9311f03f31b` adding `sequence_analyses`,
  `protein_feature_sets`, `protein_embeddings`, `protein_structures`,
  `structure_analyses`, `model_executions` (Phase 1 schema untouched).
- CLI: `proteins validate|analyze|profile`, `features extract`,
  `embeddings models|info|generate|status`,
  `structures search|download|analyze|status`,
  `intelligence report|export`, `doctor --check-protein-models`.
- API: per-protein `sequence-analysis|features|embeddings|structures|
  intelligence`, `POST /proteins/{id}/analyze`, structure
  search/download/analyze actions, `GET /models`,
  `GET /model-executions`, non-blocking `POST /embeddings/generate`.
- Optional dependency extras: `protein` (torch/transformers/safetensors),
  `structure` (Biopython); base install never requires torch and no model
  weights are committed.
- Docs: `docs/phase-2-readiness.md` audit + `docs/protein-intelligence/`
  guide set (12 files).

## [0.1.0] — Phase 1

### Added

- Project foundation: `src/`-layout package (`enzyme_x`), `uv` packaging,
  Typer CLI entry point `enzyme-x`, environment-based configuration, and
  structured logging.
- Source adapters with retry/backoff/caching HTTP client:
  PAZy (proteins, counts, filters, organisms, substrates, literature,
  FASTA/CSV/JSON exports, assay dataset download), UniProtKB
  (accession enrichment), Europe PMC (search, DOI/PMID import, OA full text).
- PAZy assay dataset importer (schema v4.2) preserving original
  values/units, dataset version, checksum, and validation reports.
- Normalized SQLAlchemy model set (proteins, organisms, substrates,
  publications, experiments, evidence claims, sources, ingestion runs,
  provenance, imported datasets, annotation conflicts) with Alembic
  migrations; SQLite default, PostgreSQL-ready.
- Idempotent ingestion service: strong-identifier upserts, conflict
  recording, checksum-deduplicated provenance.
- Research coordinator: topic → PAZy → UniProt → Europe PMC → matching →
  deterministic evidence extraction → storage, with graceful degradation.
- Evidence extraction: deterministic extractor + optional local-LLM
  interface (disabled by default; machine claims always pending review,
  never experimental ground truth).
- FastAPI application (`/api/v1`) with validated schemas, pagination,
  filters, and evidence-review endpoint.
- CLI commands: `init`, `doctor`, `version`, `sources list|status`,
  `sync pazy|uniprot`, `literature search|import`, `research`,
  `proteins list|show`, `evidence list|review`, `datasets list|export|import-pazy-assays`,
  `database status`, `serve`.
- Dataset CSV/JSON exporters with SHA-256 checksums; offline demo script
  (`scripts/demo_offline.py`).
- Test suite (unit + offline integration, respx-mocked HTTP, real-schema
  fixtures), GitHub Actions CI (ruff, format, mypy, tests, coverage,
  migration check), pre-commit config, and documentation under `docs/`.

### Scientific-integrity notes

- Oligomer-only PAZy associations are preserved and never upgraded to
  polymer-degradation evidence.
- No unit conversion in Phase 1; original reported values/units retained.
- No fabricated proteins, sequences, measurements, or publications.
