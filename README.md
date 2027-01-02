# Enzyme-X

**Evidence-guided computational research platform for plastic-degrading enzymes.**

Enzyme-X helps researchers discover PET-degrading enzymes, appraise the
experimental evidence behind them, characterise proteins computationally,
fit leakage-safe regression models of degradation endpoints, run governed
autonomous research sessions, explore everything as a typed knowledge
graph, prioritise the next measurements with active learning, and import
new experimental evidence under human review — with provenance preserved
at every step.

Current release: **1.0.0rc1** (release candidate). See `CHANGELOG.md`.

## Scientific status (Sprint 8 historical report — read before citing results)

Canonical status: [`docs/science/ENZYME_X_EVIDENCE_STATUS.md`](docs/science/ENZYME_X_EVIDENCE_STATUS.md).
The Sprint 8 figures below are retained as a historical report; they were not
re-verified by the offline Phase 2 checks in this checkout.
The 2026-12-28 science push (WP1–WP8: what ran, what is blocked, what is next) is indexed in
[`docs/science/WP1_WP8_SUMMARY.md`](docs/science/WP1_WP8_SUMMARY.md).
In brief, from the measured Kaggle real-data run (2026-12-27): the
12,201-record PAZy corpus is imported and governed; 317 proteins carry
ESM-2 embeddings; the `tpa_release` modelling set (190 obs / 41
proteins / 31 publications) shows **no demonstrated generalisation**
under leakage-safe grouped splits (all OOF R² ≤ 0), and the
real-data active-learning advantage for any single strategy is
**not established** (3 seeds, mixed final MAE). GPU throughput and
multi-node execution remain unverified (harness in
`docs/hpc/REAL_GPU_BENCHMARKS.md`). Enzyme-X today is a validated
evidence pipeline whose predictive claims await the representation
experiments in `docs/science/REPRESENTATION_EXPERIMENTS.md`.

The Phase 2 recovery and representation-control reports are indexed in
[`docs/science/`](docs/science/). In particular, the PCA-width sweep is an
**offline synthetic pipeline control**, not a real-corpus embedding benchmark;
its report records the missing real-data prerequisites and leaves the locked
test unevaluated. See
[`PHASE2_WP4_PCA_WIDTH_SWEEP.md`](docs/science/PHASE2_WP4_PCA_WIDTH_SWEEP.md)
and the linked WP1–WP3 reports for their exact scope.

## Quickstart — clone to a live dashboard

The offline path needs **Python ≥ 3.11, `git`, and a Python package manager** — no GPU, API key,
or external data service. Step 1 needs the package index; steps 2–6 run offline against SQLite.
Node ≥ 20 is needed for the dashboard in step 6. Optional extras (`protein`, `structure`,
`prediction`, `sim-*`, …) are listed under [Installation profiles](#installation-profiles-extras)
and are not required for the offline smoke test. Simulation engines are isolated opt-in profiles;
the default installation does not pull in their heavy ML stacks.

### 1. Install

```bash
git clone https://github.com/Hemansh2633/Enzyme-X && cd Enzyme-X
uv sync --extra dev            # or: python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
enzyme-x --version             # 1.0.0rc1
```

`uv sync` installs the package in editable mode, so `enzyme-x` is the CLI from this checkout.

### 2. Create the database (≈10 s)

```bash
enzyme-x init
# INFO  [alembic.runtime.migration] Running upgrade ... -> f2a7c91e4d06
# Database migrations applied (alembic upgrade head).
# Enzyme-X initialized. Run: enzyme-x doctor
```

`init` is idempotent: it creates the data directory and applies migrations, and re-running it is
safe. State lives in `data/` (SQLite by default); nothing leaves the machine.

### 3. Check the install (≈5 s)

```bash
enzyme-x doctor
# ┌────────────────────┬────────┬───────────────────────────────────┐
# │ Python >= 3.11     │ OK     │ 3.11.2                            │
# │ Data directories   │ OK     │ /path/to/Enzyme-X/data            │
# │ Database reachable │ OK     │ sqlite:////path/to/enzyme_x.db    │
# │ Optional LLM       │ OK     │ disabled (optional)               │
# └────────────────────┴────────┴───────────────────────────────────┘
```

The exit status is `0` when every **required** check passes. `enzyme-x doctor --json` is the
machine-readable form, and each failing check prints what to do about it.

### 4. Prove it works, offline (≈20 s)

```bash
enzyme-x smoke --out smoke-report.txt
# [PASS] database · research session · harness run · run report · terminal board · api · policy
#        · tool registry · cli
# 9 passed, 0 failed, 0 skipped

enzyme-x harness demo --no-report
# demo session=<uuid>
# run <uuid> state=completed engine=deterministic
# steps=3
```

`smoke` writes a report you can paste into a review. It states what it could **not** verify on this
host (GPU, provider engines) instead of skipping silently.

### 5. Talk to the orchestrator (`enzyme-x chat`)

A small shell over the same orchestrator the CLI calls: say what you want in plain English and it
plans; executing needs a named human.

```bash
enzyme-x chat
```

```
╭─ Enzyme-X chat v1.0.0rc1 ─────────────────────────────────────────╮
│ orchestrator: workforce (8 roles) + research harness               │
│ types /help for commands · Ctrl-D leaves · nothing executes        │
│ without /run and a named approver                                  │
╰────────────────────────────────────────────────────────────────────╯
❯ [no approver yet] which PETase variants deserve the next assay?
╭─ Plan wf-1a57135d1cab ────────────────────────────────────────────╮
│ Task            Role                    Output schema              │
│ t1-literature   literature_scientist    LiteratureMapPayload       │
│ t2-evidence     evidence_curator        EvidenceReviewPayload      │
│ t9-audit        reproducibility_auditor CritiquePayload            │
│ skipped: protein_scientist: no protein identifier was supplied ... │
│ plan only — nothing has run. /run executes it once a human approves│
╰────────────────────────────────────────────────────────────────────╯
❯ [no approver yet] /run
Approver (your name, recorded on the decision): Ada Lovelace
╭─ Run status ──────────────────────────────────────────────────────╮
│ wf-8def6db0f606  completed                                        │
│ critique: pass_with_findings · nothing blocking                   │
│ a synthesis is a hypothesis graded by its evidence — not a result │
╰────────────────────────────────────────────────────────────────────╯
```

| In the shell | What it does |
|---|---|
| `<plain text>` or `/plan <text>` | turns the objective into delegations; **runs nothing** |
| `/run` | executes the pending plan; asks for an approver if none is set |
| `/status [run]`, `/runs` | state, tasks, critique verdict, synthesis claims, limitations |
| `/approvals`, `/approve <run> <step>`, `/reject …` | the harness queue; decisions still name a human |
| `/context <key> <value>` (`protein`, `dataset`, `workload`, `target`) | supplies the ids that would otherwise make a specialist be skipped |
| `/roles`, `/help`, `/clear`, `/quit` | the roster, the command list, reset, leave |

Tab completes commands; history is kept in `data/chat_history.txt`. It needs a terminal, so scripts
use one-shot mode instead:

```bash
enzyme-x chat --objective "Map the evidence for PETase kinetics"                # plan only
enzyme-x chat --objective "…" --approver "Ada Lovelace"                        # plan + execute
```

No API key is needed: the deterministic engine plans and executes offline, and each specialist whose
input is missing is listed as *skipped*, not silently dropped. `ENZYME_X_LLM_BASE_URL` /
`ENZYME_X_LLM_MODEL` enable an advisory LLM planner; verification stays deterministic.

#### Watching a run in the terminal

```bash
enzyme-x harness tui                  # live board: readiness, runs, approvals, provenance
enzyme-x harness tui --once           # one frame, for a log or a screenshot
enzyme-x harness tui --run <run-id>   # focus one run
enzyme-x harness tui --layout stack   # force one column on a narrow terminal
```

The board refreshes every 3 s (`--interval 1.5` to speed it up), shows a headline strip of run and
step counts, puts runs and the approval queue side by side on wide terminals, and ends every empty
panel with the command that fills it. It is **read-only by design**: decisions are made with
`enzyme-x harness approve|reject`, which require a named human.

### 6. Open the dashboard

Two terminals, both from the repository root:

```bash
# terminal A — the API on 127.0.0.1:8000 (docs at /docs)
enzyme-x serve

# terminal B — the React dashboard on 127.0.0.1:5173
cd frontend && npm ci && npm run dev
```

Then open <http://localhost:5173>. Vite proxies `/api` to the API, so the browser stays
same-origin. The Operations and Research Harness panes poll automatically (2–30 s, default 10 s
and 5 s): the header shows a freshness dot, a **Refresh** button, a **Pause** toggle and the poll
interval. If a refresh fails, the last good numbers stay on screen behind a banner that says how
old they are — the board never silently shows stale data as current.

To serve the built assets from any static host instead of Vite:

```bash
cd frontend && npm ci && npm run build     # -> frontend/dist/ (static, no server code)
```

### 7. If something goes wrong

Every CLI failure is one line plus a `Hint:` line, and the exit code says which kind of failure it
was: `1` the operation failed · `2` the request was invalid · `3` a precondition or upstream is
missing/blocked · `4` the record does not exist · `130` cancelled. `ENZYME_X_DEBUG=1` adds the
traceback; `--json` (where offered) keeps the output machine-readable.

| What you see | What it means | What to do |
|---|---|---|
| `Error: port 8000 on 127.0.0.1 is already in use` (exit 3) | another process owns the port | stop it, or `enzyme-x serve --port 8001` and point the dashboard's Vite proxy at it |
| `Database reachable  FAIL` from `enzyme-x doctor` | the database URL is wrong or unreachable | `enzyme-x init`, then check `ENZYME_X_DATABASE_URL` |
| Dashboard badge **Network**, no data | the API is not running (Vite proxies `/api` to `127.0.0.1:8000`) | `enzyme-x serve` in another terminal, then **Retry** |
| Dashboard badge **Missing** with a hint | the API answered `404`; the hint names the list command | follow the hint — ids are UUIDs, not names |
| `harness` panes say *degraded* | optional extras (MCP, providers) are absent; each row names its fix | install the extra named in **What to do**, or ignore it — the deterministic engine needs none |
| No colour in the TUI | the terminal is not a TTY, or `NO_COLOR` is set | use `--once` when piping into a file |

The dashboard states its own failures the same way: a red box carries the HTTP status, the server's
`hint` and a **Retry**; a rendering bug is caught per pane and never blanks the other eleven.

## Optional simulation and biophysics

OpenMM, BioEmu 1.4, and Vina Python bindings are available through the
`sim-openmm`, `sim-bioemu`, `sim-docking`, and aggregate `sim-all` extras. They
are deliberately not core dependencies, so default installs do not inherit
their heavy ML stacks. GROMACS and other external executables still require
host provisioning. Active-learning
recommendation automatically creates computational test/simulation runs for
every candidate with a finite optimization result (not just the selected
batch); engine execution is automatic by default, with an explicit queue-only
option through the CLI, REST API, or `simulation_auto_execute` setting. Every
simulation result stays `computational_prediction`,
with explicit availability masks and leakage-safe Phase 3 splits. See the
[simulation guide](docs/simulation/README.md), [GPU packaging](docs/hpc/GPU_PACKAGING.md),
and [external GROMACS HPC notes](hpc/gromacs/README.md).

## Scientific objectives

- Build a trustworthy, provenance-rich evidence base for plastic-degrading
  enzymes (starting with PET/PETases).
- Keep experimental measurements, literature claims, computational
  predictions and hypotheses **visibly distinct** — never blended.
- Make regression modelling of degradation endpoints reproducible and
  leakage-safe, with calibrated uncertainty.
- Let agents *propose* and deterministically-verified pipelines *stage*,
  while humans *approve* anything that becomes trusted evidence.

## Evidence classification — read this first

| Kind | Meaning in Enzyme-X |
|---|---|
| Experimental measurement | Values reported by a study, stored verbatim with original units (+ a separately-computed normalised value). |
| Literature claim | A statement extracted from a publication; may be unverified until reviewed. |
| Computational prediction | Output of a registered Phase 3 regression model. Always labelled as such; never used as a training label. |
| Hypothesis / recommendation | Research proposals (Phase 4/6). Leads for investigation, not findings. |

High model uncertainty means *the model does not know* — never "high
activity". Embedding distance is not functional proof. Graph centrality
reflects research attention, not biological importance.

## Implemented capabilities

- **Phase 1 — Research ingestion & evidence DB:** PAZy / UniProt / Europe
  PMC adapters (offline-fixture tested), protein/publication/experiment
  records with unit normalisation, evidence claims with review workflow,
  Alembic migrations, CLI + FastAPI.
- **Phase 2 — Protein intelligence:** physicochemical features, cached
  ESM-2 embeddings (lazy, `allow_pickle=False`), structure retrieval and
  analysis (RCSB/AlphaFold), consolidated intelligence profiles.
  Alternative backends: ProtT5 and structure-aware SaProt embeddings
  (3Di tokens), OpenFold3 structure prediction, and Boltz-2
  protein–ligand/protein–protein interaction hypotheses
  (`docs/protein-intelligence/advanced-models.md`).
- **Phase 3 — Leakage-safe regression:** dataset builder with
  endpoint/unit governance, sequence-clustering/group/publication splits
  with a locked test set, model registry with append-only champion
  promotion, conformal uncertainty (90%), applicability-domain checks.
  Targets: `tpa_release`, `pet_mass_loss`, `mhet_release`.
- **Phase 4 — Autonomous research (EGIR):** deterministic-first agents
  (knowledge gaps → questions → bounded retrieval → staged candidate
  claims → verification → hypotheses → scorecards), optional
  OpenAI-compatible LLM providers (advisory only, budget-capped), human
  review/apply/rollback governance.
- **Phase 5+6 — Knowledge graph, dashboard, active learning, evidence
  integration:** typed graph projection with per-edge provenance and
  bounded queries (NetworkX analytics); React dashboard (Cytoscape graph
  explorer, live statistics); active-learning recommendations over stored
  proteins with transparent acquisition components, persisted runs and
  offline true-label simulations; evidence imports (CSV/TSV/JSON) with
  raw-file preservation, validation, human review, promotion to trusted
  experiments and immutable dataset versions.
- **Phase 7 — Production hardening:** single-source versioning, verified
  wheel/sdist installs, optional API-key authentication with roles,
  SSRF/upload/artifact-checksum protections, rate limiting, structured
  logging + metrics + health splits, integrity checks, backup/restore,
  reproducibility bundles, Docker/Compose profiles, CI security/package
  jobs, SBOM generation, and the full production/development doc sets.

## Architecture

```
CLI (Typer) ─┐
API (FastAPI) ─┼─► Services (ingestion · protein · prediction · research
Dashboard ───┘      · graph · active-learning · evidence · reproducibility)
                        │
                   Repositories ──► SQLAlchemy ──► SQLite (local) / PostgreSQL
                        │
                   Files: data_dir (imports, artifacts, caches — checksummed)
```

Modular monolith; the relational DB is the source of truth and the
knowledge graph is a rebuildable projection of it. Details:
`docs/production/architecture.md`.

## Installation

New here? The [quickstart](#quickstart--clone-to-a-live-dashboard-in-about-5-minutes) above is the
short version of this section.

Requires Python ≥ 3.11.

```bash
# Core (CLI, DB, API, research engine)
pip install enzyme-x
# or from a checkout:
uv sync --extra dev

enzyme-x init        # create data dir + apply migrations
enzyme-x doctor      # configuration/dependency health report
enzyme-x smoke       # prove it works; prints a report you can paste into a review
enzyme-x --help
```

### Native packages (Debian / RPM)

The same payload in both formats: a private interpreter under `/opt/enzyme-x` (your system Python
is untouched), `/usr/bin/enzyme-x`, a systemd unit bound to loopback, and
`/etc/enzyme-x/enzyme-x.env` as a conffile.

```bash
packaging/deb/build-deb.sh          # -> packaging/build/enzyme-x_<ver>-1_<arch>.deb  (tested, Debian 12)
packaging/rpm/build-rpm.sh          # -> packaging/build/enzyme-x-<ver>-1.<dist>.<arch>.rpm
sudo apt-get install -y ./packaging/build/enzyme-x_*.deb
sudo systemctl enable --now enzyme-x    # runs `enzyme-x init` first, then uvicorn
```

Guides: [`docs/install/debian.md`](docs/install/debian.md), [`docs/install/rpm.md`](docs/install/rpm.md)
(the RPM spec is written but has **not** been executed here — the RPM guide says so and lists the
verification checklist), [`packaging/README.md`](packaging/README.md), and
[`docs/install/`](docs/install/README.md) for Docker or a plain checkout.

### Installation profiles (extras)

| Extra | Provides |
|---|---|
| *(core)* | CLI, config, database, ingestion, research, graph, API |
| `research` | declared profile for literature/research deployments (runs on core deps) |
| `dashboard` | declared profile; frontend is Node-built static assets (no Python deps) |
| `protein` | PyTorch + Transformers + safetensors (ESM-2 inference) |
| `structure` | Biopython structural parsing/analysis |
| `prediction` | scikit-learn + matplotlib |
| `sim-openmm` / `sim-bioemu` / `sim-docking` / `sim-all` | optional OpenMM, BioEmu, and Vina simulation engines (installed only when requested) |
| `modeling` | CatBoost + XGBoost regressors |
| `postgres` | psycopg driver for PostgreSQL deployments |
| `harness` | LangGraph execution engine for the research harness |
| `agents` | agent runtime: Deep Agents + LangGraph + durable SQLite checkpoints (optional) |
| `agents-openai` / `agents-anthropic` | native provider adapters for the agent runtime (optional) |
| `deepagents` | Deep Agents exploration engine (heavy: LangChain + provider SDKs) |
| `mcp` | MCP integration layer: first-party servers (tools/resources/prompts), stdio + authenticated Streamable HTTP |
| `all` / `full` | standard protein/modelling features; simulation engines remain separately opt-in through `sim-*` |
| `dev` | pytest, ruff, mypy (development) |

```bash
pip install "enzyme-x[protein,prediction]"   # example composition
```

### CPU setup (default)

Everything except optional ESM-2 embedding runs CPU-only with SQLite.
No GPU, account, or API key is required for the core workflows.

### GPU setup (optional)

Install the `protein` extra with a PyTorch build matching your CUDA
runtime, set `ENZYME_X_PROTEIN_DEVICE=cuda` (and pin
`ENZYME_X_PROTEIN_MODEL_REVISION` for reproducibility). Embeddings cache
under the data dir; CPU fallback is automatic. ESM-2 weights are
downloaded lazily on first use — never bundled.

## First run & demo

```bash
enzyme-x init
uv run python scripts/demo_offline.py   # offline fixture demo (no network)
enzyme-x graph sync                     # build the knowledge-graph projection
```

The demo is explicitly fixture-based; real-data eligibility (e.g. Phase 3
training gates) is reported honestly (`not_eligible`) rather than faked.

## CLI essentials

```bash
enzyme-x sources list
enzyme-x proteins list --limit 5
enzyme-x predict audit                 # dataset eligibility audit
enzyme-x research status               # EGIR sessions/gaps
enzyme-x graph validate                # graph quality report
enzyme-x database integrity              # cross-table integrity checks (see below)
enzyme-x database backup /backups/enzyme.db
enzyme-x prediction bundle <run_id> --out bundle.json
```

(Full command list: `enzyme-x --help`.)

### HPC & experiments (Sprint 4+5)

```bash
enzyme-x hpc hardware                 # discovered CPU/RAM/GPU/schedulers
enzyme-x hpc doctor                   # readiness checks with remediation hints
enzyme-x hpc resources --workload embedding --items 1000
enzyme-x hpc workflow run demo        # resumable local DAG workflow
enzyme-x hpc jobs list
enzyme-x hpc benchmark                # measured local benchmark suite
enzyme-x prediction optimize --model ridge --trials 24
enzyme-x prediction leakage-audit --target tpa_release
enzyme-x prediction benchmark --target tpa_release
enzyme-x experiments list
enzyme-x experiments compare <run_a> <run_b>
enzyme-x experiments replay <run_id>
```

### Autonomous research & active learning (Sprint 6)

```bash
enzyme-x active-learning benchmark --target tpa_release   # retrospective, hidden-label isolated
enzyme-x active-learning explain <run_id> [protein_id]
enzyme-x research loop create "<objective>" --max-tasks 20
enzyme-x research loop run|pause|resume|status <session_id>
enzyme-x research loop compare <iter_a> <iter_b>
enzyme-x research loop report <session_id> --output-dir reports/
enzyme-x research gaps
```

### Agent runtime (supervisor / worker / critic)

`enzyme_x.agent_harness` adds an optional, bounded agent runtime on top of EGIR
sessions. It is inert unless `ENZYME_X_AGENT_HARNESS_ENABLED=true`, imports no
agent SDK on a core install, and exposes a small interface:

```python
from enzyme_x.agent_harness import create_harness, TaskRequest

harness = create_harness()                      # config + deps from settings
result = harness.run_research_task(TaskRequest(session_id="<egir-session>",
                                               objective="Audit TPA release evidence"))
status = harness.get_task_status(result.thread_id)
resumed = harness.resume_task(result.thread_id)  # after a pause or a crash
harness.cancel_task(result.thread_id)
for event in harness.stream_events(result.thread_id):
    ...
```

Model roles (`supervisor`, `worker`, optional `critic`) map to provider/model
*aliases* from configuration — no model id is hardcoded in Python. Routing is
capability-aware (tools, structured output, context window, availability,
operator policy, remaining budget) and records its rationale; unknown
capabilities never satisfy a requirement. Budgets cover workers, wall clock per
task and per session, tool calls, model calls, tokens, cost and delegation
depth, with retries, cancellation and deadlines. Execution state is checkpointed
(LangGraph saver + a checksummed ledger) with thread ids that encode the EGIR
session/iteration/task; scientific records remain EGIR-only.

```bash
pip install "enzyme-x[agents]"            # Deep Agents + LangGraph
pip install "enzyme-x[agents-openai]"     # + native OpenAI adapter
```

See `docs/agent-harness/01-runtime-architecture.md` and
`docs/agent-harness/02-model-routing.md`.

### Execution harness (EGIR-governed agents)

The harness executes evidence-engineering work for a research session under
EGIR policy. It is orchestration only: every step calls an existing Enzyme-X
service through a typed tool, and governance approvals still come from EGIR.

```bash
pip install "enzyme-x[harness]"        # LangGraph engine (optional)
pip install "enzyme-x[deepagents]"     # Deep Agents exploration (optional, heavy)
pip install "enzyme-x[mcp]"            # MCP server surface (optional)

enzyme-x harness tui                   # live terminal board: runs, approvals, provenance
enzyme-x harness doctor                # readiness with a remediation per check
enzyme-x harness demo                  # offline: EGIR session → 3 tools → report
enzyme-x harness capabilities          # engines/extras actually available
enzyme-x harness models                # provider routes, env-var NAMES only
enzyme-x harness run <session-id>      # deterministic, checkpointed, bounded
enzyme-x harness status <run-id>       # steps, budgets, provenance, pending approval
enzyme-x harness approvals             # what a human owes the system
enzyme-x harness approve <run> <step> --actor alice --rationale "..."
enzyme-x harness report <run> --out report.md
```

Three engines share one tool registry and one step machine: `deterministic`
(core, no model), `langgraph` (durable graph checkpoints) and `deep_agent`
(requires an explicitly configured model; filesystem/shell/subagents are
disabled, tool calls are policy-gated, nothing can self-approve). See
`docs/harness/` for the full reference and the honest capability table.

### Literature intelligence (providers, evidence contract, staging)

Published literature is searchable across official bibliographic APIs and turned
into **cited candidate evidence**, never into trusted measurements.

```bash
enzyme-x literature federated "title:\"PET hydrolase\" year:2020" --limit 10
enzyme-x literature work 10.1038/s41586-020-2149-4         # merged record + conflicts
enzyme-x literature versions 10.1038/s41586-020-2149-4     # preprint/correction/retraction
enzyme-x literature fulltext PMC7116548 --max-chars 4000   # open access only
enzyme-x literature claims 10.1038/s41586-020-2149-4 --session <EGIR session>
enzyme-x literature dossier "PET depolymerisation" --json
```

Europe PMC, Crossref, OpenAlex and NCBI/PubMed are canonical; Unpaywall and
Semantic Scholar are optional and need credentials plus an explicit opt-in.
Deduplication keeps every source identifier and a per-field provenance map,
conflicts and retractions are reported rather than smoothed over, ranking explains
every component, and claim extraction is deterministic with the project's unit
governance. Extracted claims are staged as `candidate_claims` with an evidence
contract (version, xpath, quote, checksums, reported vs normalised values,
extraction provenance, reviewer status); EGIR verification and approval decide
what becomes trusted. See `docs/literature/`.

### MCP integration layer (tools, resources, prompts)

Enzyme-X exposes its canonical services over the Model Context Protocol. Server
modules are metadata only: each exposure names the service function it calls,
and the native wrapper and the MCP handler run the same executor, so there is
no second implementation of any science.

```bash
pip install "enzyme-x[mcp]"

enzyme-x mcp list                     # seven first-party servers
enzyme-x mcp doctor                   # SDK, bindings, auth, audit, external servers
enzyme-x mcp call protein.list --args '{"limit": 5}'
python -m enzyme_x.mcp protein        # local stdio server (read-only by default)
```

Seven servers (`literature`, `web`, `protein`, `models`, `ml`, `hpc`,
`evidence`) expose 20 tools, seven resource templates and six prompt templates.
Writes, compute and caller-supplied URL egress are off by default; enabling them
needs operator configuration **and** an explicit per-tool grant. The literature
live tools use a declared `pinned_upstream` egress profile: fixed official hosts,
no caller-supplied URL, still authenticated and granted. Remote transport is
Streamable HTTP behind bearer-token authentication and refuses to start without
it. External MCP servers are disabled by default, allowlisted, per-tool granted,
and everything they return is wrapped as untrusted data. See `docs/mcp/`.

## API

```bash
uvicorn enzyme_x.api.main:app --port 8000   # docs at /docs
curl localhost:8000/health/ready
curl localhost:8000/api/v1/graph/overview
```

Local single-user mode needs no credentials. For shared deployments set
`ENZYME_X_API_KEYS_JSON='{"key":"reviewer"}'` — roles:
readonly < researcher < reviewer < admin (see
`docs/production/security-audit.md`).

## Dashboard

```bash
cd frontend && npm ci && npm run dev   # http://localhost:5173
```

Views: **Operations** · **Research Harness** · Overview · Protein Explorer ·
Knowledge Graph (Cytoscape) · Publications · Experimental Evidence ·
Predictions · Research Sessions · Active Learning · Evidence Imports ·
Models & HPC. `←`/`→` move between panes; the theme toggle persists in
`localStorage`. Or use the Docker profile (`docs/production/docker.md`).

The Operations and Research Harness panes are live: they poll the API
(2–30 s, pause/resume, manual refresh), keep the last good payload behind a
stale-data banner when a refresh fails, and show the server's remediation
`hint` on a failed request. Each pane is wrapped in an error boundary, so one
broken view does not take the others down. The dashboard itself is unverified
in a browser here — it is type-checked and built (`make frontend`), not
clicked through.

## Data sources & attribution

PAZy, UniProt (CC BY 4.0), Europe PMC, RCSB PDB, AlphaFold DB — fetched at
runtime into *your* database with per-record provenance. Third-party terms
per component: `docs/production/attribution.md`. Model weights and
datasets are never bundled in Enzyme-X artifacts.

## Reproducibility

Dataset/model versions are immutable and checksummed; training runs record
config, seed, splits and metrics. Export/verify a run with
`enzyme-x prediction bundle` / `replay-check`
(`docs/production/reproducibility.md`). Performance numbers:
`docs/production/performance-baseline.md` (reproduce with
`scripts/perf_baseline.py`).

## Testing

```bash
uv run pytest -q        # offline suite (unit + integration), no network/GPU/LLM
```

CI also runs Ruff lint/format, mypy, migrations, security, packaging, and the
frontend build. The quality matrix covers **Python 3.11 and 3.12**; passing
tests are offline compatibility evidence, not scientific validation. Python
3.13 is not claimed yet because the current locked dependency set does not
provide a validated 3.13 installation.
See [`docs/development/testing.md`](docs/development/testing.md) and the
[documentation index](docs/README.md).

## Deployment

Local, Docker/Compose (SQLite or PostgreSQL), shared-server and GPU
profiles: `docs/production/deployment.md` + `docker.md`.

## Current limitations

- No bundled authentication UI — API-key auth is for trusted networks
  behind TLS (see security audit residual risks).
- Docker images are validated as manifests/YAML in CI-less sandbox
  conditions; first Docker-host use should verify health checks.
- Real-data Phase 3 eligibility depends on corpus size (gates: ≥30
  observations, ≥10 proteins, ≥3 publications, ≥3 clusters per target).
- Live source behaviour can drift from transcribed fixtures; adapters
  parse defensively and degrade gracefully.

## Roadmap

Post-1.0: Neo4j graph backend (optional), embedding-projection views once
embedding coverage is dense enough to be honest, multi-replica metrics,
and corpus-scale SQL aggregations for dashboard statistics.

## Documentation map

- Production: `docs/production/` (architecture, security audit,
  deployment, Docker, configuration, backup/restore, observability,
  reproducibility, performance, troubleshooting, attribution).
- Development: `docs/development/` (setup, testing, conventions, release
  process, dependency policy, governance).
- HPC research program (Sprint 1 data foundation + Phases 0–10):
  `docs/hpc/` (audit, architecture, SPRINT_1_REPORT, guides, scaling),
- Simulation and biophysics: [`docs/simulation/README.md`](docs/simulation/README.md),
  with optional GPU packaging in [`docs/hpc/GPU_PACKAGING.md`](docs/hpc/GPU_PACKAGING.md).
- Phase 2 recovery and representation controls:
  [`docs/science/PHASE2_WP1_PUBLICATION_YEAR_RECOVERY.md`](docs/science/PHASE2_WP1_PUBLICATION_YEAR_RECOVERY.md),
  [`PHASE2_WP2_DATASETS_AND_BUNDLES.md`](docs/science/PHASE2_WP2_DATASETS_AND_BUNDLES.md),
  [`PHASE2_WP3_EMBEDDING_PINS.md`](docs/science/PHASE2_WP3_EMBEDDING_PINS.md), and
  [`PHASE2_WP4_PCA_WIDTH_SWEEP.md`](docs/science/PHASE2_WP4_PCA_WIDTH_SWEEP.md).
- Sprint 6 autonomous research + advanced active learning:
  `docs/autonomous-research/`, `docs/active-learning/`,
  `docs/hpc/SPRINT_6_FINAL_REPORT.md`.
- Sprint 4 HPC engine + Sprint 5 scientific ML:
  `docs/hpc/HPC_ENGINE_ARCHITECTURE.md`, `docs/hpc/SPRINT_4_5_FINAL_REPORT.md`,
  `docs/ml/` (catalogue, fusion, optimisation, validation, uncertainty,
  applicability domain, experiment tracking),
  `docs/models/` (registry, licensing), `docs/science/` (PAZy schema
  compatibility, data quality, real-data baseline, limitations).
- Feature docs: `docs/protein-intelligence/`, `docs/prediction/`,
  `docs/autonomous-research/`, `docs/knowledge-graph/`,
  `docs/dashboard/` (including `09-operations.md`, the operations board),
  `docs/active-learning/`,
  `docs/evidence-integration/`.
- Execution harness (Milestone H1): `docs/harness/` (design note,
  architecture, tools & policy, engines, checkpoints/resume, MCP, operations).
- Installing: `docs/install/` (Debian, RPM, checkout, Docker), `packaging/README.md`.
- Documentation map: `docs/README.md`.
- Harness production integration (Milestone 13): `docs/harness/07-production-surface.md`
  (CLI/API/dashboard map, provenance labels), `08-deployment-profiles.md`,
  `09-operations-runbook.md`, `10-tool-and-mcp-catalogue.md`,
  `11-unsupported-and-unverified.md`, and the worked example
  `docs/examples/petase-harness-workflow.md`.
- Agent runtime (Milestone 1): `docs/agent-harness/` (runtime architecture,
  model roles & capability-aware routing).
- MCP integration layer (Milestone 2): `docs/mcp/` (design note, architecture,
  tools & permissions, resources & prompts, transports & auth, external
  servers, operations).
- Literature intelligence (Milestone 4): `docs/literature/` (providers, evidence
  contract, staging rules, limits) and `docs/mcp/07-literature-intelligence.md`
  (live tools, egress profiles, staged writes).
- Specialist workforce (Milestone 9): `docs/workforce/AGENT_WORKFORCE.md` (roles,
  delegation, memory, approvals).
- Autonomous research workflows (Milestone 10): `docs/workflow/AUTONOMOUS_RESEARCH_WORKFLOWS.md`
  (the sixteen phases, the ten workflows, budgets, stop semantics, approvals, the
  dossier contract).
- Policy and security layer (Milestone 11): `docs/policy/POLICY_AND_SECURITY.md`
  (the rule table, the boundaries that consult it, prompt-injection handling, SSRF
  and workspace confinement, registered runners, the append-only decision log, and
  the operating commands `enzyme-x policy …`).
- Evaluation programme (Milestone 12): `docs/evaluation/EVALUATION_PROGRAMME.md`
  (the fifteen capability categories, the versioned reviewed suite and its digest, how
  claims/spans/refusals/budgets are graded, metrics with Wilson intervals and paired
  bootstrap, regression gates and recorded overrides, ablations that refuse to rank,
  blinded human review with Cohen's kappa, and the `enzyme-x eval …` / `benchmark`
  commands).

## Contributing

See `CONTRIBUTING.md` and `docs/development/contribution-guide.md`.

## Licence

MIT — see `LICENSE`. Third-party components retain their own licences
(`docs/production/attribution.md`).
