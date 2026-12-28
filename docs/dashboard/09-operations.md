# Dashboard — Operations board

The **Operations** tab is the first thing the dashboard opens. It answers one
question for a human: *where is this project, what is proven, and what needs
attention?* It is a read model over three sources that already exist — the
evaluation run store, the policy decision log and the relational database —
plus the settings that bound a run.

Nothing on the page is hand-maintained. If a value is missing the page says so
and names the command that would produce it; it never prints a zero where a
measurement does not exist.

- API: `GET /api/v1/operations/summary` (one request for the whole page) and
  `GET /api/v1/operations/evaluation` (the evaluation section alone, cheap
  enough to refresh after a run finishes).
- Code: `src/enzyme_x/services/operations_board.py` (aggregation),
  `src/enzyme_x/api/operations_routes.py` (HTTP), `frontend/src/Operations.tsx`
  (view).

## Sections

### Product strip

Package version, environment, git commit, whether the policy layer is enforcing
or advisory, the per-run cost/compute budgets, the run store path and where the
suite was loaded from (`package:` or an operator's file). These are the facts a
bug report needs.

### Readiness

Four cards, each decided from evidence on the same page rather than typed into a
checklist:

| Area | Decided by | "Blocked"/"missing" means |
|---|---|---|
| Database | row counts; `experiments_total` above zero | not initialised → `enzyme-x init` |
| Evaluation | latest stored run: violations, completion | no run → `enzyme-x benchmark` |
| Reference review | signed `ReviewProvenance` records in the suite | comparative labels withheld |
| Policy | decision-log chain verification | log unreadable or chain broken |

Status vocabulary: `ready`, `partial`, `missing`, `attention`, `blocked`.
A pipeline that has never run is `missing`, not `failed` — the two need
different actions.

### Evaluation programme

- **Suite card**: name, version, digest (first 16 hex), task count, signed
  references and coverage, rubric version, store path, difficulty mix, and the
  full task list behind a disclosure. When the suite cannot support a
  comparative claim, the card says *why* in the gate's own words and notes that
  the scores below remain a valid self-comparison over time.
- **KPI row**: tasks completed (`x/y`), claim recall with its 95% Wilson
  interval, policy violations, cost, compute and the run identity.
- **Regression gate**: the two most recent stored runs compared with the
  packaged thresholds — the same function CI uses, so the page cannot be more
  permissive than the gate. Per-metric previous/latest/Δ/verdict, the gate's
  disclosure lines, and any recorded override (an override is disclosed, never
  turned into a pass).
- **Trend**: metric selector and history window over stored runs, drawn oldest
  first. A single point is not a line: with fewer than two runs the chart says
  so. Runs on a different suite digest are a different suite and are not plotted
  as a trend.
- **Task detail**: failures first (the exact check that did not hold, with the
  missed/spurious items), then every task of the run behind a disclosure with
  its per-task rates and cost, then the difficulty breakdown.
- **Limitations and review queue**: what the run itself says it cannot claim,
  and the blinded review packets waiting for a human.

### Policy and security posture

Decision counts by outcome (one decision per tool call), the reasons behind
them, the append-only hash chain's verification result, and the most recent
decisions with timestamps and actions. An unreadable log is a stated error, not
an empty table.

### Database snapshot

Counts of proteins, sequences, features, experiments, reviewed experiments,
publications, endpoints, substrates and organisms. A database that has no tables
yet is reported with the driver's first line only — driver SQL belongs in a log,
not on a card — and the command that initialises it.

## Why it is built this way

- **One request.** The page is a single call so the numbers are mutually
  consistent: the readiness checklist, the gate and the cards all read the same
  run records in the same request.
- **Aggregation outside the route.** `operations_board.py` is plain functions
  over a store, a session and settings, so the states (`not_run`, `inconclusive`,
  `skipped`, corrupt runs, an unreadable audit log) are unit-tested without HTTP.
- **No invented scores.** Where the evaluation programme withholds a ranking,
  the dashboard withholds it too and explains the blocker instead.
- **Bounded work.** The history window is a query parameter (1–50, default 12)
  and a corrupt run is named in `unreadable_runs` rather than crashing the page.

## Running it

```bash
enzyme-x init                  # once, creates the database
enzyme-x benchmark             # creates the first stored run
uvicorn enzyme_x.api.main:app  # backend on :8000
cd frontend && npm run dev     # dashboard on :5173, proxies /api to :8000
```

The Operations tab is the default tab; the other ten tabs are unchanged and the
Overview tab still leads with database counts.
