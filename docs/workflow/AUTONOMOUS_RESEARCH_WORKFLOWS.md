# Autonomous research workflows (Milestone 10)

A **workflow** is a declared research pipeline: the objective, the scope and its success
criteria, the sixteen phases an iteration runs, the roles it delegates to, the approvals it
needs, the budgets it may spend and the conditions under which it stops. All of that is
data in code (`workflow/catalog.py`, `workflow/semantics.py`), not text in a prompt.

The harness orchestrates task-level work and hands a typed result back to EGIR. **EGIR stays
the state authority.** A workflow session *is* a `research_sessions` row; there is no second
session lifecycle, no second scheduler and no second job database.

```bash
enzyme-x research workflow list                 # the ten reusable workflows
enzyme-x research workflow start "Is the TPA-release dataset fit for modelling?" \
    --workflow dataset_quality_investigation --dataset ds-1 --target tpa_release \
    --approver operator-a
enzyme-x research workflow status <session>    # stage ledger, budget, stop reason
enzyme-x research workflow approve <session> ml_training operator-a
enzyme-x research workflow dossier <session> --out ./dossier.json
enzyme-x research workflow report  <session> --out ./report.json
```

The REST surface is the same lifecycle: `POST /research/sessions` (with a `workflow` field),
`POST /research/sessions/{id}/{run,pause,resume,cancel}`, `POST .../approvals`,
`GET .../{workflow,dossier,report}`, `GET /research/workflows`, and the existing comparison
and iteration endpoints.

## The sixteen phases

Every iteration runs the stages its workflow declares, in this fixed order
(`workflow/semantics.py: STAGE_ORDER`):

| # | Stage | What it does | Where the work comes from |
|---|---|---|---|
| 1 | `scope` | objective, boundaries, success criteria, falsifiable questions, stop criteria | `workflow/stages.py: build_scope` |
| 2 | `evidence_audit` | baseline: what the project already knows and what it cannot support | `ResearchRepository`, `scoring.evidence_indicators` |
| 3 | `gap_identification` | open knowledge gaps, deduplicated | `research/gaps.py` |
| 4 | `discovery` | literature/database search, deduped by query signature | `research/retrieval.py` |
| 5 | `verification` | candidate claims staged, verified against their source | `research/claims.py`, `research/verification.py` |
| 6 | `protein_dossier` | sequence, structures, assays, homologues — predicted parts labelled | MCP `protein_ops.*`, `protein.*` |
| 7 | `dataset_model_audit` | endpoint mapping, coverage, exclusions, leakage, model registry | MCP `ml.dataset_eligibility`, `ml.leakage_audit` |
| 8 | `hypotheses` | hypotheses with an explicit falsification condition | `research/hypotheses.py` |
| 9 | `experiment_design` | design + resource estimates; nothing is executed | `workforce` ML/HPC plans, `hpc.estimate_resources` |
| 10 | `approval` | record the named human approval, or mark it missing | `research_decisions` |
| 11 | `execution` | approved ML training or HPC submission only | `hpc.*`, `workforce` execution |
| 12 | `validation` | re-read metrics/artifacts, verify checksums | `ml.uncertainty`, `hpc.verify_artifact_checksum` |
| 13 | `critique` | independent audit: citations, provenance, denominators, self-approval | `workforce` auditor |
| 14 | `synthesis` | build and seal the dossier | `workflow/dossier.py` |
| 15 | `scorecard` | EGIR indicators before/after, success criteria evaluated | `research/scoring.py` |
| 16 | `iteration_decision` | continue or stop, with a typed reason | `workflow/progress.py: decide` |

A stage writes `{stage}` and `{stage}_result` into EGIR's existing `step_status` store, which
is what makes a session resumable: a resumed iteration replays nothing that already ran. The
workflow state lives under the `workflow` key of the same store.

## The ten workflows

`catalog.py` declares each one with the stages it uses, the inputs it requires, the roles it
delegates to, the approvals it needs and its success criteria.

| Workflow | Requires | Executes compute | Approvals |
|---|---|---|---|
| `petase_literature_landscape` | — | no | run |
| `candidate_enzyme_evidence_audit` | protein | no | run |
| `single_protein_dossier` | protein | no | run |
| `sequence_structure_family_comparison` | protein | no | run |
| `dataset_quality_investigation` | dataset | no | run |
| `representation_ablation` | dataset | yes | run, ml_training |
| `uncertainty_robustness_audit` | dataset | yes | run, ml_training |
| `active_learning_comparison` | dataset | yes | run, ml_training |
| `new_measurement_prioritisation` | — | no | run |
| `reproducibility_replication_audit` | — | no | run |

The catalogue is validated when it is imported: every workflow starts at `scope`, ends at
`iteration_decision`, includes `critique` and `synthesis`, declares at least one falsifiable
question and one success criterion, and — if it can execute compute — declares the approval
that compute requires. A workflow that executes compute without an approval cannot be built.

## Budgets

One iteration gets an allowance for searches, tool calls, tokens, cost, wall time and HPC
jobs (`workflow/budget.py`). `budget_from_settings` builds it from the deployment settings,
then:

* an EGIR session allowance (`budgets.max_searches_per_iteration`) may **lower** it;
* a per-session override may only **narrow** a dimension;
* anything that would raise a cap, add an unknown dimension or go negative raises
  `ProtectedConstraintError` and the session is not created.

Tokens are zero unless an LLM provider is enabled, and cost is zero by default: an
autonomous loop does not get a spending allowance it cannot account for.

## Controlled iteration

Each iteration must answer falsifiable questions and must declare, in advance, what would
falsify them (`Scope.falsifiable_questions`) and what would count as success
(`Scope.success_criteria`).

Progress is classified per kind, never as a single score
(`workflow/progress.py: classify_progress`):

* **research progress** — verified claims, contradictions surfaced, gaps resolved;
* **new data** — reviewed measurements applied, dataset quality improved;
* **model improvement** — metric or uncertainty improvement against the recorded baseline;
* **documentation** — a dossier over records that did not change.

A documentation-only iteration does **not** reset a plateau, and `detect_plateau` counts
consecutive iterations without scientific progress. `duplicate_queries` compares normalised
query signatures so the loop cannot re-run the same broad search, and `next_task` picks the
next question from the previous iteration's unanswered questions — when no fresh query
exists it returns none, so the loop cannot spin.

`decide()` applies a fixed precedence and returns one typed reason:

1. `budget_exhausted`
2. `approval_unavailable` — recorded, nothing submitted, the session **pauses**
3. `evidence_insufficient`
4. `duplicated_searches`
5. `repeated_failures`
6. `progress_plateau`
7. diminishing returns
8. `objective_satisfied`
9. `max_iterations`

No branch of `decide()` can waive a scientific eligibility or evaluation constraint. A
leakage check that fails stays failed; a split that is refused stays refused; a metric that
has no denominator is not published. Raising a cap or relaxing a criterion requires an
operator to change the deployment setting, which is a deployment decision, not a loop
decision.

## Approvals

`ApprovalKind.RUN` and `ApprovalKind.MEMORY` are recorded by the operation that needs them,
never by the workflow service. `grant_approval` therefore refuses them, requires a **named**
human approver, records a `research_decision`, and re-opens the stages from `approval`
onwards in the last iteration. The iteration then replays only the stages that were cleared,
which is why an approved training run executes without re-running the literature search.

No worker approves its own output: the workforce forbids `may_approve=True` on every role,
`approve_training` refuses a self-approval, and the runner checks `produced_by` again.

## The report contract

`Dossier` (`workflow/contracts.py`) is sealed with a SHA-256 over its body and carries:

* objective, scope, dates and software/model versions;
* **findings**, each with a `claim_class` — `experimental`, `database_annotation`,
  `literature_claim`, `computational`, `hypothesis` — evidence ids and citations;
* **observations** (what was measured) kept separate from **predictions** (what was
  computed);
* **quantitative results** with their denominator (`denominator` + `denominator_unit`) and
  either an uncertainty **and its kind**, or a written reason there is none;
* **artifacts** with checksums, and **tool executions** / **run ids**;
* **failed / blocked / unavailable operations**, with the reason and the run;
* **contradictions** and **limitations**, **outstanding questions**, **recommended next
  experiments** and the **approvals** the session required;
* **operational notes** — run bookkeeping (tasks re-opened, resumes, cancellations) quoted
  verbatim and kept out of `limitations`, because "call resume to continue" is not a
  statement about what the evidence supports.

Approvals reach the dossier once per `(kind, target)`, however many sources recorded them.

The dossier is written once per iteration as JSON and Markdown. `export_dossier` refuses to
silently rewrite a different dossier at the same path, and `load_dossier` re-verifies the
checksum on read, so a tampered file cannot be presented as trusted.

When the independent critique blocks publication (`verdict == "blocked"`), synthesis still
produces a dossier but withholds the findings, predictions and metrics: it records the
blocking findings and the failed operations instead. A blocked critique never becomes a
published claim.

## Proving there are no fake metrics

The fixture path is the path in which honesty is testable, and the tests use it:

* `tests/integration/test_research_workflow.py` runs a full offline session with a
  `FakeSearcher` and a canned `DictToolGateway`, and asserts that a metric appears in the
  dossier **only** because a tool returned it — with its denominator, its seeds and its
  uncertainty;
* no-evidence, missing-approval, denied-submission and failing-tool runs assert the typed
  stop reason, the failed operation and the limitation, and assert that nothing was invented;
* `tests/integration/test_workflow_api_cli.py` drives the same workflow through the REST API
  and the CLI;
* `tests/unit/test_workflow_units.py` pins the budget refusals, the stop precedence, the
  plateau rule and the dossier seal.

A stage that cannot reach a tool returns `unavailable` and records it; a stage that is not
needed returns `skipped`; nothing returns a plausible-looking number.

## Related

* `docs/workforce/AGENT_WORKFORCE.md` — the specialists a workflow delegates to.
* `docs/hpc/` — the operation layer and approval gate used by `execution`.
* `docs/mcp/` — the tool layer every delegated call goes through.
* `docs/autonomous-research/`, `docs/research-workflow.md` — the EGIR loop this extends.
