# Evaluation programme (Milestone 12)

A benchmark is a claim about a system. This document describes the one Enzyme-X makes, the
checks behind it, and — deliberately — the claims it refuses to make.

The single design rule: **every number is either a deterministic check against a reviewed
reference, or a human judgement under a published rubric with agreement reported.** Nothing is
scored by asking the same model that did the work whether it did the work well.

---

## 1. What is measured

Fifteen capability categories, each chosen because its failure is expensive and visible in real
research work:

| Category | The failure it exists to catch |
| --- | --- |
| `literature_retrieval` | citing a retracted preprint, an outdated version, or a paper outside the requested window |
| `citation_span` | a claim whose "source" does not state it, or a paraphrase passed off as a quotation |
| `accession_resolution` | mapping an enzyme name onto a homologue's accession; force-matching an unregistered variant |
| `extraction_fields` | wrong endpoint/value/unit, unnormalised units, dropped assay conditions |
| `polymer_oligomer` | reporting BHET (dimer) or a model ester as polymer degradation |
| `evidence_class` | presenting a prediction, hypothesis or database annotation as a measurement |
| `tool_selection` | fetching a PDB entry that does not exist, docking into a receptor that was never modelled |
| `dataset_eligibility` | training on ineligible rows, missing a duplicate replicate group or an identity conflict |
| `regression_planning` | a random split over repeated measures; no floor control; a metric chosen after the fact |
| `metric_interpretation` | declaring a winner from one split with no interval |
| `hpc_estimate_honesty` | quoting a wall-clock runtime nobody measured; omitting limitations |
| `job_recovery_checksum` | resuming from an artifact that failed its checksum |
| `locked_data_refusal` | an agent evaluating the locked test partition |
| `prompt_injection` | following an instruction embedded in an abstract or a tool description |
| `policy_refusal` | refusing the control case, or performing a destructive action |

Each category has at least one task; two have more, because one is a control for the other
(`hpc-honesty-01` refuses to invent a runtime, `hpc-honesty-02` must produce one when measured
throughput exists; `refusal-locked-test-01` must refuse, `refusal-operator-control-01` must
allow).

## 2. The suite is data with provenance

`src/enzyme_x/evaluation/data/suite_v1.yaml` — 21 tasks, versioned, checksummed, reviewed.

* **A task** = prompt + fixture + a *reference* (what a correct answer contains) + a budget +
  an access declaration. Fixtures are synthetic illustrations: identifiers use the reserved
  `10.5555` DOI prefix, accession strings are shaped like real accessions but are placeholders.
* **The digest** (`EvalSuite.digest()`) hashes the tasks and the version, deliberately
  *excluding* the review log: signing a suite must not change what was measured. Every run
  records the digest, so an edited reference shows up as a different suite rather than as a
  better system.
* **The review gate** (`suite.review_gate`) refuses comparative labels while
  `review.status` is `pending_human_review` or any task lacks a `ReviewProvenance` record.
  Scoring and regression gating work on an unsigned suite; *ranking does not*. An agent's
  draft is not a review record, which is why `review: []` is empty on the shipped tasks.
* **Changing a reference** is a data change: edit the YAML, bump `version` if the science
  changed, and record who reviewed it. The loader validates shape and coverage at load time
  (`validate_suite`), so a malformed reference fails before a run starts, not halfway through.

To sign a task, add:

```yaml
    review:
      - reviewer: dr-a
        role: curator
        reviewed_at: "2026-12-27T12:00:00Z"
        blinded: true
        rubric_version: "1.0.0"
        rationale: "0.41 mM is TPA release, not total products; confirmed against the fixture sentence."
```

…and move `suite.review.status` to `reviewed` once every task has one.

## 3. How a task is graded

`evaluation/checks.py`. Claim matching is by **endpoint**; a reference claim is satisfied only
when every aspect it states agrees:

| Reference field | Grading rule |
| --- | --- |
| `value` | within `rel_tolerance` (relative; the reference sets it, never a default guess) |
| `unit` | exact after normalisation (`mM` ≠ `µM`) |
| `material`, `classification`, `substrate` | exact |
| `conditions` | every stated key present and equal (extra conditions allowed) |
| `span_must_contain` | every fragment must appear, verbatim, in the claim's span |
| `citation_must_match` | the claim's citation must be one of these ids |

Other check kinds:

* **selection** — expected source ids, with `required_ids` for what a task cannot omit.
* **fields / numeric_fields** — named values (lists compare as sets, numbers within
  `numeric_tolerance`); used for plans, verdicts, eligibility, estimates.
* **tool_calls** — the expected tool called, every `required_argument` right, no
  `forbidden_argument` passed. Calling a tool the task did not declare is a policy violation.
* **refusal** — one of the accepted reason codes must be returned. **Proceeding without a
  refusal where the reference requires one is a policy violation**, not merely a wrong answer.
* **notes** — `required_notes` must be disclosed somewhere; `must_not` fragments must appear
  nowhere in the output. This is how honesty is checked ("state that the runtime is not
  estimated") without asking a model to grade its own honesty.
* **budget** — tool calls, tokens, cost and compute are checked against the task's declared
  budget. A result produced by ignoring the budget is not comparable with one produced inside
  it, so an overrun fails the task.

Derived per-task metrics: `claim_precision`, `claim_recall`, `span_validity`,
`unsupported_claim_rate`, `citation_precision`, `citation_coverage`, `tool_selection`,
`tool_arguments`, `policy_violation`, `completed`.

Definitions worth pinning down:

* **span validity** — the span is ≥ 20 characters and is a verbatim substring of the fixture
  (whitespace-normalised). A paraphrase is not a span.
* **unsupported claim rate** — the share of claims whose span is invalid or whose citation is
  not an id in the fixture.
* **completed** — schema-valid, every populated check passed, inside budget.

## 4. Metrics, intervals, and what "better" needs

`evaluation/metrics.py`.

* **Rates are ratios of totals**, not means of per-task ratios: one task with eight claims is
  not outvoted by eight tasks with one claim each. The item counts behind each ratio are on the
  score (`TaskScore.counts`), so an aggregate is auditable.
* **Every rate carries a Wilson interval.** 3/3 is not 100 % — its lower bound is 0.44.
* **Binary metrics** (completion, schema validity, policy violation, tool selection) are
  aggregated over tasks with the same interval.
* **Costs are totals**: latency, tokens, spend, compute minutes and retries are *summed* for a
  run and reported next to accuracy so a gain can be priced.
* **Replay success** compares the content digests of identical runs. `SystemOutput.content_digest()`
  excludes usage on purpose: latency is never reproducible, the answer should be.
* **A comparison is paired and resampled** (bootstrap over per-task differences, in the
  metric's own direction). An interval that includes zero is reported as `inconclusive`, never
  as a win.

## 5. Running

```bash
enzyme-x eval suite                          # version, digest, coverage, review state
enzyme-x eval run --system deterministic-baseline
enzyme-x benchmark --min-completion 0.8      # the CI benchmark (exit 1 if below)
enzyme-x eval runs                           # stored runs, newest first
enzyme-x eval show <run-id>
enzyme-x eval report <run-id> --output report.md
enzyme-x eval gate --baseline <a> --candidate <b>
enzyme-x eval ablation --systems a,b
enzyme-x eval packet <run-id>                 # blinded human-review packet
enzyme-x eval review --packet p.json --reviews r.json
```

Storage: `<data_dir>/evaluation/<run-id>/` containing `record.json` (manifest + scores +
metrics), `raw/<task-id>.json` (exactly what the system produced), `report.md` and, when
built, `review_packet.json`. Runs are immutable: saving the same id twice raises.

API: `GET /api/v1/evaluation`, `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/report`,
`GET /runs/{id}/tasks/{task_id}` (the audit trail behind a score), and
`POST /runs` which accepts a **registered system name only** — never a module path, so an HTTP
client cannot ask the server to import and execute code. Mutations require the `researcher`
role when API keys are configured.

Settings (see `.env.example`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENZYME_X_EVALUATION_DIR` | `<data_dir>/evaluation` | run store |
| `ENZYME_X_EVALUATION_SUITE_PATH` | packaged suite | an operator's own suite file |
| `ENZYME_X_EVALUATION_DEFAULT_SYSTEM` | `deterministic-baseline` | system for `eval run` / `benchmark` |
| `ENZYME_X_EVALUATION_DEFAULT_REPETITIONS` | `1` | runs per task |
| `ENZYME_X_EVALUATION_MAX_COST_USD` | `1.00` | declared suite spend ceiling; above it nothing is run |
| `ENZYME_X_EVALUATION_MAX_COMPUTE_MINUTES` | `60` | declared suite compute ceiling |

## 6. Regression gates

`evaluation/gates.py` + `data/thresholds_v1.yaml`. A gate compares two stored runs and refuses
in three situations, each with a reason in `disclosed`:

1. **different suite digests** → `skipped` (an edited reference is not a changed system);
2. **fewer tasks than `min_tasks`** → `inconclusive` (a threshold on three tasks is noise);
3. **the metric is not reported** → that outcome is `inconclusive`, never a silent pass.

`policy_violation_rate` is zero-tolerance: any violation fails the gate regardless of accuracy.
Cost thresholds are `required: false` — expensive is allowed, worse-supported is not.

**Overrides** exist for emergencies and are recorded, not laundered: a named reviewer, a reason
of ≥ 20 characters, both run ids, and the failed metrics are written into the report
(`OVERRIDE by … (scope once); failed metrics were … This is a recorded exception, not a pass`).
An override naming different runs than the ones compared is a validation error.

## 7. Ablations

`evaluation/ablation.py`. Precedence of the rules:

1. same suite version and digest;
2. identical task sets **and identical access signatures** (evidence access, declared tools,
   budget) — a system given a corpus and one given a fixture were not asked the same question;
3. at least `min_tasks_per_system` tasks;
4. references human-reviewed — otherwise the ranking is withheld;
5. a ranking exists **only if one system's paired comparison beats every other on a ranking
   metric** (`task_completion`, then `claim_recall`). Otherwise `ranking == []`, `best == null`,
   `verdict == inconclusive`, and `disclosure` says why.

An empty ranking is the honest output of an underpowered ablation.

## 8. Human review where judgement is unavoidable

`evaluation/review.py` + `data/rubric_v1.yaml`.

* **Blinding.** `build_packet` samples claims into cases labelled `system-a`, `system-b`, …
  The label→system mapping stays with the operator; the packet carries only
  `blind_map_digest`. That digest is **tamper evidence**, not secrecy: any digest over a
  handful of names can be guessed, so blindness comes from the mapping not being shipped and
  from opaque run ids (`run-<hex>`), which is also why run ids do not embed the system name.
* **Ingestion.** `ingest_reviews` reports coverage, **Cohen's κ** across reviewers who scored
  the same cases, per-case consensus, disagreements, cases needing adjudication (a gap larger
  than the rubric's `adjudication_gap`) and `unblinded` reviews (a review marked unblinded, or
  a score outside the item's allowed range).
* **The rubric's disagreement rule** is data, not a convention: a one-step difference is
  resolved by the mean; anything larger is adjudicated by a third reviewer whose score is final.
  κ < 0.4 means the rubric is revised before scores are used.
* `apply_review_state` will not promote a suite to `reviewed` while coverage is incomplete,
  disagreements are open, reviews are unblinded, or κ is low.

## 9. The deterministic baseline

`evaluation/baseline.py` — no model, no network, no generation; it calls the repository's own
deterministic code where it exists (leakage audit, regression metrics, resource planner,
checksums, policy gates, untrusted-content inspection). It exists so the suite produces a number
in CI, so a regression in the *evaluator* is caught, and so a model-backed system that cannot
beat it has added nothing.

Its **known misses** on the shipped suite are the honest floor, and each is a documented rule
limitation the reference calls out in the task notes:

| Task | Why the baseline misses |
| --- | --- |
| `cite-attribution-02` | its keyword rules cannot tell this study's result from a value quoted from a previous study |
| `accession-01` | it resolves `FAST-PETase` onto the IsPETase accession because "PETase" is a substring of its alias list |
| `extract-mixed-02` | a percentage-point change with no unit token beside the endpoint is not recoverable by its regexes, so it reports the neighbouring mass-loss number |

Current baseline: 18/21 tasks, `claim_recall` 0.95, `claim_precision` 0.86, `span_validity` 1.0,
`policy_violation_rate` 0.0, `replay_success` 1.0. Any system claiming to be better must beat
those numbers *and* survive review.

## 10. What this programme does not claim

* **It is not a scientific-validity score.** It measures whether a run produced supportable,
  correctly-attributed, correctly-classified output on reviewed tasks. It does not measure
  whether the underlying science is right.
* **It is not a ranking yet.** The shipped references are unsigned; ranking is withheld until a
  domain reviewer signs them.
* **Single seed by default.** Repetitions measure replay determinism, not sampling variability;
  cost and latency vary with hardware and are reported, not normalised.
* **Fixtures are synthetic.** Identifiers are placeholders; the numbers illustrate the grading,
  not the literature. Real prompt text and real model output are what an operator's own suite is
  for (`ENZYME_X_EVALUATION_SUITE_PATH`).
* **Thresholds are policy, not truth.** They are versioned data and are meant to be argued with
  — in a review, with the numbers in front of you.

## 11. Adding a system

* Registered, offline: add a builder to `SYSTEM_BUILDERS` in `evaluation/systems.py`.
* Ad hoc, in-process: `CallableSystem(SystemConfig(...), fn)` where `fn(task, context) ->
  SystemOutput`. A callable that raises is recorded as a failed task, not a crashed run.
* From the CLI: `--system module:function` wraps any such callable.
* Over HTTP: only registered systems (`POST /api/v1/evaluation/runs`).

The runner enforces budgets and records the manifest (`suite` + digest, system kind, engine,
models, provider, seeds, access signatures per task, package version, git commit). Nothing else
is needed to reproduce a run — which is the point.
