# Agent-controlled scientific ML (Milestone 7)

Milestone 7 exposes the Phase 3 prediction stack as **agent operations**: an external
researcher agent can audit a dataset, argue about a split, propose a bounded set of
experiments, run them through the approved service, and export a report — without
raw database writes, without touching a target definition, and without ever seeing the
locked test used for selection.

No science is re-implemented. `enzyme_x.ml_operations` wraps `PredictionService`
(datasets, training, leakage audit, uncertainty, domain, comparison, replay, registry),
`enzyme_x.active_learning` (`recommend`, `run_and_persist_benchmark`, `HiddenLabelStore`)
and `enzyme_x.reproducibility.bundle`.

## 1. What the layer adds

| concern | rule enforced in code |
| --- | --- |
| eligibility | `ml_operations.runs` and `semantics` refuse any request that carries a threshold or a target-definition field (`guard_no_eligibility_override`) |
| labels | `guard_experimental_labels` refuses rows whose label came from a model, an imputation or a prediction |
| locked test | evaluation needs a **frozen, checksummed protocol** *and* `ml_locked_test_enabled`; both are required at execution time (`verify_locked_test_protocol`) |
| selection | `SelectionBasis` requires ≥ `ml_min_seeds_for_selection` seeds, ≥ 2 metrics and a named baseline before a comparison may name a winner |
| budget | `MlBudget` caps runs, models, configurations, seeds, folds, runtime and artefacts; a breach is a refusal with the numbers |
| approval | a request above `ml_require_approval_above_runs` needs an `Approval(reviewer, reference, rationale)` |
| provenance | every outcome states `real_experimental` · `synthetic_fixture` · `retrospective_simulation` · `mixed` · `unknown` with a note |
| planning | proposals carry information gain, cost, feasibility, residual uncertainty and are Pareto-filtered — never a single score |

## 2. Operations

The thirteen required operations, plus the planner and the loop checker, all returning
the shared `OperationOutcome` envelope used by the protein layer (status, claim class,
artefacts, checksums, parameters, software, warnings, limitations, source ids,
provenance).

| operation | facade method | what it answers |
| --- | --- | --- |
| `dataset.eligibility_audit` | `dataset_eligibility_audit` | what maps to the target, what is excluded and why, which thresholds are frozen |
| `dataset.version` | `dataset_version` | one version: checksum, exclusions, clusters, source checksums, provenance |
| `matrix.build` | `build_matrix` | matrix shape, block→column map, missingness, target summary |
| `matrix.ablations` | `feature_ablations` | an ablation plan over registered configurations, plus which blocks the dataset cannot support |
| `training.catalogue` | `training_catalogue` | models with availability, configurations, split strategies, budget, locked-test switch |
| `training.plan` | `plan_training` | validation, cost estimate, budget violations, approval requirement — executes nothing |
| `training.execute` | `execute_training` | a seed sweep through `PredictionService.train_runs`, with a checksummed report |
| `run.inspect` / `run.list` | `run`, `runs` | one run's record and manifest; recent runs |
| `cv.leakage_audit` | `leakage_audit` | grouped split, leakage verdict, findings, usability for selection |
| `uncertainty.audit` | `uncertainty` | interval coverage and calibration from stored OOF predictions |
| `domain.assess` | `domain` | applicability-domain reference and per-candidate assessments |
| `experiment.compare` | `compare` | protocol equivalence, per-metric deltas, whether a winner claim is allowed |
| `experiment.replay` | `replay` | re-execution and whether the recorded metrics reproduced |
| `report.export` | `export` | a checksummed report plus reproducibility bundles for cited runs |
| `active_learning.*` | `retrospective_benchmark`, `compare_strategies`, `prioritise`, `acquisition_history` | retrospective simulation, strategy comparison, next-measurement proposals |
| `planner.plan` | `plan` | a bounded, Pareto-aware experiment set |
| `workflow.research_loop` | `research_loop` | which of the 12 loop steps the evidence satisfies, and what blocks the rest |

## 3. The research loop

The loop is fixed and auditable. `research_loop` reports, per step, the evidence ids
that satisfy it and the gaps that block it:

1. inspect the objective and target definition;
2. audit the dataset and its exclusions;
3. inspect the split design and leakage risk;
4. state a falsifiable question;
5. propose a bounded experiment matrix;
6. estimate compute, storage and runtime;
7. request approval when the resource policy requires it;
8. run through the approved training service;
9. collect metrics and artefacts;
10. independently inspect the run and its leakage report;
11. compare against a predefined baseline;
12. record limitations and the next experiments.

Steps 4 and 12 cannot be machine-checked: they report `operator_input` unless a
hypothesis is supplied, and the checklist is explicitly *not* proof of quality.

## 4. The planner

`plan_experiments` reads the recorded state (dataset version, runs, seed coverage,
leakage verdict, calibration/domain evidence, simulation history) and proposes at most
`max_experiments` items:

| proposal kind | when it appears | why |
| --- | --- | --- |
| `leakage_repair` | the audit fails, or random-split runs exist | every metric from a leaky design is unusable, so this outranks model work |
| `baseline` | no `dummy_mean`/`dummy_median`/`ridge` run exists | nothing can be compared against chance without one |
| `representation_ablation` | a registered configuration has no run | matched pairs isolate what a feature block contributes |
| `model_family_sweep` | a family has no available run | one representative decides whether a family is worth a sweep |
| `seed_replication` | a configuration has fewer seeds than required | seed dispersion bounds every later comparison |
| `uncertainty_calibration`, `applicability_domain`, `replay_reproducibility` | completed runs exist | a point error without calibration or domain cannot support a decision |
| `retrospective_simulation` | ≥ 12 proteins in the dataset | strategy choice is itself a decision worth simulating |

Each proposal carries `information_gain` (a coverage/dispersion proxy), `expected_cost_minutes`,
`feasibility`, `uncertainty`, `expected_runs`, `requires_approval` and `blocked_by`.
Dominated proposals are dropped (`pareto_optimal=false` in `deferred_proposals`), and
no kind may take more than two slots of the budget. **Nothing is executed.**

## 5. Run records

`execute_training` returns, per run: run id, run key, target, dataset id, dataset
checksum, model key, feature configuration, split strategy, target transform, seed,
folds, metrics, locked-test metrics (only if a frozen protocol was used), artefact path
and checksum, hardware (`platform`, `machine`, `cpu_count`, python) and runtime. The
report artefact records the approved configuration, budget, approval record, protocol,
per-seed dispersion, software versions and limitations.

Replay refuses when the dataset checksum changed. It also re-runs with the *recorded*
fold count — a replay that silently changed 3 folds to 5 compared two different
designs and reported a difference that did not exist.

## 6. MCP exposure

The `ml` server gains 16 read tools and 9 compute tools. The compute tier is registered
only when `ENZYME_X_MCP_ENABLE_COMPUTE_TOOLS` (or write tools) is enabled, matching the
protein server.

Read: `ml.budget`, `ml.dataset_versions`, `ml.dataset_eligibility`,
`ml.dataset_version`, `ml.training_catalogue`, `ml.runs`, `ml.run`,
`ml.leakage_audit`, `ml.uncertainty`, `ml.domain`, `ml.compare`, `ml.planner`,
`ml.research_loop`, `ml.champion`, `ml.strategy_compare`, `ml.acquisition_history`.

Compute: `ml.matrix_build`, `ml.feature_ablations`, `ml.training_plan`,
`ml.training_execute`, `ml.locked_test_freeze`, `ml.experiment_replay`,
`ml.report_export`, `ml.active_learning_benchmark`, `ml.prioritise`.

The training tool accepts no threshold, no target definition and no eligibility flag:
those fields do not exist in its schema, and the operation layer refuses them again if
a caller reaches it directly.

## 7. Settings

| variable | default | effect |
| --- | --- | --- |
| `ENZYME_X_ML_MAX_RUNS_PER_REQUEST` | `12` | runs one request may execute |
| `ENZYME_X_ML_MAX_MODELS_PER_REQUEST` | `6` | distinct model keys |
| `ENZYME_X_ML_MAX_FEATURE_CONFIGS_PER_REQUEST` | `6` | distinct configurations |
| `ENZYME_X_ML_MAX_SEEDS_PER_REQUEST` | `5` | seeds per request |
| `ENZYME_X_ML_MAX_FOLDS` | `5` | folds per request |
| `ENZYME_X_ML_MAX_PLANNER_EXPERIMENTS` | `6` | proposals per plan |
| `ENZYME_X_ML_MAX_RUNTIME_MINUTES` | `240` | estimated runtime ceiling |
| `ENZYME_X_ML_MAX_ARTIFACT_BYTES` | `50000000` | estimated artefact ceiling |
| `ENZYME_X_ML_REQUIRE_APPROVAL_ABOVE_RUNS` | `4` | approval threshold |
| `ENZYME_X_ML_MIN_SEEDS_FOR_SELECTION` | `3` | seeds required for a selection claim |
| `ENZYME_X_ML_LOCKED_TEST_ENABLED` | `false` | operator switch for locked-test evaluation |
| `ENZYME_X_ML_OPERATIONS_DIR` | `<data>/artifacts/ml_operations` | report/artefact root |

## 8. Evidence classes

* **real experimental data** — `real_experimental`; metrics describe this dataset
  version, not unseen enzymes.
* **synthetic fixtures** — `synthetic_fixture`; plumbing evidence only, and every
  outcome says so in `warnings`.
* **retrospective simulation** — `retrospective_simulation`; labels were revealed inside
  the simulator to score the curve, so it measures the value of a strategy on known
  data, never a prospective hit rate.

A higher R² is not success. A claim needs dispersion across seeds and folds, a named
baseline, a metric set (not one score), calibration, an applicability domain and a run
id that replays.
