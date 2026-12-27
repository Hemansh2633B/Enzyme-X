# Sprint 6 Final Report — Autonomous Scientific Research, Advanced Active Learning & Iterative Discovery

Date: 2026-12-27 · Branch: `arena/0f21706d-enzyme-x` · Base: Sprint 4+5
(PR #19). Everything extends existing subsystems (EGIR orchestrator,
Phase 6 active learning, Sprint 4 HPC, Sprint 5 prediction); no
parallel frameworks were introduced.

## 1. Existing implementation assessment (audit)

| Component | Found | Sprint 6 action |
|---|---|---|
| Active-learning pool/scoring/ranking/service | Phase 6, functional, persisted runs + review | Extended (EI, cost, committee families, gap-v2, constraints, candidate context) |
| Acquisition `simulation.py` | v1 remainder-eval, single-seed-ish, protein-level | **Kept for compatibility**; v2 simulator added with independent eval partition |
| Pareto acquisition | Existed (fronts + proxy ordering) | Retained; constraints applied uniformly |
| EGIR orchestrator (sessions/iterations/tasks, resume) | Phase 4, mature | Wrapped by IterationManager; cycle layer added |
| Knowledge gaps | Deterministic rules (11) | +3 rules (calibration, material characterisation, structure coverage) |
| Verification/governance | Deterministic checks, review→apply→rollback | Unchanged semantics; cycle human-review gate added |
| Literature retrieval | Europe PMC + FakeSearcher, DOI dedup | Retained (additional sources = future work, network-limited here) |
| Agents/providers | AgentRunner + schemas + provider registry | Retained; budget counting hooks confirmed |
| Planning | Question templates per gap category | §13-enriched specs (scope/evidence/validation/budget) |
| DB | `research_*`, `acquisition_runs/candidates` | +3 additive tables (`d6e7f8a9b0c1`) |
| CLI/API/dashboard | research + active-learning surfaces | Extended (§28–30 lists below) |

## 2. New active-learning architecture

`score_candidates` now attaches, per candidate (all persisted):
uncertainty (+raw), committee disagreement with **partner families**,
novelty, scarcity, gap relevance + gap-v2 signals, **expected
improvement** (+experimental reference), **cost** (breakdown + units),
weights, OOD flag (uncertainty discounted). Pool rows carry factual
`candidate_context` (protein × target × polymer classes × observed
material/conditions — never invented, never a protocol).
`rank_candidates` enforces per-cluster caps and cost budgets across
every strategy; identical inputs reproduce identical batches (tested).

## 3. Acquisition strategies (§5)

random (baseline) · uncertainty · diversity · committee (family-collapsed:
same-family configs = one voice) · knowledge_gap/gap_driven ·
**expected_improvement (new, per-endpoint)** · **cost_aware (new)** ·
combined (legacy) · pareto · cluster. EI references the best
*experimental* value (unit-converted), never predictions; endpoints
are never pooled into a composite objective.

## 4. Simulation methodology (§8)

Component-disjoint partition (sequence-cluster ∪ publication
union-find) → initial labelled pool / hidden query pool / independent
evaluation set. Acquisition receives label-free `CandidateView`s +
train-derived signals only; `HiddenLabelStore` reveals labels solely
for selected proteins; metrics (MAE/RMSE/Spearman) on the untouched
evaluation set per round. Estimability gates: ≥12 proteins, ≥20 obs,
≥3 components → else `inconclusive`.

## 5. Dataset eligibility

Real corpus in this deployment: **empty** (Sprint 1 gates intact) →
benchmark returns `inconclusive` with reasons. Synthetic plumbing
fixture (24 proteins/48 obs/6 publications) demonstrates the machinery.

## 6. Hidden-label isolation methodology

Three layers: (1) type-level — `CandidateView` has no label field;
(2) signature-level — `select_batch(views, signals, …)` cannot access
labels; (3) empirical — test scrambles all hidden query-pool labels and
asserts the first acquisition batch is unchanged (later rounds may
change only via revealed training labels). Signals/normalisation/EI
reference derive exclusively from revealed rows.

## 7. Learning-curve results (synthetic fixture, 2026-12-27)

Seeds 42–44, 3 rounds × batch 2, k-mer RF model. Final eval MAE:
random 0.217±0.068 · uncertainty 0.205±0.074 · diversity 0.222±0.047 ·
committee 0.218±0.059 · knowledge_gap 0.211±0.065 · EI 0.196±0.077 ·
cost_aware 0.201±0.045 · combined 0.205±0.074 · pareto 0.203±0.056.
AUCs 0.208–0.228. **All within seed noise of random — no strategy
improvement is claimed.** 27 evaluations persisted
(`acquisition_evaluations`, evidence class `simulation`).

## 8. Strategy comparisons

Per-strategy final MAE, AUC vs random, label efficiency, cluster
coverage, publication diversity and cost are reported together in
benchmark output (`comparison_vs_random`); see LEARNING_CURVES.md
table. On real data: not yet estimable.

## 9. Autonomous research architecture (§11–12)

`research/cycle.py`: 12 explicit stages with input/output schemas and
evidence classes, mapping onto EGIR steps; independently executable;
failures recorded without corrupting completed stages; human-review
gate is a hard stage. IterationManager lifecycle + budgets (§19, §23);
plateau detection + proposals-only self-improvement (§20–21);
HPC workload submission with prior budget checks (§22).

## 10. Agent responsibilities (§15)

Planner (planning templates), literature researcher (Europe PMC),
extractor (schema-validated), auditor (deterministic verification),
protein analyst (stored context), prediction analyst (service values),
critical reviewer (contradictions retained), synthesizer (evidence-
linked), orchestrator (budgets/state). Providers: deterministic
default, OpenAI-compatible configurable, fake for CI; validated
structured outputs; no hardcoded credentials.

## 11. Evidence-verification results

Deterministic verification unchanged and tested (Phase 4 suites green):
substrate/unit checks, duplicate detection, contradiction flagging,
governance apply only after review. Sprint 6 adds no LLM-trust path;
invalid LLM output still cannot create candidate rows.

## 12. Knowledge-gap improvements (§18)

+3 deterministic rules (uncertainty calibration, material
undercharacterisation, structure coverage) joining the existing 11;
stable keys, rationale-carrying priorities, lifecycle transitions.

## 13. HPC resource utilisation (§22–24)

Cycle workloads submit through the Sprint 4 scheduler (local verified;
Slurm per Sprint 4 status). Budget checks precede submission;
consumption recorded per session. Utilisation in this sandbox: local
executor only (2 CPU, no GPU/cluster) — multi-node/GPU arms remain
**unverified**, unchanged from Sprint 4. §24 tier ordering prevents
expensive-first spending.

## 14. Research iteration examples

Lifecycle exercised in tests: create (with budget) → pause blocks start
→ resume → over-budget start refused → plateau fabricated-iteration
detection fires → comparison flags dataset-version confound → report
renders with limitations. Full EGIR iteration execution path remains
the Phase 4 orchestrator's (resumable steps), now budget-guarded.

## 15. Reproducibility results

Deterministic: acquisition selections (seeded), simulator curves
(seed + partition checksums recorded per run), report `content_sha256`
seals, pool/result checksums on runs. Migration `d6e7f8a9b0c1` verified
by `alembic upgrade head` from empty.

## 16. Test results (2026-12-27)

| Suite | Result |
|---|---|
| Unit | **411 passed, 9 skipped** (torch/catboost/xgboost absent) — includes 25 new Sprint 6 tests |
| Integration | **54 passed, 1 skipped** |
| ruff check / format / security select | clean |
| mypy (197 files) | clean |
| Frontend build | passed |
| Alembic upgrade to head | verified (3 new tables) |

## 17. Limitations

See docs/science/RESEARCH_LIMITATIONS.md. Headlines: no eligible real
corpus (real-data AL benchmark inconclusive); simulator uses k-mer/RF
machinery checks, not production embeddings; EI sigma proxies are
approximations; plateau thresholds are heuristics; Europe PMC is the
only live literature source; multi-node HPC unverified.

## 18. Unfinished tasks

- Real-data retrospective benchmark (publication-aware + chronological
  partitions) — blocked on eligible corpus.
- Additional legitimate literature sources beyond Europe PMC.
- Embedding-feature simulator arms (ESM-class features) once a GPU host
  generates eligible embeddings.
- Chronological AL evaluation variant.
- PDF rendering beyond Markdown/JSON (text-first by design).

## 19. Recommended Sprint 7

1. Bulk-load PAZy corpus to eligibility (Sprint 1 gates) → first real
   retrospective AL benchmark + representation ablation.
2. GPU host provisioning → real embedding generation → simulator arm
   with production features; structure retrieval campaign per §24.
3. Chronological + publication-held-out AL evaluations.
4. Literature source expansion (Crossref/OpenAlex metadata) with the
   same dedup/checksum discipline.
5. Multi-node Slurm verification run of the research workflow.

## Capability status matrix (never combined)

| Capability | Planned | Implemented | Unit-tested | Integration-tested | Real-data-tested | Scientifically benchmarked |
|---|---|---|---|---|---|---|
| EI / cost-aware / committee-v2 / gap-v2 acquisition | | ✅ | ✅ | ✅ (service+pool) | ✅ Kaggle tpa_release retrospective (mixed, noise-dominated) | ❌ (no win claimed) |
| Batch constraints (cluster cap, cost budget) | | ✅ | ✅ | ✅ | ❌ | ❌ |
| Simulator v2 + isolation | | ✅ | ✅ | ✅ (persisted evals) | ✅ estimable on Kaggle tpa_release (190 rows) | ❌ (final MAE mixed vs random) |
| Research cycle stages | | ✅ | ✅ | ✅ (orchestrator suites) | ❌ | ❌ |
| Iteration manager + budgets | | ✅ | ✅ | ✅ | ❌ | ❌ |
| Plateau detection / self-improvement proposals | | ✅ | ✅ | ✅ | ❌ | ❌ |
| HPC workload submission (local) | | ✅ | ✅ | ✅ | ✅ local + Kaggle 2×T4 embeddings measured | ❌ (multi-node/GPU benchmark arms unverified) |
| Reports + iteration comparison | | ✅ | ✅ | ✅ | ❌ | ❌ |
| Dashboard research centre / AL laboratory | | ✅ | build ✅ | API ✅ | ❌ | ❌ |


## 20. Addendum (2026-12-27): Kaggle real-data verification run

After the Sprint 6 merge, the full staged Kaggle run
(`docs/runbooks/KAGGLE_T4_TESTING_GUIDE.md`) completed on 2× Tesla T4:

- **Corpus:** PAZy assay import 12,201 records, 0 errors
  (see `docs/science/REAL_DATA_BASELINE.md` for mapping/condition counts).
- **Embeddings:** 317 proteins embedded with ESM2-650M on CUDA
  (execution `9807f78b…`, 0 failed) after PAZy REST sequence merge.
- **Dataset/training:** `tpa_release` 190 obs / 41 proteins /
  31 publications; grouped-split OOF R² ≤ 0 for ridge/HGB/RF under both
  `sequence_cluster` and `combined_strict` — no generalization claim.
- **AL benchmark:** `ea04857098edc3c9` (27 evaluations) estimable on
  real data; all strategies beat random on normalized AUC,
  `knowledge_gap` best final MAE, several strategies worse than random
  on final MAE — directional only, no win claimed.
- **HPC:** quick suite reports `gpu: hardware_visible_not_benchmarked`,
  `multi_node: unavailable`; measured GPU evidence is the embedding
  run itself (see `docs/hpc/PERFORMANCE_BENCHMARKS.md`).
- **Live fixes with regression tests:** `e516ac2` (init before import),
  `c894fd3` (UniProt-attributed accession harvest + Stage-3 sync),
  `3c22d99` (nested PAZy `strain` object), `39d4dea` (duplicate
  accession across PAZy entries), `3166e07` (categorical-condition
  classification by construction).

Capability-matrix updates above supersede the §17/§18 statements that
the real-data benchmark was inconclusive/absent; multi-node Slurm
remains unverified. Unchanged governance: predictions were never
promoted to labels, failed runs are retained, and no eligibility gate
was relaxed at any point.
