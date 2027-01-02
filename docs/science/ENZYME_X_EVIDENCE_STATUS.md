# Enzyme-X Evidence Status (canonical, Sprint 8)

**Status date:** 2026-12-28 · **Package version:** `1.0.0rc1` · **Alembic head:** `8b41f2c9d7ae`

This is the single canonical statement of what Enzyme-X has actually
demonstrated scientifically. Where older documents disagree, this
document wins; historical reports are kept and marked, never deleted.
Companion Sprint 8 documents:

- [TPA_DATASET_FORENSICS.md](TPA_DATASET_FORENSICS.md) — dataset quality investigation
- [REPRESENTATION_EXPERIMENTS.md](REPRESENTATION_EXPERIMENTS.md) — feature-block experiments (protocol + status)
- [ROBUSTNESS_AND_UNCERTAINTY.md](ROBUSTNESS_AND_UNCERTAINTY.md) — fold variance, conformal, locked test
- [ACTIVE_LEARNING_REAL_DATA.md](ACTIVE_LEARNING_REAL_DATA.md) — real-data AL benchmark reassessment
- [../hpc/REAL_GPU_BENCHMARKS.md](../hpc/REAL_GPU_BENCHMARKS.md) — GPU benchmarking status/harness

## 1. Provenance of the historical Kaggle measurements

All Stage 0–6 numbers below come from one recorded execution session
on a Kaggle 2×T4 notebook on 2026-12-27 (driver
`scripts/kaggle_t4_run.py`, guide `docs/runbooks/KAGGLE_T4_TESTING_GUIDE.md`),
transcribed into the repository by PR #20 (merged `943ea08`) and PR #21
(merged `d92b7a4`). Sprint 8 artifact recovery (2026-12-27) searched
this repository for `kaggle_summary.json`, `benchmark_suite.json`,
dataset manifests/artifacts, training records, and embedding metadata:

> **None of those files exist in the repository.** The Kaggle working
> directory is not available to this environment. The values below are
> therefore *reported historical measurements* with session-log
> provenance (execution/run/benchmark IDs and checksums quoted in
> PR #20/#21 docs), **not** independently re-derived from artifacts in
> this checkout. See `reproducibility/kaggle-2026-12-27/` for the
> inventory and the regeneration commands. No log or output has been
> reconstructed.

Treat every number in §2–§6 as reported-but-not-reproducible-from-this-repo
until the run is repeated on a host with the database (commands in
`reproducibility/kaggle-2026-12-27/README.md`).

## 2. Corpus: what the counts mean

The PAZy assay import creates one `experiments` row per assay
measurement record. **Records ≠ measurements aggregated ≠ proteins ≠
publications** — the distinctions matter for every denominator below.

| Quantity | Value | Notes |
|---|---|---|
| Imported assay records (`pazy_assay`, `experimental`) | 12,201 | 0 import errors |
| Polymer-material records | 11,737 | |
| Oligomer-material records | 464 | Kept identifiable, never merged into polymer targets |
| Distinct proteins (full corpus) | *not retained* | Only sequenced/embedded subsets are known (below) |
| Distinct publications (full corpus) | *not retained* | `tpa_release` subset: 31 |
| Conditions present (corpus-wide) | temperature 11,823 · pH 11,538 · duration 11,491 · enzyme conc. 7,249 | Presence ≠ usable numeric value after unit governance |

Target-mapping preview over all 12,201 records (builder governance,
endpoints never merged):

| Mapping | Records |
|---|---|
| `tpa_release` | 368 |
| `mhet_release` | 316 |
| `pet_mass_loss` | 176 |
| `unmapped:ambiguous_endpoint_tpa_and_mhet` | 4,975 |
| `unmapped:no_target_definition_for_endpoint` | 6,020 |
| `unmapped:substrate_not_supported:*` (PUR 115, PBAT 98, PEF 98, PBS 25, PLA 6, PHA 4) | 346 |

Eligibility gates (unchanged, never relaxed): ≥30 aggregated
observations, ≥10 independent proteins, ≥3 linked publications,
≥3 sequence clusters. Only `tpa_release` was built and trained in the
recorded run; `mhet_release`/`pet_mass_loss` datasets were not built in
the retained outputs, so their eligibility is **unknown**, not failed.

## 3. Embedding coverage

| Quantity | Value |
|---|---|
| Proteins with stored sequence after PAZy REST sync | ≥317 (exact sequenced total not retained) |
| Proteins embedded (ESM2-650M, fp16, CUDA) | **317, 0 failed** — execution `9807f78b-4a75-4692-9d23-8e0c10522d14` |
| Model | `facebook/esm2_t33_650M_UR50D`, 1280-dim, revision reported as `latest`/`unresolved` in the run log (a reproducibility weakness: pin the revision next run) |
| Coverage denominator | Unknown → **coverage % is not estimable** from retained evidence |
| UniProt enrichment | Skipped: systematic HTTP 500 retries from `rest.uniprot.org` during the run; PAZy sequences sufficed for the embedded set |

The historical `tpa_release` dataset was built **without** `--embedding-model`,
so its rows carry `has_embedding` from descriptor computation only and
`embedding_artifact_path: null`. ESM2-feature experiments therefore
still require a rebuilt dataset (protocol in
[REPRESENTATION_EXPERIMENTS.md](REPRESENTATION_EXPERIMENTS.md)).

## 4. Regression evidence (`tpa_release`, descriptors+conditions)

Dataset: `tpa_release` v1 `948bb0ac…` (artifact checksum `944960e9…`),
190 obs / 41 proteins / 31 publications, 203 recorded exclusions,
190 replicate groups. Post-fix reruns used a rebuilt dataset
(`cc47fd8b…`) for `sequence_cluster`. Config `E_descriptors_conditions`,
identity transform, locked-test fraction 0.15 reserved (never evaluated
in retained outputs — see §7).

| Split | Model | RMSE OOF | MAE OOF | R² OOF |
|---|---|---|---|---|
| combined_strict | ridge | 24.88 | 11.83 | −18.76 |
| combined_strict | hist_gradient_boosting | 7.288 | 4.111 | −0.695 |
| combined_strict | random_forest | 6.267 | 2.660 | −0.253 |
| sequence_cluster | hist_gradient_boosting | 7.639 | 3.580 | −0.378 |
| sequence_cluster | ridge | 58.10 | 19.14 | −78.73 |

(`random_forest`/`sequence_cluster` row was not in the retained tail
output and is not quoted.) **Every reported grouped OOF R² is
non-positive: no defensible generalisation has been demonstrated for
any model/target/split combination evaluated so far.** Leakage audit
(`sequence_cluster`): verdict `no_critical_leakage`, split not clean
(publication straddle 4/3/4/3/1 per fold); all 190 rows lack
`publication_year`, so chronological evaluation is unavailable.
Full analysis: [ROBUSTNESS_AND_UNCERTAINTY.md](ROBUSTNESS_AND_UNCERTAINTY.md).

## 5. Active-learning evidence (real data)

Retrospective simulator benchmark `ea04857098edc3c9` (27 evaluations =
9 strategies × seeds 42/43/44, component-disjoint partitions, hidden
labels revealed only on selection), target `tpa_release`:

- All 8 non-random strategies improved normalized learning-curve AUC
  over random; `knowledge_gap` was best on both AUC (1.413 vs 2.458)
  and final MAE (1.384 vs 2.330).
- uncertainty / diversity / combined / pareto / cost_aware finished
  with **worse** final MAE than random.
- 3 seeds, no retained per-seed dispersion → **the knowledge-gap
  advantage is not established confidently**; no strategy is promoted.
  Detail: [ACTIVE_LEARNING_REAL_DATA.md](ACTIVE_LEARNING_REAL_DATA.md).

## 6. HPC / hardware evidence

Discovery (Kaggle): 2× Tesla T4 (15,360 MiB, CC 7.5, driver
580.178.04), CUDA 13.0, Xeon 4 logical cores, ~31 GiB RAM,
`recommended_profile: multi_gpu`, no scheduler/containers/bio-tools.
Quick benchmark suite: `gpu: hardware_visible_not_benchmarked`,
`multi_node: unavailable`. The embedding engine binds **one** adapter
to **one** CUDA device (no DDP/DataParallel in code), so the recorded
embedding run used a single T4; **multi-GPU scaling and GPU throughput
are unverified** — harness prepared in Sprint 8:
[../hpc/REAL_GPU_BENCHMARKS.md](../hpc/REAL_GPU_BENCHMARKS.md).

## 7. Locked test and uncertainty status

- A 15% group-aware locked test was reserved in the Stage 4 runs but
  **never evaluated** (`locked_test_metrics: null`; evaluating it is a
  separate, explicitly-gated action). It must stay untouched until an
  evaluation protocol is frozen *before* looking at it.
- Conformal half-width (ridge/`sequence_cluster`, α=0.1): 51.85,
  empirical OOF coverage 0.919 (n=124) with the stored caveat that OOF
  residuals are not an independent calibration sample under group shift.
- Applicability-domain coverage for the historical runs was not
  retained in transcribed outputs.

## 8. Unverified capabilities (explicit)

| Capability | Status |
|---|---|
| ESM2 embedding features for regression (configs E/F/G/H) | Implemented (registry + fold-local PCA path); **not yet evaluated on real data** |
| Structural features (config H) | Implemented; no retained structure coverage/features for the 41 `tpa_release` proteins; AlphaFold refs observed on some PAZy records only |
| PLS regression | **Absent from model catalogue** (KernelRidge/SVR present as kernel alternatives) |
| Chronological splits | Implemented; blocked — publication years missing for all 190 rows |
| Multi-GPU embedding execution | Not implemented (single-device engine) |
| Multi-node/Slurm execution | Implemented abstractions; unverified |
| UniProt enrichment at scale | Observed systematic HTTP 500s on Kaggle; root cause unresolved |
| ProtT5/SaProt/ESMC/ESM3 real-data features | Probe-ready on Kaggle Stage 1; not run |
| CatBoost/XGBoost | Optional deps; availability on Kaggle not recorded |

## 9. Current scientific limitations (headline)

1. One trainable target (`tpa_release`), 190 rows, 41 proteins,
   31 publications — small, and publication years/metadata incomplete.
2. No model has beaten the mean under leakage-safe grouped splits.
3. Embedding contribution to *prediction* is untested (embeddings exist
   for 317 proteins; the trained dataset did not use them).
4. AL advantage for any strategy is statistically unestablished.
5. GPU throughput/multi-GPU/multi-node claims would be fabricated —
   hence labelled unverified, with a harness ready (Sprint 8).
6. Historical artifacts live only in the Kaggle working directory;
   this repo holds their transcribed summary values (§1 caveat).

## 10. Document reconciliation map

| Document | Status |
|---|---|
| `REAL_DATA_BASELINE.md` | Historical sandbox result retained at top; Kaggle section added by PR #21. Read the Kaggle section as current for corpus availability. |
| `PERFORMANCE_BENCHMARKS.md` | Sandbox measurements retained; Kaggle section added by PR #21; Sprint 8 GPU harness linked from `REAL_GPU_BENCHMARKS.md`. |
| `SPRINT_6_FINAL_REPORT.md` | §17/§18 statements superseded by its §20 addendum + Sprint 8 (this document). |
| `COMPETITION_DEMO.md` | Sprint-4-era demo; claims are fixture/synthetic-scoped. Sprint 8 banner added pointing here. |
| Sprint 8 set | This document + the five companions listed at top. |

**Bottom line:** Enzyme-X today is a validated *evidence pipeline*
(ingestion governance, leakage-safe evaluation machinery, honest
benchmarks) that has **not yet demonstrated predictive generalisation**
for enzyme activity. Sprint 8’s job — completed here as far as the
available evidence allows — is to make that boundary exact and
reproducible, not to move it.

## 11. Addendum (2026-12-27): execution harness (Milestone H1)

The harness (`docs/harness/`) changes *how* evidence work is orchestrated, not
what any result means. Statements below are deliberately narrow.

| Statement | Status |
|---|---|
| Harness runs are bound to an existing EGIR session; no parallel research DB | Implemented and tested (FK + service guard + test asserting session count unchanged) |
| Tools only call existing services (15 tools, service paths resolved in tests) | Implemented and tested |
| Governance/expensive tools cannot execute without an EGIR approval row | Implemented and tested (API, CLI, service, MCP) |
| Verification still writes `verified` claims, not experiments | Implemented and tested (experiment count asserted 0 until application) |
| Checkpoints are integrity-checked and resume skips completed steps | Implemented and tested |
| Deep Agents engine constrained to harness tools, no shell/filesystem/subagents | Implemented and tested with a fake chat model |
| Deep Agents behaviour with a real LLM provider | **Unverified** — no credentials were available; no provider was called |
| LangGraph engine at scale (long plans, many runs) | **Unverified** — small offline runs only |
| Any scientific improvement from agent-driven exploration | **Not claimed** — no experiment was run against model quality |
| MCP transport other than stdio; interaction with third-party clients | **Not implemented / unverified** |

Consequence for the headline limitations in §9: none of them move. The harness
makes existing evidence operations auditable, resumable and policy-gated; it
adds no new predictive evidence.

## 12. Addendum (2026-12-27): agent runtime foundation (Milestone 1)

The optional agent runtime (`docs/agent-harness/`) adds supervisor/worker/critic
execution over EGIR sessions. It changes *how* work can be orchestrated, not
what any result means.

| Statement | Status |
|---|---|
| Core install imports with no agent SDK (subprocess meta-path blocker test) | Implemented and tested |
| Roles/aliases and capabilities come from configuration; no model id in code | Implemented and tested |
| Unknown capability never satisfies a requirement | Implemented and tested |
| Budgets, deadlines, cancellation, retries and delegation depth are enforced | Implemented and tested offline |
| Thread ids map to EGIR session/iteration/task and resume across runtimes | Implemented and tested |
| Secrets absent from rows, events, checkpoints, errors and capability reports | Implemented and tested |
| Deep Agents adapter works with a fake LangChain chat model | Implemented and tested |
| Any live provider call (real model, real cost, real latency) | **Unverified** — no credentials used, no network call made |
| Declared provider capabilities (tool use, structured output, context) | **Unverified** — configuration, not measurement |
| OpenTelemetry export to a collector | **Unverified** — `opentelemetry-sdk` not installed; span creation untested against a backend |
| Tool calling / MCP / specialist agents | **Not implemented** — deliberately out of scope for this milestone |

Consequence: the §9 headline limitations do not move. No experiment, claim or
model was produced by the agent runtime; it only prepares bounded model calls
whose outputs are proposals for EGIR's verification and governance.

## 13. MCP integration layer (Milestone 2, 2026-12-28)

What the tests establish: routing/authorisation/metadata behaviour of the
registry; that every exposure resolves to a canonical service function and that
the native and MCP paths return equal results for the same fixture; that
arguments are validated before any service runs; that role, grant, scope,
authentication and policy denials are enforced and audited; that rate,
concurrency, timeout and circuit-breaker guards fire; that outputs are capped
with explicit truncation metadata; that secrets do not appear in audit records;
that SSRF targets (loopback, private, link-local, metadata, CGNAT, documentation
ranges) are refused while public ones pass; that the stdio transport works as a
real subprocess; and that the HTTP transport answers 401/403/421/200 correctly
with a static bearer verifier.

What remains unverified, and should not be described as working:

| Area | Status | Why |
|---|---|---|
| Live OAuth issuer / JWT verification | unverified | only the static token verifier is exercised; no identity provider was configured |
| Real external MCP server | unverified | the client is tested against fake sessions and in-memory servers, not a third-party deployment |
| Scheduler-backed HPC status | unverified | `hpc.jobs` reads local job records only; nothing queries a cluster |
| Live network fetch | unverified | `web.fetch_metadata` runs through an injected fetcher in tests; no outbound call was made |
| Scientific completeness of the tool catalogue | not implemented | this milestone ships read-only smoke tools, not domain-complete operations |
| Write/compute tools | not implemented | authorisation for them exists and is tested with synthetic specs only |
| Deep Agents ↔ MCP tool wiring | not implemented | the agent harness still runs with no tools by design |
| Subscription/notification, sampling, elicitation | not implemented | not used by Enzyme-X reasoning |


## 14. Literature intelligence (Milestone 4, 2026-12-28)

What the tests establish, offline and against recorded provider response shapes:

* Federated search over Europe PMC, Crossref, OpenAlex and PubMed merges records
  by DOI/PMID/PMCID and then by normalised title + first author + compatible year,
  keeping every source identifier and a per-field provenance map.
* Duplicate DOIs across providers become one work; disagreeing year/journal/title
  become reported conflicts; a retraction reported by any provider retracts the
  work (`fail_closed`) instead of picking a winner.
* Ranking exposes every component and penalty; the optional model reranker is
  blended at 0.25, cannot remove a work, and a failing reranker leaves the
  deterministic order intact.
* Open-access full text is parsed into sections/paragraphs with xpaths and
  checksums; a work without an OA route is refused with `not_open_access`.
* Extraction is deterministic; the same sentence produces the same claim key
  twice. Values with an unrecognised unit are refused, never normalised.
  Reported and normalised values are stored separately.
* An instruction-like sentence in a paper is flagged, attached to the claim, and
  never executed; the injected "99 %" does not appear as a normalised value.
* Staging writes `candidate_claims` + `literature_evidence_spans` only, with
  `review_status="pending"`; retracted sources, mismatched spans and
  unverifiable model proposals are refused; restaging counts duplicates instead of
  inserting rows; the `experiments` count stays 0.
* MCP: the live tools register with `pinned_upstream` egress (declared hosts), are
  denied without authentication/scope, and the staged write is denied without a
  grant and for the `critic` role.

What remains unverified, and must not be described as working:

| Area | Status | Why |
|---|---|---|
| Any live bibliographic API call | unverified | every adapter is tested through `httpx.MockTransport`; no outbound request was made |
| Provider rate limits, quotas, outages, response drift | unverified | no live traffic, no recorded long-run behaviour |
| Unpaywall / Semantic Scholar | unverified | optional providers; no credentials configured, so only the "skipped, missing configuration" path is tested |
| PMC OA route coverage | unverified | OA parsing is tested on a fixture article, not on the live corpus |
| Model-assisted extraction quality | unverified | model proposals are validated structurally against a quote; no model was called |
| Recall/precision of deterministic claim extraction | **not claimed** | no annotated corpus exists; there is no precision or recall number to report |
| Literature-derived statements changing any predictive result | **not claimed** | nothing from this layer has been used to train or evaluate a model |

Consequence: §9's headline limitation — "no demonstrated predictive
generalisation" — does not move. This milestone makes published evidence
*findable, citable and auditable*, and it stages candidates for EGIR; it produces
no new measurement and promotes no claim.

## 15. Addendum (2026-12-28): the 8-work-package science push (WP1–WP8)

Scope: make the step from "validated evidence pipeline" toward a defensible result **without**
HPC. Six of the eight work packages were executed as far as this checkout allows; where a
precondition failed, the work package stopped and says so rather than improvising data.

**The environment fact that shapes everything below:** this checkout has no PAZy corpus
(`data/enzyme_x.db` holds 0 experiments), no ESM-2 vectors, and no outbound access to
`rest.uniprot.org`, the model hub or any bibliographic API. Every "blocked" line follows from that,
and every number below came from a command that was actually run.

| Item | Status | Evidence |
|---|---|---|
| Versioned, checksummed dataset bundles (npz + parquet + manifest + datasheet) | **Implemented and executed** on a synthetic corpus | `PROTOCOL_reproducibility_artifacts.md`, `WP1_REPRODUCIBILITY_REPORT.md`, `tests/integration/test_repro_artifacts.py` |
| Real `tpa_release` bundle | **Blocked** — no dataset in this checkout | needs a host with the DB; `make repro-artifacts DATASET_ID=…` |
| Embedding-model revision pinning (`configs/model_pins.json`, fail on `latest`) | **Implemented; pins empty (blocked)** | `WP1_REPRODUCIBILITY_REPORT.md` §4; three ESM-2 pins are `null`, deliberately |
| CPU-sized embedding backends (35M / 150M next to 650M), per-model embedding storage | **Already present; verified, not rebuilt** | `embeddings/registry.py`; `protein_embeddings` keyed by `(model_name, model_revision)` |
| UniProt HTTP-500 root cause | **Still unknown**; triage tool shipped and run here → `blocked_network` | `enzyme-x sources uniprot-diagnose Q6A0I4` |
| Endpoint audit of the 4,975 / 6,020 discarded records | **Tool implemented and executed on synthetic input; real audit blocked** | `PROTOCOL_endpoint_recovery.md`, `WP2_ENDPOINT_RECOVERY_REPORT.md` |
| Unit dimensions named (`µmol/mL` → mM; rate/per-enzyme/bare-mass named, not converted) | **Implemented and tested** | same protocol §3 |
| New governed target `aromatic_release_total` (+ disabled `melting_temperature`/`optimal_temperature`) | **Registered; never built on real data — eligibility unknown** | `prediction/targets/registry.py` |
| `relative_activity` (reference by sequence identity, per block) | **Implemented and tested; reference list empty (no fabricated sequences)** | `prediction/data/relative_activity.py` |
| T2 (within-family variant ranking) feasibility gate | **Implemented and tested; real decision blocked** | `prediction/data/feasibility.py`, `WP3_WP4_BLOCKED.md` |
| Within-block rank metrics, cluster bootstrap, grouped permutation test, 5 baselines | **Implemented and executed on synthetic data** | `PROTOCOL_statistics_controls.md`, `WP5_STATISTICS_REPORT.md` |
| Positive/negative controls + width-sensitivity sweep | **Executed**: positive ρ = 0.330 (p = 0.00498), negative ρ = 0.093 (R² = −0.033, p = 0.0995) at 8 dims; recovery → ρ = −0.163 at 1280 dims | `WP5_STATISTICS_REPORT.md` §2 |
| Power to detect a within-block ρ of 0.3 at 80 % | **≈90 proteins** measured at 8 dims (simulation, seed 42) | same |
| Representation arms E–H on real data (WP4) | **Blocked** — no dataset, no embeddings | `WP3_WP4_BLOCKED.md` |
| Closed autonomous loop on real data (WP6) | **Blocked** — no corpus, no network; cassette recorder for bibliographic providers **not implemented** | `WP6_WP7_BLOCKED.md` |
| Claim-extraction gold set (WP6) | **Live gold set blocked** — offline blank template/guideline/scorer shipped in WP10; human annotation and paper selection remain required | `annotation/`, `WP10_ANNOTATION_KIT.md` |
| Candidate generation `discover` (WP7) | **Blocked** — needs Pfam/InterPro access and the corpus; nothing hard-coded | same |

**The one new scientific statement this addendum adds** (and it is a statement about the
pipeline, not about enzymes): under the recorded group structure, the evaluation machinery is
sensitive to a planted signal when `proteins / feature_dim ≳ 5` and blind when
`proteins / feature_dim < 1`. At 41 proteins × 1280 dimensions — the shape of the real corpus —
it cannot recover a planted one-direction signal (ρ = −0.163). The historical "R² ≤ 0" is
therefore **design-limited**; the next lever is more proteins or far fewer dimensions, not a
richer model head. That interpretation is new; the null itself is unchanged, and **no predictive
generalisation is claimed anywhere**.

§9's headline limitation does not move. §8's "ESM-2 embedding features for regression — not yet
evaluated on real data" does not move. The locked test remains untouched.
