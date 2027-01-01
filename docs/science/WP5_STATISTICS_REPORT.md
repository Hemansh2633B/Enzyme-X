# WP5 — Statistics that can detect "nothing": report

**Date:** 2026-12-28 · **Branch:** `arena/33cb3ef5-enzyme-x`
**Protocol:** `docs/science/PROTOCOL_statistics_controls.md` (registered before the run; one
amendment, recorded there and in §5 below)

## 1. Headline (this is the first *measured* result of this work stream)

The pipeline **can** recover a planted signal — but only while the feature width stays small
relative to the number of independent proteins. At the real corpus's shape (≈41 proteins,
**1280-dim ESM-2 vectors**) it cannot recover a planted one-direction signal at all
(within-block ρ = −0.16). So the recorded "R² ≤ 0" is **design-limited**, not evidence of a pipeline
bug — and it cannot be fixed with a better model head; it needs fewer dimensions or more proteins.

Three consequences, stated before anyone builds another model:

1. the "no generalisation" result stands and is now *interpretable*;
2. embeddings must be reduced (fold-local PCA to single digits of components, or a learned
   low-rank head) before they can contribute at 41 proteins;
3. the power analysis says ≈**90 proteins** are needed to detect a within-block ρ of 0.3 at 80 %
   power under this group structure (at a width where the pipeline has power).

## 2. Executed command and output (real, this sandbox)

```bash
enzyme-x prediction controls --out wp5_report.json --n-sims 6
```

```
WP5 controls (synthetic data — pipeline sensitivity, not enzymes)
design  41 proteins · 31 publications · 5 blocks/protein -> 205 obs
positive control  pass rho=0.330 p=0.004975 (planted 0.6)
negative control  pass rho=0.093 R2=-0.033

         Sensitivity vs feature width (planted signal)
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ embedding dim ┃ proteins/dim ┃ within-block rho ┃ recovered ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━┩
│ 4             │ 10.25        │ 0.395            │ 0.67      │
│ 8             │ 5.125        │ 0.370            │ 1.00      │
│ 16            │ 2.562        │ 0.236            │ 0.33      │
│ 32            │ 1.281        │ 0.076            │ 0.00      │
│ 64            │ 0.641        │ -0.073           │ 0.00      │
│ 160           │ 0.256        │ -0.032           │ 0.00      │
│ 1280          │ 0.032        │ -0.163           │ 0.00      │
└───────────────┴──────────────┴──────────────────┴───────────┘
power to detect rho=0.3 at 80%: n=20:0.17, n=41:0.67, n=60:0.67, n=90:1.00, n=130:1.00, n=180:1.00
verdict: pipeline sensitive; a real-data null would be interpretable
```

Raw numbers from `wp5_report.json` (seed 42):

| Quantity | Value |
|---|---|
| positive control, planted 0.6 | within-block ρ = **0.330**, permutation p = **0.00498** (200 perms, null mean 0.006, null sd 0.090) |
| negative control (shuffled labels) | ρ = **0.093**, R² = **−0.033**, p = **0.0995** |
| recovery: dim 4 / 8 / 16 / 32 / 64 / 160 / 1280 | ρ = 0.395 / 0.370 / 0.236 / 0.076 / −0.073 / −0.032 / **−0.163**; recovered fraction 0.67 / 1.00 / 0.33 / 0 / 0 / 0 / 0 (3 seeds each) |
| power curve (dim 8, ρ = 0.3, α = 0.05, grouped permutation test) | 0.17 (n=20) · 0.67 (41) · 0.67 (60) · **1.00 (90)** · 1.00 (130) · 1.00 (180) |
| proteins for 80 % power | **90** |
| baselines, within-block ρ | publication_mean **undefined** (constant inside a block) · global_mean undefined · cluster_mean (leave-one-out) 0.240 · nearest_neighbour_identity 0.120 · shuffled_labels −0.058 |

The `recovered` column is the pre-registered criterion (ρ ≥ 0.5 × planted **and** permutation
p < 0.05); `recovered=0.67` at dim 4 means 2 of 3 seeds passed it.

## 3. What the numbers mean — and what they do not

* **Mean:** a pipeline of fold-local scaling + fold-local PCA + ridge recovers a planted
  one-direction signal when `proteins / dim ≳ 5`, and is blind when `proteins / dim < 1`. The real
  corpus sits at 0.032.
* **Not mean:** anything about PET hydrolases. The data are simulated; the numbers describe the
  *pipeline's* sensitivity.
* The dimension sweep is *not* a model comparison: the same pipeline (PCA to ≤10 components) is used
  at every width, so the fall-off is a property of sample size relative to width, not of the head.
* The power curve is computed at 8 dimensions, where the pipeline demonstrably has power. Quoting it
  for the 1280-dim case would be dishonest — at that width power is ~0 at every n in the grid, which
  is precisely what the sensitivity table shows.

## 4. What was added

* `prediction.evaluation.controls`: within-block Spearman/Kendall/top-k/NDCG@k + MAE/RMSE (pooled R²
  is not a headline metric and is labelled `r2`), cluster bootstrap CI, grouped label-permutation
  test, five baselines (including a leave-one-out cluster mean so the "protein identity" baseline is
  not leakage), a grouped simulation, positive/negative controls, the width-sensitivity sweep and
  the power analysis.
* `enzyme-x prediction controls [--out|--json]` — one command, fixed seeds, exits non-zero if a
  control fails.
* Tests: `tests/unit/test_wp5_controls.py` (10 tests), including that a deliberately blind design
  (dim 64, 24 proteins) **fails** the positive control — so the control cannot silently pass.

## 5. Honesty notes

* One criterion was amended after a first exploratory run and before anything was reported: the
  negative control's `|ρ| < 0.2` bound was too tight for 8-block designs (a run gave ρ = −0.222 with
  p = 0.5). The shipped criterion is significance-based (p > 0.05) with `|ρ| < 0.35` as a coarse
  guard; the amendment is recorded in the protocol, not just here.
* Every number above came from a command run in this environment; the report JSON is regenerable
  with the command in §2 (runtime ≈2 min for `--n-sims 6`).
* Real-data controls (the same suite against `tpa_release` predictions) are **blocked**: no corpus
  and no trained predictions in this checkout.

## 6. What changed in `EVIDENCE_STATUS.md`

§15: the "R² ≤ 0" headline now carries its interpretation — design-limited (proteins ≪ dimensions),
measured with positive/negative controls, with the protein count needed for power. No claim of
predictive generalisation was added.
