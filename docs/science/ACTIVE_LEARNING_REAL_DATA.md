# Active-Learning Validation on Real Data (Sprint 8 reassessment)

Benchmark under review: retrospective simulator v2, `tpa_release`,
benchmark id `ea04857098edc3c9`, 27 evaluations (9 strategies ×
seeds 42/43/44), persisted to `acquisition_evaluations` in the Kaggle
DB (not in this repo — Evidence Status §1). Simulator guarantees
(retained from Sprint 6): component-disjoint initial/query/independent
-evaluation partitions (sequence-cluster ∪ publication union-find),
label-free candidate views, labels revealed only on selection,
identical query budgets per seed.

## 1. Recorded results (final MAE / normalized AUC; lower is better)

| Strategy | Final MAE | vs random | AUC (norm.) | vs random |
|---|---|---|---|---|
| random | 2.330 | — | 2.458 | — |
| knowledge_gap | 1.384 | +0.946 | 1.413 | +1.045 |
| committee | 2.133 | +0.196 | 1.627 | +0.830 |
| expected_improvement | 2.199 | +0.130 | 1.667 | +0.791 |
| uncertainty | 2.739 | −0.409 | 1.841 | +0.616 |
| cost_aware | 2.566 | −0.236 | 1.961 | +0.497 |
| combined | 2.750 | −0.420 | 1.835 | +0.623 |
| diversity | 2.777 | −0.448 | 1.491 | +0.967 |
| pareto | 3.141 | −0.811 | 1.946 | +0.512 |

`vs_random` = random − strategy (positive = strategy better), for both
metrics. Dataset 190 obs / 41 proteins / 31 publications; same
component partitions and budgets across strategies within each seed.

## 2. Stability assessment

**The knowledge-gap advantage is not established.** Reasons, in
order of severity:

1. **Three seeds, no retained dispersion.** Only per-strategy means
   survive in transcribed outputs; per-seed paired differences (the
   correct unit — same seed ⇒ same partition/budget) are not in this
   repo. With n=3 seeds, no interval can exclude zero honestly.
2. **Final-MAE/AUC disagreement inside strategies.** Every strategy
   beats random on AUC, yet five of eight finish *worse* than random
   on final MAE. Learning-curve shape vs endpoint genuinely differ
   here; cherry-picking the favourable metric per strategy would be
   exactly the undisclosed-flexibility failure this simulator was
   built to prevent. Both metrics must be reported together (as in
   §1) in any rerun.
3. **Tiny independent pool.** 41 proteins / 31 publications under
   component-disjoint partitioning leaves few independent components;
   seed resampling shuffles partitions but cannot create independent
   evidence. Effective sample size is closer to the component count
   than to 190.
4. **Surrogate dependence.** Curves come from the simulator’s
   internal surrogate machinery on descriptor/condition features —
   the same feature class that showed R² ≤ 0 in supervised grouped
   evaluation. Relative strategy effects may not transfer to
   embedding-feature surrogates (untested; see
   [REPRESENTATION_EXPERIMENTS.md](REPRESENTATION_EXPERIMENTS.md)).

What *can* be said: the simulator is estimable on real data (not
`inconclusive`), the machinery ran end-to-end (27 persisted
evaluations), and AUC ordering uniformly favouring non-random
strategies is a weak directional signal worth a properly powered
rerun — nothing stronger.

## 3. Prescribed rerun (host with DB)

```bash
# Same budgets/partitions, 10 seeds; means AND per-seed paired deltas:
enzyme-x active-learning benchmark --target tpa_release \
  --seeds 42,43,44,45,46,47,48,49,50,51
enzyme-x active-learning history --target tpa_release   # per-evaluation records (if DB retained)
```

Analysis requirements for the rerun report:

- paired per-seed differences vs random for final MAE **and** AUC
  (mean, sd, sign count) — no strategy promoted unless its paired
  interval excludes 0 on the pre-declared primary metric;
- component-level bootstrap (resample publications/clusters, not
  rows) for interval estimates;
- identical budgets verified per seed from persisted records;
- primary metric declared *before* running (recommendation:
  final MAE; AUC secondary) — both printed regardless.

## 4. Status

Historical benchmark: **preserved, reassessed, not promoted.**
`knowledge_gap` = best recorded means on both metrics; superiority
**inconclusive** pending the §3 rerun. No acquisition default in the
product was changed on the basis of 3 seeds.
