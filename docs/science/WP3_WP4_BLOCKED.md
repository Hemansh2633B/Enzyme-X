# WP3 / WP4 — blocked status report

**Date:** 2026-12-28 · **Branch:** `arena/33cb3ef5-enzyme-x`

Both work packages stop at their preconditions, as the task's stop condition requires. What was
delivered instead is the *gate* that decides WP3/T2, plus the exact commands that unblock each item.

## WP3 — reformulating the learning problem

| Item | Status | Why |
|---|---|---|
| T2 feasibility audit (how many proteins are variants of a shared parent) | **Implemented and tested** | `prediction/data/feasibility.py`, `enzyme-x prediction data variant-audit`, 6 tests |
| T2 itself (within-family variant ranking) | **Blocked pending the audit** | the audit needs sequences; this checkout has none (`proteins` table empty) |
| Within-publication / assay-block targets (centred or standardised per block) | **Not implemented** | needs the corpus to define blocks; implementing it blind would bake in assumptions the data must decide |
| Pairwise preference targets + Bradley–Terry model | **Not implemented** | same reason; also depends on T2 being feasible first |
| Substrate/assay descriptors first-class (crystallinity, morphology, particle size, pretreatment, loading, T, pH, time) with a completeness table | **Not implemented** | the completeness numbers must come from the database; inventing a schema without the strings is guesswork |
| Mixed-effects baseline (publication random intercept) | **Not implemented** | `statsmodels` is not a dependency; the publication-mean baseline (WP5) covers the "publication effect only" comparison until the corpus exists |

Run on a host with the corpus:

```bash
enzyme-x prediction data variant-audit --out variant_audit.json
# decision "feasible" -> T2 may be pre-registered; "infeasible" -> T2 is dropped (documented)
```

The audit's decision rule is fixed in the module docstring and asserted by tests: ≥3 parents with ≥5
variants each, spanning ≥3 publications, and ≥10 usable sequences; "identical" means ≥0.999 identity
so a single-residue mutant counts as a variant rather than a duplicate.

## WP4 — representation experiments on CPU

| Arm | Status | Why |
|---|---|---|
| E–H on the real `tpa_release` dataset (fold-local PCA/scaling; ridge, kernel ridge, BayesianRidge, kNN, GP on PCA, TabPFN if installable) | **Blocked** | no dataset, no embeddings in this checkout |
| Structure-derived features (Ser-His-Asp geometry, cleft volume/SASA, disulfides, surface charge) with a coverage report | **Blocked** | no structures, and `biopython`/structure sources are not reachable |
| One-feature-block-at-a-time ablation | **Not run on real data** | needs the above; the existing `scripts/multimodal_ablation.py` harness reports `not_eligible` on an empty DB (tested) |

**The WP5 result changes what WP4 should do first.** With 41 proteins and 1280-dimension vectors the
pipeline has no power for even a planted signal (recovery ρ = −0.163 at that width,
`WP5_STATISTICS_REPORT.md`). So the first WP4 experiment is not "which model head wins" but
**how few dimensions can carry the signal**, with the number of components chosen by inner CV:

```bash
# fold-local PCA width sweep, OOF only, no locked fraction:
for comps in 2 4 8 16 32 64; do
  enzyme-x prediction train --target tpa_release --configs C_embedding_only \
    --models ridge --strategy combined_strict --seed 42   # with the PCA width pinned to $comps
done
```

(Running that today would report `not_eligible` — the dataset does not exist here.)

## What is *not* claimed

No representation experiment, no variant ranking and no structure feature was run on real data.
Nothing in WP3/WP4 moves `EVIDENCE_STATUS.md` §8 or §9.
