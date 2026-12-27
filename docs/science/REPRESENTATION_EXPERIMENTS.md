# Representation Experiments (Sprint 8 protocol + status)

Question: **do ESM-2 embeddings improve leakage-safe prediction of
`tpa_release` over physicochemical descriptors and assay conditions?**
Historical answer so far: descriptors+conditions alone do not
generalise (grouped OOF R² ≤ 0 — see
[ENZYME_X_EVIDENCE_STATUS.md](ENZYME_X_EVIDENCE_STATUS.md) §4). The
embedding arms have **not yet been run on real data**: the recorded
dataset was built without `--embedding-model`, so no row carried an
embedding into training, even though 317 cached ESM2 vectors exist in
the Kaggle DB. This document fixes the exact experiment so the answer
is decidable on a host with the database, and records the Sprint 8
sandbox execution (blocked, honestly).

## 1. Configuration map (Sprint 8 arms → registry ids)

| Arm | Features | Registry config id(s) | Status |
|---|---|---|---|
| A | Mean/median baseline | models `dummy_mean`, `dummy_median` (any config) | Available; **must be beaten** |
| B | Descriptors only | `B_descriptors_only` / `cfg_descriptors_only` | Implemented |
| C | Conditions only | `A_conditions_only` / `cfg_conditions_only` | Implemented |
| D | Descriptors + conditions | `E_descriptors_conditions` | **Run historically: R² ≤ 0** |
| E | ESM-2 embeddings only | `C_embedding_only` / `cfg_esm2_only` (requires dataset embedding_model family `esm2`) | Implemented; not run |
| F | ESM-2 + conditions | `F_embedding_conditions` / `cfg_sequence_conditions` | Implemented; not run |
| G | ESM-2 + descriptors + conditions | `G_embedding_descriptors_conditions` | Implemented; not run |
| H | Structural (+ combos) | `D_structure_only` / `H_all` / `cfg_sequence_structure*` | Implemented; **blocked** — no verified structure features for the 41 proteins |

Models (existing catalogue only): `dummy_mean`, `dummy_median`,
`ridge`, `elastic_net`, `bayesian_ridge`, `huber`, `kernel_ridge`,
`svr`, `random_forest`, `extra_trees`, `hist_gradient_boosting`,
`voting_ensemble`; `catboost`/`xgboost` iff installed. **PLS is absent
from the catalogue** (Sprint 8 decision: not added — KernelRidge/SVR
cover the kernel hypothesis; fold-local PCA+ridge covers the latent
factor hypothesis). Dimensionality reduction is fold-local by
construction (`build_pipeline` fits PCA inside each training fold;
embedding coverage gate applies before any embedding config runs).

## 2. Protocol (pre-registered before touching the locked test)

1. **Dataset:** rebuild `tpa_release` with embeddings attached:
   `enzyme-x prediction data build --target tpa_release --embedding-model esm2-650m`
   (use the exact `model_name` whose 317 vectors are cached; record
   dataset id/version/checksum + `embedding_dim`). Aggregation:
   median (builder default; replicate groups already aggregated).
2. **Splits (headline order):** `combined_strict` (cluster ∪
   publication components — primary), `sequence_cluster`,
   `publication`. `chronological` only after publication-year recovery
   ([TPA_DATASET_FORENSICS.md](TPA_DATASET_FORENSICS.md) §3) with ≥3
   year groups. `random` diagnostic only, never headline.
3. **Locked test:** reserve once with a frozen seed
   (`--locked-test-fraction 0.15`) for the single confirmatory
   evaluation *after* model/config selection on OOF. Repeated-seed
   model comparison uses `--locked-test-fraction 0` (OOF only) so the
   locked partition never varies with seed-hunting. Evaluating the
   locked test is a separate explicit action
   (`--evaluate-locked-test`), taken once, reported whatever it shows.
4. **Seeds:** GroupKFold is deterministic; seed variation enters via
   locked-holdout/model randomness. Screen with seeds 42–46 (OOF,
   no locked fraction); confirm the winner once on the frozen locked
   split. (GroupKFold fold assignment itself does not reshuffle with
   seed — seed-CIs therefore reflect model/holdout variance, and
   fold metrics + per-group metrics must also be reported.)
5. **Transform:** identity primary (historical comparability);
   `log1p` as a pre-registered secondary arm (permitted for
   `tpa_release`) *iff* forensics confirms heavy right-skew. Chosen
   before seeing locked results.
6. **Success criterion (fixed now):** an embedding arm “helps” iff,
   under `combined_strict`, its OOF MAE beats **both** dummy baselines
   and arm D, with per-seed paired differences consistently signed
   (no seed where it loses to dummy_mean by more than it wins on
   average), and R² > 0. Anything less is “not established”.
7. **Reporting per run:** dataset id/version/checksum, config, model,
   strategy, seed, n obs/proteins/publications/clusters, OOF
   MAE/RMSE/R²/Spearman + fold summaries, conformal half-width,
   AD/domain coverage where stored. Every run is retained (incl.
   failures) via the existing run registry.

## 3. Exact commands (host with Kaggle DB + cached embeddings)

```bash
enzyme-x prediction data build --target tpa_release --embedding-model esm2-650m
enzyme-x prediction data list --target tpa_release

# Screening grid (OOF only; locked fraction 0):
for cfg in B_descriptors_only A_conditions_only E_descriptors_conditions \
           C_embedding_only F_embedding_conditions G_embedding_descriptors_conditions; do
  enzyme-x prediction train --target tpa_release --configs "$cfg" \
    --models dummy_mean,dummy_median,ridge,kernel_ridge,svr,random_forest,hist_gradient_boosting \
    --strategy combined_strict --seed 42
done
# Repeat winners across --strategy sequence_cluster/publication and seeds 43..46,
# then freeze ONE confirmatory run with --locked-test-fraction 0.15 --evaluate-locked-test.
enzyme-x prediction leakage-audit --target tpa_release --strategy combined_strict
```

Quick structure check (arm H gate): `cfg_structure_only` runs will
skip/report missing structure blocks until retrieval+verification for
the 41 proteins exists (AlphaFold/RCSB refs exist on some PAZy records;
sequence-correspondence verification is the gating step — see
[ENZYME_X_EVIDENCE_STATUS.md](ENZYME_X_EVIDENCE_STATUS.md) §8).

## 4. Sprint 8 execution record (this sandbox)

Executed 2026-12-27: `scripts/multimodal_ablation.py` (existing
harness: blocks alone + fused, dummy/Ridge/RF, sequence-cluster
GroupKFold) against the sandbox database → all targets
`not_eligible` (0 records), report written with explicit blockers.
**No representation experiment was run on real data in Sprint 8**
because neither the Kaggle DB nor its embedding artifacts exist in
this environment (see Evidence Status §1). No synthetic substitute
was run as science. The protocol above is the reproducible
configuration; §3 commands are the rerun.

## 5. Interpretation guardrails

- ESM2 provenance (large pretrained model) earns nothing: arm E must
  beat arm A on grouped OOF or the answer is “embeddings did not help
  here, on this dataset, with these heads”.
- 1280-dim embeddings on ≤190 rows: expect PCA/regularised heads to
  dominate raw 1280-dim ridge; the fold-local PCA path is mandatory,
  and `kernel_ridge`/`svr` results must be read against the same
  dummy baselines.
- If all arms remain R² ≤ 0 under `combined_strict`, the correct
  conclusion is dataset/representation insufficiency — next lever is
  data (more proteins/publications, year recovery, `mhet_release`),
  not more model complexity.
