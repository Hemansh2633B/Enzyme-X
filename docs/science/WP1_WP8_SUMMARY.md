# Science push 2026-12-28 — index and per-WP summaries

Branch `arena/33cb3ef5-enzyme-x`, five commits (`33d395e` WP1, `b68f4e4` WP2, `b4dd82b` WP5,
`42c869d` WP3-gate + WP8; plus the earlier `fb0e3b7`). Protocol-first: every protocol document was
committed before its experiment ran.

**Environment, stated once:** no PAZy corpus (0 experiments in `data/enzyme_x.db`), no ESM-2
vectors, no GPU/torch, no outbound access to UniProt, the model hub or any bibliographic API. So
three work packages could be *executed* (on synthetic data where a real corpus was missing, always
labelled), and four are blocked with named preconditions. Not one number below is fabricated, and
"not run" means not run.

| WP | Outcome | Report |
|---|---|---|
| 1 Reproducibility | bundles + pinning + UniProt triage shipped; bundle executed on synthetic data; **real bundle blocked** | `WP1_REPRODUCIBILITY_REPORT.md` |
| 2 Endpoint recovery | audit + unit dimensions + 1 new target + relative activity shipped; **real audit blocked** | `WP2_ENDPOINT_RECOVERY_REPORT.md` |
| 3 Reformulation | T2 feasibility gate shipped and tested; **T2 blocked on the gate's input** | `WP3_WP4_BLOCKED.md` |
| 4 Representation (CPU) | **blocked** — no dataset/embeddings; WP5 changes what to do first | `WP3_WP4_BLOCKED.md` |
| 5 Statistics | **executed** on synthetic data: controls, sensitivity, power | `WP5_STATISTICS_REPORT.md` |
| 6 Autonomous loop | **blocked** — no corpus, no network, no key, no annotator | `WP6_WP7_BLOCKED.md` |
| 7 Candidate generation | **blocked** — no InterPro/Pfam access; nothing hard-coded | `WP6_WP7_BLOCKED.md` |
| 8 Honesty & docs | `EVIDENCE_STATUS.md` §15 + `NEXT_EXPERIMENTS.md` | this file |

---

## WP1 — reproducibility (10 lines)

1. `enzyme-x prediction data export-artifacts <dataset> --out DIR` writes `dataset.npz`
   (`allow_pickle=False`), `observations.parquet`, `manifest.json` (sha256 per file) and a datasheet.
2. Executed on a labelled synthetic `tpa_release` build: npz 6195 B, datasheet 2891 B, parquet
   19387 B, `bundle verified`.
3. Tamper → `checksum mismatch for observations.parquet`; a pickled npz is refused by name; CSV
   fallback is declared in the manifest, never silent.
4. Manifest records `unrecorded: ["publication_year"]` — absent fields are named, not imputed.
5. `make repro-artifacts` / `make repro-pins`; `--json` everywhere.
6. Revision pinning: hex commits only, `latest`/branches/tags rejected,
   `ENZYME_X_PROTEIN_REQUIRE_PINNED_REVISION=1` refuses to embed unpinned.
7. The three ESM-2 pins ship **null** — no hub access, and a fabricated hash is worse than none.
8. CPU backends (35M/150M) already existed and store per `(model_name, model_revision)`; verified,
   not rebuilt.
9. `enzyme-x sources uniprot-diagnose` classifies failures; run here it returned `blocked_network`
   (local TLS block) and explicitly *not* evidence about UniProt.
10. **Not run:** the real `tpa_release` bundle; the Kaggle-era 500s were not reproduced.

## WP2 — endpoint recovery (10 lines)

1. `enzyme-x prediction data endpoint-audit` answers per endpoint string: records, dimension,
   mapping/reason, advisory proposal, requirement.
2. Ran on 26 synthetic rows carrying the exact strings from the forensics doc; empty DB says "no
   experiments" instead of passing.
3. `µmol/mL` → mM (factor 1.0) — the one genuinely molar `unknown_unit` string.
4. `mmol/mol enzyme`, `mg TAeq h^-1 mg enzyme^-1`, bare `mg` are now **named** dimensions and refused
   with `non_convertible_unit:<unit>`.
5. New governed target `aromatic_release_total` (mM) only for endpoints that state a sum.
6. `TPA and MHET concentration` still maps to nothing — tested in both directions.
7. `melting_temperature` / `optimal_temperature` registered but disabled pending the real audit.
8. `relative_activity`: value ÷ reference in the same publication+assay+condition block, reference
   by sequence identity (0.999 = the reference itself), named refusals, reference list ships empty.
9. `pet_mass_loss` gains `weight_loss` / `conversion %` aliases (a new dataset version, not an edit).
10. **Not run:** the 4,975 / 6,020 recovery counts — they need the database.

## WP3 — reformulation (10 lines)

1. Shipped the gate that decides T2 instead of guessing: `variant-audit`.
2. Identity families → variants per parent → publications spanned → `feasible|infeasible|
   insufficient_data`.
3. Rule: ≥3 parents × ≥5 variants, ≥3 publications, ≥10 sequences (fixed, tested).
4. 0.999 identity means "the same protein", so a single-residue mutant counts as a variant — the
   first draft used 0.99 and silently called every single mutant a duplicate.
5. On synthetic families the gate returns `feasible` (3 parents, 30 pairs, 3 publications).
6. On unrelated enzymes it returns `infeasible`, on 2 sequences `insufficient_data`.
7. Duplicate sequences are not counted as variants.
8. **Not run:** the real decision (no sequences here).
9. **Not implemented:** block-centred targets, pairwise Bradley–Terry, descriptor completeness,
   mixed-effects baseline — all need the corpus to define blocks honestly.
10. Do these only after the gate says `feasible`; otherwise T2 is infeasible and that is the result.

## WP5 — statistics that can detect "nothing" (10 lines) — the only *measured* result

1. Within-block Spearman/Kendall/top-k/NDCG@k + MAE/RMSE (pooled R² demoted), cluster bootstrap,
   grouped permutation test, five baselines.
2. Positive control **passed**: within-block ρ = 0.330 vs planted 0.6, permutation p = 0.00498
   (null mean 0.006).
3. Negative control **passed**: shuffled labels ρ = 0.093, R² = −0.033, p = 0.0995.
4. Sensitivity vs width (3 seeds each): ρ = 0.395 (4 dims) → 0.370 (8) → 0.236 (16) → 0.076 (32) →
   −0.073 (64) → −0.163 (1280).
5. At the real corpus's shape (41 proteins × 1280 dims) the pipeline is **blind to a planted signal**.
6. Therefore the historical "R² ≤ 0" is design-limited, not a pipeline bug — measured, not assumed.
7. Power for within-block ρ = 0.3 at 80 %: 0.17 at n=20, 0.67 at 41, **1.00 at 90** → ≈90 proteins.
8. A deliberately blind design must fail the positive control — asserted, so the control cannot lie.
9. One criterion was amended (negative control made significance-based) and the amendment, with the
   run that motivated it, is in the protocol.
10. **Not run:** real-data controls (no predictions exist). No claim about PET hydrolases.

## WP8 — honesty (10 lines)

1. `EVIDENCE_STATUS.md` §15: status table with evidence links for every WP.
2. One new interpretive statement (design-limited sensitivity) — nothing moved out of "unverified".
3. Blocked reports for WP3/4 and WP6/7 name the precondition and the exact unblocking command.
4. `NEXT_EXPERIMENTS.md`: cheap-now, then server-scale, then five HPC experiments, then wet-lab only.
5. WP6 claim-extraction template/scorer and WP7 `discover` were **not** shipped as shells.
6. The cassette recorder needs one live capture per provider; fixtures remain the honest mechanism.
7. No gold label exists; no LLM was called; no candidate was generated.
8. The locked test was not touched; no gate was relaxed; no row was edited in place.
9. Gates: ruff clean, mypy 400 files, **1388 passed / 53 skipped**.
10. CI status for these five commits was not observed (no workflow run registered yet at push time).

---

## The five highest-value experiments once HPC (or a big network window) exists

1. **Pinned-revision embeddings across model sizes (8M→3B) for every sequenced protein**, then the
   real WP5 width sweep — answers "do embeddings help?" once, honestly.
2. **Structure-derived feature block at scale** (AlphaFold/RCSB + verified sequence correspondence:
   Ser-His-Asp geometry, cleft volume/SASA, disulfides, surface charge) with a coverage report and a
   one-block ablation.
3. **Masked-marginal variant proposals** over active-site neighbourhoods, scored against a
   held-out wet-lab panel — the first experiment needing compute *and* new measurements.
4. **Cross-family discovery** from InterPro/Pfam (no memorised accessions) → motif filters → identity
   clustering → WP5-metric ranking with AD flags, output as hypotheses only.
5. **Frozen-protocol locked-test replication** on the enlarged (≈90-protein) corpus, evaluated once —
   the only path by which any predictive claim becomes admissible.
