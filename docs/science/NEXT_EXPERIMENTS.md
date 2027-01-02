# Next experiments — what is cheap now, and what needs HPC or wet lab

Written 2026-12-28 at the end of the WP1–WP8 pass. Ordered by value per unit of resource. Every
entry names its precondition, so nobody starts an item whose data does not exist yet.

## A. Cheap, no new hardware — do these first (a laptop with the corpus)

1. **Endpoint audit on the real corpus.** `enzyme-x prediction data endpoint-audit --out
   endpoint_audit.json`. Decides, per endpoint string, what the 4,975 + 6,020 discarded records
   actually are. Precondition: database.
2. **T2 feasibility gate.** `enzyme-x prediction data variant-audit`. If `feasible`, pre-register T2
   (within-family variant ranking, grouped by publication); if not, record `T2 infeasible` and skip it.
   Precondition: protein sequences.
3. **Claim-extraction annotation kit.** The offline blank template, guideline, and scorer are now
   shipped (`WP10_ANNOTATION_KIT.md`). Live selection of ~30 reproducibly-selected OA papers and human
   gold labels still need a human annotator and provider access; the scorer was tested only on synthetic
   fixtures.
4. **Publication-year recovery** for the 31 DOIs (fill-if-missing, conflicts recorded), rebuild as a
   new dataset version, then — only if ≥3 year groups survive — enable the chronological split.
   Precondition: DOI worklist + Crossref access.
5. **Dimension sweep before model sweep.** With 41 proteins × 1280 dims the pipeline is blind
   (WP5). Sweep fold-local PCA width (2…64) with one regularised model, OOF only. The answer is a
   *dimension* number, not a model name.
6. **Pin the three ESM-2 revisions** (`enzyme-x models pin …`), then re-embed so the artifacts are
   reproducible.

## B. Needs a modest server or a few weeks of curation (no cluster)

7. **Grow the corpus to ≈90 proteins per target** — the measured 80 %-power requirement for a
   within-block ρ of 0.3 at the width where the pipeline works (`WP5_STATISTICS_REPORT.md`). This is
   curation and governance work, not compute.
8. **Substrate/assay descriptor completion** (crystallinity, morphology, particle size, pretreatment,
   loading) with a per-feature completeness table per target — the highest-leverage *feature* work,
   because it attacks protocol heterogeneity that currently dominates the variance.
9. **Record/replay cassettes** for Europe PMC, Crossref, OpenAlex, PubMed: one live capture each,
   then replay in tests. Precondition: network.
10. **A budget-capped advisory LLM run** with token/cost logging, compared against the deterministic
    extraction. Precondition: API key + explicit cap.

## C. Needs HPC / GPU — the five highest-value experiments once a cluster exists

1. **Full-corpus ESM-2 embeddings at a pinned revision, per model size** (8M/35M/150M/650M/3B) over
   every sequenced protein, stored per `(model_name, model_revision)` — then re-run the WP5 width
   sweep with real embeddings. This answers "do embeddings help?" once, properly.
2. **Structure-derived features at scale**: AlphaFold/RCSB retrieval + verified sequence
   correspondence, then Ser-His-Asp geometry, cleft volume/SASA, disulfide count, surface charge for
   every protein, with a coverage report and a one-block-at-a-time ablation.
3. **Masked-marginal variant proposal sweep** over active-site neighbourhoods (ESM-2 650M, CPU-heavy
   but GPU-cheap), scored against a held-out wet-lab panel — the first experiment that needs both
   compute *and* new measurements.
4. **Cross-family discovery at scale**: InterPro/Pfam family retrieval, motif filters, identity
   clustering, then ranking with the WP5 metrics and the AD flags — output as *hypotheses* only.
5. **Power-calibrated replication of the whole locked-test protocol** on the enlarged corpus, once,
   with the partition frozen beforehand — the only route by which any predictive claim becomes
   admissible.

## D. Needs wet-lab evidence — never substitutable by compute

* Any statement that a proposed variant actually hydrolyses PET (rates, crystallinity dependence,
  product spectrum).
* Calibration of predicted magnitudes (so the dossier can move from *rank-only* to *calibrated*).
* Validation of relative-activity references across publications.

## Standing rules that must not bend

Gates are not relaxed; the locked test is not evaluated without a frozen protocol; computational
predictions are never labels; a correction is a new dataset version; exclusions are never
performance-motivated; LLM output is advisory and only stages candidates.
