# TPA Dataset Forensics (`tpa_release`, Sprint 8)

Target: `tpa_release` (canonical unit mM, dimension molar_concentration;
permitted transforms identity/log1p). Dataset under investigation:
v1 `948bb0ac-4c2f-4d67-ae43-c51a6db930a6`, artifact checksum
`944960e9f82acd24804b2d8ddb36d03a527e3173f533c9180beb32f175f865c9`,
190 obs / 41 proteins / 31 publications, 190 replicate groups.
(Post-fix reruns rebuilt the dataset as `cc47fd8b…`; row-level
forensics must be re-run against whichever version is current — the
harness below always reports the dataset id/version/checksum it used.)

## 1. Evidence availability (read first)

| Evidence | Available in this repo? |
|---|---|
| Aggregate build stats (counts, exclusions sample, checksum) | Yes — transcribed in PR #21 docs |
| Row-level dataset artifact (`dataset.json.gz`) | **No** (Kaggle working dir only) |
| Per-row target distribution / duplicates / extremes | **No** — blocked until artifact/DB access |
| Exclusion *reasons* distribution (full) | Partial — top reasons sampled in session output; full list lives in dataset manifest |
| Database (experiments/proteins/publications) | **No** |

Consequence: this report records (a) everything establishable from the
retained aggregates, (b) precise hypotheses the aggregates imply, and
(c) the exact reproducible procedure (`scripts/tpa_forensics.py`) that
produces the row-level report on any host holding the database. No
row-level number is invented here. Sprint 8 executed the harness
against this sandbox’s empty DB: `status: blocked_no_dataset` (honest
empty result, verified by unit test).

## 2. What the aggregates establish

### 2.1 Exclusion anatomy (203 exclusions)

Builder governance removed 203 candidate rows before modelling.
Sampled reasons from the recorded build output:

- `substrate_not_supported:PBAT` — repeated. Correct by governance:
  PBAT is not a supported PET-polymer substrate for this target;
  TPA measured on PBAT must not enter a PET `tpa_release` model.
- `unknown_unit:*` — e.g. `mmol/mol enzyme`, `mg TAeq h^-1 mg enzyme^-1`,
  `mg`, `µmol/mL`. These are dimensionally incompatible with canonical
  mM concentration (rates/per-enzyme quantities are *different
  endpoints/dimensions*, correctly not converted by guessing).
- `dimension_mismatch` — reported unit dimension ≠ target dimension.
- `non_numeric_or_missing_value` — categorical/missing results.

Audit trail requirement: every exclusion already carries
`experiment_id`, `reason`, `endpoint`, `protein_id` in the dataset
manifest. Any future unit-conversion addition must extend the
governed converter (with unit tests on the exact string) and rebuild a
**new dataset version** — never edit rows in place.

### 2.2 Scale/shape signals implied by modelling results

- Ridge OOF R² −78.7 (`sequence_cluster`) with fold-mean R² −29,264
  (std 63,821) vs MAE fold-mean 19.0 (std 29.2): extreme fold-to-fold
  instability concentrated in a few folds — consistent with a small
  number of very large target values and/or high-leverage descriptor
  outliers dominating squared-error fits. **Hypothesis, not finding:**
  the row-level harness must report the target quantiles and Tukey
  flags (§4) before any transform decision. `log1p` is permitted for
  this target and is the principled candidate *if* skew is confirmed —
  chosen by protocol (pre-registered), not by test performance.
- Spearman ρ ≈ 0.26–0.41 (positive) while R² < 0 for the same runs:
  weak rank signal with poor calibration/scale — models order
  proteins somewhat better than chance under grouped splits but
  predict magnitudes badly. Rank-based prioritisation claims would
  still need the locked/confirmatory protocol in
  [REPRESENTATION_EXPERIMENTS.md](REPRESENTATION_EXPERIMENTS.md).

### 2.3 Identity anomalies already observed live

- PAZy entries 21 and 153 share UniProt accession `Q6A0I4` with
  **different sequences** (262 vs 263 aa, different MD5). Protein
  identity in this corpus is therefore not safely keyed by accession
  alone; sequence digest must be part of identity (the dataset rows
  carry `sequence_sha256` — the forensics harness cross-tabulates
  accession↔digest to enumerate exactly this class).
- Duplicate-accession handling now records an annotation conflict and
  keeps the first owner (`39d4dea`); the losing entry keeps its own
  sequence under its PAZy id.

### 2.4 Completeness (known)

- Corpus-wide condition presence (all targets): temperature 11,823 /
  pH 11,538 / duration 11,491 / enzyme concentration 7,249 of 12,201.
  `tpa_release`-subset completeness was not retained — harness output.
- `cond_dispersity_mw_mn`: entirely missing in the trained folds
  (imputer skipped it with warnings). Feature is dead weight for this
  dataset until PAZy records carry dispersity.
- Publication years: **missing for all 190 rows**. PAZy assay import
  stores publications by DOI without year metadata, and the builder
  propagates `publication_year` only when present.

## 3. Publication-year / bibliographic recovery

The 31 dataset publications are identified by DOI in the `publications`
table. Recovery path (genuinely available metadata only):

1. List DOIs with missing year:
   `scripts/tpa_forensics.py` emits `dois_missing_publication_year`.
2. Resolve each DOI against Europe PMC / Crossref metadata
   (existing Europe PMC adapter; DOI→record), capturing
   `publication_year`, title, authors into `Publication` via the
   ingestion upsert (fill-if-missing; conflicts recorded, never
   overwritten silently).
3. Human-verifiable spot-check: sampled DOIs cross-checked against
   publisher landing pages during the recovery run.
4. Rebuild the dataset as a **new version**; only then is chronological
   splitting admissible (and only if ≥3 independent year-groups with
   enough proteins survive — §6 of the evaluation protocol).

Until step 2 completes on a host with the DB, years stay missing.
Sprint 8 sandbox has no DB and no DOI list beyond counts, so **no year
was recovered here** — recorded as blocked, with the harness emitting
the DOI worklist wherever the DB exists.

## 4. Row-level procedure (reproducible)

```bash
# On a host holding the Kaggle database (ENZYME_X_DATABASE_URL set):
PYTHONPATH=src python3 scripts/tpa_forensics.py \
  --target tpa_release --out tpa_forensics_report.json
```

The report contains, per dataset version/checksum:

- target distribution (min/Q1/median/Q3/max/mean/sd, zeros/negatives);
- Tukey extreme flags with `experiment_id`, accession, raw value/unit
  (flagged for provenance review — **never auto-discarded**);
- measurements-per-protein and per-publication count distributions;
- duplicate signatures (protein+publication+raw endpoint/unit/value+
  condition fingerprint) surviving replicate aggregation;
- unit-conversion table (`unit_raw → unit_canonical`, method, count);
- condition completeness + categorical value counts (incl.
  `material_form`, `morphology` — the class that broke training);
- descriptor completeness (worst-first);
- accession↔sequence-digest anomalies (multi-sequence accessions,
  shared digests);
- sequence-cluster size distribution;
- embedding/structure coverage counts;
- DOIs missing publication year (recovery worklist, §3).

Extreme-value governance: a flagged row is investigated against its
`experiment_id` provenance (source location, raw unit conversion,
replicate group). Corrections require an audit-trailed new dataset
version; performance-motivated removal is prohibited.

## 5. Open forensics questions (blocked on artifact access)

1. Target skew/outlier structure behind ridge fold instability (§2.2).
2. Per-protein measurement concentration (singleton-heavy? top-heavy?).
3. Duplicate/near-duplicate observations across publications
   (same protein+conditions republished).
4. Unit-conversion correctness sample (µM→mM paths, `value_raw` vs `y`).
5. Sequence-cluster sizes: 41 proteins → how many independent clusters?
6. Material/condition completeness within the 190 (corpus numbers in
   §2.4 are not denominator-correct for this subset).

## 6. Status

Aggregate forensics: **complete** (this document). Row-level forensics:
**blocked** — dataset artifact/DB absent from repo and sandbox;
harness delivered, unit-tested (pure summariser + honest-empty CLI),
ready to run unchanged wherever the Kaggle database lives.
