# PROTOCOL — versioned dataset artifacts (WP1, pre-registered)

**Registered:** 2026-12-28, before any artifact was produced. **Status:** export/verify machinery
implemented and verified on a *synthetic* corpus; the real `tpa_release` export is **blocked**
(no database, no ESM-2 vectors and no network in the environment where this was written — see
`docs/science/WP1_REPRODUCIBILITY_REPORT.md`).

Purpose: make a trained-on dataset a *file*, not a DB row — so a reviewer can check, months later
and on another machine, that a reported number refers to these exact rows, this exact feature
block and this exact embedding revision.

## 1. What is exported (fixed now)

For one `PredictionDataset` row, into one directory:

| File | Content | Format |
|---|---|---|
| `dataset.npz` | `y`, `row_index`, `conditions_numeric` (n×k float64), `descriptors` (n×m float64), `embeddings` (n×d float32, optional), plus each block's column names as unicode arrays | NumPy `.npz`, **`allow_pickle=False`**; no object arrays, ever |
| `observations.parquet` | one row per aggregated observation: ids, accession, publication(+year), sequence digest, cluster key, replicate group, `y`, canonical unit, raw endpoint/value/unit, conversion method, `has_embedding`, categorical conditions | Parquet (pyarrow). CSV fallback if pyarrow is absent — recorded in the manifest, never silently |
| `manifest.json` | schema id, creation time, package version, git commit, dataset id/version/checksum, counts, block shapes, **sha256 + byte size of every other file**, the exact reproduce command | JSON |
| `datasheet.md` | Gebru-style datasheet: motivation, composition, collection, preprocessing and unit rules, uses, distribution, maintenance, and an explicit *non-claims* section | Markdown |

## 2. Acceptance criteria (decided before implementation)

1. **Round trip:** `load_artifacts(dir)` returns matrices whose values equal the source rows'
   values bit-for-bit (float64 for blocks, float32 for embeddings) — asserted in
   `tests/integration/test_repro_artifacts.py`.
2. **Tamper evidence:** editing one byte of any file makes `verify_artifacts` fail with the file
   name in the issue list, and `load_artifacts` refuses to return data.
3. **No code execution on load:** every `.npz` is read with `allow_pickle=False`; a bundle
   containing an object array is rejected with an explicit message (tested).
4. **Format honesty:** if pyarrow is unavailable the table is CSV, the manifest says
   `"table_format": "csv"`, and the datasheet says so; there is no silent substitution.
5. **Provenance is incomplete, not invented:** fields the dataset does not carry (e.g. publication
   year, substrate crystallinity) are written as `unrecorded` — never imputed, never guessed.
6. **Synthetic bundles are marked:** a dataset with `is_synthetic=True` produces a datasheet whose
   first line says `SYNTHETIC — not a scientific dataset`, and the manifest carries
   `"scientific_use": false`.

## 3. Decisions that are *not* part of this protocol (unchanged gates)

- No eligibility gate is relaxed to make an export possible. A `not_eligible` dataset still
  exports (audit trail) but its manifest records `status: not_eligible` and the datasheet says it
  must not be trained on.
- The locked test partition lives on the *run*, not on the dataset, so a bundle cannot exclude it.
  The datasheet therefore states, in the non-claims section, that a bundle is the full dataset and
  that the frozen locked partition of any run must be re-derived from that run's seed and
  `--locked-test-fraction` — a bundle must never be used to evaluate a locked test by hand.
- Exported rows are never edited in place: a correction means a new dataset version and a new
  bundle.

## 4. Reproduce command (as shipped)

```bash
make repro-artifacts DATASET_ID=<dataset id> OUT=artifacts/tpa_release
# equivalently:
enzyme-x prediction data export-artifacts <dataset id> --out artifacts/tpa_release
enzyme-x prediction data verify-artifacts artifacts/tpa_release
```
