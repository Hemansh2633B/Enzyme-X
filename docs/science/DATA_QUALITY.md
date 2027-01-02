# Data Quality

## PAZy v4.2 (Phase 1 corrections, verified)

Official-schema defects found and fixed in the importer (see
`INITIAL_AUDIT.md` for the full list): measurements keyed by
`metric_type`/`analyte` were dropped (official example yielded 0); assay
`substrate` ignored; `form` misused as material category; chemistry and
detection-method shapes mishandled; uncertainty/replicate/digitisation
metadata unmodelled; categorical-only results dropped; unknown fields
silent. All are now preserved with warnings, and the official example +
empty template are regression fixtures (`tests/unit/test_pazy_v42.py`).

Endpoint discipline: total soluble products ≠ TPA ≠ MHET ≠ mass loss.
Polymer-target eligibility still requires `material_category=polymer`
(downstream target registry), so oligomer/monomer/model-substrate
evidence stays separately identifiable and never trains polymer targets.

## Dataset audit (Phase 2 tooling)

`enzyme-x datasets audit` (`datasets/audit.py`) reports, for stored
EXPERIMENTAL records: totals, numeric vs categorical-only, digitised
count, uncertainty coverage, distinct proteins/publications, per-target
polymer eligibility, and condition-feature missingness (temperature, pH,
duration, enzyme concentration, crystallinity, Mw). Missing ≠ zero and
missing ≠ imputed — sparsity is reported as a first-class fact.

Fixture-verified example (legacy test fixture, 3 records): polymer 2 /
oligomer 1; `mhet_release` polymer-eligible = 0 (oligomer) as required;
crystallinity/Mw missing 3/3 — reported, not filled.

## Real-data baseline: MEASURED INSUFFICIENT (Sprint 1)

`scripts/baseline_evaluation.py` run 2026-12-27: all targets
`not_eligible` with 0 records (gates 30/10/3/3 unmet; gates not relaxed).
Detail: `docs/science/REAL_DATA_BASELINE.md`.

## Real-data baseline: NOT YET MEASURED (superseded above)

This sandbox cannot reach `pazy.eu` (network allowlist), so no real
counts of PET polymer observations/proteins/publications/clusters are
stated anywhere in this project. Establish them on a networked host:

```bash
enzyme-x datasets import-pazy-assays --download
enzyme-x datasets audit
```

Rebuild (do not patch) any dataset created before the Phase 1 fix.

## Material-aware features

Material/condition fields now survive first-class (substrate_properties /
conditions JSON + typed core columns): polymer architecture, form,
morphology, crystallinity, Mw/Mn/dispersity, thickness/particle size/
surface area, pretreatment steps, enzyme loading/preparation, substrate
loading, reaction volume, agitation, buffer, detection method. Feature
availability/provenance travels with each dataset build; downstream
condition extraction keeps missing values missing.

## Sprint 1: per-target audit (Task 3)

`enzyme_x.datasets.audit.audit_by_target()` (also exposed via
`enzyme-x datasets audit` and `GET /api/v1/datasets/audit` as
`by_target`) reports, **per registered target**: raw measurement count,
numeric count, eligible PET-polymer count, distinct proteins /
publications / sequence clusters (clusters computed only when sequences
are present, otherwise explicitly unavailable), conditions and material
metadata availability, missing-value percentages, unit-compatibility
counts with reasons (`prediction.data.units.convert`), duplicate
observations, conflicting-value groups with examples, and evidence
completeness (uncertainty / replicates / reported-or-categorical /
digitisation-known / source-location / complete core conditions).
Oligomer/monomer/model-substrate measurements matching a target endpoint
are counted separately (`non_polymer_categories_separated`) and never
used as polymer labels or negatives.

Measured on fixtures: legacy fixture → `mhet_release` raw 1 (oligomer),
eligible 0; official v4.2 example → 0 raw for all three polymer targets
(total-soluble-products is a distinct endpoint). See
`docs/science/REAL_DATA_BASELINE.md` for the (currently empty) real-data
baseline and exact gate reasons.

## Unit semantics v3 (2027-01-01)

New prediction datasets use `exp-conditions-v3`. Raw values and raw units remain beside every
normalized field; missing or unknown-unit values stay `None` and carry an exclusion/reason where
applicable. No standard condition, molecular weight, duration, loading, percentage or zero is
imputed by the extractor.

| Canonical field | Meaning / unit |
|---|---|
| `enzyme_loading_mg_ml` | enzyme loading in mg/mL |
| `enzyme_loading_molar_mm` | enzyme loading in mM |
| `substrate_loading_mass_mg_ml` | substrate loading in mg/mL |
| `substrate_loading_molar_mm` | substrate loading in mM |
| `substrate_loading_percent` | explicitly reported percent loading |
| `crystallinity_percent` | crystallinity in percent; generic unitless values stay missing |
| `particle_size_um`, `thickness_um` | length in µm |
| `mw_da`, `mn_da` | molar mass in Da (numerically g/mol) |
| `surface_area_m2_g` | specific surface area in m²/g |
| `degree_of_polymerization` | reported degree of polymerization |

`enzyme_loading_dimension` and `substrate_loading_dimension` are categorical provenance features.
For µmol/mL, the stable `method_id` is `micromolar_per_ml_to_millimolar`; method provenance
explicitly records `µmol/mL = mmol/L = mM` in both `method` and `method_description`. Mass and molar columns coexist
deliberately; a governed molar→mass enzyme derivation can populate
both, while the source dimension and both conversion methods remain recorded. The deprecated
`enzyme_loading_normalized` and `substrate_concentration_normalized` aliases are not matrix features.

The only cross-dimension target conversion is mass concentration → molar concentration with a
fixed analyte molar mass in the target registry:

- TPA: `166.13 g/mol`; MHET: `194.18 g/mol` (C10H10O5).
- `mM = (mg/mL × 1000) / molar_mass_g_mol`; the method is
  `mass_to_molar_via_molar_mass_<value>`.
- Enzyme molar→mass loading additionally requires the protein's descriptor-derived MW:
  `mg/mL = mM × MW_Da / 1000`. Without that MW, the mass field stays missing.
- Length, molar-mass and specific-surface-area conversions remain within their dimensions. Short
  spellings such as `nm`/`mm`/`um`/`m` require an explicit physical dimension when ambiguous;
  legacy molar behavior is not silently replaced.

Rate targets are alternative datasets derived from one base endpoint, never blended:

| Rate target | Formula | Required prerequisites |
|---|---|---|
| `tpa_release_rate` | `tpa_release_mM / duration_hours` | duration > 0 |
| `tpa_per_enzyme_rate` | `tpa_release_mM / duration_hours / enzyme_loading_mg_ml` | duration > 0 and mass loading > 0 |
| `mhet_release_rate` | `mhet_release_mM / duration_hours` | duration > 0 |
| `pet_mass_loss_rate` | `pet_mass_loss_percent / duration_hours` | duration > 0 |

Missing prerequisites exclude with `missing_duration_for_rate` or
`missing_enzyme_loading_for_rate`; non-positive values use explicit invalid-prerequisite reasons.
Each row and manifest records `derived_from_target`, `derivation_formula`, the base normalized value,
and prerequisite values. Eligibility gates remain ≥30 observations, ≥10 proteins, ≥3 publications
and ≥3 clusters.

The conditions block also includes row-wise `cond_derived_*` features: `log_duration_hours`,
`log_enzyme_loading_mg_ml`, `enzyme_exposure_mg_ml_h`, `enzyme_per_substrate`,
`substrate_per_enzyme`, `temp_duration`, `ph_minus_pi`, `crystallinity_surface_proxy`, and
`log_particle_size_um`. They use no fitted statistics; missing/zero/negative guards are explicit.

For new training runs, TPA and MHET default to `log1p`; metrics are computed after inverse
transformation to the original scale, with negative inverse predictions clipped to zero. This does
not rewrite historical Sprint-8 results or evaluate a locked test. v2 mixed-dimension condition
builds are not comparable to v3 builds; v2 artifacts remain readable through the governed fallback.
