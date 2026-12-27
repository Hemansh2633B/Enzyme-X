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
