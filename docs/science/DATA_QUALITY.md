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

## Real-data baseline: NOT YET MEASURED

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
