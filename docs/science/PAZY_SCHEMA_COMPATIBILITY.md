# PAZy Schema Compatibility (Sprint 1, Task 2)

Parser: `src/enzyme_x/datasets/importers/pazy_assays.py`
(`pazy-assay-v4.2-1`), validated against the **official populated v4.2
example** and **empty template** (vendored verbatim as
`tests/fixtures/pazy_assay_example_v4_2.json` /
`pazy_assay_empty_template_v4_2.json`, retrieved 2026-12-27) plus the
pre-existing simplified legacy fixture (`pazy_assays.json`), which still
parses identically (backward compatibility).

## Field mapping (official v4.2 → Enzyme-X)

### Record level

| PAZy v4.2 field | Parser handling | Storage |
|---|---|---|
| `schema_version` | dataset version (must be present; parser version recorded) | `ExperimentRecord.dataset_version`, `raw_payload.schema_version` |
| `protein_id` (int) | `protein_source_id` | stub-protein identity iff id/accession exists |
| `protein_name` | `protein_name` | protein stub name |
| `synonyms[]` as objects `{name, synonym_type, source_doi, source_database}` | names extracted to `raw_payload.synonym_names`; full objects preserved | `raw_payload.synonyms` |
| `literature_doi` | normalized DOI | `publication_doi` → Publication row |
| `reference_role` | typed field | `experiments.reference_role` |
| `supporting_types[]` | typed list | `experiments.supporting_types` |

### Assay level

| PAZy field | Handling |
|---|---|
| `substrate` (e.g. `"PET"`) | authoritative substrate; abbreviation resolved via known-polymer map; falls back to material fields (legacy) |
| `is_representative`, `representative_group` | typed columns |
| `material.*` | **all** fields preserved verbatim in `substrate_properties` (incl. `reported_name`, `polymer_architecture`, `degree_of_polymerization(_reported)`, `form`, `morphology`, `crystallinity_percent`, `mw/mn_value+unit`, `dispersity_mw_mn`, `molecular_weight_reported`, `supplier`, `thickness/particle_size/surface_area value+unit`, `dimensions`, `pretreatment`, `pretreatment_steps[]`) |
| `material.material_category` | **only** explicit category used (`polymer/oligomer/monomer/model_substrate`); `form` (film/powder) is a physical presentation, never a category — name-text inference is a labelled fallback emitting a parser warning |
| `conditions.*` | preserved verbatim in `conditions` JSON; typed columns for temperature/pH/duration/enzyme concentration; remaining fields (`enzyme_amount_*`, `enzyme_preparation`, `enzyme_features`, `substrate_amount_*`, `substrate_concentration_*`, `reaction_volume_*`, `agitation_*`, `buffer`, `additional_conditions`, `temperature_reported`) retained for feature extraction |
| `degradation_chemistry[]` (list of `{reaction_type, bond_type, evidence_level, reported_description, evidence_source, evidence_location}`) | preserved in raw payload; legacy dict `{products:[...]}` still read for `degradation_products` |
| `detection_methods[]` (`{method, role}` objects or legacy strings) | structured text e.g. `"HPLC (quantitative)"` in `assay_method` |
| `evidence {source, location}` | `SourceLocation.locator` (+ legacy section/table/figure/page fields) |

### Measurement level — endpoint disambiguation (explicit)

Official measurements carry `metric_type` + `analyte` (no `endpoint` key).
`derive_endpoint()` resolves:

| metric/analyte | Derived endpoint | Polymer target? |
|---|---|---|
| analyte contains TPA (not MHET) | `tpa_concentration` | `tpa_release` if polymer material |
| analyte contains MHET (not TPA) | `mhet_concentration` | `mhet_release` if polymer material |
| analyte contains both TPA and MHET | generic `metric:analyte` | **none** — ambiguous, excluded downstream, never guessed |
| mass + loss | `mass_loss_percent` | `pet_mass_loss` if polymer |
| total soluble … products | `total_soluble_pet_products_concentration` | **none** (distinct endpoint, no target) |
| legacy `endpoint` key | verbatim | per target registry aliases |

Measurement metadata preserved in typed columns: `qualifier`,
`categorical_result`, `reported_result`, `uncertainty_value`,
`uncertainty_type`, `replicate_n`, `replicate_n_reported`,
`value_is_digitized`. Categorical-only results (numeric value null) are
kept as text (`value_text`) — never converted to zero. Fully-empty
template measurements are skipped and counted
(`skipped_empty_measurements`), not fabricated into observations.

## Guarantees

- Full original record/assay/measurement preserved verbatim in
  `raw_payload`; original values/units never altered; `normalized_*`
  stays NULL at import (conversion happens later, recorded, in the
  dataset builder).
- Unknown fields at any level are preserved **and** reported in parser
  metadata (`unknown_fields` counts + `parser_warnings`), surfaced in
  the import validation report — never silently discarded.
- Missing conditions/properties stay missing (NULL) end-to-end.
- Top-level shapes accepted: `{"records": [...]}` (real downloads),
  single bare record object (official example/template), bare list.
- Schema version is recorded per experiment; parser version
  (`pazy-assay-v4.2-1`) in every raw payload and import metadata.

## Verification (executed)

Official example → 1 experiment (total soluble products, 125.4 µM,
uncertainty 8.2 SD, n=3, not digitised, crystallinity 8.5%, Mw/Mn/
dispersity, pretreatment steps, full conditions). Empty template → 0
experiments, 1 skipped. Legacy fixture → 3 experiments, backward
compatible. See `tests/unit/test_pazy_v42.py` (9 tests) and
`tests/unit/test_sprint1_data_foundation.py`.
