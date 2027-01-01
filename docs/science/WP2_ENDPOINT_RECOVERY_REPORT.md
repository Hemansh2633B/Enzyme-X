# WP2 — Endpoint recovery: report

**Date:** 2026-12-28 · **Branch:** `arena/33cb3ef5-enzyme-x`
**Protocol:** `docs/science/PROTOCOL_endpoint_recovery.md` (registered before implementation)

## 1. Headline

The machinery that answers "what did we throw away, and what can be recovered" now exists and runs:
a governed endpoint audit, four named unit dimensions instead of `unknown_unit`, one new enabled
target (`aromatic_release_total`), two registered-but-disabled auxiliary targets, and a
sequence-identity-based `relative_activity` computation.

**The audit itself has not been run against the real corpus.** This checkout has no PAZy data
(`data/enzyme_x.db` holds 0 experiments), so the 4,975 / 6,020 counts remain as recorded in
`ENZYME_X_EVIDENCE_STATUS.md` §2 and are **not** re-derived here. Nothing in this report claims how
many of those records are recoverable — that number requires the database.

## 2. Executed: the audit table (synthetic input, strings from the forensics document)

A 26-row synthetic corpus (`source="synthetic_test"`, invented values) using the exact endpoint and
unit strings listed in `TPA_DATASET_FORENSICS.md` §2.1, then:

```bash
ENZYME_X_DATA_DIR=/tmp/wp2/data ENZYME_X_DATABASE_URL=sqlite:////tmp/wp2/wp2.db \
  enzyme-x prediction data endpoint-audit
```

```
endpoint audit
experiments 26 · distinct endpoints 8

 records  endpoint                     unit                    dimension                 target / reason
       6  TPA and MHET concentration   mM                      molar_concentration       excluded: ambiguous_endpoint_tpa_and_mhet → propose aromatic_release_total (advisory)
       4  TPA concentration            µmol/mL                 molar_concentration       tpa_release
       4  total aromatic release       mM                      molar_concentration       aromatic_release_total
       3  activity                     mg TAeq h^-1 mg enzyme  mass_rate_per_enzyme_mass excluded: no_target_definition_for_endpoint → propose activity_rate (advisory)
       3  specific activity            mmol/mol enzyme         molar_per_enzyme_amount   excluded: no_target_definition_for_endpoint → propose enzyme_normalised_yield (advisory)
       2  Tm                           °C                      temperature               excluded: … → propose melting_temperature | optimal_temperature (registered, disabled)
       2  enzyme_half_life             h                       time                      excluded: no_target_definition_for_endpoint
       2  product formation            mg                      mass_unspecified          excluded: no_target_definition_for_endpoint

excluded by reason:
  no_target_definition_for_endpoint            12
  ambiguous_endpoint_tpa_and_mhet              6
```

(Columns trimmed for width here; the CLI prints the full strings, and `--json` carries every field
including `proposal_requires` and `example_experiment_ids`.)

On the **real** database this command is the deliverable: the same table with the real counts, and
`--out endpoint_audit.json` for the appendix.

## 3. Unit converter: named dimensions, exact strings

| `unknown_unit:*` string from the build | Now classified as | Converts to a concentration? |
|---|---|---|
| `µmol/mL` | `molar_concentration` | **yes** — 140 µmol/mL = 140 mM (factor 1.0, `micromolar_per_ml_to_millimolar`) |
| `mmol/mol enzyme` | `molar_per_enzyme_amount` | no — `non_convertible_unit:mmol/mol enzyme` |
| `mg TAeq h^-1 mg enzyme^-1` | `mass_rate_per_enzyme_mass` | no — `non_convertible_unit:…` |
| `mg` | `mass_unspecified` | no — `non_convertible_unit:mg` |
| anything else (e.g. `furlongs`) | `None` | no — `unknown_unit:furlongs` |

The distinction matters: a rate reported as a concentration would be a fabricated unit conversion.
`classify(unit)` is a new public function; `convert()` keeps refusing, but now names *why*.

## 4. Targets

| Target | Status | Rule |
|---|---|---|
| `aromatic_release_total` | **enabled, new** | endpoint must state a sum (`total`/`sum`/`+`/`aromatic`); unit must be molar; never merged with `tpa_release`/`mhet_release` |
| `melting_temperature`, `optimal_temperature` | **registered, disabled** | auxiliary endpoints; enabling needs the audit's real endpoint strings |
| `pet_mass_loss` | aliases widened | `weight_loss`, `conversion %`, `conversion_percent` — same endpoint, same unit dimension, new dataset version |

Consequence for existing data: `TPA and MHET concentration` still maps to **nothing** (asserted in
tests, both directions). Only explicit sums move, and they move into a new target.

## 5. Relative activity

`prediction.data.relative_activity.compute_relative_activity()` implements:

- block = `publication + assay + normalised conditions`;
- denominator = the block's **exact** reference measurement (sequence identity ≈ 1 to a configured
  reference; references come from `ENZYME_X_RELATIVE_ACTIVITY_REFERENCES`, **empty by default**);
- variants (identity ≥ 0.95, < 1) get `value / denominator`; the identity and method are stored;
- refusals, each tested: `no_reference_in_block`, `ambiguous_reference_value`, `zero_reference_value`,
  `non_numeric_value`;
- a name is never an identity (a composition-shuffled sequence does not resolve).

Not run: the real configuration (IsPETase WT / LCC-ICCG / PHL7 sequences) was **not** filled in,
because supplying sequences from memory would be fabrication. Fill them on a host with the
sequences, then the relative target can be built as a new dataset version.

## 6. Blocked, with the exact command that unblocks each

| Blocked item | Command |
|---|---|
| Real audit of 4,975 + 6,020 records | `enzyme-x prediction data endpoint-audit --out endpoint_audit.json` |
| Real per-target eligibility under unchanged gates | `enzyme-x prediction data build --target aromatic_release_total` (then `data show`) |
| T2 feasibility (variant pairs; WP3) | needs the corpus + sequence identity audit |
| Relative-activity target on real data | fill the reference list, then build |

## 7. What changed in `EVIDENCE_STATUS.md`

§15 gains: audit command exists; unit dimensions named; `aromatic_release_total` registered; the
real recovery counts **unknown**; no gate relaxed. No scientific number moved.

## 8. Non-claims

* The synthetic audit table is not a result about PAZy.
* No record was recovered, relabelled or re-mapped in this repository.
* `aromatic_release_total` has never been built on real data, so its eligibility is **unknown**, not
  failed.
