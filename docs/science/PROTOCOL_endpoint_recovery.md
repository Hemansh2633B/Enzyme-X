# PROTOCOL — endpoint recovery (WP2, pre-registered)

**Registered:** 2026-12-28, before any audit was run against the real corpus.
**Status:** units + targets + audit + relative-activity machinery implemented and tested offline on
synthetic records; the audit of the real 4,975 `ambiguous_endpoint_tpa_and_mhet` and 6,020
`no_target_definition_for_endpoint` records is **blocked** (no corpus in this environment).

## 1. Question

The recorded PAZy build discarded 11,341 of 12,201 assay records because the endpoint string could
not be mapped to one of three targets. Which of those records are *recoverable with a defensible
definition*, and which must stay excluded?

## 2. Rules fixed before implementation

1. **No relabelling of existing targets.** A recovered class becomes a **new** governed target with
   its own id, unit, eligibility notes and limitations, and a **new dataset version**. `tpa_release`,
   `mhet_release` and `pet_mass_loss` are never widened to absorb them.
2. **No unit guessing.** A unit converts only inside a dimension. Rate-type
   (`mass_rate_per_enzyme_mass`), per-enzyme (`molar_per_enzyme_amount`) and basis-free
   (`mass_unspecified`) units are *named* and excluded with `non_convertible_unit:<unit>`; they are
   not converted into a concentration. Only a string whose dimension is genuinely molar is added to
   the convertible table (`µmol/mL` → mM, factor 1.0).
3. **A sum must be stated.** `aromatic_release_total` accepts an endpoint only when it says it is a
   sum (`total`, `sum`, `+`, `aromatic`). An endpoint that merely mentions TPA and MHET stays
   `ambiguous_endpoint_tpa_and_mhet`: the components have different molar masses and an unstated
   mixture cannot be summed without inventing weights.
4. **Relative activity is measured, not named.** `relative_activity` = value / reference value in
   the same publication + assay + condition block, with the reference resolved **by sequence
   identity to an exactly matching reference measurement** (config list, empty by default). Rows
   with no reference in their block, disagreeing reference replicates, or a zero reference are
   refused with a named reason. The identity value, method and block key are stored per row.
5. **Proposals are advisory.** The audit's `proposed_target` is text plus an `automatic: false` flag;
   it never re-maps a record.
6. **Eligibility gates unchanged.** The audit counts *candidate records* only; readiness is decided by
   the builder with the same gates (≥30 observations, ≥10 proteins, ≥3 publications, ≥3 clusters).

## 3. Acceptance criteria

- `classify()` names a dimension for every unit string seen in the forensics document, and
  `convert()` still refuses each of them for a molar target (unit tests, exact strings).
- `map_endpoint` maps an explicit sum to `aromatic_release_total` and keeps a bare
  "TPA and MHET …" ambiguous (unit tests, both directions).
- The audit answers per endpoint string: records, proteins, publications, dimension, unit
  convertibility, current mapping/reason, proposal, and the requirement to satisfy — asserted on a
  synthetic corpus containing one row of every discarded class.
- On an empty database the audit reports zero records and says so; it never emits an empty
  "everything is fine".
- `relative_activity` refuses each of: no reference in block, ambiguous reference replicates, zero
  reference, non-numeric value; and separates blocks by publication.

## 4. What is deliberately NOT in this protocol

- Merging TPA and MHET into one absolute target (different molar masses, different sampling times).
- A BHET component in `aromatic_release_total` (no endpoint carrying BHET was observable here; adding
  it later is a new target version, not an edit).
- Any wet-lab or literature-derived value: the audit reports what the database contains.
