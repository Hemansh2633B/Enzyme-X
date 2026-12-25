# Data Quality Auditor

`audit_eligibility` runs after verification and records an `eligibility`
dict on the claim:

- `eligible_for_experiment`: verified + numeric + protein has a sequence +
  mapped target + not a duplicate of an existing experiment.
- `eligible_for_evidence_claim`: verified.
- `reasons`: machine-readable blockers (e.g. `non_numeric_claim_cannot_become_experiment`,
  `protein_missing_sequence`, `endpoint_not_mapped_to_registered_target`).
- `condition_completeness`: count of temperature/pH/duration present.
- `review_required: true` — eligibility is permission to *ask* for review,
  not approval itself.

Phase 3 dataset gates (≥30 observations, ≥10 proteins, ≥3 publications,
≥3 sequence clusters) still decide training readiness on every rebuild;
applied experiments do not bypass them.
