# Verification

`research/verification.py` is the trust pipeline. `critique_claim` (Scientific
Critic rules) flags: missing source text, missing citation, numeric value
without unit, missing assay conditions, oligomer numeric claims,
computational claims carrying measurements, unresolved protein identity.

`verify_claim` then runs deterministic checks and sets status +
`evidence_category`:

| Check | Failure effect |
|---|---|
| publication reference, protein identity, source text ≥10 chars | `insufficient_information` |
| endpoint mapped to a registered Phase 3 target | high-severity fail |
| unit convertible to the canonical unit (`prediction.data.units`) | `rejected` |
| duplicate of an existing experiment (protein+endpoint+value+unit+pub) | ineligible |
| contradiction (trusted experiment or sibling candidate, >50% relative difference) | `contradictory` (both sides flagged) |

Otherwise the claim becomes `verified`. Evidence categories use
`EvidenceCategory` (`directly_retrieved_measurement` for experimental numeric
claims with a publication, `primary_publication_experimental`,
`curated_database`, `secondary_literature`, `computational_prediction`,
`model_generated_hypothesis`, `unknown`). LLM critic output is advisory only —
it is recorded as flags, never as the decision.
