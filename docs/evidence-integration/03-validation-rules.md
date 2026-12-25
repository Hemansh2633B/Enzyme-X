# Evidence Integration — Validation Rules

`validate_import` checks every record and assigns a status:

| Status | Meaning |
|---|---|
| `pending_review` | valid; awaiting human decision |
| `duplicate` | identical protein+endpoint+value+unit+publication already in the import or database |
| `contradictory` | >50% relative difference vs an existing experiment for same protein+endpoint (advisory; preserved, not deleted) |
| `incomplete` | required identity/substrate fields unresolved |
| `rejected` | hard failures: unmapped endpoint, incompatible/unknown unit (Phase 1 converter), invalid numeric value, missing endpoint |

Rules reuse Phase 1 identity resolution (accession/name → stored protein),
Phase 3 endpoint mapping (`map_endpoint`) and the Phase 1 unit converter.
DOIs from the file create **metadata-only** publications (no fabricated
abstracts/authors). Import-level status becomes `pending_review`,
`incomplete`, `duplicate` or `contradictory` accordingly; counts per status
are returned and stored in the import report.
