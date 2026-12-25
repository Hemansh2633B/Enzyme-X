# Evidence Integration — Review Workflow

`review_record(record_id, action, reviewer, note)`:

- `accept` — only from `pending_review`; marks the record `accepted`;
- `reject` — marks `rejected` with the reviewer/note stored in issues.

Reviewing a non-pending record raises `DataValidationError`. Accepting does
**not** by itself create experiments — promotion is a separate explicit step
so a reviewer can accept a batch, inspect it, and promote later (or never).

Contradictions are preserved for human judgement: a contradictory record
can be accepted if the reviewer documents why, keeping the disagreement
visible in the audit trail.

API: `POST /evidence/imports/{id}/records/{record_id}/review`.
CLI: `enzyme-x evidence review-record <record_id> --action accept --reviewer you`
(Phase 1 claim review remains `enzyme-x evidence review <claim_id> --status ...`).
