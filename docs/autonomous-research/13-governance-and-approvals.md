# Governance and approvals

`research/governance.py` is the only path from staged claims to trusted data:

1. **Review** — `review_claim` records a `claim_reviews` row + a
   `research_decisions` entry. Actions: `accepted` (→ `approved`),
   `rejected`, `needs_clarification` (→ `insufficient_information`),
   `contradictory`, `deferred`.
2. **Apply** — `apply_claim` requires status `approved` *and* auditor
   eligibility; converts the raw value to the target canonical unit (raw
   value preserved verbatim on the Phase 1 `experiments` row, normalised
   fields alongside), and links `applied_experiment_id`. Idempotent.
3. **Rollback** — archives the applied experiment (source suffixed
   `:archived`, limitation note added; the row is never deleted), archives
   `ready` datasets built from it, and restores the claim to `verified`
   with review pending.
4. **Champion promotion** — `maybe_promote_champion` compares candidate
   registered models against the incumbent by OOF RMSE. Default policy
   (`research_auto_promote_champion=false`) sends everything to
   `pending_human_review`; with auto-promotion enabled a challenger still
   needs ≥ `research_promotion_margin` (default 2%) relative improvement.
   `promote_model_manual` records a human decision and archives the incumbent.
5. **Dataset proposals** — iterations that applied claims create a
   `dataset_change_proposals` row (added experiments/claims, validation
   report) for review via `resolve_proposal`.

Decisions outside a session (e.g. bare CLI promotion) are recorded on the
model row (`status`, `promoted_at`) because `research_decisions.session_id`
is NOT NULL.
