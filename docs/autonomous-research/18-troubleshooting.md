# Troubleshooting

**Session failed immediately.** Check `research_events` for
`iteration_failed` (also in `GET /research/sessions/{id}/events`). Common
causes: search provider unreachable (recorded per-search, iteration
continues), or a database error during a step. Completed steps are kept, so
fixing the cause and re-running resumes after them.

**No candidate claims were produced.** Abstract prose only yields
assertion/condition claims by design. Numeric candidates require structured
evidence payloads or an LLM extractor returning explicit values; either way
they must pass verification (mapped endpoint + convertible unit) before
eligibility.

**Claim applied but dataset still `not_eligible`.** Expected until Phase 3
gates pass (≥30 observations, ≥10 proteins, ≥3 publications, ≥3 clusters per
target). The proposal/validation report shows the modeling outcome.

**Champion did not auto-promote.** Default policy is human review. Check
`pending_human_review` reasons (`auto_promotion_disabled`,
`margin_below_threshold`, `no_incumbent_requires_human_review`), then use
`research promote` or enable `ENZYME_X_RESEARCH_AUTO_PROMOTE_CHAMPION=true`.

**LLM calls show `skipped`.** Either no endpoint is configured
(`ENZYME_X_LLM_BASE_URL`/`ENZYME_X_LLM_MODEL` unset → deterministic mode) or
the per-session budget (50) is exhausted. Executions record the exact reason.

**Duplicate claims after resume.** Cannot happen for identical evidence:
`candidate_claims.dedup_key` is unique and search queries dedupe per session.

**Migration head.** `79ba096aca52` follows Phase 3 `3ec3d483934f`.
`enzyme-x init` upgrades an empty or existing database; downgrade/re-upgrade
verified in CI tests (`tests/integration/test_migrations.py`).
