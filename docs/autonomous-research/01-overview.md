# Autonomous research — overview

Phase 4 adds a bounded, evidence-guided research loop (*EGIR*: Evidence-Gap
Iteration Research) on top of the Phase 1–3 platform. The system audits what
the database knows, detects knowledge gaps, plans targeted questions,
retrieves and extracts candidate evidence, verifies it deterministically,
rebuilds Phase 3 datasets, retrains models, and records measurable progress —
then stops at explicit budgets. It never presents hypotheses or LLM output as
discoveries.

## What the loop does (one iteration)

1. **Audit knowledge** — compute evidence/dataset/predictive indicators.
2. **Detect gaps** — deterministic rules over proteins, experiments,
   literature backlog, and Phase 3 dataset/model state.
3. **Plan** — turn top gaps into questions with sources, success criteria and
   a retrieval budget (LLMs never re-rank priorities).
4. **Retrieve** — bounded Europe PMC searches; publications deduplicated and
   ingested as *metadata only*.
5. **Extract** — deterministic + structured-source extraction into *candidate
   claims* (staged; never trusted truth).
6. **Verify** — Scientific Critic flags + deterministic verification checks
   (publication, protein identity, substrate, endpoint mapping, units,
   duplicates, contradictions).
7. **Audit** — Data Quality Auditor decides experiment/evidence eligibility.
8. **Update knowledge** — only verified + approved claims become experiments
   (Phase 3 eligibility still applies on rebuild).
9. **Evaluate models** — Phase 3 dataset rebuild + leakage-safe training;
   champion promotion stays human-gated by default.
10. **Compare + synthesize** — per-area scorecard (no single percentage) and a
    synthesis record with limitations.

## Invariants

- LLM output is advisory; status and eligibility are deterministic.
- Contradictions are stored and surfaced, never hidden or auto-resolved.
- Every iteration records configuration, prompt/provider versions (when used),
  searches, decisions and events; sessions are resumable without repeating
  completed steps.
- Source documents are untrusted data; agents cannot run shell/SQL or write
  outside their role-scoped tools.
- Hypotheses are worded relative to the currently indexed dataset and are
  explicitly *not* discoveries.

See `docs/phase-4-readiness.md` for the prerequisite audit, and the numbered
documents in this folder for each subsystem.
