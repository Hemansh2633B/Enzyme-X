# Architecture (Phase 4)

## State machine

Sessions move through `ResearchSessionState`:
`created → initializing → auditing_knowledge → identifying_gaps →
planning_research → retrieving_evidence → extracting_evidence →
verifying_evidence → auditing_data → updating_knowledge →
evaluating_models → comparing_results → synthesizing → completed`
(terminal alternatives: `completed_with_limitations`, `failed`, `cancelled`).
Iteration results use `ResearchIterationResult`
(`new_evidence_discovered`, `data_quality_improved`, `knowledge_gap_resolved`,
`predictive_performance_improved`, `uncertainty_reduced`,
`contradiction_identified`, `inconclusive`, `no_meaningful_progress`).

## Components

| Component | Module | Role |
|---|---|---|
| Orchestrator | `research/orchestrator.py` | EGIR loop, resumable steps, budgets, events |
| Gap detection | `research/gaps.py` | Deterministic gap rules + upsert/resolve |
| Planning | `research/planning.py` | Gap → question templates (deterministic) |
| Retrieval | `research/retrieval.py` | Searcher protocol, dedup, metadata ingestion |
| Agents | `research_agents/` | 8 roles, prompts, providers, strict schemas |
| Verification | `research/verification.py` | Critic flags, checks, evidence category, eligibility audit |
| Governance | `research/governance.py` | Reviews, apply/rollback, champion policy, proposals |
| Hypotheses | `research/hypotheses.py` | Constrained proposals + status refresh |
| Scoring | `research/scoring.py` | Indicators + per-area scorecard (no aggregate) |

## Persistence

`database/research_models.py` adds 13 tables: `research_sessions`,
`research_iterations`, `research_tasks`, `agent_executions`, `knowledge_gaps`,
`research_questions`, `research_hypotheses`, `research_searches`,
`candidate_claims`, `claim_reviews`, `research_decisions`,
`dataset_change_proposals`, `research_events`. Migration
`79ba096aca52` (head). Candidate claims are staged records — Phase 1
`proteins`/`publications`/`experiments`/`evidence_claims` are reused, never
duplicated.

## Reuse map (what Phase 4 builds on)

- Europe PMC search + ingestion upserts (Phase 1) via `LiteratureSearcher`.
- Deterministic extractor semantics (Phase 1): abstract prose yields
  assertion/condition claims; measurements require structured payloads or
  explicit numeric content.
- Phase 2 protein context is read-only; the loop never triggers transformer
  inference.
- Phase 3 `PredictionService` for dataset build/train; governance wraps
  champion promotion with the human-review policy.
