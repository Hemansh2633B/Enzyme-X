# Orchestration, budgets and resume

`ResearchOrchestrator.run(session_id, max_iterations=...)` executes EGIR
iterations until the cap (`research_max_iterations`, default 3) or a plateau
(`research_plateau_rounds` consecutive `no_meaningful_progress` iterations →
`completed_with_limitations`).

Each iteration runs named steps (`gap_detection`, `planning`,
`retrieval_extraction`, `protein_context_predictor`, `hypotheses`,
`modeling`, `synthesis`), recording `step_status` on the iteration row.
**Resume**: completed steps are skipped; candidate claims dedupe globally;
searches dedupe per session. A session that hit its cap can be continued by
calling `run` again with a higher `max_iterations` (`cancelled`/`failed` are
terminal).

Budgets (settings): searches/iteration (10), publications/iteration (25),
LLM calls/session (50), per-task retries (2), request timeout (120 s).
Failures inside an iteration set the iteration/session to `failed` with the
error recorded as an event — partial steps already committed stay committed
and are skipped on retry after operator intervention.
