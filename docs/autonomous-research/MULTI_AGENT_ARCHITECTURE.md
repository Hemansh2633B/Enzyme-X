# Multi-Agent Architecture (Sprint 6D, §15–16)

The Phase 4 agent system is retained and extended, not replaced:

| Role | Implementation | Deterministic core |
|---|---|---|
| Research planner | planning.question_for_gap (+ Sprint 6 §13 fields) | template questions from gaps |
| Literature researcher | retrieval.EuropePMCSearcher (+ FakeSearcher for tests) | DOI/PMID dedup, checksums |
| Evidence extractor | agents.candidates_from_publication / _from_llm_output | schema-validated extraction only |
| Scientific auditor | verification.verify_and_audit | deterministic checks; LLM never decides |
| Protein analyst | agents.protein_context | stored intelligence facts |
| Prediction analyst | PredictorOutput via AgentRunner + PredictionService | values from the model service, not the LLM |
| Critical reviewer | CriticOutput + contradiction detection | stored contradictions, never suppressed |
| Research synthesizer | SynthesisOutput + report.py | evidence-linked, class-labelled |
| Orchestrator | ResearchOrchestrator + IterationManager | budgets, resumability, state |

## Provider architecture (§16)

`research_agents/providers.py` (retained): `LLMProvider` protocol,
`DeterministicProvider` (safe default), `OpenAICompatibleProvider`
(any OpenAI-compatible/local/NVIDIA-style endpoint via config),
`FakeProvider` (CI), `ProviderRegistry` (per-role resolution, secret-free
`describe()`). AgentRunner enforces: structured-output validation with
one bounded repair, prompt-version tracking, untrusted-document
delimiting (`<untrusted_source_data>` + safety suffix), token-usage and
runtime recording, and deterministic fallback when a provider is
unavailable. Credentials come from settings/env only — never hardcoded,
never persisted in `describe()` output. LLM calls are counted against
session budgets (§23: `max_llm_calls`).

Invalid LLM output cannot enter the DB: schema validation failure →
recorded execution with `validation_status`, no candidate rows.
