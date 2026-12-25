# Phase 4 readiness audit (Milestone A)

Audit date: 2026-12-24. Method: code inspection + full test suite run
(**184 passed, 1 skipped**, network-marked) on the Phase 3 head
(`a27e6a5`). No subsystem was assumed; each interface below was located
in source and exercised by existing tests.

## Phase 1 — research engine: OPERATIONAL, reused directly

| Capability | Interface used by Phase 4 |
|---|---|
| Literature search | `EuropePMCAdapter.search_page/iter_search` (async, `sources/europe_pmc`) — researcher agent wraps it behind a sync, bounded, injectable searcher |
| Publication storage/dedupe | `IngestionService.upsert_publication` / `ingest_publications` (DOI/PMID identity, provenance rows) |
| Protein↔publication linking | `IngestionService.link_protein_publication`, deterministic matcher in `research/literature.py` (strong/textual with reasons) |
| Evidence extraction | `DeterministicExtractor` (Phase 1) + `LLMExtractor` patterns in `extraction/`; output schema `ExtractedClaim` |
| Claim storage/review | `evidence_claims` table + `ReviewStatus` (pending/accepted/rejected/requires_clarification…); Phase 4 candidate claims are separate until verified+approved |
| Experiments | `IngestionService.upsert_experiment(ExperimentRecord)` — governance applies approved claims through this, preserving originals/provenance |
| LLM config | `llm_base_url/llm_model/llm_api_key/llm_extra_headers` + `Settings.llm_enabled` (OpenAI-compatible; disabled by default) |

The Phase 1 `ResearchCoordinator` is a one-shot topic workflow; Phase 4's
orchestrator is a separate, persistent state machine that delegates to the
same adapters/services. Coordinator untouched. CLI note: the legacy
top-level `research <topic>` command becomes `research query <topic>`
when `research` turns into the Phase 4 command group (no tests depended
on the old form; documented in CHANGELOG).

## Phase 2 — protein intelligence: OPERATIONAL, read-only use

`ProteinIntelligenceService` + `ProteinIntelligenceRepository` provide
sequence presence, stored/on-demand descriptors, cached embeddings and
structure analyses. The Protein Context Analyst consumes these read-only;
Phase 4 never triggers transformer inference (reuse cached artifacts).

## Phase 3 — regression: OPERATIONAL, invoked unchanged

`PredictionService` supplies `audit`, `build_dataset`, `train_runs`,
`select_champion`, `promote_model`, `champion`, run/model listings, the
target registry and the unit converter. Phase 4 calls these; it does not
reimplement training, splits, metrics, conformal calibration, or champion
logic. Promotion policy (margin, auto vs human) lives in Phase 4 config
and defaults to **human review** — candidates never silently replace a
champion.

## Gaps found in earlier phases (documented, worked around honestly)

1. **No persistent research-session state** existed (coordinator is
   one-shot) → Phase 4 adds session/iteration/task/event tables.
2. **No candidate-claim staging area** between extraction and the trusted
   `experiments` table → Phase 4 adds `candidate_claims` + verification +
   review; only approved claims become experiments.
3. **No LLM provider abstraction per agent role** (single global extractor
   config) → Phase 4 adds a provider layer seeded from the same `llm_*`
   settings, with per-agent assignment in session config and a
   deterministic no-LLM mode.
4. **No knowledge-gap/hypothesis entities** → Phase 4 adds them, computed
   deterministically from DB + Phase 3 audit outputs.
5. **Real-data eligibility still unknown** until a live PAZy import +
   embedding generation run on a network-enabled machine (Phase 3 note).
   Phase 4 therefore treats `not_eligible` datasets as a first-class
   research finding (ML knowledge gaps), never as a reason to fabricate.
6. **Europe PMC adapter is async** while CLI/orchestrator steps are sync →
   researcher wraps it per-search with `asyncio.run`-equivalent isolation;
   failures degrade to recorded search errors, not crashes.

## Conclusion

All prerequisites are functional and directly integrable. Phase 4 adds
only orchestration, agent, gap/verification/hypothesis, governance and
memory layers on top — no duplicated tables for proteins, publications,
experiments or evidence claims, and no changes to Phase 1–3 behaviour.
