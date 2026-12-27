# Research Orchestration (Sprint 6D, §11–12)

Enzyme-X already had the EGIR orchestrator (`research/orchestrator.py`:
resumable sessions/iterations/tasks with deterministic verification and
governance). Sprint 6 adds the explicit **research cycle** layer
(`research/cycle.py`) mapping the §12 chain onto those verified
components — one framework, not two:

```text
research_question → literature_retrieval → evidence_extraction →
claim_verification → contradiction_analysis → knowledge_gap_identification
→ protein_intelligence → prediction_uncertainty → active_learning_selection
→ research_prioritisation → human_review → approved_evidence_update
```

Stage→executor mapping (each independently executable via
`ResearchCycle.run_stage`, returning `StageResult{status, output,
error, evidence_class}`):

| Stage | Executor | Evidence class |
|---|---|---|
| research_question | planning.question_for_gap (§13-enriched) | hypothesis |
| literature_retrieval / evidence_extraction / claim_verification / contradiction_analysis | EGIR orchestrator steps (retrieval, agents, verify_and_audit) | literature_claim |
| knowledge_gap_identification | gaps.detect_gaps (deterministic rules) | computational |
| protein_intelligence | agents.protein_context | computational |
| prediction_uncertainty | PredictionService.predict (interval + AD) | computational |
| active_learning_selection | active_learning.service.recommend | computational |
| research_prioritisation | cycle.prioritise_computation (§24 tiers) | computational |
| human_review | gate stage — always `awaiting_human_review`, never auto-approves | governance |
| approved_evidence_update | governance.apply_claim (only after review) | experimental |

A failed stage records `status=failed` + reason and leaves completed
stages untouched; resumability comes from persisted step_status in the
orchestrator. LLM output remains advisory everywhere: verification is
deterministic code.
