# Tools and policy

## Tool catalogue

| Tool | Risk | Canonical service |
|---|---|---|
| `research.session_overview` | read-only | `ResearchOrchestrator.session_summary` |
| `research.knowledge_indicators` | read-only | `research.scoring.all_indicators` |
| `research.detect_gaps` | staged write | `research.gaps.detect_gaps` (+ `persist_gaps`) |
| `research.list_open_gaps` | read-only | `ResearchRepository.gaps_for` |
| `research.plan_questions` | staged write | `research.planning.plan_questions` |
| `research.list_pending_claims` | read-only | `ResearchRepository.claims_for` |
| `research.verify_pending_claims` | staged write | `research.verification.verify_and_audit` |
| `research.verify_claim` | staged write | `research.verification.verify_and_audit` |
| `research.search_literature` | staged write (network) | `research.retrieval.ingest_new_publications` |
| `research.run_iteration` | expensive compute (network) | `ResearchOrchestrator.run_iteration` |
| `evidence.review_claim` | governance-gated | `research.governance.review_claim` |
| `evidence.apply_claim` | governance-gated | `research.governance.apply_claim` |
| `protein.describe` | read-only | `research_agents.agents.protein_context` |
| `prediction.dataset_status` | read-only (requires `sklearn`) | `PredictionService.list_datasets` |
| `prediction.model_status` | read-only (requires `sklearn`) | `PredictionService.list_models` |

`enzyme-x harness tools --json` prints the same list with JSON schemas.

## Risk classes

| Class | Meaning | Default decision |
|---|---|---|
| `read_only` | no writes | allow |
| `staged_write` | writes staged/derived records (gaps, questions, verification, metadata ingestion) | allow |
| `governance_gated` | can change trusted state (evidence promotion, review decisions) | require EGIR approval |
| `expensive_compute` | full EGIR iteration / training | require EGIR approval |
| `external_submission` | would submit outside the platform | require EGIR approval (no such tool yet) |
| `destructive` | deletion/rewrite | require EGIR approval; denied by default |

Network access is a separate flag: `harness_allow_network_tools` (default
`true`) governs bounded outbound reads such as literature search. Write
promotions never become automatic by enabling it.

## Policy object

`HarnessPolicy.from_settings(settings, overrides=…)` builds the immutable policy
stored on the run row:

```json
{
  "allowed_risks": ["read_only", "staged_write"],
  "approval_risks": ["destructive", "expensive_compute", "external_submission", "governance_gated"],
  "denied_tools": [],
  "allowed_tools": null,
  "allow_network": true,
  "budget": {"max_steps": 20, "max_tool_calls": 40, "max_seconds": 600.0, "max_retries_per_step": 1},
  "max_approvals_per_run": 25
}
```

Overrides are accepted from the API (`policy_overrides`) and CLI
(`--max-steps`, `--max-seconds`). An override can tighten or widen *within the
run*, but the run row records exactly what was used, and approvals still come
from EGIR.

## Gate outcomes

* `allow` — executed; provenance recorded.
* `require_approval` — **not executed**; the step is left `awaiting_approval`
  with `requirements=["egir_decision:<step_key>"]`.
* `deny` — step is `blocked`; a required step turns the run `failed`, an
  optional one becomes a recorded limitation.
* `unavailable` — an optional Python module is missing (`requires` on the
  spec); reported, never silently faked.

## Adding a tool (checklist)

1. Add a strict argument model (`ArgsModel` subclass, `extra=forbid`).
2. Add a handler that calls an existing service function — do not implement
   science in the harness.
3. Register a `ToolSpec` with `name` (dotted namespace), `risk`, `service`
   (dotted path, class methods allowed), `evidence_class`, `scopes`, optional
   `network`/`requires`/`limitations`.
4. Run `pytest tests/unit/test_harness_tools.py` — it resolves every service
   path and checks the JSON schema forbids extra properties.
5. Update this table and the CHANGELOG.
