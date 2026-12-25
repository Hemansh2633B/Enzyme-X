# API (`/api/v1/research/*`)

| Method & path | Purpose |
|---|---|
| `GET /research/sessions` | List sessions |
| `POST /research/sessions` | Create session `{objective, llm_enabled}` (201) |
| `GET /research/sessions/{id}` | Summary + indicators + iteration scorecards |
| `POST /research/sessions/{id}/run` | Run/resume `{max_iterations}` |
| `POST /research/sessions/{id}/cancel` | Cancel `{reason}` |
| `GET /research/sessions/{id}/gaps|questions|hypotheses|claims|iterations|events|decisions|proposals` | Session-scoped records |
| `GET /research/claims?session_id&status&review_status` | Candidate claims |
| `GET /research/claims/contradictions` | All contradictory claims |
| `POST /research/claims/{id}/review` | `{action, reviewer, rationale}` |
| `POST /research/claims/{id}/apply` | Apply approved+eligible claim → experiment |
| `POST /research/claims/{id}/rollback` | Archive applied experiment |
| `POST /research/sessions/{id}/promote-champion` | Evaluate promotion policy |
| `POST /research/models/{id}/promote` | Manual champion promotion |
| `GET /research/agents/prompts`, `GET /research/agents/providers`, `GET /research/agents/{role}/prompt` | Agent introspection (no secrets) |

Errors map `NotFoundError → 404`, other `EnzymeXError → 400`. The run
endpoint is synchronous and bounded by session budgets; in deterministic
offline mode it completes in seconds. For long LLM-backed runs, prefer
creating the session via API and driving iterations from a worker/CLI.
