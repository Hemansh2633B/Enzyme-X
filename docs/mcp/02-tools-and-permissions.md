# 02 — Tools and permissions

## Metadata every tool carries

| Field | Meaning | Why it matters |
|---|---|---|
| `name` / `tool_version` | `<server>.<verb>` and a version | audit and drift detection |
| `description` | what it does, not what it might do | the model reads this; honesty is a security control |
| `input_model` | strict pydantic model (`extra="forbid"`) | malformed arguments never reach science code |
| `output_model` | declared content schema | the client can validate what it receives |
| `service` | dotted path of the canonical implementation | one implementation, checked by `doctor` |
| `permission` | `read` \| `write` \| `compute` \| `network` | decides grants, scopes, authentication |
| `egress` / `pinned_hosts` | `none` \| `pinned_upstream` \| `arbitrary_url` | distinguishes a fixed official upstream from a caller-supplied URL |
| `harness_risk` | `ToolRisk` from the H1 policy engine | chooses the gate decision |
| `intensity` | `light` \| `moderate` \| `heavy` | capacity planning and future scheduling |
| `timeout_seconds` | per-call ceiling (also capped globally) | bounded latency |
| `data_classification` | `public` \| `internal` \| `sensitive` \| `restricted` | disclosure control |
| `provenance` | `none` \| `reference` \| `checksum` \| `full` | what a caller may rely on |
| `approval_required` | bool | writes/submissions that need an EGIR decision |
| `allowed_roles` | subset of `supervisor`, `worker`, `critic` | per-agent allowlists |

## Tool catalogue (Milestones 2 and 4)

| Tool | Permission | Risk | Roles | Service |
|---|---|---|---|---|
| `literature.search` | read | read_only | all | `services.literature_search` |
| `literature.get` | read | read_only | all | `services.literature_get` |
| `protein.list` | read | read_only | all | `services.protein_list` |
| `protein.profile` | read | read_only | all | `services.protein_profile` |
| `protein.experiments` | read | read_only | all | `services.protein_experiments` |
| `ml.dataset_versions` | read | read_only | all | `services.dataset_versions` |
| `models.runs` | read | read_only | all | `services.model_runs` |
| `hpc.jobs` | read | read_only | all | `services.hpc_jobs` |
| `hpc.job_status` | read | read_only | all | `services_hpc_ops.hpc_job_status` (Milestone 8: refreshed from the owning scheduler) |
| `evidence.session_summary` | read | read_only | all | `services.session_summary` |
| `evidence.run_bundle` | read | read_only | all | `services.run_bundle` |
| `web.fetch_metadata` | network (`arbitrary_url`) | read_only | all | `services.web_metadata` (only when `ENZYME_X_MCP_NETWORK_ENABLED=true`) |
| `literature.search_literature` | network (`pinned_upstream`) | read_only | all | `services_literature.search_literature` |
| `literature.get_publication` | network (`pinned_upstream`) | read_only | all | `services_literature.get_publication` |
| `literature.get_open_access_full_text` | network (`pinned_upstream`) | read_only | all | `services_literature.get_open_access_full_text` |
| `literature.get_references` | network (`pinned_upstream`) | read_only | all | `services_literature.get_references` |
| `literature.get_citations` | network (`pinned_upstream`) | read_only | all | `services_literature.get_citations` |
| `literature.get_publication_versions` | network (`pinned_upstream`) | read_only | all | `services_literature.get_publication_versions` |
| `literature.compare_publication_versions` | network (`pinned_upstream`) | read_only | all | `services_literature.compare_publication_versions` |
| `literature.extract_candidate_claims` | write | staged_write | supervisor, worker | `services_literature.extract_candidate_claims` |
| `literature.get_claim_evidence_spans` | read | read_only | all | `services_literature.get_claim_evidence_spans` |

## Tool catalogue (Milestone 7, `ml` server)

| Tool | Permission | Risk | Roles | Service |
|---|---|---|---|---|
| `ml.budget` | read | read_only | all | `services_ml_ops.ml_budget` |
| `ml.dataset_eligibility` | read | read_only | all | `services_ml_ops.ml_dataset_eligibility` |
| `ml.dataset_version` | read | read_only | all | `services_ml_ops.ml_dataset_version` |
| `ml.training_catalogue` | read | read_only | all | `services_ml_ops.ml_training_catalogue` |
| `ml.runs`, `ml.run` | read | read_only | all | `services_ml_ops.ml_runs`, `ml_run` |
| `ml.leakage_audit`, `ml.uncertainty`, `ml.domain` | read | read_only | all | `services_ml_ops.*` |
| `ml.compare`, `ml.champion`, `ml.strategy_compare`, `ml.acquisition_history` | read | read_only | all | `services_ml_ops.*` |
| `ml.planner`, `ml.research_loop` | read | read_only | all | `services_ml_ops.*` |
| `ml.matrix_build`, `ml.feature_ablations` | compute | expensive_compute / read_only | all | `services_ml_ops.*` |
| `ml.training_plan`, `ml.locked_test_freeze` | compute | read_only | all | `services_ml_ops.*` |
| `ml.training_execute`, `ml.experiment_replay` | compute | expensive_compute | all | `services_ml_ops.*` |
| `ml.report_export`, `ml.prioritise` | compute | read_only / expensive_compute | all | `services_ml_ops.*` |
| `ml.active_learning_benchmark` | compute | expensive_compute | all | `services_ml_ops.ml_active_learning_benchmark` |

The compute rows are registered only when `ENZYME_X_MCP_ENABLE_COMPUTE_TOOLS` (or
write tools) is on, and they still pass through the authorisation rules below: compute
needs authentication and a grant, and `expensive_compute` needs approval the MCP layer
cannot grant. Training itself is executed by the prediction service, so no tool here
writes a scientific table directly, and none can set a target definition, an
eligibility threshold or the locked-test switch.

## Tool catalogue (Milestone 8, `hpc` server)

| Tool | Permission | Risk | Roles | Service |
|---|---|---|---|---|
| `hpc.inspect_hardware` | read | read_only | all | `services_hpc_ops.hpc_inspect_hardware` |
| `hpc.inspect_readiness` | read | read_only | all | `services_hpc_ops.hpc_inspect_readiness` |
| `hpc.inspect_available_tools` | read | read_only | all | `services_hpc_ops.hpc_inspect_available_tools` |
| `hpc.estimate_resources` | read | read_only | all | `services_hpc_ops.hpc_estimate_resources` |
| `hpc.estimate_storage` | read | read_only | all | `services_hpc_ops.hpc_estimate_storage` |
| `hpc.plan_workflow` | read | read_only | all | `services_hpc_ops.hpc_plan_workflow` |
| `hpc.job_status` | read | read_only | all | `services_hpc_ops.hpc_job_status` |
| `hpc.stream_or_retrieve_logs` | read | read_only | all | `services_hpc_ops.hpc_stream_or_retrieve_logs` |
| `hpc.list_artifacts` | read | read_only | all | `services_hpc_ops.hpc_list_artifacts` |
| `hpc.retrieve_artifact` | read | read_only | all | `services_hpc_ops.hpc_retrieve_artifact` |
| `hpc.verify_artifact_checksum` | read | read_only | all | `services_hpc_ops.hpc_verify_artifact_checksum` |
| `hpc.submit_job` | compute | expensive_compute | all | `services_hpc_ops.hpc_submit_job` |
| `hpc.cancel_job` | compute | staged_write | all | `services_hpc_ops.hpc_cancel_job` |
| `hpc.resume_job` | compute | expensive_compute | all | `services_hpc_ops.hpc_resume_job` |
| `hpc.export_reproducibility_manifest` | compute | staged_write | all | `services_hpc_ops.hpc_export_reproducibility_manifest` |

`hpc.submit_job` is the one tool that spends compute. It accepts a *registered workload
key* and values for that workload's declared parameters — there is no field for a command,
an executable, an environment map or a work directory, because the command is rendered by
a fixed builder. Beyond the MCP authorisation rules, the operation layer enforces
per-user/per-session budgets and a recorded human approval before a job record is created;
a refusal comes back as `failed` with `approval_required`, `budget_denied` or
`unknown_workload`. See `../hpc/AGENT_OPERATIONS.md`.

Writes to trusted tables are not shipped, and staged writes ship only where declared. The
authorisation path for trusted writes exists and is tested with synthetic specs; the one
staged write that ships (literature candidate claims) is refused unless
`ServerOptions.include_staged_writes` is on (default) and the caller is authenticated with a
grant.

## Tool catalogue (Milestone 9, `workforce` server)

| Tool | Permission | Risk | Roles | Service |
|---|---|---|---|---|
| `workforce.roles` | read | read_only | all | `services_workforce.workforce_roles` |
| `workforce.plan` | read | read_only | all | `services_workforce.workforce_plan` |
| `workforce.status` | read | read_only | all | `services_workforce.workforce_status` |
| `workforce.runs` | read | read_only | all | `services_workforce.workforce_runs` |
| `workforce.reports` | read | read_only | all | `services_workforce.workforce_reports` |
| `workforce.synthesis` | read | read_only | all | `services_workforce.workforce_synthesis` |
| `workforce.critique` | read | read_only | all | `services_workforce.workforce_critique` |
| `workforce.memory_search` | read | read_only | all | `services_workforce.workforce_memory_search` |
| `workforce.contradictions` | read | read_only | all | `services_workforce.workforce_contradictions` |
| `workforce.skills` | read | read_only | all | `services_workforce.workforce_skills` |
| `workforce.run` | compute | expensive_compute | all | `services_workforce.workforce_run` |
| `workforce.resume` | compute | expensive_compute | all | `services_workforce.workforce_resume` |
| `workforce.cancel` | compute | staged_write | all | `services_workforce.workforce_cancel` |
| `workforce.propose_memory` | write | staged_write | all | `services_workforce.workforce_propose_memory` |
| `workforce.approve_memory` | compute | governance_gated | all | `services_workforce.workforce_approve_memory` |
| `workforce.approve_job` | compute | governance_gated | all | `services_workforce.workforce_approve_job` |

The workforce executes other people's tools, so it is the one server whose *own* calls are a
permission boundary twice over: the MCP executor authorises, rate-limits and audits each
worker call, and the worker's gateway refuses any tool outside the role's declared grant and
beyond its tool-call budget. `workforce.run` needs a named human approver; `approve_memory`
refuses the record's producer and any low-confidence model summary; `approve_job` records the
approver and re-opens only the HPC task, which then resubmits under the existing idempotency
key. See `../workforce/AGENT_WORKFORCE.md`.

## Authorisation rules

1. **Role.** The caller's role must be listed on the exposure. `worker` and
   `critic` are read-only everywhere; `supervisor` is required for anything
   non-read.
2. **Grant.** A non-read call also needs `tool:<name>` in the caller's grants (or
   the `mcp:write` scope) plus `mcp:network` for network calls. A configured
   external server is never trusted wholesale either. `pinned_upstream` egress
   skips the `allow_network` policy but not the grant, the scope or
   authentication.
3. **Authentication.** Writes, compute and network calls require
   `authenticated=True` (only the HTTP transport can produce that; a stdio
   session never can).
4. **Policy engine.** The exposure's `harness_risk` is passed to
   `HarnessPolicy.decide`. Under the default policy:
   * `read_only`, `staged_write` → allowed (given 1–3),
   * `expensive_compute`, `external_submission`, `governance_gated`,
     `destructive` → **approval required**, which MCP cannot grant — the caller
     must use the CLI/API where an actor and an EGIR decision are recorded.

Denials are results (`status="denied"` or `"approval_required"`) with a reason,
and they are audited. Nothing is silently skipped.

## Adding a tool

1. Implement (or reuse) the canonical service function. It takes
   `(args: BaseModel, ctx: McpCallContext)` and returns a dict.
2. Add a strict argument model and a declared output model.
3. Register an `McpToolSpec` in the owning `servers/<domain>.py` with all
   metadata — no defaults silently deciding permission class or roles.
4. `enzyme-x mcp doctor` must show `service_bindings: ok`.
5. Extend `tests/unit/test_mcp_registry.py` expectations and add a transport test
   if the tool has interesting failure modes.

Never: query the database from a server module, catch `Exception` to "keep
going", accept unstructured `**kwargs` as the public schema, or expose a write
without `approval_required=True` and a policy risk in the approval set.
