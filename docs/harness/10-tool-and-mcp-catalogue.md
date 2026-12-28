# Harness — Tool and MCP catalogue

Generated from the running code: `enzyme-x harness tools --json` and `enzyme-x harness mcp --json`.
Treat this page as documentation of the *current* registry; the commands are authoritative.

## Harness tools (15)

`risk` decides the gate; `evidence_class` decides the label the dashboard must show. A
`governance_gated` tool always pauses the run for a human decision unless the run was created with
an explicit approval.

| Tool | Risk | Evidence class | Service it calls | Gated by default | Network | Extra required |
|---|---|---|---|---|---|---|
| `evidence.apply_claim` | governance_gated | experimental | `enzyme_x.research.governance.apply_claim` | yes | no | — |
| `evidence.review_claim` | governance_gated | literature_assertion | `enzyme_x.research.governance.review_claim` | yes | no | — |
| `prediction.dataset_status` | read_only | computational | `enzyme_x.prediction.service.PredictionService.list_datasets` | no | no | sklearn |
| `prediction.model_status` | read_only | computational | `enzyme_x.prediction.service.PredictionService.list_models` | no | no | sklearn |
| `protein.describe` | read_only | computational | `enzyme_x.research_agents.agents.protein_context` | no | no | — |
| `research.detect_gaps` | staged_write | unknown | `enzyme_x.research.gaps.detect_gaps` | no | no | — |
| `research.knowledge_indicators` | read_only | computational | `enzyme_x.research.scoring.all_indicators` | no | no | — |
| `research.list_open_gaps` | read_only | unknown | `enzyme_x.database.repositories.ResearchRepository.gaps_for` | no | no | — |
| `research.list_pending_claims` | read_only | literature_assertion | `enzyme_x.database.repositories.ResearchRepository.claims_for` | no | no | — |
| `research.plan_questions` | staged_write | unknown | `enzyme_x.research.planning.plan_questions` | no | no | — |
| `research.run_iteration` | expensive_compute | unknown | `enzyme_x.research.orchestrator.ResearchOrchestrator.run_iteration` | yes | yes | — |
| `research.search_literature` | staged_write | literature_assertion | `enzyme_x.research.retrieval.ingest_new_publications` | no | yes | — |
| `research.session_overview` | read_only | unknown | `enzyme_x.research.orchestrator.ResearchOrchestrator.session_summary` | no | no | — |
| `research.verify_claim` | staged_write | literature_assertion | `enzyme_x.research.verification.verify_and_audit` | no | no | — |
| `research.verify_pending_claims` | staged_write | literature_assertion | `enzyme_x.research.verification.verify_and_audit` | no | no | — |

Reading the table honestly:

- `read_only` tools cannot change scientific state. `staged_write` tools create *candidates* (a gap,
  a question, a verification) that still need the EGIR governance path.
- `expensive_compute` means “ask before spending”: `research.run_iteration` is gated and may need a
  compute budget; it is off in the offline profile.
- `unknown` means the tool's own output does not assert an evidence class; the dashboard shows
  “unclassified” rather than guessing.
- No harness tool reviews or promotes a claim without a human: `evidence.review_claim` is refused for
  agent principals by the policy layer, which is why the dashboard's approval queue exists.

## MCP servers (9)

Read-only over MCP where the action would create scientific state: MCP is an integration surface,
not a second control plane.

| Server | Title | Tools | Transports | Primary limitation |
|---|---|---|---|---|
| `evidence` | Evidence and reproducibility | 2 | stdio, streamable-http | read-only: claim promotion and approvals are not available over MCP |
| `hpc` | HPC operations | 12 | stdio, streamable-http | local and Slurm schedulers only; other backends need an operator-configured executor |
| `literature` | Literature | 11 | stdio, streamable-http | live tools depend on the operator's provider configuration |
| `ml` | Scientific ML | 16 | stdio, streamable-http | no target definition, eligibility threshold or locked-test switch can be set by a tool |
| `models` | Models | 1 | stdio, streamable-http | no inference and no BioNeMo/ESM/Boltz execution |
| `protein` | Protein intelligence | 3 | stdio, streamable-http | no structure prediction or embedding is computed over MCP |
| `protein_ops` | Protein operations | 9 | stdio, streamable-http | similarity/homology/family/structure never establish enzymatic activity |
| `web` | Web research | 0 | stdio, streamable-http | metadata only; no page body is returned to the caller |
| `workforce` | Specialist research workforce | 10 | stdio, streamable-http | coordination only: all scientific results come from existing services |

`enzyme-x harness mcp` reports `available: false` when the `mcp` extra is not installed — the servers
are still *described*, which is what an operator needs to plan an install.

## Model routes

`enzyme-x harness models` lists, per provider: alias, env-var **names**, base URL host, whether the
credential is present (boolean), and the role → provider/model mapping. Three engines ship:

| Engine | Extra | Determinism | Evidence |
|---|---|---|---|
| `deterministic` | none | byte-identical replanning for the same inputs | planner is operator-supplied or rule-based; no model |
| `langgraph` | `harness` | deterministic given the same provider responses | model may propose steps; policy still gates every tool |
| `deep_agent` | `deepagents` | provider-dependent | same gates; not installed in any default profile |

Token and cost accounting is reported **only** when the engine meters it. The deterministic engine
prints `not metered`; it never reports `0` tokens, because a zero would imply a measurement.

## Licences of model dependencies

The harness itself is Apache-2.0. Model weights are *not* bundled: a provider or a local checkpoint
is chosen by the operator, and the operator is responsible for its licence. See
`docs/models/MODEL_LICENSING_REGISTER.md` for the register and the per-model restrictions
(non-commercial, gated access, redistribution).
