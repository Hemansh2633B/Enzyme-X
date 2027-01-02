# Documentation map

Where to look, by question. Every page states what it does *not* cover; if a claim is missing from
the docs and from a test, treat it as unverified.

## Start here

| Question | Page |
|---|---|
| How do I install this? | [install/README.md](install/README.md) — `.deb`, `.rpm`, Docker, or a checkout |
| How do I run it on Debian/Ubuntu? | [install/debian.md](install/debian.md) |
| How do I run it on Fedora/RHEL? | [install/rpm.md](install/rpm.md) |
| What can it do today, and what is proven? | [science/ENZYME_X_EVIDENCE_STATUS.md](science/ENZYME_X_EVIDENCE_STATUS.md), [../README.md](../README.md) |
| What does the API expose? | [api.md](api.md) |
| What is the architecture? | [architecture.md](architecture.md), [production/architecture.md](production/architecture.md) |

## By capability

| Area | Where |
|---|---|
| Execution harness (governed runs) | [harness/](harness/README.md) — design, tools/policy, engines, checkpoints, production surface, deployment profiles, runbook, catalogue, limits |
| Harness terminal board | [harness/13-terminal-board.md](harness/13-terminal-board.md) |
| Worked example (PETase, offline) | [examples/petase-harness-workflow.md](examples/petase-harness-workflow.md) |
| Dashboard | [dashboard/](dashboard/) — including the operations board and the Research Harness tab |
| Agent runtime and model routing | [agent-harness/](agent-harness/) |
| MCP servers and external tools | [mcp/](mcp/) |
| Literature intelligence | [literature/](literature/) |
| Research workflows | [workflow/AUTONOMOUS_RESEARCH_WORKFLOWS.md](workflow/AUTONOMOUS_RESEARCH_WORKFLOWS.md) |
| Specialist workforce | [workforce/AGENT_WORKFORCE.md](workforce/AGENT_WORKFORCE.md) |
| Policy and security | [policy/POLICY_AND_SECURITY.md](policy/POLICY_AND_SECURITY.md), [production/security-audit.md](production/security-audit.md) |
| Evaluation programme | [evaluation/](evaluation/) |
| HPC, GPU and Slurm | [hpc/](hpc/) |
| Simulation and biophysics | [simulation/README.md](simulation/README.md), [GPU packaging](hpc/GPU_PACKAGING.md) |
| Phase 2 recovery and representation controls | [WP1 year recovery](science/PHASE2_WP1_PUBLICATION_YEAR_RECOVERY.md), [WP2 datasets](science/PHASE2_WP2_DATASETS_AND_BUNDLES.md), [WP3 pins](science/PHASE2_WP3_EMBEDDING_PINS.md), [WP4 PCA controls](science/PHASE2_WP4_PCA_WIDTH_SWEEP.md) |
| Models, licences, availability | [models/](models/) |
| Science and limits | [science/](science/) |
| Production operation | [production/](production/) — deployment, configuration, observability, backup, troubleshooting |
| Development | [development/](development/) — setup, testing, conventions, release |

## Reading a status page honestly

Three vocabularies recur, and they are not interchangeable:

- **ready / degraded / unavailable** — a *deployment* can serve traffic (harness health,
  `/health/ready`). Degraded is a normal state on a stock offline install.
- **ready / partial / missing / attention / blocked** — a *project artefact* exists and verifies
  (the operations board's readiness checklist).
- **pass / fail / inconclusive / not_enough_runs** — an *evaluation gate* (the regression check).

None of them means "the science is right". A completed harness run means the tools ran and their
outputs were recorded; a passing gate means the pipeline did not regress against its own suite.

## Historical audits

Point-in-time notes kept for traceability, not as current state: `phase-2-readiness.md` …
`phase-5-readiness.md`, `production/phase-7-readiness.md`, `production/readiness-audit.md`. They
describe earlier milestones against the commits named inside them; the current picture is the
operations board (`docs/dashboard/09-operations.md`) and the evidence-status page.
