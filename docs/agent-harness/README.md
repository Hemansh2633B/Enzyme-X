# Agent harness (Milestone 1)

Optional supervisor / worker / critic runtime over EGIR sessions, with
capability-aware model routing, hard budgets, checkpointed threads and
secret-free telemetry.

| Document | Contents |
|---|---|
| [01-runtime-architecture.md](01-runtime-architecture.md) | problem, decisions, components, identity, budgets, secrets, verified vs unverified |
| [02-model-routing.md](02-model-routing.md) | roles, configuration aliases, capability declarations, routing algorithm, operating advice |

Not to be confused with [`docs/harness/`](../harness/README.md) (Milestone H1),
which executes **tools** under EGIR governance. This package runs **agents**;
tool/MCP integration is a later milestone.

## Quick start (offline)

```python
from enzyme_x.agent_harness import TaskRequest, create_harness
from enzyme_x.agent_harness.config import HarnessConfig
from enzyme_x.agent_harness.factory import HarnessDependencies

config = HarnessConfig.fake()          # fake providers, no network, no SDK
harness = create_harness(config, HarnessDependencies(session_factory=factory))
result = harness.run_research_task(
    TaskRequest(session_id="<existing EGIR session id>", objective="Audit TPA evidence")
)
print(result.status, result.route.rationale, result.usage)
```

## Quick start (Deep Agents)

```bash
pip install "enzyme-x[agents]"
export ENZYME_X_AGENT_HARNESS_ENABLED=true
export ENZYME_X_AGENT_HARNESS_PROVIDERS='[{"name":"main","kind":"openai_compatible","base_url_env":"ENZYME_X_LLM_BASE_URL","api_key_env":"ENZYME_X_LLM_API_KEY"}]'
export ENZYME_X_AGENT_HARNESS_MODELS='[{"provider":"main","alias":"reasoner","capabilities":{"supports_tools":true,"context_window":128000}}]'
export ENZYME_X_AGENT_HARNESS_ROLES='{"supervisor":"main:reasoner"}'
```

## Status (2026-12-27)

Verified offline: import isolation, configuration validation without network,
routing decisions, budgets/deadlines/cancellation/retries/depth, checkpoint
identity and restart/resume, secret redaction, Deep Agents adapter with a fake
LangChain chat model, `agents` extra wheel installation.

Not verified: any live provider call or cost/latency measurement, declared
provider capabilities, OpenTelemetry export to a collector (SDK not installed
here), tool calling, MCP, multi-process concurrent checkpoint writers.
