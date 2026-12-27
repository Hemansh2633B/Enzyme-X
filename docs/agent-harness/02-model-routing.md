# Model roles and capability-aware routing

## Roles

| Role | Purpose | Typical configuration |
|---|---|---|
| `supervisor` | decomposes the task, decides what to delegate, writes the final proposal | high-reasoning model |
| `worker` | executes one bounded sub-task | cost-effective general model |
| `critic` | independent review of a supervisor/worker proposal | a **different provider or model** (independence is enforced) |

Roles are configured; nothing is hardcoded:

```jsonc
// ENZYME_X_AGENT_HARNESS_PROVIDERS
[
  {
    "name": "main",
    "kind": "openai_compatible",
    "base_url_env": "ENZYME_X_LLM_BASE_URL",   // name only, never a value
    "api_key_env": "ENZYME_X_LLM_API_KEY",     // name only, never a value
    "timeout_seconds": 120
  },
  {
    "name": "independent",
    "kind": "native",
    "native_package": "langchain_anthropic"    // optional dependency group
  }
]

// ENZYME_X_AGENT_HARNESS_MODELS
[
  {"provider": "main", "alias": "reasoner", "model_id": "<provider-side id>",
   "capabilities": {"supports_tools": true, "supports_structured_output": true,
                    "context_window": 128000,
                    "cost_per_1k_input_tokens": 0.003,
                    "cost_per_1k_output_tokens": 0.015}},
  {"provider": "main", "alias": "cheap", "model_id": "<provider-side id>",
   "capabilities": {"supports_tools": true, "context_window": 32000}},
  {"provider": "independent", "alias": "reviewer", "model_id": "<provider-side id>",
   "capabilities": {"supports_structured_output": true, "context_window": 200000}}
]

// ENZYME_X_AGENT_HARNESS_ROLES
{"supervisor": "main:reasoner", "worker": "main:cheap", "critic": "independent:reviewer"}
```

An **alias** is a configuration label. The harness never claims the provider
actually serves that model: availability means "the endpoint/key env var names
are set", reported as `endpoint configured (reachability unverified)`.

## Capability declaration

`CapabilitySet` is tri-state: `true`, `false` or `null` (unknown).

| Field | Effect when `null` |
|---|---|
| `supports_tools` | cannot satisfy a tool requirement (`tools_unknown`) |
| `supports_structured_output` | cannot satisfy a structured-output requirement |
| `supports_streaming` | informational only (no requirement uses it yet) |
| `context_window` | cannot satisfy `min_context_tokens` |
| `max_output_tokens` | passed to the adapter as a ceiling when set |
| `cost_per_1k_*` | cost cannot be estimated → rejected when a cost ceiling/budget applies |

## Routing algorithm

Deterministic, in this order, with every rejection recorded:

1. **Candidate pool** — the role's configured alias first, then every other
   declared alias (role-preferred, not role-exclusive).
2. **Availability** — disabled harness/provider/alias, missing base URL or key
   env var, missing native package → `unavailable:<reason>`.
3. **Policy** — fake models only when `allow_fake_models`; provider allowlist;
   critic independence (critic provider ≠ supervisor provider by default).
4. **Capabilities** — tri-state satisfaction as above.
5. **Budget** — remaining model calls/tokens from `BudgetSnapshot`; per-call
   cost ceiling (`max_cost_per_call_usd`) and remaining cost budget when set.
6. **Selection** — the role's configured alias if it survived; otherwise the
   cheapest eligible alias (ties broken by label) when `prefer_lowest_cost`,
   otherwise declaration order.

The decision is stored on `agent_harness_tasks.route`:

```json
{
  "role": "supervisor",
  "selected": {"provider": "main", "model_alias": "reasoner", "available": true},
  "rationale": [
    "role=supervisor",
    "requirements=tools:not_required,structured:not_required,min_context:any",
    "budget=calls:30,tokens:200000,cost:unbounded",
    "reject independent:reviewer: policy:critic_not_independent(...)",
    "select main:reasoner",
    "selection matches the configured role alias"
  ],
  "rejected": [{"model": "main:cheap", "reasons": ["budget:estimated_cost_exceeds_ceiling(0.002)"]}]
}
```

No secret is ever part of a decision: provider descriptions expose env-var
**names** and booleans only.

## Budget interaction

`BudgetSnapshot.from_limits(limits, usage, remaining)` is recomputed before each
attempt, so a task that already burned 80% of its token budget routes the next
call with a smaller remaining budget; if nothing is left, routing fails with an
explicit reason instead of attempting a call.

## Startup validation (no network)

`HarnessConfig` validation checks: known roles, declared alias references,
duplicate providers/aliases, budget sanity (task ≤ session wall clock, retry
delay ordering), and that an enabled harness has a `supervisor`. Provider
"availability" is computed from environment presence and installed packages
only — no request is made. `tests/unit/test_agent_harness_isolation.py` and
`test_agent_harness_runtime.py::test_initialisation_makes_no_network_calls`
enforce this.

## Operating advice

* Declare capabilities **only** for what you verified for that provider/model
  version; omit what you do not know. Unknown is safer than optimistic.
* Give the critic a genuinely different provider. The router refuses to select
  the supervisor's provider for the `critic` role when
  `require_critic_independence` is true (default).
* Keep `max_cost_usd` unset unless every candidate declares costs; otherwise
  routing correctly refuses to guess.
* Use `engine: "fake"` plus `HarnessConfig.fake()` for tests and dry runs: it
  never touches the network and mirrors the real routing rules.
