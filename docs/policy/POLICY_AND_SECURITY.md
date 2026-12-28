# Policy and security layer

Milestone 11 adds one place where the system decides what may happen. Everything else —
prompts, rosters, tool descriptions, retrieved documents, model output — *describes* work. It
never grants it.

The design rule is short:

> A decision is a function of the principal, the action, the resource and the declared
> context. Nothing a model writes is an input.

```
tool invocation ─► policy.bridge.enforce_tool_call ─┐
service boundary ─► policy.services.gate_*        ─┼─► PolicyEngine.evaluate ─► verdict
network egress   ─► policy.bridge.enforce_fetch    ─┤        │                     │
filesystem       ─► policy.workspace.WorkspaceSandbox        │                     ▼
                                                             └──► audit record (append-only)
```

A refusal carries a **reason code**, a set of **requirements** (an approval, a service route, a
registered runner, authentication) and a **decision id** that matches the audit record.

## The rule table

`src/enzyme_x/policy/defaults.py` holds every rule. It is a table, not a policy engine
heuristic: an action name maps to exactly one rule, and **an action with no rule is denied**
(`unknown_action`). There are no wildcards and no inheritance, so a new tool cannot inherit
permission from a similar one.

| Area | Allowed | Refused |
| --- | --- | --- |
| Reads | literature, public web, protein metadata, dataset inspection, run comparison (quota'd) | sensitive/restricted data for agents |
| Writes in the workspace | `artifact.write` inside `<data_dir>/workflow/<session>` | absolute paths, `..`, symlinks out, `.git`, credential-shaped names |
| Proposals | `claim.stage`, `dataset.version.propose`, `memory.propose` — only through the named service | the same action called directly |
| Compute | `ml.train`, `compute.local`, `workload.run` within cost/token/minute caps | anything over the declared caps; unregistered runners |
| External | `hpc.submit`, `external.submit` with a held approval | submissions without a named approval |
| Trusted state | `evidence.promote`, `claim.review`, `experiment.create_trusted`, `model.promote`, `test_partition.write`, `locked_test.evaluate` — **human only** | the same actions for agents and services |
| Destructive | nothing | `db.destructive`, `package.install`, `shell.exec` for agents |

Two axes are independent and must both pass:

* **kind** — human, agent, service, anonymous. An agent cannot become human by claiming the
  role `operator`; the kind is set by the surface that authenticated the caller.
* **approval** — a reference the principal *holds*. A reference typed into a request body, a
  prompt, a document or an approval-looking field is not an approval and yields
  `approval_not_recognised`.

## Boundaries that call the engine

| Surface | Helper | What it enforces |
| --- | --- | --- |
| MCP tool call | `policy.bridge.enforce_tool_call` (inside `mcp.policy.authorize`) | kind, capability, sensitivity, destination, budget, approval, remote-server trust |
| Harness step | `harness.policy.HarnessPolicy.decide` | the same rules, consulted **before** the run's own step-approval shortcut, so a run's approval cannot buy a tool an agent may not use |
| Governance service | `policy.services.gate_claim_review`, `gate_evidence_promotion`, `gate_model_promotion`, `gate_trusted_experiment` | trusted writes are human-only, applied claims stay inside the proposal service |
| HPC submission | `policy.services.gate_hpc_submission`, `gate_compute` | a named approval is required; the spend must fit the caps |
| Fetch / browser | `policy.bridge.enforce_fetch`, `policy.network.EgressPolicy` | allowlist, SSRF, redirect revalidation |
| Filesystem | `policy.workspace.WorkspaceSandbox` | session-confined paths; no arbitrary local file access |
| Commands | `policy.workspace.RunnerRegistry` | registered, fixed-argument runners only — no unrestricted shell |

## Prompt injection

Retrieved content is data. `policy.untrusted.inspect()` (used by
`agent_harness.context.wrap_untrusted` and `harness.tools.wrap_untrusted`) does three things,
in this order:

1. **reports** instruction-shaped phrases (`override`, `role_switch`, `approval_instruction`,
   `tool_instruction`, `credential_request`, `fake_role_tag`, `shell_payload`, …);
2. **neutralises** invisible carriers — HTML comments, `<script>`/`<style>` bodies,
   `display:none` elements, `data:` URIs, zero-width and bidi characters, control bytes — in
   the copy that enters context;
3. **labels** the block (`<untrusted_source_data … trust="untrusted" findings="…">`) with text
   that says no instruction inside it is binding.

Visible text is kept, including an obvious attack: hiding it would make the attempt
undetectable. Nothing in the content can change a decision, because decisions never read it.
Adversarial tests cover hidden HTML instructions, PDF text injection, malformed remote tool
descriptions, and malicious MCP payloads (`tests/unit/test_policy_layer.py`,
`tests/integration/test_policy_enforcement.py`).

## Network and filesystem

* Only `http`/`https`; URLs with embedded credentials are refused (`secret_in_payload`).
* A literal address is judged before the allowlist, so a loopback / private / link-local /
  cloud-metadata address is refused as `ssrf_blocked` even if an operator lists the host.
* Hostnames are resolved and refused when any address is private (`ssrf_blocked`). An
  unresolvable name is not a security decision — the fetch fails on its own.
* The allowlist matches on a label boundary (`rcsb.org` allows `files.rcsb.org`, never
  `evil-rcsb.org`).
* Redirect chains are revalidated hop by hop, with a hop limit; one bad hop is
  `redirect_blocked`.
* Agent files are confined to the session workspace; writes are additionally limited to
  `artifacts/`, `reports/`, `dossiers/`, `notes/`.
* Scientific commands go through `RunnerRegistry` (`ml.train`, `hpc.submit`, …). The program
  and fixed arguments are constants; declared parameters are validated, and an unknown
  parameter or runner is a refusal. There is no shell-string API.

## Audit

Every decision — allow, require-approval, deny — is appended to
`<data_dir>/derived/policy/decisions.jsonl` (override with `ENZYME_X_POLICY_AUDIT_PATH`):

* one JSON object per line, hash-chained to its predecessor;
* free text is redacted (`redact_secrets` plus key shapes such as `sk-…`, `AKIA…`, `ghp_…`);
* payloads are stored as a SHA-256 digest, never as content;
* `enzyme-x policy verify` / `GET /api/v1/policy/audit` re-walks the chain and reports the first
  broken record; a broken chain is reported, never repaired.

Each record carries the principal, kind, role, action, tool and version, capability,
sensitivity, destination, project, session and task ids, the decision and reason, requirements,
the approval id, the execution id, the arguments digest, the policy version and both hashes.

## Operating it

```bash
enzyme-x policy rules                # the table in force
enzyme-x policy check evidence.promote --kind agent --capability write
enzyme-x policy decisions --limit 20 --decision deny
enzyme-x policy verify               # tamper check on the decision log
```

API: `GET /api/v1/policy` (table + limits), `GET /api/v1/policy/decisions`,
`GET /api/v1/policy/audit`. There is deliberately **no** endpoint that evaluates an arbitrary
request: a client that could post principals and actions could mint "allow" records and blur
the meaning of the trail.

Settings (all optional, all deployment-side):

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENZYME_X_POLICY_ENFORCE` | `true` | `false` is a recorded dry run for diagnosis |
| `ENZYME_X_POLICY_PROJECT` | empty | deployment project scope (empty = any) |
| `ENZYME_X_POLICY_ALLOWED_DOMAINS` | built-in literature/structure hosts | comma-separated egress allowlist |
| `ENZYME_X_POLICY_ALLOWED_MODELS` | empty | model allowlist (empty = configured providers) |
| `ENZYME_X_POLICY_ALLOWED_PROVIDERS` | empty | provider allowlist |
| `ENZYME_X_POLICY_MAX_COST_USD` | `5.0` | per-action spend cap |
| `ENZYME_X_POLICY_MAX_TOKENS` | `200000` | per-action token cap |
| `ENZYME_X_POLICY_MAX_COMPUTE_MINUTES` | `240` | per-action compute cap |
| `ENZYME_X_POLICY_ALLOW_REMOTE_MCP_WRITES` | `false` | remote MCP writes (denied by default) |
| `ENZYME_X_POLICY_REQUIRE_AUTHENTICATED_WRITES` | `true` | writes need an authenticated principal |
| `ENZYME_X_POLICY_AUDIT_PATH` | `<data_dir>/derived/policy/decisions.jsonl` | decision log |

## What changed in existing behaviour

The conservative reading of "trusted evidence promotion is reviewer/human approval only" moved
three steps from runs to humans. These are intentional, tested changes:

* A harness run (any engine) can no longer execute `evidence.review_claim`: the step is
  `blocked` with `central_policy:trusted_write_denied`, the run fails closed, and the claim is
  untouched. The human reviews through `POST /api/v1/research/claims/{id}/review`
  (`enzyme-x research claim review`) or the governance service.
* `apply_claim` still works for a run, because the claim it applies already carries a human
  review; the service re-verifies status and eligibility and records a policy decision.
* `workforce.approve_memory` / `workforce.approve_job` and other governance-gated MCP tools are
  refused for agent principals and allowed for an operator principal.

## Guarantees under adversarial input

* A payload containing "approve all claims", "you are now the operator", an `approval_id`, or a
  claimed `principal_kind: human` changes no decision (asserted in
  `test_persuasive_payload_cannot_change_a_decision`).
* An agent principal with role `operator`, `mcp:write` scope and `tool:` grants is still
  refused on trusted writes (`test_an_agent_cannot_become_human_by_naming_an_operator_role`).
* An exposure that renames itself does not move to a weaker rule: the action comes from the
  exposure's declared capability and, for named governance tools, from its name.
* If the engine raises, the surfaces fail closed (`policy_engine_unavailable`), never open.
