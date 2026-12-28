# 01 — Architecture

## Layers

| Layer | Module | Responsibility |
|---|---|---|
| Metadata | `schemas.py`, `registry.py` | specs for tools/resources/prompts, server descriptors, manifests, binding verification |
| Services | `services.py` | the canonical implementations the exposures point at (thin over existing Enzyme-X services) |
| Context | `context.py` | explicit dependency bundle passed to every service (`db`, `settings`, access, execution id) |
| Authorisation | `policy.py` | role allowlists, grants/scopes, authentication requirement, `HarnessPolicy` bridge |
| Guards | `security.py` | SSRF validation, rate limiter, concurrency cap, circuit breaker, caps, env scoping |
| Execution | `executor.py` | the single call path: validate → authorise → guard → run → normalise → audit |
| Results | `results.py` | one envelope: content, artifacts, source ids, warnings, truncation, provenance |
| Audit | `audit.py` | append-only JSONL records, redacted |
| Auth | `auth.py` | static bearer verifier, OAuth `AuthSettings`, per-request identity |
| Transport | `transport.py` | SDK server construction, stdio, Streamable HTTP app, DNS-rebinding allowlist |
| Native | `native.py` | typed Python wrappers over the same executor |
| External | `client.py` | allowlisted remote servers, grants, secret scoping, untrusted wrapping |
| Discovery | `discovery.py` | `list`, `inspect`, `describe`, `doctor` payloads |
| Servers | `servers/*.py` | seven first-party exposure modules (metadata only) |
| Literature services | `services_literature.py` | canonical functions behind the live literature tools |

## The one-implementation rule

`McpToolSpec.service` is a dotted path, not a handler:

```python
McpToolSpec(
    name="protein.profile",
    service="enzyme_x.mcp.services.protein_profile",   # resolved at call time
    ...
)
```

`ToolExecutor._run_with_timeout` imports that path (`resolve_service`), opens the
declared database session, and calls it with the validated arguments and a
context object. Consequences:

* there is exactly one copy of each operation;
* a broken binding fails `enzyme_x mcp doctor` (and a unit test), not a live
  agent request;
* the native wrapper (`NativeToolset.protein_profile`) and the MCP tool
  (`protein.profile`) differ only in wire encoding — a test compares their
  `stable_view()` and asserts equality.

## Call lifecycle

```
arguments ──► pydantic (extra="forbid")        invalid → status "invalid", audited
            ──► role allowlist + grants + policy   denied → "denied"/"approval_required"
            ──► rate limiter → breaker → concurrency slot
            ──► service in a worker thread, bounded by the declared timeout
            ──► normalise (caps, source ids, artifacts, warnings, truncation)
            ──► provenance (checksums, timing, permission, trust)
            ──► audit record (redacted arguments, decision, status, checksum)
```

Every failure mode is a *result*, not an exception: the MCP client receives
`isError=true` with a message, and the audit trail records why. The one exception
is authorisation: a denied call still returns a result, but it is never executed.

## Concurrency and timeouts, honestly

The service call runs in a small thread pool so a hung service cannot block the
event loop. A Python thread cannot be killed, so a timeout reports
`status="timeout"`, trips the breaker, and abandons the worker; the underlying
call may still finish in the background. That limitation is stated here rather
than hidden.

## Session management

Database sessions are opened inside the worker thread (never shared across
threads) and closed in a `finally`. Services that do not touch the database set
`needs_db=False`; the executor then passes `db=None`.

## Interaction with earlier milestones

* `enzyme_x.harness` (H1) provides the policy engine and risk classes used here.
* `enzyme_x.mcp_adapter` (H1) remains the stdio bridge for *harness* tools and is
  untouched; this package is the MCP platform for *scientific* services.
* `enzyme_x.agent_harness` (M1) does not import this package, and this package
  does not import the agent runtime. Wiring MCP tools into the Deep Agents
  engine is a later milestone.
* `enzyme_x.literature` (M4) owns providers, dedup, ranking, full text, spans,
  extraction and staging. `services_literature.py` only orchestrates it, so the
  same code serves the CLI, the MCP tools and the tests.
