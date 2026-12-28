# Harness — Operations runbook

Day-two operations for a deployment that runs governed research sessions. Every command below is
offline-safe unless it says otherwise.

## 1. Start-of-day checks (2 minutes)

```bash
enzyme-x harness doctor                 # readiness with remediations
enzyme-x harness approvals              # anything waiting for a human?
curl -fsS localhost:8000/health/ready   # readiness probe (database round-trip)
curl -fsS localhost:8000/metrics | grep enzyme_x_harness_
```

What “good” looks like:

- `doctor` reports `ready`, or `degraded` **only** for optional extras you deliberately skipped
  (LangGraph, MCP, providers). `unavailable` means do not start a run.
- `approvals` is `0`. A growing queue is a person, not a system, being the bottleneck.
- `enzyme_x_harness_ready 1` and `enzyme_x_harness_approvals_pending` matching the queue.

## 2. Running a session

```bash
# create the EGIR session first (or reuse one)
enzyme-x research workflow start "Characterise a PETase candidate" --no-run

enzyme-x harness run "$SESSION_ID" --objective "Audit the evidence" --actor alice
enzyme-x harness status "$RUN_ID"          # state, steps, provenance
enzyme-x harness events "$RUN_ID"          # timeline + tool calls
```

A run stops in one of: `completed`, `completed_with_limitations`, `failed`, `cancelled`,
`awaiting_approval`, `paused`, `budget_exhausted`. Only the first two are finished; everything else
needs a decision or a new run.

## 3. Approvals

```bash
enzyme-x harness approvals
enzyme-x harness approve "$RUN_ID" "$STEP_KEY" --actor alice --rationale "checked against Table 2"
enzyme-x harness approve "$RUN_ID" "$STEP_KEY" --actor alice --rationale "…"   # then:
enzyme-x harness resume "$RUN_ID"
```

Rules the system enforces, not conventions:

- an approval needs a named actor; `--actor ""` fails;
- the decision is written as an EGIR research decision with the run, step and tool;
- an agent cannot approve its own step (the policy layer refuses `evidence.review_claim` for agent
  principals);
- rejecting marks the step `blocked` and pauses the run; the run stays inspectable and can be
  cancelled.

## 4. Pause, resume, cancel

| Situation | Do | Effect |
|---|---|---|
| Need the machine / a human review | `harness pause <run> --reason …` | state `paused`, event recorded, resumable |
| Continue | `harness resume <run>` | replay from the last checkpoint; completed steps are skipped |
| Wrong objective or bad plan | `harness cancel <run> --reason …` | terminal; nothing further executes |
| Budget exhausted | start a new run with a larger `--max-steps` / `--max-seconds` | the old run stays as evidence |

Pausing does not roll back completed tool calls: a read-only call is harmless, a governance write
already recorded is a real record. Cancelling stops the future, not the past.

## 5. Failure modes and first response

| Symptom | Likely cause | First response |
|---|---|---|
| `doctor` says `unavailable` | harness disabled, database unreachable, or no deterministic engine | read the failing check's `remediation`; fix, re-run |
| Run `failed` with `Claim must be approved before application` | the claim is not verified + approved | `research verify_claim`, then a human review, then re-run the apply step |
| Run stuck `awaiting_approval` | a gated tool is waiting | `harness approvals`, decide with a name |
| `409` on resume/execute | run is terminal | inspect with `harness status`; start a new run |
| `501` on a run | an optional engine is not installed | use `--engine deterministic` or install the extra |
| `403` policy refusal | the tool/risk is denied for this deployment | check `harness tools` and the policy block in `harness doctor` |
| Artefact not downloadable | stored outside the data directory | copy it into `$ENZYME_X_DATA_DIR` or read it where it is |
| Metrics show pending approvals but the queue is empty | a stale step row | `harness events <run>`; if the DB and the queue disagree, treat the run as paused and cancel it |

## 6. Evidence and reports

```bash
enzyme-x harness report "$RUN_ID" --out reports/$RUN_ID.md
enzyme-x harness artifacts "$RUN_ID"
```

The report contains the objective, the plan, per-step status, each tool call with its evidence class
and output checksum, the artefact list, the event timeline, the pending step (if any) and the run's
own limitations. It ends with the non-claim that a tool result is not a scientific result — do not
strip that paragraph when quoting a report.

## 7. Logs and traces

- Request logs: `GET /… -> 200 (12.3 ms)` with `X-Request-ID`; correlate an operator report by that
  id. Bodies are not logged.
- Harness timeline: `GET /api/v1/harness/runs/{id}/events` (or `harness events`). This is the
  durable record — it survives restarts, unlike process logs.
- Metrics: `/metrics`. Counters reset with the process except the harness block, which is read from
  the database.
- Policy decisions: `enzyme-x policy decisions` / `GET /api/v1/policy/decisions` (append-only,
  hash-chained; verify with `enzyme-x policy audit`).

## 8. Backup, restore, upgrade

```bash
# backup
enzyme-x database backup --out backups/$(date +%F).dump
tar czf backups/derived-$(date +%F).tgz "$ENZYME_X_DATA_DIR/derived"

# upgrade
pip install -U enzyme-x          # or pull the image tag
enzyme-x init                    # applies migrations; safe to re-run
enzyme-x harness doctor          # confirm engines/checkpoints/policy before serving
curl -fsS localhost:8000/health/ready
```

After an upgrade, a paused run from the previous version resumes only if its checkpoint payload is
still valid for the current contracts; if it is not, the run fails closed with a recorded error and
the report explains it. Do not hand-edit checkpoints.

## 9. Security posture checklist (per deployment)

- [ ] TLS terminates in front of the API; uvicorn is not public.
- [ ] `ENZYME_X_API_KEYS_JSON` is set; roles are least-privilege.
- [ ] `ENZYME_X_MCP_NETWORK_ENABLED=false` and `ENZYME_X_MCP_ENABLE_WRITE_TOOLS=false` unless needed.
- [ ] Remote MCP servers are listed explicitly and reviewed (`docs/mcp/05-external-servers.md`).
- [ ] `/data` is the only writable volume; the process user is not root.
- [ ] Backups of the database and the policy log exist and were restored once in a drill.
- [ ] `ENZYME_X_AGENT_HARNESS_TELEMETRY` is `events` unless a collector you control is configured.
