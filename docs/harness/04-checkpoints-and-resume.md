# Checkpoints, resume and recovery

## What a checkpoint contains

A JSON record per execution pass:

```json
{
  "run_id": "…", "sequence": 2, "engine": "deterministic",
  "state": "awaiting_approval", "step_index": 5,
  "completed_steps": ["session_overview", "knowledge_indicators", "detect_gaps"],
  "budget_usage": {"steps": 5, "tool_calls": 5, "seconds": 0.84, "retries": 0},
  "pending_step": "review",
  "payload_checksum": "…", "created_at": "…", "engine_state": {"halted_reason": null}
}
```

Execution state only. No proteins, experiments, claims or model artefacts.

## Where they live

* Default root: `ENZYME_X_HARNESS_CHECKPOINT_DIR`, else
  `<data_dir>/derived/harness/checkpoints`.
* Layout: `<root>/<run_id>/000001.json`, `000002.json`, … (atomic write, newest
  retained up to `ENZYME_X_HARNESS_MAX_CHECKPOINTS_PER_RUN`).
* LangGraph adds its own graph checkpoints at `<root>/langgraph/<run_id>.sqlite`.
* Paths are validated against traversal (`core.security.confined_path`), and
  run ids must match `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`.

## Integrity

Each record carries a SHA-256 over its canonical JSON (excluding the checksum
field). On load the checksum is recomputed; a mismatch raises
`HarnessCheckpointError` instead of resuming from tampered state. Tests cover
this (`test_checkpoint_files_are_integrity_checked`).

## Resume semantics

1. `HarnessService.execute(run_id)` reloads the run row, its step rows and the
   approved step keys.
2. The engine rebuilds the `StepMachine` with the persisted step history, so
   `completed`/`skipped` steps are not re-executed and a previously
   `awaiting_approval` step runs only when its approval exists.
3. A new checkpoint is written with an incremented sequence.

Guarantees and non-guarantees:

* **Guaranteed**: completed steps are not re-run inside the same run; a run is
  never restarted from scratch by an API/CLI resume.
* **Guaranteed**: a terminal run (`completed*`, `failed`, `cancelled`) cannot be
  executed again; `budget_exhausted` runs require a new run with a bigger
  budget.
* **Not guaranteed**: exactly-once side effects for tools that are not
  idempotent if the process dies *after* a tool committed but *before* the step
  row committed. Tools are written to be idempotent where the underlying
  service is (gaps upsert, verification is deterministic, metadata ingestion
  deduplicates, governance application returns the existing experiment).

## Crash recovery example

```bash
enzyme-x harness run <session>          # crashes mid-plan
enzyme-x harness status <run-id>        # shows persisted steps
enzyme-x harness resume <run-id>        # continues; completed steps skipped
```

## Interrupting a run

`enzyme-x harness cancel <run-id> --reason "…"` sets `cancelled`, records an
EGIR event and stops further execution. It does not undo scientific writes
already made by completed steps; those are reverted through EGIR governance
(for example `governance.rollback_claim`), never by the harness.
