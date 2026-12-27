# Checkpointing and Recovery

## Task-level checkpoints

Inference and feature tasks checkpoint **per task**, not per operation:
each task directory holds `state.json` (lifecycle + attempt history,
written atomically), `outputs/` (immutable artifacts), `logs/`, and —
on success — a sealed `manifest.json` with SHA-256 checksums.

Recovery behaviour after interruption (timeout, node loss, OOM kill,
preemption, disconnect):

1. Persisted state identifies the task and its attempts.
2. Completed tasks whose checksums re-validate are **reused** untouched.
3. Partial/corrupt outputs are detected by checksum mismatch and
   recomputed; sibling tasks keep their validated outputs.
4. Only unfinished work re-runs.

## Retry policy

`RetryPolicy(max_attempts, base_delay_seconds)`:

- **Transient** failures (timeouts, OS errors, OOM-class exceptions,
  non-zero command exits other than 2) retry up to `max_attempts`,
  with every attempt recorded (timing, error, status).
- **Permanent** failures fail fast on attempt 1: `PermanentTaskError`,
  configuration/validation errors (`ValueError`, `TypeError`,
  `KeyError`, missing input files), and command exit code 2
  (usage/config error convention).
- A task is never marked complete before output validation.

## Training checkpoints

For model training, Enzyme-X's reproducibility contract is the
**training-run record + sealed model artifact** (hyperparameters, seed,
dataset checksum, library versions, OOF metrics) rather than
optimizer-state checkpoints, because the regression catalogue is
CPU/sklearn-classical: refitting deterministically from the manifest
reproduces the model. Neural fine-tuning (not currently a production
path — see MULTI_TASK/REGRESSION docs) must record model + optimizer +
scheduler + RNG state in its run artifact before any HPC training claim;
that requirement is documented here so it is not discovered later.
`enzyme-x experiments replay <run_id>` re-executes a recorded
configuration and refuses if the dataset checksum moved.

## Demonstrated behaviour (unit-tested)

- Transient failure twice → success on attempt 3.
- Permanent failure → exactly 1 attempt.
- Simulated crashed worker (`state.json` stuck at `running`, partial
  output) → recovery overwrites only the incomplete artifact.
- Corrupt output (checksum mismatch) → recompute, never reuse.
- Workflow resume → all stages `reused=true`, zero re-execution.
