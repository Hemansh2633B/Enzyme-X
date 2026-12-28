# Example: a PETase research session through the harness

An end-to-end walkthrough that needs no network, no GPU and no API key. It shows the shape of a
governed session: an EGIR session, a harness run over it, an approval, a report, and the honest
labels on what came out.

The subject — a PET hydrolase candidate (PETase) and its measured TPA release — is chosen because the
repository already ships literature fixtures for it, so the demonstration is reproducible offline.

## 0. Prepare a data directory

```bash
export ENZYME_X_DATA_DIR="$PWD/demo-data"
enzyme-x init
enzyme-x harness doctor
```

`doctor` will say `degraded` on a clean install: the deterministic engine, database, checkpoints and
policy are fine, but no model provider is configured and the `mcp` extra is not installed. That is the
expected offline state; each check carries the remediation that would fix it.

## 1. The one-command demo

```bash
enzyme-x harness demo --objective "Screen PETase candidates and check the evidence" \
                      --out reports/petase-demo.md
```

What it does:

1. creates an EGIR research session;
2. creates a harness run with three read-only steps —
   `research.session_overview`, `research.list_open_gaps` (limit 3), `research.list_pending_claims`
   (limit 5);
3. executes them with the deterministic engine, writing a checkpoint after each;
4. renders `reports/petase-demo.md`.

The report contains the objective, the plan and its rationale, the engine, the state, budget usage
(`3/20 steps`, `3/40 calls`), the checkpoint store, one row per tool call (service path, evidence
class, duration, output checksum), the artefact list (empty), the event timeline and the limitations —
ending with the statement that these results are **not a scientific claim**.

Because the deterministic engine does not meter models, the token/cost line reads **not metered**.

## 2. A run you control, with a real gate

```bash
SESSION_ID=$(enzyme-x harness demo --json | jq -r .session_id)

# read-only exploration first
enzyme-x harness run "$SESSION_ID" \
  --engine deterministic \
  --step 'overview=research.session_overview:{}' \
  --step 'claims=research.list_pending_claims:{"limit": 5}'
```

Then take one pending claim through the governed path. **The agent may verify, but never review:**

```bash
# a human reviews the claim through EGIR governance (not through the harness)
enzyme-x research claims review "$CLAIM_ID" --reviewer reviewer-a --action accepted \
  --rationale "table 2 matches the extracted value"

# the harness may now apply it — and applying is gated
RUN=$(enzyme-x harness run "$SESSION_ID" --json \
  --step "apply=evidence.apply_claim:{\"claim_id\": \"$CLAIM_ID\"}" | jq -r .run_id)

enzyme-x harness approvals
enzyme-x harness approve "$RUN" apply --actor curator \
  --rationale "verified against table 2, unit identity confirmed"
enzyme-x harness resume "$RUN"
enzyme-x harness report "$RUN" --out "reports/$RUN.md"
```

If a step is refused instead:

```bash
enzyme-x harness reject "$RUN" apply --actor curator --rationale "assay conditions are missing"
```

the step is recorded as `blocked`, the run becomes `paused` (inspectable, cancellable) and the queue
no longer lists it — no phantom decision stays behind.

## 3. What the review saw

Read the report bottom-up. The timeline explains the order of operations; the tool-call table explains
where each number came from:

| Column | Why it matters |
|---|---|
| `service` | which code path produced the value (`enzyme_x.research.verification.verify_and_audit`) |
| `evidence_class` | `literature_assertion` for a paper's number, `experimental` only for a curated record |
| `gate` | `allow` or `approval` — whether a human stood in front of the write |
| `duration_ms` | how long the call took; a 0 ms call means it did not touch a database |
| `output_checksum` | the exact bytes, so a rerun can be compared |

In the dashboard's **Research Harness** tab the same rows appear with the provenance badges, the
checkpoint list (resumability), the artefact metadata and the pending step, and the approval queue is
where the curator's name is typed.

## 4. Verify reproducibility

```bash
enzyme-x harness events "$RUN" --json > /tmp/a.json
# re-create the run from the same session and the same steps
enzyme-x harness run "$SESSION_ID" --step ... --json > /tmp/b.json
```

The tool-call checksums for the read-only steps are identical; timestamps and run ids differ. A
governance write is **not** byte-identical on a second run (the underlying record already exists) —
that difference is the point: writes are decisions, not recomputations.

## 5. What this example does not show

- It does not call a language model, a GPU, or a Slurm cluster (see
  `docs/harness/11-unsupported-and-unverified.md`).
- It does not establish any biological fact about PETase; it demonstrates the plumbing that keeps an
  assertion labelled as literature until a human promotes it.
- Its claim values come from the repository's literature fixtures, not from a new experiment.
