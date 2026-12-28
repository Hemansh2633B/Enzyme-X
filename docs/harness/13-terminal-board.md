# Harness — the terminal board (`enzyme-x harness tui`)

One screen that answers the operator's four questions in order: *can this deployment run
anything?*, *what ran?*, *what did it touch?*, *what is waiting for me?*

```bash
enzyme-x harness tui                     # live, refreshes every 3 s; Ctrl-C to leave
enzyme-x harness tui --once              # a single frame (also what a non-TTY gets)
enzyme-x harness tui --run <run-id>      # focus one run
enzyme-x harness tui --session <id>      # only runs of one EGIR session
enzyme-x harness tui --interval 10       # slower refresh; --limit 25 for a longer list
```

The board is **read-only by design**. Approving a gated step must name an accountable human, so it
stays in `harness approve` / `harness reject` / the API; every empty panel prints the exact command
that fills it, including the run and step ids.

## What each panel means

| Panel | Source | Notes |
|---|---|---|
| Header | `production.harness_health` | status (`ready`/`degraded`/`unavailable`), engine list, database reachability, checkpoint store, provider count, pending approvals, frame time |
| **Needs attention** | the same health checks | only non-`ok` checks, each with its remediation — never a bare "degraded" |
| **Runs** | `repo.list_runs` | short id, state, session, `completed/total` steps, tool calls, objective; `▸` marks the focused run |
| **Run detail** | `production.run_timeline` | plan with per-step status, gate and duration; tool calls with evidence label, duration and output checksum; the checkpoint count; resumable yes/no; the last events |
| **Approvals** | `production.approval_queue` | only steps genuinely awaiting a decision, with the copy-pasteable approve/reject command |
| Footer | — | refresh interval, how to quit, where to read the full report |

Colour is used for state only: green finished, yellow finished-with-limitations or skipped, red
failed/cancelled, magenta a decision, cyan paused. Text always carries the state too, so the board
is readable in a pipe, a log capture or a monochrome terminal.

## Honesty rules the board keeps

- **No fabricated numbers.** The deterministic engine reports no token or cost usage; the board
  shows none rather than a `0`.
- **Evidence labels, not confidence.** A tool call shows *experimental evidence*, *literature
  claim*, *computational prediction*, *hypothesis* or *unclassified* — the class of the output, not
  a score. The frame ends with the sentence that a completed call is not a scientific result.
- **States, not stack traces.** An unreadable run id prints `run … could not be read: …` in the
  panel; a database failure appears in the header and the attention list.
- **Empty means empty.** No runs → `enzyme-x harness demo`; no session runs →
  `enzyme-x harness run <session>`; no approvals → "every approval-gated step has been decided".

## Implementation notes

- `src/enzyme_x/harness/tui.py` — `HarnessTui.snapshot()` opens its **own short session per frame**,
  so the board never shows a stale identity-mapped row and never holds a transaction while a
  human reads it.
- Rendering uses Rich (`Group`, `Panel`, `Table`); the CLI drives the loop with `Live`, and falls
  back to a single frame when stdout is not a TTY (`--once` or `| less`).
- No keyboard handling: Rich's `Live` does not own the terminal's input portably, and a
  half-working key handler is worse than none. The commands are in the footer.
- Tests render frames into a `StringIO` console (`tests/unit/test_harness_tui.py`) and assert on
  the text: empty-state commands, provenance labels, the exact approval command, and that the
  board picks up a run created *after* the first frame was drawn.

## Related

- [`09-operations-runbook.md`](09-operations-runbook.md) — what to do when a panel is not green
- [`07-production-surface.md`](07-production-surface.md) — the same data over the API and CLI
- [`10-tool-and-mcp-catalogue.md`](10-tool-and-mcp-catalogue.md) — what the tools and risk classes mean
