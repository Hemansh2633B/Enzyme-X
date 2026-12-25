# Performance Baseline (measured, Phase 7)

Reproduce with: `uv run python scripts/perf_baseline.py`
(fresh numbers will differ by hardware — that is expected and fine).

## Measured on the Phase 7 audit machine

Environment: 2-core x86_64 sandbox, Python 3.11.2, SQLite, demo database
(2 proteins, 1 experiment, 238 graph nodes / 300 edges) after
`scripts/demo_offline.py`. These are **baseline reference numbers, not
promises** — do not quote them as guarantees on other hardware.

| Metric | Median / value |
|---|---|
| CLI startup (`enzyme-x --help`, subprocess, best of 2) | 1.125 s |
| App construction (`create_app`) | 0.017 s |
| `GET /health/live` (median of 20) | 6.94 ms |
| `GET /api/v1/dashboard/overview` (median of 20) | 16.86 ms |
| `GET /api/v1/graph/overview` (median of 20) | 32.14 ms |
| `GET /api/v1/graph/subgraph` depth=2 (median of 20) | 7.91 ms |
| Incremental graph sync (no-op, 238-node graph) | 0.096 s |
| Active-learning recommend (5, no predictions) | 0.017 s |
| Peak RSS (CLI + API + services imported) | ≈108 MB |

## Reading the numbers

- CLI startup is dominated by Typer app construction; interactive use is
  unaffected, batch scripting should call services in-process.
- Latencies include TestClient transport overhead; real uvicorn latency is
  of the same order on loopback.
- Graph overview cost grows with stored graph size (NetworkX load per
  call); subgraph queries stay fast because they are SQL-bounded.
- Re-run after upgrades and append dated entries here when shifts exceed
  ~25% so regressions are visible in review.

## Optimization pass (2026-12-25) — measured before/after

Method: seeded scratch DB at scale (300 proteins, 900 experiments,
2796 graph nodes / 5251 edges, synthetic_test-labelled), service-level
timing with SQL statement counting, plus a live-HTTP user journey
(import -> validate -> review -> promote, graph queries, dashboard).

| Operation | Before | After | Change |
|---|---|---|---|
| `dashboard.overview` (300 proteins) | 135.9 ms, **910 SQL** | 5.2 ms, 19 SQL | SQL aggregates replace per-protein N+1 |
| `dashboard.protein_statistics` | 117.3 ms, 901 SQL | 1.4 ms, 6 SQL | distinct-count aggregates |
| `graph.graph_statistics` | 270.8 ms | 57.2 ms | single shared load; column-pruned rows (no ORM/JSON hydration) |
| `graph.research_coverage` | 14.2 ms | 3.9 ms | SQL group-by |
| CLI `--help` wall (demo machine) | 1.125 s | 0.507 s | lazy pandas import in dataset exporters (318 ms of startup) |
| Frontend initial JS | 644 kB single chunk (204 kB gzip) | 43 kB app + 141 kB react-vendor (57 kB gzip); graph view lazy (461 kB on demand) | manualChunks + React.lazy |

Demo-DB baseline re-run after optimisation: CLI 0.507 s, dashboard
overview median 10.6 ms, graph overview 10.5 ms, subgraph depth=2
24.1 ms (note: earlier subgraph figure measured a 422 error path —
wrong query parameter in the measurement script; now fixed to
`center=` and re-measured honestly).

Regression guards: `tests/unit/test_dashboard_performance.py` pins
bounded statement counts and the pandas-free CLI import boundary.

Bugs found by the live journey (fixed): `GET /evidence/imports` was
shadowed by `/evidence/{claim_id}` (route order) returning 404;
`experiments_reviewed` read a non-existent column (always 0) — now
counts human-reviewed evidence-import promotions.

