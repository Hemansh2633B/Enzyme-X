# Active-Learning Benchmarks (Sprint 6)

## How to run

```bash
enzyme-x active-learning benchmark --target tpa_release --seeds 42,43,44 --rounds 4 --batch-size 3
enzyme-x active-learning simulate            # legacy v1 (remainder-eval), kept for compat
enzyme-x active-learning compare <run_a> <run_b>
enzyme-x active-learning explain <run_id> [protein_id]
```
API: `GET /active-learning/strategies`, `GET|POST /active-learning/benchmarks`.
Dashboard: Active Learning Laboratory → Learning-curve explorer (persisted evaluations).

## Protocol guarantees

- Same query budget, seeds and independent evaluation partition for all strategies.
- Random baseline always included; comparisons report `final_mae_vs_random`
  and `auc_vs_random` with seed std — a delta inside noise is reported as noise.
- Hidden labels isolated (RETROSPECTIVE_SIMULATION.md); cost + coverage tracked per round.
- Inconclusive (too-small data) is a first-class outcome, never papered over.

## Status (2026-12-27)

| Capability | Status |
|---|---|
| Simulator v2 + isolation proof | Implemented + unit/integration-tested |
| 9-strategy × multi-seed benchmark | Implemented; ran on synthetic fixture (27 evaluations persisted) |
| Scientific strategy ranking | **Not demonstrated** — no eligible real corpus; fixture shows all ≈ random within noise |
| Publication/chronological variants | Partition is publication-aware (components); chronological AL = future work on real data |
