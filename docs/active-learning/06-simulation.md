# Active Learning — Offline Simulation

`simulation.run_simulation` evaluates acquisition strategies *offline* using
historical data only:

- measured proteins are split into a visible pool and a hidden pool;
- each round, a strategy picks a batch from the hidden pool;
- only then are the **true labels revealed** (predictions are never
  substituted for labels) and a reference model refit;
- metrics per round: MAE, RMSE, calibration error, interval coverage.

Strategies compared: `random` (baseline), `uncertainty`, `diversity`,
`combined`. If the history has fewer than 12 proteins or 20 observations for
the target, the simulation returns `inconclusive` with the reason instead
of fabricated rankings.

Run it: `enzyme-x active-learning simulate --target tpa_release` or
`POST /api/v1/active-learning/simulations`. Treat simulation wins as
evidence about the *strategy on this historical slice*, not as a guarantee
for future measurements.
