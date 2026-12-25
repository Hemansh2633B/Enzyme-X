# Dashboard — Predictions and Research Sessions

Routes: **Predictions**, **Research Sessions** tabs.

Predictions view:

- dataset/model/prediction counts from `/dashboard/prediction-statistics`;
- registered model versions with status; the champion is highlighted;
- every model row carries a `Computational prediction` badge;
- targets table (tpa_release, pet_mass_loss, mhet_release) with units.

Interpretation: conformal intervals quantify model uncertainty under the
Phase 3 calibration protocol. A wide interval means "insufficient support",
never "high activity". Champion selection is done by Phase 3 out-of-fold
metrics with a locked test set; the dashboard only displays registry state.

Research view:

- session list with status/iteration;
- per-session timeline of iterations and events (Phase 4 EGIR);
- aggregate counts (gaps, hypotheses by status, candidate claims) from
  `/dashboard/research-statistics`.

Recommendations and hypotheses shown here are research leads, not
experimental validation.
