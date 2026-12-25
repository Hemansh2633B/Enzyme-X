# Dashboard — Overview

The Research Intelligence Dashboard (`frontend/`, React + TypeScript + Vite)
is a thin client over the Enzyme-X API. It stores no data of its own and
never loads the whole database into the browser: every view calls paginated
REST endpoints with relative `/api/v1/...` URLs.

Design principles:

- **Real values only.** Charts are drawn from API responses and state their
  unit, filters and sample basis.
- **Predictions are labelled** `Computational prediction` everywhere and are
  visually distinct from experimental measurements.
- **Uncertainty honesty.** High model uncertainty is displayed as model
  ignorance, never as predicted high activity.
- **No raw embedding vectors.** Protein pages show embedding *metadata*
  (model, dimension, sequence match), never vector contents.
- **Incompatible units are never pooled.** The evidence explorer filters by
  endpoint *and* unit.

Light and dark themes are supported (toggle in the header, persisted in
`localStorage`); the UI is keyboard navigable (tab list with arrow keys,
focus-visible outlines) and uses semantic landmarks.
