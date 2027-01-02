# Testing

- `uv run pytest tests/unit -q` — core logic, adapters (respx fixtures),
  security helpers, graph/AL/evidence/prediction units.
- `uv run pytest tests/integration -q` — offline end-to-end journeys
  (ingestion, research run, Phase 3 flow, Phase 5+6 §26 journey, API/CLI,
  migrations).
- `uv run pytest -q --cov=src/enzyme_x` — coverage (package-level;
  `cli/main.py` excluded by config, exercised via CLI integration tests).
- Network tests are opt-in: `uv run pytest -m network` (skipped in CI).
- CI runs the unit, integration, and full suites on Python 3.11 and 3.12.
  Heavy simulation backends are mocked or dry-run validated; no GPU, live
  engine, or external scientific result is implied by a passing job. Python
  3.13 remains unverified and is not part of the current support matrix.

Rules: deterministic fixtures only; synthetic data is labelled
`source="synthetic_test"` and must never enter real datasets; no test may
require GPU, LLM, or live APIs. Phase 7 security/ops tests live in
`tests/unit/test_security_phase7.py` and `tests/unit/test_production_ops.py`.
