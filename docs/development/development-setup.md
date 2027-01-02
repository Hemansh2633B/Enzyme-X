# Development Setup

Requirements: Python 3.11+, Node 22 (frontend), `uv` (recommended).

```bash
git clone https://github.com/Hemansh2633B/Enzyme-X && cd Enzyme-X
uv sync --extra dev --extra structure --extra prediction
uv run enzyme-x init
uv run pytest -q                      # offline suite; no network/LLM/GPU required
uv run python scripts/demo_offline.py # fixture-based end-to-end demo

cd frontend && npm ci && npm run dev  # dashboard on :5173 (API on :8000)
```

Optional heavy extras: `--extra protein` (torch/ESM-2), `--extra modeling`
(CatBoost/XGBoost), `--extra postgres` (psycopg), and `--extra sim-all`
(OpenMM/BioEmu/Vina). CI installs dev+structure+prediction without simulation
engines; each simulation profile brings its own transitive runtime packages.
Tests that require an optional
provider or model must skip explicitly when that provider is absent—never
treat a skip as a successful live inference.

Pre-commit (optional): `uv run pre-commit install` mirrors CI lint/format.
