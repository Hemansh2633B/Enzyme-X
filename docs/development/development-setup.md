# Development Setup

Requirements: Python 3.11+, Node 22 (frontend), `uv` (recommended).

```bash
git clone https://github.com/Hemansh2633B/Enzyme-X && cd Enzyme-X
uv sync --extra dev --extra structure --extra prediction
uv run enzyme-x init
uv run pytest -q                      # 250+ offline tests, no network/LLM/GPU
uv run python scripts/demo_offline.py # fixture-based end-to-end demo

cd frontend && npm ci && npm run dev  # dashboard on :5173 (API on :8000)
```

Optional heavy extras: `--extra protein` (torch/ESM-2), `--extra modeling`
(CatBoost/XGBoost), `--extra postgres` (psycopg). CI installs
dev+structure+prediction only; torch-dependent tests skip cleanly without
the protein extra.

Pre-commit (optional): `uv run pre-commit install` mirrors CI lint/format.
