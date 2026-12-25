# Dashboard — Getting Started

Prerequisites: the Python backend (`uv sync --extra all`) and Node ≥ 18.

```bash
# 1) initialise + seed a demo database (offline fixtures)
uv run enzyme-x init
uv run python scripts/demo_offline.py
uv run enzyme-x graph sync

# 2) start the API (terminal 1)
uv run uvicorn enzyme_x.api.main:app --host 0.0.0.0 --port 8000

# 3) start the dashboard (terminal 2)
cd frontend && npm install && npm run dev   # http://localhost:5173
```

In development Vite proxies `/api` to `http://127.0.0.1:8000`, so the browser
stays same-origin. For production, run `npm run build` and serve `dist/`
behind any static host with `/api` routed to the backend.

Backend health check without the UI:

```bash
enzyme-x dashboard doctor   # verifies dashboard statistics endpoints
```
