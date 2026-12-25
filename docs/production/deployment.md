# Enzyme-X Deployment Guide

Four supported profiles (Phase 7, §10/§21). Configuration is by
`ENZYME_X_*` environment variables (`docs/production/configuration.md`);
development defaults never silently apply to shared deployments because
`ENZYME_X_ENVIRONMENT=production` without API keys logs a startup warning
and Docker profiles set it explicitly.

## 1. Local researcher (default)

```bash
pip install enzyme-x            # or: uv sync --extra dev
enzyme-x init                   # migrations + dirs under ./data
enzyme-x doctor
enzyme-x --help
uvicorn enzyme_x.api.main:app --host 127.0.0.1 --port 8000   # optional API
cd frontend && npm ci && npm run dev                          # optional dashboard
```

SQLite, CPU-only, optional local LLM (`ENZYME_X_LLM_*`). No auth needed.

## 2. Containerised (Compose)

See `docs/production/docker.md`. Default profile = API + web on SQLite
volume; `postgres` profile adds PostgreSQL; `worker` profile provides a
CLI shell sharing the data volume.

## 3. Shared research server

Compose `postgres` profile (or your own host): FastAPI + nginx-served
frontend + PostgreSQL + persistent volumes. **Required:** strong
`ENZYME_X_API_KEYS_JSON`, TLS termination at your proxy, regular
`enzyme-x database backup` (see backup-and-recovery.md), and
`ENZYME_X_CORS_ORIGINS` restricted to your dashboard origin.

## 4. GPU inference (optional)

GPU is never required. For ESM-2 on GPU: install the `protein` extra with a
PyTorch build matching your CUDA runtime, set
`ENZYME_X_PROTEIN_DEVICE=cuda`, mount a persistent model cache
(`ENZYME_X_DATA_DIR`), and pin `ENZYME_X_PROTEIN_MODEL_REVISION`. CPU
fallback is automatic ("auto" device). Documented in README GPU section.

## Environments at a glance

| | development | research workstation | shared server | CI |
|---|---|---|---|---|
| DB | SQLite | SQLite | PostgreSQL | SQLite (tmp) |
| Auth | off | off | **required** | off |
| LLM | fixture/mock | optional local | optional gateway | none |
| Logging | text | text | json recommended | text |
