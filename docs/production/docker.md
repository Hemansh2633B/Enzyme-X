# Docker Deployment

Assets: `docker/Dockerfile.api`, `docker/Dockerfile.web`,
`docker/nginx.conf`, `docker/entrypoint.sh`, `compose/compose.yaml`.
The API image is multi-purpose (API server or CLI/worker via command
override); the web image builds the frontend and serves it via nginx,
proxying `/api/` to the API service.

## Run (SQLite, default)

One backend service (`api`) serves both database profiles; nginx proxies
to `api:8000` either way.

```bash
docker compose -f compose/compose.yaml up --build
# dashboard: http://localhost:8080   API: http://localhost:8000/health/live
```

## Run (PostgreSQL profile)

```bash
export POSTGRES_PASSWORD='choose-a-strong-password'
export ENZYME_X_API_KEYS_JSON='{"your-key":"admin"}'
export INSTALL_POSTGRES_EXTRA=1
export ENZYME_X_DATABASE_URL="postgresql+psycopg://enzyme:${POSTGRES_PASSWORD}@postgres:5432/enzyme_x"
docker compose -f compose/compose.yaml --profile postgres up --build
```

## Worker / one-off CLI

```bash
docker compose -f compose/compose.yaml --profile worker run --rm worker enzyme-x database status
```

## Image properties

- Non-root `enzyme` user; `/data` is the only writable volume.
- Healthcheck on `/health/live`.
- Entrypoint runs `enzyme-x init` (Alembic upgrade) unless
  `ENZYME_X_SKIP_MIGRATIONS=1` — take a backup before destructive upgrades
  (see backup-and-recovery.md).
- No model weights/datasets baked in. Protein extra opt-in:
  `--build-arg INSTALL_PROTEIN_EXTRA=1` (large; needs a persistent cache).
- Base images: `python:3.11.11-slim-bookworm`, `node:22-alpine`,
  `nginx:1.27-alpine`, `postgres:16-alpine`.

## Verification status

Compose YAML is validated in-repo. Image builds were **not** executed in
the Phase 7 sandbox (no Docker daemon available); first-use on a Docker
host should run the commands above and `docker compose ps` health checks.
This limitation is recorded in the Phase 7 final report.
