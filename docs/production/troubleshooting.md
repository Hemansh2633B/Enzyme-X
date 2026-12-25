# Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `enzyme-x: command not found` after pip install | venv not activated / scripts dir not on PATH | activate the venv; reinstall with `pip install enzyme-x` |
| `database status` errors on a fresh dir | DB not initialised | run `enzyme-x init` first (applies migrations) |
| API 401 everywhere | auth enabled but no/wrong key | send `X-API-Key` matching `ENZYME_X_API_KEYS_JSON`, or unset it for local mode |
| API 403 on review/promote | role too low | use reviewer/admin key for review, apply, promote, rollback, approve |
| API 429 | rate limit hit | wait for the minute window; raise `ENZYME_X_RATE_LIMIT_PER_MINUTE` for batch clients |
| API 413 on import | body over `ENZYME_X_MAX_REQUEST_BYTES` / file over `ENZYME_X_MAX_IMPORT_BYTES` | split the file or raise limits deliberately |
| Dashboard empty | backend down or `/api` proxy misrouted | `curl localhost:8000/health/ready`; check Vite proxy / nginx `proxy_pass` |
| Graph explorer empty | graph never synced | `enzyme-x graph sync` |
| Prediction: "checksum mismatch" | artifact tampered/corrupt | restore artifact from backup or retrain; never bypass |
| Prediction: "no recorded checksum" | legacy artifact predates registry checksums | retrain to register a checksummed artifact |
| Training says `not_eligible` | dataset below Phase 3 gates (≥30 obs/≥10 proteins/≥3 pubs/≥3 clusters) | honest gate — import more evidence; see `enzyme-x prediction audit` |
| LLM features inert | not configured | set `ENZYME_X_LLM_*`; deterministic mode is default and sufficient for tests |
| Postgres connection failures | driver missing | `pip install "enzyme-x[postgres]"` (psycopg) |
| `database restore` checksum error | tampered/partial backup | re-create the backup; do not restore unverified files |
