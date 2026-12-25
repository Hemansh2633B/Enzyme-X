# Enzyme-X Configuration Reference

All settings are environment variables prefixed `ENZYME_X_` (or `.env`).
Source of truth: `src/enzyme_x/config.py`. Secrets (API keys, LLM keys,
DB passwords) must only ever come from the environment — never commit them.

## Core

| Variable | Default | Purpose |
|---|---|---|
| `ENZYME_X_ENVIRONMENT` | `development` | `development \| test \| production` (production warns when auth unset) |
| `ENZYME_X_DATA_DIR` | `./data` |warnings root for DB, caches, artifacts, imports |
| `ENZYME_X_DATABASE_URL` | SQLite in data dir | e.g. `postgresql+psycopg://…` (needs `postgres` extra) |
| `ENZYME_X_LOG_FORMAT` | `text` | `text \| json` structured logs |
| `ENZYME_X_LOG_LEVEL` | `INFO` | logging level |

## Security (Phase 7)

| Variable | Default | Purpose |
|---|---|---|
| `ENZYME_X_API_KEYS_JSON` | unset (auth off) | JSON `{"key":"role"}`; roles readonly<researcher<reviewer<admin. Malformed non-empty values fail startup (fail closed) |
| `ENZYME_X_TRUSTED_PROXIES` | empty (trust none) | comma-separated proxy IPs/CIDRs whose X-Forwarded-For is trusted for rate limiting; malformed values fail startup |
| `ENZYME_X_CORS_ORIGINS` | empty (off) | comma-separated allowed origins |
| `ENZYME_X_MAX_REQUEST_BYTES` | 67108864 | HTTP body cap → 413 (enforced via Content-Length and during streamed/chunked consumption) |
| `ENZYME_X_MAX_IMPORT_BYTES` | 26214400 | decoded evidence import cap |
| `ENZYME_X_RATE_LIMIT_PER_MINUTE` | 600 | per-IP request cap (0=off) |
| `ENZYME_X_MUTATION_RATE_LIMIT_PER_MINUTE` | 120 | per-IP mutating-request cap (0=off) |
| `ENZYME_X_ALLOW_PRIVATE_NETWORKS` | `false` | permit private/loopback retrieval targets (SSRF guard off) |

## Scientific compute

| Variable | Default | Purpose |
|---|---|---|
| `ENZYME_X_PROTEIN_MODEL_ID` | `facebook/esm2_t33_650M_UR50D` | default PLM (lazy-downloaded, never bundled) |
| `ENZYME_X_PROTEIN_MODEL_REVISION` | unset | pin model revision for reproducibility |
| `ENZYME_X_PROTEIN_DEVICE` | `auto` | `auto \| cpu \| cuda[:N]` |
| `ENZYME_X_PREDICTION_RANDOM_SEED` | 42 | splits/training seed |
| `ENZYME_X_PREDICTION_MMSEQ2_PATH` | unset | optional mmseqs2 binary (greedy fallback otherwise) |
| `ENZYME_X_SAPROT_TOKENS_FILE` | unset | TSV accession<TAB>Foldseek 3Di tokens for SaProt backends |
| `ENZYME_X_SAPROT_TRUST_REMOTE_CODE` | `false` | allow custom modeling code when loading SaProt weights |
| `ENZYME_X_OPENFOLD3_PATH` / `ENZYME_X_BOLTZ_PATH` | unset (PATH lookup) | external structure/interaction tool executables |
| `ENZYME_X_BOLTZ_USE_MSA_SERVER` | `false` | Boltz builds MSAs via its server (network) |
| `ENZYME_X_STRUCTURE_TOOL_TIMEOUT_SECONDS` | 3600 | OpenFold3/Boltz subprocess timeout |
| `ENZYME_X_LLM_BASE_URL` / `_MODEL` / `_API_KEY` | unset | optional OpenAI-compatible provider (deterministic mode when unset) |
| `ENZYME_X_RESEARCH_*` | see config | EGIR budgets/promotion policy |

Validate current config any time with `enzyme-x doctor` (secrets redacted)
or `enzyme-x database status`.
