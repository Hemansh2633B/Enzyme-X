# Enzyme-X Security Audit (Phase 7, Milestone D)

Threat-model-based review of the Phase 6 codebase, with remediations
implemented and tested in Phase 7 (`tests/unit/test_security_phase7.py`).

## Findings and remediations

| ID | Severity | Finding | Remediation |
|---|---|---|---|
| C-1 | Critical | Pickled model artifacts loaded without checksum verification; `artifact_path` joined to data dir (traversal → arbitrary unpickle) | `verify_sha256` against registry checksum + `confined_path` confinement before `pickle.load`; missing checksum = reject (`prediction/service.py`) |
| C-2 | Critical (shared) | No authentication/authorization on API | Optional API-key auth (`ENZYME_X_API_KEYS_JSON` → roles readonly/researcher/reviewer/admin); local mode unchanged; prod-without-keys startup warning |
| C-3 | High | Evidence imports: unbounded base64 payloads | `max_import_bytes` (default 25 MB) enforced in service; global `max_request_bytes` (413) in middleware |
| C-4 | High | External retrieval URLs unvalidated (SSRF) | `validate_external_url`: scheme allowlist, no credentials, private/loopback/link-local/metadata IP blocking incl. DNS results; wired into `HttpSourceClient` + PAZy downloader; `allow_private_networks` opt-in |
| H-2 | High | `/health` always ok; DB-down still `status: ok` | Split `/health/live`, `/health/ready` (503 when DB down), `/health/dependencies`; legacy `/api/v1/health` now reports `degraded` |
| H-3 | High | No rate limiting on expensive endpoints (train/recommend/sync/predict) | Per-IP fixed-window limits (600/min reads, 120/min mutations, configurable, 429 + Retry-After) |
| H-4 | High | SQLite FKs unenforced | `PRAGMA foreign_keys=ON` connect listener (matches PostgreSQL) |
| H-6 | Medium | No CORS/security headers/request correlation | Configurable CORS (default off); nosniff/DENY/no-referrer/no-store/CSP-for-API headers; `X-Request-ID` + access logs; JSON log mode with secret redaction |

## Residual risks (accepted, documented)

- Optional auth is API-key based (no sessions/JWT/passwords): appropriate
  for trusted research networks behind TLS; terminate TLS at a reverse
  proxy. Role strings are audit labels when auth is disabled.
- Rate limiting is in-process (per-replica); multi-replica deployments
  should enforce limits at the proxy.
- SSRF DNS checks are application-level (TOCTOU at socket layer remains);
  private-network blocking is the primary control.
- Pickle remains the model format for registry-owned artifacts — now
  checksum-verified and path-confined, but pickle is still unsafe for
  *untrusted* artifacts. Never load artifacts from outside the registry.
- LLM providers are env-configured endpoints; agent output passes Phase 4
  verification before any record is staged, and prompts treat retrieved
  text as untrusted data (deterministic verification decides).

## Verification

`tests/unit/test_security_phase7.py` covers: URL guard (schemes, private/
loopback/metadata, credentials, DNS rebinding), path confinement, checksum
verify/reject, secret redaction, upload limit, tampered/traversal/no-checksum
pickle rejection, auth matrix (401/403/role gating incl. reviewer promote),
headers, rate limit (429), body limit (413), health splits (503 path),
metrics endpoint.
