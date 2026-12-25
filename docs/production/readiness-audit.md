# Enzyme-X — Production Readiness Audit (Phase 7, Milestone A)

Audit baseline: HEAD `d9f2a2c` (Phase 5+6). Verified by inspection plus a
fresh gate run: **256 passed / 1 skipped, ruff clean, mypy clean (133 files)**.
Classifications below reflect the implementation behind each interface, not
merely the presence of an endpoint or CLI command. Each defect refers to the
remediation milestone that addresses it (B–L) and to
`security-audit.md` for security items.

## Subsystem classification

| Subsystem | Classification | Evidence / notes |
|---|---|---|
| Configuration (`config.py`, pydantic-settings) | Stable but requiring improvements | Env-prefixed, cached, `.env.example` present. Missing deployment/security settings (auth, CORS, limits) → Milestone D. |
| Database layer + repositories | Stable but requiring improvements | SQLAlchemy 2, typed repositories. SQLite `PRAGMA foreign_keys` **not enabled** (defect H-4) → Milestone B/E. |
| Alembic migrations | Production-ready | Chain `0b2f95072714 → … → 301028cf559a`; fresh-DB upgrade/downgrade/re-upgrade verified in Phase 5+6 and again in Phase 7 (Milestone E). No backup/restore tooling (H-5). |
| CLI (Typer) | Stable but requiring improvements | Broad, consistent surface. No `database backup/restore/integrity` commands → Milestone E. |
| FastAPI application | Stable but requiring improvements | Versioned `/api/v1`, typed schemas, injectable factory. **No authentication, authorization, CORS, security headers, rate limiting or body-size limits** (C-2) → Milestone D. Health conflates liveness/readiness (H-2). |
| Frontend (React+TS+Vite) | Stable but requiring improvements | Builds cleanly (`tsc` + `vite build`), bounded graph queries, honest labelling. No auth-token handling, no code splitting → Milestones D/H. |
| Source adapters (PAZy, UniProt, Europe PMC…) | Stable but requiring improvements | Deterministic offline fixtures tested. No SSRF validation on retrieval URLs (C-4) → Milestone D. |
| Research orchestration (EGIR) | Stable | Deterministic-first agents; LLM advisory only; verification pipeline reuses Phase 1/3 rules. Prompt-injection hardening partially implicit → Milestone D tests. |
| Protein intelligence (features, ESM-2) | Stable (optional deps) | Lazy PLM loading; embeddings stored `allow_pickle=False` (good). Heavy deps correctly optional. |
| Structure retrieval/analysis | Experimental | Optional-extra dependent; fixture-tested; network paths untested live (sandbox egress). |
| Regression engine (Phase 3) | Stable but requiring improvements | Leakage-safe splits, locked test, conformal uncertainty, append-only promotion. **Model artifacts are unpickled without checksum verification or path confinement** (C-1) → Milestone B/D. |
| Knowledge graph | Production-ready (within scope) | Typed registry, provenance on every edge, bounded queries, diff-sync idempotent (tests + demo verified). |
| Active learning | Production-ready (within scope) | Transparent components, reproducible runs (checksum tested), offline simulation with inconclusive guard. |
| Evidence integration | Stable but requiring improvements | **No upload size limit** on base64 imports (C-3) → Milestone D. Raw-file preservation + SHA-256 already implemented. |
| Authentication / authorization | **Not implemented** | No auth anywhere (audit grep: only `llm_api_key` for outbound LLM calls). Acceptable for local single-user, blocker for shared deployments → Milestone D. |
| Observability (logging/metrics/health) | Partially implemented | Text logging exists (`logging.py`); no JSON mode, no request-id, no secret redaction filter, no metrics endpoint, health semantics wrong (H-2/H-3) → Milestone H. |
| Packaging | Partially implemented | Hatchling + `src/` layout + extras exist. Version hardcoded in 4 places (pyproject, `__init__`, frontend, HTTP User-Agent) (H-1); `research`/`dashboard` profiles missing; `all` extra omits modeling deps; build/install never verified in a clean env → Milestone C. |
| CI/CD | Partially implemented | One quality workflow (py3.11/3.12: lint, types, tests, one migration smoke). No frontend build, security scan, package build, dependabot or release workflow → Milestone I. |
| Deployment (Docker/compose) | **Not implemented** | No Dockerfile/compose anywhere → Milestone G. |
| Reproducibility | Partially implemented | Dataset/model manifests, checksums, seeds recorded. No exportable research bundle or replay inspection → Milestone F. |
| Backup / restore | **Not implemented** | No commands, no documented procedure tested → Milestone E. |
| Licensing / attribution | Partial (owner decision pending) | MIT `LICENSE` file + pyproject metadata already present (2024). Third-party attribution registry missing → Milestone J/L docs. |
| SBOM / release artifacts | **Not implemented** | No SBOM generator, release workflow or artifact checksums → Milestones I/L. |
| Scientific data integrity checks | Partially implemented | Graph validation + dataset manifests exist; no cross-table FK/orphan/checksum integrity report → Milestone B/E. |

## Critical defects

- **C-1 (Critical, security/data-integrity):** `prediction/service.py` loads
  model artifacts with `pickle.load` and **never verifies the recorded
  SHA-256 checksum**; `artifact_path` is joined to `data_dir` without
  confinement (traversal → arbitrary file unpickle if the DB row is hostile).
- **C-2 (Critical for shared deployments):** API has no authentication or
  authorization. Mutating endpoints (promote model/dataset, review/apply
  claims, evidence promotion, training, graph sync, research runs) accept
  anonymous requests.
- **C-3 (High):** Evidence-import base64 payloads have **no size limit** at
  route or service layer → trivial memory/disk exhaustion.
- **C-4 (High):** External retrieval/downloader URLs are not validated
  (scheme allowlist, private/loopback blocking) → SSRF surface via
  compromised manifests/metadata and future URL-driven features.

## High-severity gaps

- **H-1:** Version duplicated in pyproject, `enzyme_x/__init__.py`,
  `frontend/package.json` and a hardcoded HTTP User-Agent.
- **H-2:** `/health` returns `status: ok` without checking anything;
  `/api/v1/health` reports database `unavailable` yet still returns
  `status: ok`. No liveness/readiness/dependencies split, no
  `/api/v1/meta/version`.
- **H-3:** No request-id correlation, structured (JSON) logging mode, or
  secret-redaction filter; no metrics endpoint; expensive endpoints
  (train, recommend, graph sync, research run, predict) are unthrottled.
- **H-4:** SQLite connections do not enable `PRAGMA foreign_keys=ON`, so FK
  violations are silently accepted on the default local database.
- **H-5:** No backup/restore commands or tested restore procedure.
- **H-6:** No Docker deployment, SBOM, release workflow, or frontend CI job.

## Medium / documentation inaccuracies

- README (407 lines) predates Phase 5+6 dashboard details in places; CLI
  help and docs are otherwise accurate. `CHANGELOG.md` currently documents
  through Phase 4 under `[Unreleased]`; Phase 5+6 entry + Phase 7 release
  section needed (Milestone J).
- `all` extra omits `modeling` deps (catboost/xgboost) despite claiming
  "full" (Milestone C).
- Coverage is strong overall (256 tests) but `cli/main.py` is excluded from
  coverage config and `active_learning/acquisition/functions.py` sits at
  ~71% (champion-prediction path needs a trained champion to exercise).

## What is genuinely production-ready

Migration discipline, append-only scientific records, dataset/model
immutability with manifests and checksums, leakage-safe Phase 3 evaluation,
deterministic-first research agents with human governance, bounded graph
queries, and the breadth of the offline test suite. Phase 7 hardens around
these strengths rather than replacing them.


---

**Phase 7 outcome (addendum):** C-1…C-4 remediated; H-1…H-6 addressed as
recorded in `docs/production/phase-7-readiness.md` (final classification:
RELEASE CANDIDATE READY, version 1.0.0rc1). This audit remains the
pre-hardening baseline record and is intentionally not rewritten.
