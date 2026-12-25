# Phase 7 Final Readiness Review (Milestone L)

Evidence-based classification at the close of Phase 7 (production
hardening). Baseline at audit (Milestone A): 256 passed / 1 skipped,
ruff + mypy clean, with critical defects C-1…C-4 and high gaps H-1…H-6
recorded in `readiness-audit.md`.

## Final classification: RELEASE CANDIDATE READY (1.0.0rc1)

Not STABLE RELEASE READY, because the items below marked ◐ are implemented
and locally verified but not yet exercised in their real deployment
environments. Nothing known is broken or stubbed.

## Milestone evidence

| # | Milestone | Evidence | State |
|---|---|---|---|
| A | Readiness audit | `docs/production/readiness-audit.md` (C-1…C-4, H-1…H-6) | ✅ |
| B | Architecture/reliability | FK enforcement on SQLite; health splits (503-ready); bounded traversals retained; docs `architecture.md` | ✅ |
| C | Packaging | Single-source `1.0.0rc1`; extras `protein/structure/prediction/modeling/research/dashboard/postgres/all/full/dev`; `uv build` wheel+sdist; **clean-venv installs from both artifacts** → `--version`, `init`, `database status` @ head `301028cf559a`; no `.db/.pkl/.pt/.env` in wheel | ✅ |
| D | Security | `docs/production/security-audit.md`; SSRF guard, checksum+confinement artifact loading, upload/body/rate limits, optional API-key RBAC (raw matrix-tested), headers, redacted JSON logging; ruff `S` gate clean in CI config | ✅ |
| E | Database reliability | 18-check `database integrity` (live 18/18 on demo DB); SQLite backup/restore round-trip + tamper rejection (unit + CLI live); PostgreSQL `pg_dump`/`pg_restore` paths implemented | ✅ SQLite / ◐ PostgreSQL (no live PG in sandbox) |
| F | Reproducibility | `prediction bundle` + `replay-check` live-verified on a seeded completed run (`replayable=true, exact=false` honest); package-version capture | ✅ |
| G | Deployment | `docker/Dockerfile.api|web`, nginx, entrypoint, `compose/compose.yaml` (sqlite/postgres/worker profiles), YAML validated | ◐ assets complete; **image builds unverified** (no Docker in sandbox) |
| H | Observability/performance | Request-ID JSON logs, `/metrics`, health splits; measured `performance-baseline.md` via `scripts/perf_baseline.py` (CLI 1.1s, health ~7ms, dashboard ~17ms, graph overview ~32ms medians) | ✅ |
| I | CI/CD/release | ci.yml +frontend/security/package jobs; tag-triggered `release.yml` (build, SBOM CycloneDX, SHA256SUMS, GitHub Release — **no PyPI publish**); dependabot; SBOM generator validated (69 components locally) | ◐ workflows written/validated locally; first remote run pending first PR/merge to `main` (branch pushes do not trigger ci.yml) |
| J | Docs & OSS | README rewritten to shipped functionality; CONTRIBUTING refreshed; CODE_OF_CONDUCT; SECURITY.md; issue/PR templates; `docs/production/*` (12) + `docs/development/*` (9) | ✅ |
| K | Release verification | Wheel E2E: install→init→migrate→doctor→integrity→backup→restore→health 200s. Sdist E2E: install→init→status. Demo offline exit 0. Frontend `tsc -b` + `npm run build` ✅. Full suite **284 passed, 10 skipped** (skips: torch/transformers/catboost/xgboost guards + opt-in network) | ✅ |
| L | This review | classification + residuals below | ✅ |

## Quality gates (final run)

- `pytest`: **284 passed, 10 skipped** (256/1 at audit; +37 new Phase 7 tests, −9 torch-guard skips in the core-profile env).
- `ruff check` clean; `ruff format --check` clean; `mypy src/enzyme_x` clean (139 files).
- Coverage: `core/security.py` 93%, `api/security.py` 93%; package modules exercised in the final run total 85%. Documented exclusions: PostgreSQL backup/restore branches (no live PG available), exotic integrity-corruption branches, bundle error paths.
- Frontend: `tsc -b` clean, production build succeeds (chunk-size advisory only).

## Residual risks carried to 1.0 (explicit, accepted)

1. Docker image builds/runtime unverified — runbook in `docker.md`.
2. Remote CI (GitHub Actions): **verified** — the first PR run completed after CI fixes (interpreter pinning via setup-python, dependency vulnerability upgrades, scoped pip-audit); all five jobs green (quality 3.11/3.12, frontend, security audit, package build). Docker builds and live PostgreSQL (items 1 and 3) remain the open items.
3. PostgreSQL live paths (driver, dump/restore, FK parity) code-complete, sandbox-untested.
4. API-key auth is a trusted-network control (TLS termination external); no sessions/JWT by design.
5. Pickle model artifacts remain code-executing by nature — now checksum-verified + confined; never load unregistered artifacts.
6. SSRF DNS guard is application-level (TOCTOU at socket layer documented).
7. First public release/PyPI publish requires the owner's explicit authorization (not done here).

## Verdict

**RELEASE CANDIDATE READY** — the codebase is feature-complete for the
1.0 scope, security-hardened with tested controls, reproducibly packaged,
and honestly documented. Promote to STABLE after: one verified Docker
build, one live-PostgreSQL restore drill, and the owner's release
authorization. (The green remote CI run is done — see item 2 above.)
