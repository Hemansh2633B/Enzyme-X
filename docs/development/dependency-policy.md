# Dependency Policy

- Runtime deps are pinned with ranges in `pyproject.toml` and locked in
  `uv.lock`; CI installs `--frozen`. Never edit the lockfile by hand —
  run `uv lock` and review the diff.
- New runtime dependencies need a justification in the PR (what capability,
  why not stdlib/existing, licence, size). Heavy/optional capabilities go
  in extras (`protein`, `modeling`, `postgres`), never core.
- Dependabot opens weekly pip/npm PRs; security fixes are reviewed first.
  `pip-audit` + Ruff S-rules run in CI (see ci.yml `security` job).
- Major upgrades: check upstream release notes, run the full suite, and
  sanity-check numerical behaviour for scientific code (Phase 3 metrics on
  fixtures) before merging. Record intentional pins in the PR description.
- SBOM: `scripts/generate_sbom.py` (CycloneDX) is regenerated per release.
