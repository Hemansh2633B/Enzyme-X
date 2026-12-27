# Release Process

Owner-authorised only. Never publish to PyPI from CI automatically.

1. Bump the single-source version in `pyproject.toml` **and**
   `frontend/package.json` (and `src/enzyme_x/__init__.py` fallback);
   verify with `tests/unit/test_packaging.py` (`test_version_single_source`).
   Pre-release suffixes (`1.0.0rc1`) are valid SemVer.
2. Update `CHANGELOG.md` (move Unreleased → versioned section).
3. Run full gates locally: ruff, mypy, pytest, frontend build,
   `uv build`, wheel+sdist install smoke in clean venvs.
4. Tag `v<version>` and push the tag (workflow triggers only on
   `v*.*.*`; a bare `v1` tag pushed on 2026-12-27 failed validation by
   design and must not be treated as a release). The release workflow validates
   tag↔version, re-runs tests, builds artifacts, generates the CycloneDX
   SBOM, writes `SHA256SUMS.txt`, and creates a GitHub Release.
5. Manual (owner): download artifacts, verify checksums, then
   `uv publish` or `twine upload dist/*` with your credentials.
6. Announce with the release notes; link docs/production/performance-baseline.md
   numbers if they changed.

Hotfix policy: patch releases (`1.0.1`) for backward-compatible fixes;
minor (`1.1.0`) for additive features/endpoints; major for breaking
schema/API changes (with migration notes in CHANGELOG).
