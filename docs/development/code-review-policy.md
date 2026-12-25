# Code Review Policy

- Every PR: CI green (lint/format/mypy/tests/frontend/security/package),
  one approving review for `main` merges (squash or merge — keep history).
- Reviewers check first: scientific integrity (provenance, immutability,
  uncertainty honesty), then correctness, then style.
- Breaking changes require: migration path, CHANGELOG entry, version bump
  rationale, and tests for old+new behaviour where applicable.
- Security-sensitive changes (auth, uploads, artifact loading, retrieval)
  require explicit security review notes referencing
  `docs/production/security-audit.md` categories.
- No drive-by refactors in feature PRs; file follow-up issues instead.
