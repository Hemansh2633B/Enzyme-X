# Governance

- **Maintainer:** repository owner (Hemansh2633B) — final say on releases,
  licensing questions, and scientific-policy changes (e.g. promotion gates).
- **Decisions:** recorded in `docs/` (audit/readiness docs per phase) and
  CHANGELOG; architecture changes that break compatibility need a migration
  note and a major-version bump.
- **Licence:** MIT (see `LICENSE`, owner-approved 2024). Third-party
  components keep their own licences — see attribution registry in
  `docs/production/attribution.md` (Phase 7).
- **Stability:** APIs under `/api/v1` are the public contract within a major
  version; experimental surfaces are labelled as such in docs. Deprecations
  are announced one minor version ahead with removal in the next major.
- **Conduct:** `CODE_OF_CONDUCT.md` applies to all project spaces.
