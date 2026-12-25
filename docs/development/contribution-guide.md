# Contribution Guide

See also `CONTRIBUTING.md` (quick version) and `docs/development/`.

1. Fork + branch from `main`.
2. Set up dev env (`development-setup.md`), run the suite.
3. Make the smallest change that fixes/improves one thing; add tests.
4. Run gates: `ruff check`, `ruff format --check`, `mypy src/enzyme_x`,
   `pytest -q`, frontend `tsc -b && npm run build` if you touched the UI.
5. Open a PR filling the template; describe scientific-integrity impact
   explicitly (provenance, immutability, no fabricated data).

Non-negotiables: never fabricate proteins/measurements/publications;
predictions never become training labels; dataset/model versions are
append-only; contradictions are preserved, not hidden.
