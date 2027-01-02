# Phase 2 WP1 — publication-year recovery

**Status:** offline implementation complete; **live recovery `blocked_live`**.

**Commit basis:** WP0 environment gate `1ff4426`.
**Scope:** missing publication years only; no historical evidence values were changed.

## What was implemented

- `src/enzyme_x/literature/recovery.py` selects only rows with
  `publication_year IS NULL`, resolves them through the existing asynchronous
  provider adapters, and writes a year only when the stored value is still NULL.
- Crossref and Europe PMC are consulted in the order supplied by the CLI. A
  provider exception is recorded and does not prevent fallback to the next
  provider. A response without a year is not treated as a recovered year.
- Each successful write adds publication provenance with the provider, source
  record, URL, raw payload/checksum, and retrieval timestamp. Existing years
  and other existing metadata are not overwritten.
- `scripts/recover_publication_years.py` uses `build_providers` and the
  repository adapters; it does not define replacement API endpoints or invent
  identifiers/revisions. It supports `--dry-run`, `--limit`, `--providers`,
  `--database-url`, and `--out`.
- `tests/unit/test_publication_year_recovery.py` covers fill-if-missing,
  provenance, provider fallback/error reporting, dry-run non-writing, and rows
  without identifiers.

## Environment gate and live outcome

WP0 found no real Kaggle/PAZy database and TLS/EOF failures for Crossref and
Europe PMC. Therefore **no real publication year was recovered**. The empty
schema probe was run with:

```bash
PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/python \
  scripts/recover_publication_years.py \
  --database-url sqlite:////tmp/phase2-wp1-empty.db \
  --out /tmp/phase2-wp1-empty.json
```

It exited **1**, reported `status: blocked`, and included the exact
`OperationalError: ... no such table: publications`; the temporary database
remained zero bytes. This is not a corpus result.

## Offline validation actually run

```bash
PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/python -m pytest \
  tests/unit/test_publication_year_recovery.py \
  tests/unit/test_literature_providers.py \
  tests/unit/test_literature_staging.py -q
```

Result: **29 passed** (with the existing pytest-asyncio deprecation warning).
A focused recovery rerun also passed **4/4**. Targeted mypy reported no issues
in the resolver and CLI, and Ruff check/format passed on the three new Python
files. No live provider request was made by these tests; all provider results
are scripted offline.

## Unblocking command

Once a real initialized database and working provider network are available:

```bash
ENZYME_X_DATABASE_URL=sqlite:////absolute/path/to/kaggle.db \
PYTHONPATH=src python3 scripts/recover_publication_years.py \
  --out publication_year_recovery.json
```

Use `--dry-run` first when review is required. Exit `0` means all selected
rows were resolved or there were no candidates; exit `3` means unresolved or
blocked rows remain; exit `1` means the database/command could not run. The
JSON report must be retained with the actual database version/checksum before
any year-coverage claim is made. The locked test remains unevaluated.
