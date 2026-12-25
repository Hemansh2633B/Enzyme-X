# Backup and Recovery

Phase 7 (§7). Commands: `enzyme-x database backup <dest>`,
`enzyme-x database restore <src> [--yes]`, `enzyme-x database integrity`.

## What a backup contains

- SQLite: an online-consistent copy of the DB file (sqlite3 backup API)
  plus `<dest>.manifest.json` sidecar: timestamp, Enzyme-X version, size,
  SHA-256, Alembic version.
- PostgreSQL: `pg_dump` custom-format archive + same sidecar (requires
  PostgreSQL client tools on PATH; credentials via libpq env/`PG*`).

Artifacts outside the DB (model pickles under `data/derived/prediction/`,
embedding caches, evidence-import raw files) are **not** in the DB backup:
back up the whole `ENZYME_X_DATA_DIR` (or the Docker volume) on the same
schedule. Model artifacts are additionally checksum-verifiable against the
registry (`enzyme-x database integrity`).

## Restore

```bash
enzyme-x database restore /backups/enzyme-2026-01-01.db        # SQLite
enzyme-x database restore /backups/enzyme-pg.dump --yes        # PostgreSQL (destructive)
```

- Sidecar SHA-256 is verified first; tampered backups are rejected.
- SQLite restore first copies the live DB to `<db>.pre-restore-<ts>.db`.
- After restore a smoke check runs (connect, Alembic version, protein
  count) and `enzyme-x database integrity` should be run.

## Policy (choose your own; not hardcoded)

Suggested starting point for a shared server: nightly automated backup,
7-day retention on-site + one off-site copy, monthly restore drill.
For a local workstation: backup before every `enzyme-x init`/upgrade and
before bulk imports. Whatever you choose, **test restores** — an untested
backup is a hope, not a backup. Phase 7 tests include a full
backup→delete→restore round-trip plus tamper rejection.

## Disaster notes

- Failed migration during upgrade: restore pre-upgrade backup, fix the
  issue, re-run `enzyme-x init`.
- Corrupt model artifact: prediction refuses to load (checksum); retrain
  or restore artifacts from the data-dir backup. Registry rows are kept.
- Lost data dir but DB backup exists: restore DB, then re-derive caches
  (embeddings/features recompute lazily from stored sequences).
