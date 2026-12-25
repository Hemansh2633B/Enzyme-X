"""Database backup and restore (Phase 7, §7).

SQLite (default local profile): backup/restore use the ``sqlite3`` backup
API (online-safe, no table locking beyond the copy), written atomically via
a temp file + rename, with a JSON sidecar manifest (size, SHA-256, Alembic
version, Enzyme-X version, timestamp). Restore verifies the sidecar
checksum when present, keeps a timestamped safety copy of the current
database, and runs a post-restore smoke check (connect + Alembic version +
protein count).

PostgreSQL (shared profile): ``pg_dump``/``pg_restore``/``psql`` are invoked
as argument lists (never a shell string) when the binaries are available;
restore additionally requires an explicit ``confirm=True``. The module
itself never embeds credentials — libpq reads them from the environment
(``PG*`` variables / ``.pgpass``), consistent with the secrets policy.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from enzyme_x import __version__
from enzyme_x.config import Settings
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.core.security import sha256_file


def _alembic_version(session: Session) -> str | None:
    try:
        rows: Any = session.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
        return ", ".join(str(r) for r in rows) or None
    except Exception:  # noqa: BLE001
        session.rollback()
        return None


def _manifest(settings: Settings, db_path: Path, session: Session | None) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "enzyme_x_version": __version__,
        "database_url_scheme": settings.resolved_database_url.split(":", 1)[0],
        "file": db_path.name,
        "size_bytes": db_path.stat().st_size,
        "sha256": sha256_file(db_path),
        "alembic_version": _alembic_version(session) if session is not None else None,
    }


def backup_database(
    settings: Settings, dest: Path, *, session: Session | None = None
) -> dict[str, Any]:
    """Back up the configured database to ``dest`` (+ ``<dest>.manifest.json``)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = settings.resolved_database_url

    if url.startswith("postgresql"):
        pg_dump = shutil.which("pg_dump")
        if pg_dump is None:
            raise EnzymeXError(
                "pg_dump not found on PATH; install PostgreSQL client tools or "
                "back up with your platform tooling (see docs/production/backup-and-recovery.md)"
            )
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        result = subprocess.run(
            [pg_dump, "--dbname", url, "--format=custom", "--file", str(tmp)],
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )
        if result.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise EnzymeXError(f"pg_dump failed: {result.stderr.strip()[:500]}")
        tmp.replace(dest)
    elif url.startswith("sqlite"):
        source = settings.database_path
        if not source.exists():
            raise EnzymeXError(f"sqlite database file not found: {source}")
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        src_conn = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        dst_conn = sqlite3.connect(str(tmp))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        tmp.replace(dest)
    else:
        raise EnzymeXError(f"unsupported database scheme for backup: {url.split(':')[0]}")

    manifest = _manifest(settings, dest, session)
    (dest.parent / f"{dest.name}.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _verify_sidecar(src: Path) -> dict[str, Any] | None:
    sidecar = src.parent / f"{src.name}.manifest.json"
    if not sidecar.exists():
        return None
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    expected = manifest.get("sha256")
    if expected and sha256_file(src).lower() != str(expected).lower():
        raise EnzymeXError(
            f"backup checksum mismatch for {src}: sidecar sha256 {expected} != actual"
        )
    return manifest


def restore_database(
    settings: Settings,
    src: Path,
    *,
    confirm: bool = False,
    session_factory: Any = None,
) -> dict[str, Any]:
    """Restore a backup created by :func:`backup_database`.

    SQLite: the live database is first copied to
    ``<db>.pre-restore-<timestamp>`` as a safety net. PostgreSQL requires
    ``confirm=True`` (CLI ``--yes``) because restores are destructive.
    Returns a post-restore smoke report.
    """
    src = Path(src)
    if not src.is_file():
        raise EnzymeXError(f"backup file not found: {src}")
    manifest = _verify_sidecar(src)
    url = settings.resolved_database_url
    safety_copy: str | None = None

    if url.startswith("sqlite"):
        live = settings.database_path
        live.parent.mkdir(parents=True, exist_ok=True)
        if live.exists():
            stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
            safety = live.with_suffix(f".pre-restore-{stamp}.db")
            shutil.copy2(live, safety)
            safety_copy = str(safety)
        tmp = live.with_suffix(".restore-tmp")
        src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        dst_conn = sqlite3.connect(str(tmp))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        tmp.replace(live)
    elif url.startswith("postgresql"):
        if not confirm:
            raise EnzymeXError(
                "PostgreSQL restore is destructive and requires confirm=True (CLI --yes)"
            )
        pg_restore = shutil.which("pg_restore")
        if pg_restore is None:
            raise EnzymeXError("pg_restore not found on PATH; install PostgreSQL client tools")
        result = subprocess.run(
            [pg_restore, "--dbname", url, "--clean", "--if-exists", str(src)],
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )
        if result.returncode not in (0, 1):
            raise EnzymeXError(f"pg_restore failed: {result.stderr.strip()[:500]}")
    else:
        raise EnzymeXError(f"unsupported database scheme for restore: {url.split(':')[0]}")

    smoke = _post_restore_smoke(settings, session_factory)
    return {
        "restored_from": str(src),
        "sidecar_manifest": manifest,
        "safety_copy": safety_copy,
        "smoke_check": smoke,
    }


def _post_restore_smoke(settings: Settings, session_factory: Any) -> dict[str, Any]:
    from enzyme_x.database.session import create_engine_and_sessionmaker

    factory = session_factory
    if factory is None:
        _, factory = create_engine_and_sessionmaker(settings)
    with factory() as session:
        version = _alembic_version(session)
        proteins = session.execute(text("SELECT COUNT(*) FROM proteins")).scalar()
    return {"alembic_version": version, "proteins": int(proteins or 0), "connected": True}
