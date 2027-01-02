"""Offline migration proof for additive ensemble run metadata."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import alembic.command
import alembic.config


def test_ensemble_migration_preserves_existing_run_as_missing(tmp_path: Path, monkeypatch) -> None:
    database = tmp_path / "ensemble-migration.db"
    url = f"sqlite:///{database}"
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", url)
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    package_dir = Path(__file__).resolve().parents[2] / "src" / "enzyme_x"
    config = alembic.config.Config()
    config.set_main_option("script_location", str(package_dir / "database" / "migrations"))
    config.set_main_option("sqlalchemy.url", url)

    alembic.command.upgrade(config, "c4a7e9f12b63")
    connection = sqlite3.connect(database)
    try:
        connection.execute(
            """
            INSERT INTO simulation_runs (
                id, engine, status, config, config_hash, cache_key, versions,
                artifacts, artifact_checksums, features, feature_availability,
                feature_masks, runtime_metrics, record_type, provenance,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-run",
                "legacy",
                "completed",
                "{}",
                "0" * 64,
                "1" * 64,
                "{}",
                "[]",
                "{}",
                "{}",
                "{}",
                "{}",
                "{}",
                "computational_prediction",
                "{}",
                "2027-01-01 00:00:00",
                "2027-01-01 00:00:00",
            ),
        )
        connection.commit()
    finally:
        connection.close()

    alembic.command.upgrade(config, "head")
    connection = sqlite3.connect(database)
    try:
        row = connection.execute(
            "SELECT ensemble FROM simulation_runs WHERE id = 'legacy-run'"
        ).fetchone()
        assert row is not None
        assert json.loads(row[0]) == {}
    finally:
        connection.close()

    alembic.command.downgrade(config, "c4a7e9f12b63")
    connection = sqlite3.connect(database)
    try:
        columns = {item[1] for item in connection.execute("PRAGMA table_info(simulation_runs)")}
        assert "ensemble" not in columns
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM simulation_runs WHERE id = 'legacy-run'"
            ).fetchone()[0]
            == 1
        )
    finally:
        connection.close()
