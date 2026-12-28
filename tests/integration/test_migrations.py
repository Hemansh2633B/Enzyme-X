"""Integration test: Alembic migrations build the schema from an empty DB."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import alembic.command
import alembic.config
import pytest


def test_alembic_upgrade_head_from_empty_database(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "migrated.db"
    url = f"sqlite:///{db_path}"
    monkeypatch.setenv("ENZYME_X_DATABASE_URL", url)
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))

    package_dir = Path(__file__).resolve().parents[2] / "src" / "enzyme_x"
    cfg = alembic.config.Config()
    cfg.set_main_option("script_location", str(package_dir / "database" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    alembic.command.upgrade(cfg, "head")

    conn = sqlite3.connect(db_path)
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        conn.close()
    expected = {
        "proteins",
        "organisms",
        "substrates",
        "protein_substrate_associations",
        "publications",
        "protein_publications",
        "experiments",
        "evidence_claims",
        "data_sources",
        "ingestion_runs",
        "data_provenance",
        "imported_datasets",
        "annotation_conflicts",
        # Milestone H1 execution telemetry (runs reference research_sessions).
        "harness_runs",
        "harness_steps",
        "harness_tool_invocations",
        # Milestone 1 agent runtime metadata (threads reference research_tasks).
        "agent_harness_tasks",
        # Milestone 4 literature intelligence: the evidence contract behind a claim.
        "literature_evidence_spans",
    }
    assert expected.issubset(tables)


@pytest.mark.network
def test_live_sources_reachable() -> None:  # pragma: no cover - opt-in only
    pytest.skip("network tests are opt-in; enable with -m network")
