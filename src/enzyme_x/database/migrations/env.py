"""Alembic environment for Enzyme-X.

The database URL comes from Enzyme-X settings (``ENZYME_X_DATABASE_URL`` or
the default SQLite file in the data directory), so migrations always target
the same database as the application.
"""

from __future__ import annotations

import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# Allow running from a source checkout without installation.
_src = Path(__file__).resolve().parents[3]
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

import enzyme_x.database.agent_harness_models  # noqa: E402,F401  (agent runtime tables)
import enzyme_x.database.harness_models  # noqa: E402,F401  (execution harness tables)
import enzyme_x.database.intelligence_models  # noqa: E402,F401  (Phase 5/6 tables)
import enzyme_x.database.literature_models  # noqa: E402,F401  (literature evidence spans)
import enzyme_x.database.prediction_models  # noqa: E402,F401  (Phase 3 tables)
import enzyme_x.database.protein_models  # noqa: E402,F401  (Phase 2 tables)
import enzyme_x.database.research_models  # noqa: E402,F401  (Phase 4 tables)
import enzyme_x.database.simulation_models  # noqa: E402,F401  (simulation runs)
from enzyme_x.config import Settings  # noqa: E402
from enzyme_x.database.models import Base  # noqa: E402

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _get_url() -> str:
    override = os.environ.get("ENZYME_X_DATABASE_URL")
    if override:
        return override
    return Settings().resolved_database_url


def run_migrations_offline() -> None:
    context.configure(
        url=_get_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    cfg = config.get_section(config.config_ini_section, {})
    cfg["sqlalchemy.url"] = _get_url().replace("%", "%%")
    connectable = engine_from_config(
        cfg,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
