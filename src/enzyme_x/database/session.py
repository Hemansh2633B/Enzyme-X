"""Database engine/session factories.

SQLite is the default for Phase 1. The same models/session code work with
PostgreSQL by setting ``ENZYME_X_DATABASE_URL`` — no scientific model changes
are required.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.exceptions import ConfigurationError
from enzyme_x.database.models import Base


def _connect_args(database_url: str) -> dict:
    if database_url.startswith("sqlite"):
        return {"check_same_thread": False}
    return {}


def create_engine_and_sessionmaker(
    settings: Settings | None = None,
    *,
    database_url: str | None = None,
    echo: bool = False,
) -> tuple[Engine, sessionmaker[Session]]:
    """Create a SQLAlchemy engine and session factory for ``settings``."""
    # Register every model module on Base.metadata so create_all()
    # builds the complete schema regardless of caller import order
    # (production deployments use Alembic; this hardens dev/test paths).
    from enzyme_x.database import (
        agent_harness_models,  # noqa: F401
        harness_models,  # noqa: F401
        intelligence_models,  # noqa: F401
        literature_models,  # noqa: F401
        prediction_models,  # noqa: F401
        protein_models,  # noqa: F401
        research_models,  # noqa: F401
        simulation_models,  # noqa: F401
    )

    effective = settings or get_settings()
    url = database_url or effective.resolved_database_url

    if url.startswith("sqlite:///"):
        path_part = url[len("sqlite:///") :]
        if path_part and path_part != ":memory:":
            path = Path(path_part)
            if not path.is_absolute():
                path = (Path.cwd() / path).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{path}"

    try:
        engine = create_engine(
            url,
            echo=echo,
            future=True,
            pool_pre_ping=True,
            connect_args=_connect_args(url),
        )
    except Exception as exc:  # pragma: no cover - defensive
        raise ConfigurationError(f"could not create database engine for {url!r}: {exc}") from exc

    if url.startswith("sqlite"):
        # Phase 7 (H-4): enforce foreign keys on SQLite (off by default there),
        # matching PostgreSQL behaviour so constraint violations surface early.
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    factory = sessionmaker(bind=engine, autoflush=True, expire_on_commit=False)
    return engine, factory


def init_database(settings: Settings | None = None) -> Engine:
    """Create all tables if they do not exist (used by ``enzyme-x init``).

    Alembic migrations are the canonical schema path; this helper creates the
    schema directly for fresh local databases and is also used by tests.
    """
    import enzyme_x.database.protein_models  # noqa: F401 - register Phase 2 tables

    engine, _ = create_engine_and_sessionmaker(settings)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional session scope: commit on success, rollback on error."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session(factory: sessionmaker[Session] | None = None) -> Iterator[Session]:
    """FastAPI-friendly session dependency factory/generator."""
    effective_factory = factory or create_engine_and_sessionmaker()[1]
    session = effective_factory()
    try:
        yield session
    finally:
        session.close()
