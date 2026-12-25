"""FastAPI dependency injection helpers."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy.orm import Session, sessionmaker

from enzyme_x.config import Settings, get_settings
from enzyme_x.database.session import create_engine_and_sessionmaker


def get_settings_dep(request: Request) -> Settings:
    settings: Settings | None = getattr(request.app.state, "settings", None)
    return settings or get_settings()


def get_session_factory(request: Request) -> sessionmaker[Session]:
    factory = getattr(request.app.state, "session_factory", None)
    if factory is None:
        _, factory = create_engine_and_sessionmaker(get_settings_dep(request))
        request.app.state.session_factory = factory
    return factory


def get_db(request: Request) -> Iterator[Session]:
    factory = get_session_factory(request)
    session = factory()
    try:
        yield session
    finally:
        session.close()
