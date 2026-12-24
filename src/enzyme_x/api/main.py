"""FastAPI application factory for Enzyme-X."""

from __future__ import annotations

from fastapi import FastAPI
from sqlalchemy.orm import Session, sessionmaker

from enzyme_x import __version__
from enzyme_x.api.routes import router
from enzyme_x.config import Settings, get_settings


def create_app(
    settings: Settings | None = None,
    *,
    session_factory: sessionmaker[Session] | None = None,
) -> FastAPI:
    """Create the Enzyme-X FastAPI application.

    ``settings`` and ``session_factory`` are injectable for tests; by
    default the app uses environment settings and a lazily created engine.
    """
    effective = settings or get_settings()
    app = FastAPI(
        title="Enzyme-X",
        version=__version__,
        description=(
            "Evidence-driven research engine for plastic-degrading enzymes "
            "(Phase 1: discovery, enrichment, literature, evidence database)."
        ),
    )
    app.state.settings = effective
    app.state.session_factory = session_factory
    app.include_router(router, prefix="/api/v1")

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {
            "name": "Enzyme-X",
            "version": __version__,
            "docs": "/docs",
            "api": "/api/v1",
        }

    @app.get("/health", include_in_schema=False)
    def root_health() -> dict:
        return {"status": "ok", "version": __version__}

    return app


app = create_app()
