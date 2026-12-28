"""FastAPI application factory for Enzyme-X."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from enzyme_x import __version__
from enzyme_x.api.evaluation_routes import router as evaluation_router
from enzyme_x.api.harness_routes import router as harness_router
from enzyme_x.api.operations_routes import router as operations_router
from enzyme_x.api.policy_routes import router as policy_router
from enzyme_x.api.routes import router
from enzyme_x.api.security import SecurityMiddleware, render_metrics
from enzyme_x.config import Settings, get_settings
from enzyme_x.logging import get_logger

_LOG = get_logger("enzyme_x.api")


def _default_factory(app: FastAPI) -> Any:
    """Lazily build (and cache) the session factory the probes and metrics use."""

    factory = getattr(app.state, "session_factory", None)
    if factory is not None:
        return factory
    cached = getattr(app.state, "_default_session_factory", None)
    if cached is None:
        from enzyme_x.database.session import create_engine_and_sessionmaker

        _, cached = create_engine_and_sessionmaker(app.state.settings)
        app.state._default_session_factory = cached
    return cached


def _database_ready(app: FastAPI) -> bool:
    """True when a trivial DB round-trip succeeds (readiness probe)."""
    factory = getattr(app.state, "session_factory", None)
    if factory is None:
        cached = getattr(app.state, "_default_session_factory", None)
        if cached is None:
            from enzyme_x.database.session import create_engine_and_sessionmaker

            _, cached = create_engine_and_sessionmaker(app.state.settings)
            app.state._default_session_factory = cached
        factory = cached
    try:
        with factory() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - probe must report, not raise
        return False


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
            "(Phases 1-6: discovery, protein intelligence, regression, "
            "autonomous research, knowledge graph, dashboard, active learning)."
        ),
    )
    app.state.settings = effective
    app.state.session_factory = session_factory
    app.state.metrics = {}
    app.include_router(router, prefix="/api/v1")
    app.include_router(harness_router, prefix="/api/v1")
    app.include_router(policy_router, prefix="/api/v1")
    app.include_router(evaluation_router, prefix="/api/v1")
    app.include_router(operations_router, prefix="/api/v1")

    if effective.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=effective.cors_origin_list,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["X-API-Key", "Authorization", "Content-Type", "X-Request-ID"],
        )
    app.add_middleware(SecurityMiddleware, settings=effective, metrics=app.state.metrics)
    if effective.environment == "production" and not effective.api_key_roles():
        _LOG.warning(
            "ENZYME_X_ENVIRONMENT=production but no API keys configured; "
            "the API is running unauthenticated. Set ENZYME_X_API_KEYS_JSON."
        )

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
        # Legacy probe kept for compatibility; prefer /health/live + /ready.
        return {"status": "ok", "version": __version__}

    @app.get("/health/live", include_in_schema=False)
    def health_live() -> dict:
        """Liveness: the process is up (no dependency checks)."""
        return {"status": "live", "version": __version__}

    @app.get("/health/ready", include_in_schema=False, response_model=None)
    def health_ready() -> dict[str, Any] | JSONResponse:
        """Readiness: the database answers a trivial round-trip."""
        if _database_ready(app):
            return {"status": "ready", "database": "ok", "version": __version__}
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "database": "unavailable", "version": __version__},
        )

    @app.get("/health/dependencies", include_in_schema=False)
    def health_dependencies() -> dict:
        """Informational dependency status (never fails the probe itself)."""
        return {
            "version": __version__,
            "database": "ok" if _database_ready(app) else "unavailable",
            "llm_configured": bool(effective.llm_base_url and effective.llm_model),
            "protein_extra_installed": importlib.util.find_spec("torch") is not None,
            "prediction_extra_installed": importlib.util.find_spec("sklearn") is not None,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        }

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> PlainTextResponse:
        """Prometheus-compatible counters.

        HTTP counters are in-process (they reset on restart); harness counters are read from the
        database so a restart does not hide a stuck approval queue. Only counts are exported —
        never an objective, a tool argument or a paper passage.
        """
        text = render_metrics(app.state.metrics)
        try:
            from enzyme_x.harness.production import prometheus_lines

            factory = app.state.session_factory or _default_factory(app)
            with factory() as session:
                text += "\n".join(prometheus_lines(session)) + "\n"
        except Exception as exc:  # noqa: BLE001 - an exporter must not fail
            _LOG.warning("harness metrics unavailable: %s", exc)
        return PlainTextResponse(text)

    @app.get("/api/v1/meta/version", include_in_schema=False)
    def meta_version() -> dict:
        return {
            "name": "Enzyme-X",
            "version": __version__,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "api_prefix": "/api/v1",
        }

    return app


app = create_app()
