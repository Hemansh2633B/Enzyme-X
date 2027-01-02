"""FastAPI application factory for Enzyme-X."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException

from enzyme_x import __version__
from enzyme_x.api.evaluation_routes import router as evaluation_router
from enzyme_x.api.harness_routes import router as harness_router
from enzyme_x.api.operations_routes import router as operations_router
from enzyme_x.api.policy_routes import router as policy_router
from enzyme_x.api.routes import router
from enzyme_x.api.security import SecurityMiddleware, render_metrics
from enzyme_x.api.simulation_routes import router as simulation_router
from enzyme_x.config import Settings, get_settings
from enzyme_x.core.exceptions import EnzymeXError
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


_HTTP_STATUS_FOR_EXIT_CODE = {2: 422, 3: 503, 4: 404}


def _request_id(request: Request) -> str | None:
    return request.headers.get("x-request-id") or request.headers.get("X-Request-ID")


def _error_response(
    status_code: int,
    *,
    message: str,
    hint: str | None = None,
    code: str = "error",
    request: Request | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    """One error shape everywhere: ``detail`` for humans, plus ``code``/``hint``/``request_id``.

    ``detail`` stays the primary field because every existing client (and FastAPI convention)
    reads it; the extra keys are additive, so a dashboard can show the hint without guessing.
    """

    payload: dict[str, Any] = {"detail": message, "code": code, "hint": hint}
    if request is not None:
        payload["request_id"] = _request_id(request)
    if extra:
        payload.update(extra)
    return JSONResponse(status_code=status_code, content=payload)


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(EnzymeXError)
    async def _enzymex_error(request: Request, exc: EnzymeXError) -> JSONResponse:
        payload = exc.error_payload()
        status = _HTTP_STATUS_FOR_EXIT_CODE.get(int(payload["exit_code"]), 500)
        _LOG.info("api error %s: %s", payload["code"], payload["message"])
        return _error_response(
            status,
            message=payload["message"],
            hint=payload["hint"],
            code=payload["code"],
            request=request,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [
            {
                "field": ".".join(str(part) for part in error.get("loc", [])[1:]) or "body",
                "message": error.get("msg", "invalid value"),
            }
            for error in exc.errors()[:8]
        ]
        return _error_response(
            422,
            message="the request did not validate: "
            + "; ".join(f"{problem['field']}: {problem['message']}" for problem in problems),
            hint="check the field names and types in /docs (OpenAPI) for this endpoint",
            code="validation_error",
            request=request,
            extra={"fields": problems},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        hints = {
            401: "send X-API-Key (see ENZYME_X_API_KEYS_JSON) or Authorization: Bearer",
            403: "this role is not allowed to do that; ask an operator for a grant",
            404: "list the collection first; ids are UUIDs, not names",
            405: "this endpoint does not accept that method",
            429: "slow down: the security middleware rate-limits per key",
        }
        return _error_response(
            exc.status_code,
            message=str(exc.detail),
            hint=hints.get(exc.status_code),
            code=f"http_{exc.status_code}",
            request=request,
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Never leak a traceback or a record payload to a client; keep it in the log.
        _LOG.exception("unhandled API error on %s", request.url.path)
        return _error_response(
            500,
            message="internal error; the details are in the server log",
            hint="retry once; if it repeats, attach the server log and `X-Request-ID` to a report",
            code=type(exc).__name__,
            request=request,
        )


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
    app.include_router(simulation_router, prefix="/api/v1")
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

    _install_error_handlers(app)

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
