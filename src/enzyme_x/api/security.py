"""API security middleware (Phase 7).

Optional deployment authentication plus always-on hardening:

- **Authentication (opt-in):** when ``ENZYME_X_API_KEYS_JSON`` maps API keys
  to roles, requests must present `X-API-Key` (or `Authorization: Bearer`).
  Roles rank ``readonly < researcher < reviewer < admin``. Reads require
  ``readonly``; mutations require ``researcher``; the privileged actions
  enumerated in the explicit route policy table below (review, promote,
  apply, rollback, champion selection) require ``reviewer``. Malformed
  ``ENZYME_X_API_KEYS_JSON`` fails startup (fail closed). With no keys
  configured the API stays in local single-user mode (a startup warning
  fires in ``production`` environments).
- **Always on:** request-id correlation, access logging (no bodies/keys),
  body-size limit enforced both from Content-Length and while consuming
  the request stream (413), per-IP fixed-window rate limits (429) keyed by
  the trusted-proxy-aware client IP, security response headers, and
  dependency-free Prometheus-style metrics counters.

Health/meta endpoints stay public so probes work either way.
"""

from __future__ import annotations

import ipaddress
import re
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from enzyme_x.config import Settings
from enzyme_x.logging import get_logger, request_id_var

_LOG = get_logger("enzyme_x.api")

ROLE_RANK = {"readonly": 0, "researcher": 1, "reviewer": 2, "admin": 3}
# Explicit per-route authorization policy: (method, full-path pattern) pairs
# requiring the reviewer role. This table is the source of truth — do not
# §nfer privileges from URL substrings. A unit test audits this table
# against the registered FastAPI routes so a new privileged endpoint cannot
# slip §n unreviewed.
_REVIEWER_ROUTES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (method, re.compile(pattern))
    for method, pattern in (
        ("POST", r"/api/v1/evidence/[^/]+/review"),
        ("POST", r"/api/v1/evidence/imports/[^/]+/records/[^/]+/review"),
        ("POST", r"/api/v1/evidence/imports/[^/]+/review"),
        ("POST", r"/api/v1/evidence/imports/[^/]+/promote"),
        ("POST", r"/api/v1/prediction/models/champion"),
        ("POST", r"/api/v1/prediction/models/[^/]+/promote"),
        ("POST", r"/api/v1/research/claims/[^/]+/review"),
        ("POST", r"/api/v1/research/claims/[^/]+/apply"),
        ("POST", r"/api/v1/research/claims/[^/]+/rollback"),
        ("POST", r"/api/v1/research/sessions/[^/]+/promote-champion"),
        ("POST", r"/api/v1/research/models/[^/]+/promote"),
        ("POST", r"/api/v1/active-learning/recommendations/[^/]+/candidates/[^/]+/review"),
    )
)
_PUBLIC_PREFIXES = ("/health", "/docs", "/redoc", "/openapi.json")
_PUBLIC_EXACT = {"/", "/api/v1/health", "/api/v1/meta/version"}


def required_role(method: str, path: str) -> str:
    """Minimum role for a request, resolved from the explicit route policy."""
    upper = method.upper()
    for route_method, pattern in _REVIEWER_ROUTES:
        if upper == route_method and pattern.fullmatch(path):
            return "reviewer"
    if upper in {"GET", "HEAD", "OPTIONS"}:
        return "readonly"
    return "researcher"


def is_public_path(path: str) -> bool:
    if path in _PUBLIC_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in _PUBLIC_PREFIXES)


def _is_trusted_proxy(
    address: str,
    networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    if not networks:
        return False
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(ip.version == network.version and ip in network for network in networks)


def client_ip(
    request: Request,
    trusted_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
) -> str:
    """Derive the client address used for rate limiting.

    ``X-Forwarded-For`` is honoured only when the direct peer is a configured
    trusted proxy (``ENZYME_X_TRUSTED_PROXIES``). The chain is then walked
    right-to-left, skipping trusted hops, so a client-supplied spoofed first
    entry is ignored. Untrusted peers always rate-limit by their own address.
    """
    peer = request.client.host if request.client is not None else "unknown"
    if not _is_trusted_proxy(peer, trusted_networks):
        return peer
    forwarded = request.headers.get("x-forwarded-for")
    if not forwarded:
        return peer
    chain = [part.strip() for part in forwarded.split(",") if part.strip()]
    for address in reversed(chain):
        if not _is_trusted_proxy(address, trusted_networks):
            return address
    return chain[0] if chain else peer


class SecurityMiddleware(BaseHTTPMiddleware):
    """Auth + hardening middleware; see module docstring for behaviour."""

    def __init__(
        self,
        app: Callable[..., Awaitable[None]],
        settings: Settings,
        metrics: dict,
    ) -> None:
        super().__init__(app)
        self._settings = settings
        self._metrics = metrics
        self._key_roles = settings.api_key_roles()
        self._trusted_networks = settings.trusted_proxy_networks()
        self._buckets: dict[tuple[str, str, int], int] = {}

    # -- helpers ------------------------------------------------------------
    def _role_for(self, request: Request) -> str | None:
        presented = request.headers.get("x-api-key")
        if not presented:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                presented = auth[7:].strip()
        if not presented:
            return None
        for known_key, role in self._key_roles.items():
            if secrets.compare_digest(presented, known_key):
                return role
        return None

    def _rate_limited(self, request: Request, *, mutating: bool) -> bool:
        limit = (
            self._settings.mutation_rate_limit_per_minute
            if mutating
            else self._settings.rate_limit_per_minute
        )
        if limit <= 0:
            return False
        window = int(time.time() // 60)
        key = (client_ip(request, self._trusted_networks), "mut" if mutating else "all", window)
        count = self._buckets.get(key, 0) + 1
        self._buckets[key] = count
        if len(self._buckets) > 10000:  # opportunistic prune of stale windows
            self._buckets = {k: v for k, v in self._buckets.items() if k[2] >= window}
        return count > limit

    # -- dispatch -------------------------------------------------------------
    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[override]
        settings = self._settings
        started = time.perf_counter()
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        try:
            path = request.url.path
            method = request.method.upper()
            mutating = method not in {"GET", "HEAD", "OPTIONS"}

            # CORS preflight must not require auth (browser sends no API key).
            if method == "OPTIONS" and "access-control-request-method" in request.headers:
                passthrough: Response = await call_next(request)
                return self._finalise(request, passthrough, request_id, started)

            # Body-size limit (checked before the body is consumed downstream).
            content_length = request.headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > settings.max_request_bytes:
                        return self._error(413, "request body too large", request_id)
                except ValueError:
                    return self._error(400, "invalid Content-Length header", request_id)

            # Authentication / authorization (only when keys are configured).
            if self._key_roles and not is_public_path(path):
                role = self._role_for(request)
                if role is None:
                    self._metrics["auth_rejections"] = self._metrics.get("auth_rejections", 0) + 1
                    return self._error(401, "missing or invalid API key", request_id)
                needed = ROLE_RANK[required_role(method, path)]
                if ROLE_RANK[role] < needed:
                    self._metrics["auth_rejections"] = self._metrics.get("auth_rejections", 0) + 1
                    return self._error(
                        403, f"role {role!r} may not perform this operation", request_id
                    )
                request.state.role = role

            # Streaming body-size limit: count bytes as they are consumed so
            # chunked bodies without a Content-Length header are capped too.
            # The buffered bytes (never more than the limit) are stored as the
            # cached body, which Starlette replays to downstream handlers.
            if mutating:
                chunks: list[bytes] = []
                total = 0
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > settings.max_request_bytes:
                        return self._error(413, "request body too large", request_id)
                    chunks.append(chunk)
                request._body = b"".join(chunks)
                request._stream_consumed = False

            # Rate limiting.
            if self._rate_limited(request, mutating=mutating):
                self._metrics["rate_limited"] = self._metrics.get("rate_limited", 0) + 1
                limited = self._error(429, "rate limit exceeded; retry shortly", request_id)
                limited.headers["Retry-After"] = "60"
                return limited

            response: Response = await call_next(request)
            return self._finalise(request, response, request_id, started)
        finally:
            request_id_var.reset(token)

    # -- internals ------------------------------------------------------------
    def _error(self, status: int, detail: str, request_id: str) -> JSONResponse:
        response = JSONResponse(status_code=status, content={"detail": detail})
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def _finalise(
        self, request: Request, response: Response, request_id: str, started: float
    ) -> Response:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        metrics = self._metrics
        metrics["requests_total"] = metrics.get("requests_total", 0) + 1
        metrics["duration_sum_ms"] = metrics.get("duration_sum_ms", 0.0) + elapsed_ms
        metrics["duration_count"] = metrics.get("duration_count", 0) + 1
        status_class = f"{response.status_code // 100}xx"
        by_class = metrics.setdefault("by_status_class", {})
        by_class[status_class] = by_class.get(status_class, 0) + 1

        response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
            response.headers.setdefault("Content-Security-Policy", "default-src 'none'")
        _LOG.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response


def render_metrics(metrics: dict) -> str:
    """Render the in-process counters in Prometheus text exposition format."""
    lines = [
        "# HELP enzyme_x_http_requests_total Total HTTP requests handled.",
        "# TYPE enzyme_x_http_requests_total counter",
        f"enzyme_x_http_requests_total {int(metrics.get('requests_total', 0))}",
    ]
    for klass, count in sorted(metrics.get("by_status_class", {}).items()):
        lines.append(f'enzyme_x_http_requests_total{{status_class="{klass}"}} {int(count)}')
    total_ms = float(metrics.get("duration_sum_ms", 0.0))
    count = int(metrics.get("duration_count", 0))
    lines.append("# HELP enzyme_x_http_request_duration_seconds HTTP latency.")
    lines.append("# TYPE enzyme_x_http_request_duration_seconds summary")
    lines.append(f"enzyme_x_http_request_duration_seconds_sum {total_ms / 1000.0}")
    lines.append(f"enzyme_x_http_request_duration_seconds_count {count}")
    lines.append(f"enzyme_x_http_rate_limited_total {int(metrics.get('rate_limited', 0))}")
    lines.append(f"enzyme_x_http_auth_rejections_total {int(metrics.get('auth_rejections', 0))}")
    return "\n".join(lines) + "\n"
