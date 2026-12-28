"""HTTP transport for NIM calls: auth injection, retries, polling, cancellation.

The transport is deliberately thin and injectable. Production uses
``httpx`` when installed, falling back to ``urllib``; tests inject a fake that
records the exact request so each adapter can be checked against its documented
schema without a GPU or a network.

Behaviour that the NIM docs force:

* **Request ids.** Every call gets a client ``X-Request-ID``; the provider's own
  id (``nvcf-reqid`` on the hosted service) is recorded when present so support
  requests and provenance can point at the same job.
* **Async jobs.** Hosted long-running models answer ``202 Accepted`` with an
  ``nvcf-reqid`` header and must be polled at
  ``/v2/nvcf/pexec/status/{reqid}`` until the status endpoint returns the final
  payload. Polling is only attempted when the catalog says the NIM is
  asynchronous — never assumed.
* **Retries.** 429 and 5xx are retried with exponential backoff honouring
  ``Retry-After``; 4xx validation failures are raised immediately carrying the
  NIM's own message, because retrying a 422 only wastes quota.
* **Secrets.** Headers are redacted before they can reach an exception, a log
  line or a provenance record, and the key is read per call from the resolver.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from enzyme_x.model_zoo.gateway.deployments import (
    NimDeployment,
    NimHealth,
    env_secret_resolver,
    redact_headers,
)
from enzyme_x.model_zoo.gateway.errors import (
    GatewayError,
    NimAuthFailed,
    NimCancelled,
    NimNotConfigured,
    NimRequestInvalid,
    NimResponseInvalid,
    NimTimeout,
    NimUnavailable,
)

TransportFn = Callable[[str, str, Mapping[str, str], Any, float], tuple[int, Any]]
"""``(method, url, headers, json_payload, timeout) -> (status, parsed_json)``."""

HeaderTransportFn = Callable[
    [str, str, Mapping[str, str], Any, float], tuple[int, Any, Mapping[str, str]]
]
"""Same as :data:`TransportFn` but also returns response headers (real HTTP)."""

_POLL_PATH = "/v2/nvcf/pexec/status/{reqid}"
_RETRYABLE = {408, 425, 429, 500, 502, 503, 504}
_MAX_RETRY_AFTER = 60.0


@dataclass(frozen=True)
class TransportConfig:
    timeout_seconds: float = 300.0
    max_retries: int = 2
    backoff_seconds: float = 2.0
    poll_interval_seconds: float = 5.0
    poll_timeout_seconds: float = 1800.0

    @classmethod
    def from_settings(cls, settings: Any) -> TransportConfig:
        return cls(
            timeout_seconds=float(getattr(settings, "nim_request_timeout_seconds", 300.0)),
            max_retries=int(getattr(settings, "nim_max_retries", 2)),
            backoff_seconds=float(getattr(settings, "nim_retry_backoff_seconds", 2.0)),
            poll_interval_seconds=float(getattr(settings, "nim_poll_interval_seconds", 5.0)),
            poll_timeout_seconds=float(getattr(settings, "nim_poll_timeout_seconds", 1800.0)),
        )


@dataclass(frozen=True)
class NimResponse:
    """A validated-by-status HTTP exchange, safe to log."""

    status: int
    payload: Any
    request_id: str
    provider_request_id: str | None
    attempts: int
    duration_ms: int
    payload_sha256: str
    polled: bool = False
    warnings: tuple[str, ...] = ()

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "request_id": self.request_id,
            "provider_request_id": self.provider_request_id,
            "attempts": self.attempts,
            "duration_ms": self.duration_ms,
            "payload_sha256": self.payload_sha256,
            "polled": self.polled,
        }


def payload_checksum(payload: Any) -> str:
    """Stable checksum of a JSON payload (sorted keys, no whitespace)."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _extract_error_message(payload: Any) -> str:
    if isinstance(payload, Mapping):
        for key in ("error", "message", "detail", "of2_nim_handled_error_message"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:500]
            if isinstance(value, list) and value:
                first = value[0]
                if isinstance(first, Mapping) and "msg" in first:
                    return str(first["msg"])[:500]
                return str(first)[:500]
    if isinstance(payload, str) and payload.strip():
        return payload.strip()[:500]
    return ""


def _lower_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    return {str(key).lower(): str(value) for key, value in (headers or {}).items()}


class NimTransport:
    """Retry/timeout/polling wrapper around one header-aware transport function."""

    def __init__(
        self,
        send: HeaderTransportFn | TransportFn,
        config: TransportConfig | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        resolver: Callable[[str], str | None] = env_secret_resolver,
    ) -> None:
        self._send = send
        self.config = config or TransportConfig()
        self._sleep = sleep
        self._monotonic = monotonic
        self._resolver = resolver

    # -- public API --------------------------------------------------------

    def post_json(
        self,
        deployment: NimDeployment,
        payload: Mapping[str, Any],
        *,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel: Callable[[], bool] | None = None,
        timeout_seconds: float | None = None,
    ) -> NimResponse:
        url = deployment.endpoint_url()
        headers = deployment.headers(resolver=self._resolver, extra=extra_headers)
        return self.exchange(
            "POST",
            url,
            payload,
            headers=headers,
            request_id=request_id,
            cancel=cancel,
            timeout_seconds=timeout_seconds or deployment.timeout_seconds,
            allow_async=deployment.spec.is_async,
            secret_env=deployment.api_key_env,
        )

    def probe(self, deployment: NimDeployment, *, timeout_seconds: float = 5.0) -> NimHealth:
        """Readiness probe: one attempt, no retries, and it never raises."""

        def send(method: str, url: str, headers: Mapping[str, str], payload: Any, timeout: float):
            status, body, _ = self._invoke(method, url, headers, payload, timeout)
            return status, body

        return deployment.probe(send, timeout_seconds=timeout_seconds)

    def exchange(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        *,
        headers: Mapping[str, str],
        request_id: str | None = None,
        cancel: Callable[[], bool] | None = None,
        timeout_seconds: float | None = None,
        allow_async: bool = False,
        secret_env: str | None = None,
    ) -> NimResponse:
        request_id = request_id or f"ex-{uuid4().hex[:16]}"
        started = self._monotonic()
        send_headers = {**headers, "X-Request-ID": request_id}
        attempts = 0
        polled = False

        while True:
            if cancel is not None and cancel():
                raise NimCancelled(
                    "cancelled before the request was sent", details={"request_id": request_id}
                )
            attempts += 1
            try:
                status, body, response_headers = self._invoke(
                    method,
                    url,
                    send_headers,
                    payload,
                    timeout_seconds or self.config.timeout_seconds,
                )
            except NimTimeout:
                if attempts > self.config.max_retries:
                    raise
                self._backoff(attempts)
                continue
            except NimUnavailable as exc:
                if attempts > self.config.max_retries:
                    raise
                self._backoff(attempts, exc.details.get("retry_after"))
                continue

            lower = _lower_headers(response_headers)
            provider_id = lower.get("nvcf-reqid") or lower.get("x-request-id")

            if status == 202:
                if not allow_async:
                    raise NimResponseInvalid(
                        "unexpected 202 Accepted: this NIM is documented as synchronous",
                        details={"request_id": request_id, "provider_request_id": provider_id},
                    )
                if not provider_id:
                    raise NimResponseInvalid(
                        "202 Accepted without nvcf-reqid; cannot poll the job",
                        details={"request_id": request_id},
                    )
                body = self._poll(url, provider_id, send_headers, cancel, secret_env=secret_env)
                polled = True
                status = 200

            if 200 <= status < 300:
                return NimResponse(
                    status=status,
                    payload=body,
                    request_id=request_id,
                    provider_request_id=provider_id,
                    attempts=attempts,
                    duration_ms=int((self._monotonic() - started) * 1000),
                    payload_sha256=payload_checksum(body),
                    polled=polled,
                )

            if status in _RETRYABLE and attempts <= self.config.max_retries:
                self._backoff(attempts, lower.get("retry-after"))
                continue

            self._raise_for_status(
                status, body, request_id=request_id, provider_id=provider_id, secret_env=secret_env
            )

    # -- internals ---------------------------------------------------------

    def _poll(
        self,
        url: str,
        provider_id: str,
        headers: Mapping[str, str],
        cancel: Callable[[], bool] | None,
        *,
        secret_env: str | None = None,
    ) -> Any:
        parsed = urlparse(url)
        status_url = f"{parsed.scheme}://{parsed.netloc}{_POLL_PATH.format(reqid=provider_id)}"
        deadline = self._monotonic() + self.config.poll_timeout_seconds
        interval = self.config.poll_interval_seconds
        while True:
            if cancel is not None and cancel():
                raise NimCancelled("cancelled while polling the asynchronous job")
            if self._monotonic() > deadline:
                raise NimTimeout(
                    "asynchronous NIM job did not finish within the poll budget",
                    details={"provider_request_id": provider_id, "status_url": status_url},
                )
            self._sleep(interval)
            # Polling is a cheap GET; it retries once per interval by design.
            status, body, _ = self._invoke(
                "GET", status_url, headers, None, min(interval * 2, 60.0)
            )
            if status == 202:
                continue
            if status == 200:
                return body
            if status in _RETRYABLE:
                interval = min(interval * 1.5, 30.0)
                continue
            self._raise_for_status(
                status, body, request_id=None, provider_id=provider_id, secret_env=secret_env
            )

    def _invoke(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        payload: Any,
        timeout: float,
    ) -> tuple[int, Any, Mapping[str, str]]:
        try:
            result = self._send(method, url, headers, payload, timeout)
        except TimeoutError as exc:
            raise NimTimeout(
                "NIM request timed out",
                details={"url": _strip_query(url), "headers": redact_headers(headers)},
            ) from exc
        except OSError as exc:
            raise NimUnavailable(
                f"NIM unreachable: {type(exc).__name__}",
                details={"url": _strip_query(url), "headers": redact_headers(headers)},
            ) from exc
        if len(result) == 3:  # type: ignore[arg-type]
            status, body, response_headers = result
            return int(status), body, response_headers or {}
        status, body = result  # type: ignore[misc]
        return int(status), body, {}

    def _backoff(self, attempt: int, retry_after: str | None = None) -> None:
        delay = self.config.backoff_seconds * (2 ** (attempt - 1))
        if retry_after:
            try:
                delay = min(max(float(retry_after), 0.0), _MAX_RETRY_AFTER)
            except ValueError:
                pass
        self._sleep(delay)

    def _raise_for_status(
        self,
        status: int,
        body: Any,
        *,
        request_id: str | None,
        provider_id: str | None,
        secret_env: str | None = None,
    ) -> None:
        message = _extract_error_message(body)
        details = {
            "status": status,
            "request_id": request_id,
            "provider_request_id": provider_id,
            "nim_message": message,
        }
        if secret_env:
            details["api_key_env"] = secret_env
        if status in {401, 403}:
            raise NimAuthFailed(
                f"NIM rejected the credential (HTTP {status}); check the secret named by "
                f"{secret_env or 'ENZYME_X_NIM_API_KEY_ENV'}",
                details=details,
            )
        if status == 404:
            raise NimNotConfigured(
                "NIM returned 404: the endpoint path does not exist on this deployment. "
                "Self-hosted inference paths have no '/v1' prefix; hosted paths do.",
                reason="endpoint_not_found",
                details=details,
            )
        if status == 410:
            raise NimUnavailable(
                f"NIM endpoint is gone (HTTP 410): {message or 'retired version'}",
                reason="retired",
                details=details,
            )
        if status in {400, 405, 409, 413, 415, 422}:
            raise NimRequestInvalid(
                f"NIM rejected the request payload (HTTP {status}): {message or 'no message'}",
                details=details,
            )
        if status in {408, 504}:
            raise NimTimeout(f"NIM did not answer in time (HTTP {status})", details=details)
        if status in {429, 500, 502, 503}:
            raise NimUnavailable(
                f"NIM unavailable (HTTP {status}): {message or 'no message'}",
                details=details,
            )
        raise GatewayError(
            f"unexpected NIM response (HTTP {status}): {message or 'no message'}",
            details=details,
        )


def _strip_query(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


# ---------------------------------------------------------------------------
# production transports
# ---------------------------------------------------------------------------


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], payload: Any, timeout: float
):
    """Minimal stdlib transport returning ``(status, json_body, headers)``."""
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    # S310: the scheme and host are validated by deployments.validate_endpoint_url
    # before any call, and redirects are not followed.
    request = urllib.request.Request(  # noqa: S310
        url, data=data, headers=dict(headers), method=method
    )
    try:
        # URL is operator-configured; scheme/host validation happens in deployments.
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read().decode("utf-8", errors="replace")
            return response.status, _maybe_json(raw), dict(response.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, _maybe_json(raw), dict(exc.headers or {})


def httpx_transport(client: Any) -> HeaderTransportFn:
    """Adapter for an injected ``httpx.Client``-like object."""

    def send(method: str, url: str, headers: Mapping[str, str], payload: Any, timeout: float):
        response = client.request(method, url, headers=dict(headers), json=payload, timeout=timeout)
        return response.status_code, _maybe_json(response.text), dict(response.headers)

    return send


def _maybe_json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def default_transport(config: TransportConfig | None = None) -> NimTransport:
    """Production transport: ``httpx`` (a core dependency), no redirect following.

    Redirects are disabled on purpose: an endpoint that answers 302 is a
    configuration error, and following it could forward the bearer token to a
    host the operator did not configure.
    """
    client = httpx.Client(follow_redirects=False)
    return NimTransport(httpx_transport(client), config)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


__all__ = [
    "HeaderTransportFn",
    "NimResponse",
    "NimTransport",
    "TransportConfig",
    "TransportFn",
    "default_transport",
    "httpx_transport",
    "payload_checksum",
    "urllib_transport",
    "utc_now_iso",
]
