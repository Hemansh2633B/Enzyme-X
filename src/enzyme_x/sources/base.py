"""Shared HTTP client and adapter base class for scientific sources.

Reliability requirements implemented here (prompt §13):

* connect/read timeouts from settings,
* retries with exponential backoff + jitter for transport errors, HTTP 429
  and 5xx (honouring ``Retry-After`` when present),
* no retries on other 4xx client errors or malformed payloads,
* local file caching of GET responses with ``ETag``/``Last-Modified``
  conditional revalidation (304 → cached body),
* identifiable ``User-Agent``,
* structured ``SourceUnavailableError`` / ``SourceResponseError`` failures so
  callers can degrade gracefully when one source is down.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.exceptions import SourceResponseError, SourceUnavailableError
from enzyme_x.core.security import validate_external_url
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class HttpSourceClient:
    """Async HTTP client with retry, caching, and conditional requests."""

    def __init__(
        self,
        base_url: str,
        *,
        settings: Settings | None = None,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        client: httpx.AsyncClient | None = None,
        user_agent: str | None = None,
        backoff_base: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.settings = settings or get_settings()
        # Phase 7 (C-4): structural SSRF check at construction (scheme/host/IP
        # literals); full DNS resolution check happens in _get_client().
        validate_external_url(
            base_url,
            allow_private=self.settings.allow_private_networks,
            resolve=False,
        )
        self.cache_dir = Path(cache_dir) if cache_dir else self.settings.cache_dir
        self.use_cache = use_cache
        self._client = client
        if user_agent is None:
            from enzyme_x import get_version

            user_agent = f"Enzyme-X/{get_version()} (+https://github.com/Hemansh2633B/Enzyme-X)"
        self.user_agent = user_agent
        self.backoff_base = backoff_base
        self._sleep = sleep or asyncio.sleep
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- lifecycle ---------------------------------------------------------
    async def __aenter__(self) -> HttpSourceClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            # Phase 7 (C-4): full SSRF validation (incl. DNS) before any
            # outbound request with a real transport. Injected clients
            # (tests) bypass this because _get_client is not used for them.
            validate_external_url(
                self.base_url,
                allow_private=self.settings.allow_private_networks,
                resolve=True,
            )
            timeout = httpx.Timeout(self.settings.request_timeout)

            async def _guard_redirect(response: httpx.Response) -> None:
                validate_external_url(
                    str(response.url),
                    allow_private=self.settings.allow_private_networks,
                    resolve=False,
                )

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=timeout,
                follow_redirects=True,
                verify=self.settings.verify_ssl,
                event_hooks={"response": [_guard_redirect]},
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "application/json, text/plain;q=0.9, */*;q=0.5",
                },
            )
        return self._client

    # -- cache -------------------------------------------------------------
    def _cache_key(
        self, path: str, params: Mapping[str, Any] | list[tuple[str, Any]] | None
    ) -> str:
        raw = f"GET {path} {json.dumps(params or {}, sort_keys=True, default=str)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> dict[str, Any] | None:
        if not self.use_cache:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            logger.warning("ignoring corrupt cache entry %s", path)
            return None

    def _write_cache(self, key: str, entry: dict[str, Any]) -> None:
        if not self.use_cache:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path(key).with_suffix(".tmp")
            tmp.write_text(json.dumps(entry), encoding="utf-8")
            tmp.replace(self._cache_path(key))
        except OSError as exc:
            logger.warning("could not write cache entry %s: %s", key, exc)

    # -- retry/backoff -----------------------------------------------------
    def _retry_delay(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(float(retry_after), 120.0)
                except ValueError:
                    pass
            if response.status_code == 429:
                return min(self.settings.rate_limit_backoff * (2**attempt), 120.0)
        base = self.backoff_base * (2**attempt)
        jitter = random.uniform(0, 0.25 * base) if base else 0.0  # noqa: S311 - jitter only
        return base + jitter

    # -- core request ------------------------------------------------------
    async def request(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | list[tuple[str, Any]] | None = None,
        headers: Mapping[str, str] | None = None,
        use_cache: bool | None = None,
        method: str = "GET",
        json_body: Any = None,
    ) -> httpx.Response:
        """Perform a request with retries and optional cache support (GET)."""
        use_cache = (self.use_cache if use_cache is None else use_cache) and method.upper() == "GET"
        key = self._cache_key(path, params)
        cached = self._read_cache(key) if use_cache else None

        request_headers: dict[str, str] = dict(headers or {})
        if cached:
            if cached.get("etag"):
                request_headers["If-None-Match"] = str(cached["etag"])
            if cached.get("last_modified"):
                request_headers["If-Modified-Since"] = str(cached["last_modified"])

        client = self._get_client()
        max_retries = max(0, self.settings.retry_count)
        last_error: BaseException | None = None

        for attempt in range(max_retries + 1):
            try:
                if method.upper() == "POST":
                    response = await client.post(
                        path,
                        params=params,
                        json=json_body,
                        headers=request_headers or None,
                    )
                else:
                    response = await client.get(
                        path, params=params, headers=request_headers or None
                    )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                delay = self._retry_delay(attempt, None)
                logger.warning(
                    "transport error on %s (attempt %s): %s; retrying in %.2fs",
                    path,
                    attempt + 1,
                    exc,
                    delay,
                )
                await self._sleep(delay)
                continue

            if response.status_code == 304 and cached is not None:
                logger.debug("cache hit (304) for %s", path)
                return httpx.Response(
                    200,
                    text=str(cached.get("body_text", "")),
                    content=cached.get("body_bytes_b64")
                    and _b64decode(str(cached["body_bytes_b64"])),
                    headers={"X-EnzymeX-Cache": "hit"},
                )

            if response.status_code in _RETRYABLE_STATUS and attempt < max_retries:
                delay = self._retry_delay(attempt, response)
                logger.warning(
                    "HTTP %s on %s (attempt %s); retrying in %.2fs",
                    response.status_code,
                    path,
                    attempt + 1,
                    delay,
                )
                await self._sleep(delay)
                continue

            if response.status_code >= 400:
                if response.status_code in _RETRYABLE_STATUS:
                    last_error = SourceUnavailableError(
                        f"{self.base_url}{path} returned HTTP {response.status_code} after retries"
                    )
                else:
                    raise SourceResponseError(
                        f"{self.base_url}{path} returned HTTP {response.status_code}: "
                        f"{response.text[:500]!r}"
                    )
            else:
                if use_cache and response.status_code == 200:
                    self._store_cache(key, response)
                return response

        raise SourceUnavailableError(
            f"request to {self.base_url}{path} failed after {max_retries} retries: {last_error}"
        )

    def _store_cache(self, key: str, response: httpx.Response) -> None:
        entry: dict[str, Any] = {
            "status": response.status_code,
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
            "fetched_at": datetime.now(UTC).isoformat(),
            "body_text": response.text,
        }
        # Only store a base64 copy for non-JSON payloads (FASTA/CSV/XML/...).
        content_type = response.headers.get("Content-Type", "")
        if "json" not in content_type:
            import base64

            entry["body_bytes_b64"] = base64.b64encode(response.content).decode("ascii")
        self._write_cache(key, entry)

    async def get_json(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | list[tuple[str, Any]] | None = None,
        use_cache: bool | None = None,
    ) -> Any:
        response = await self.request(path, params=params, use_cache=use_cache)
        try:
            return response.json()
        except ValueError as exc:
            raise SourceResponseError(
                f"invalid JSON response from {self.base_url}{path}: {exc}"
            ) from exc

    async def get_text(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | list[tuple[str, Any]] | None = None,
        use_cache: bool | None = None,
    ) -> str:
        response = await self.request(path, params=params, use_cache=use_cache)
        return response.text

    async def get_bytes(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | list[tuple[str, Any]] | None = None,
        use_cache: bool | None = None,
    ) -> bytes:
        response = await self.request(path, params=params, use_cache=use_cache)
        return response.content

    async def post_json(
        self,
        path: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | list[tuple[str, Any]] | None = None,
        use_cache: bool | None = None,
    ) -> Any:
        """POST a JSON body (e.g. RCSB Search API) with the same retry policy."""
        response = await self.request(
            path, params=params, use_cache=use_cache, method="POST", json_body=json_body
        )
        try:
            return response.json()
        except ValueError as exc:
            raise SourceResponseError(
                f"invalid JSON response from {self.base_url}{path}: {exc}"
            ) from exc


def _b64decode(value: str) -> bytes:
    import base64

    return base64.b64decode(value.encode("ascii"))


async def _no_sleep(_seconds: float) -> None:  # pragma: no cover - helper for tests
    return None


class BaseSourceAdapter(ABC):
    """Base class for scientific source adapters.

    Adapters normalize payloads into core schemas and expose async fetch
    methods. They never write to the database.
    """

    name: str = "unknown"
    base_url: str = ""
    api_version: str | None = None

    def __init__(self, client: HttpSourceClient) -> None:
        self.client = client

    async def close(self) -> None:
        await self.client.close()

    async def __aenter__(self) -> BaseSourceAdapter:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the source appears reachable."""
        raise NotImplementedError
