"""Runtime guards for the MCP layer: SSRF, rate, concurrency, breakers, caps.

These guards are applied by :class:`enzyme_x.mcp.executor.ToolExecutor` on every
call, so a server module cannot accidentally bypass them. They are deliberately
small, deterministic and injectable (clock/resolver) so the tests can prove the
policy without a network or a real sleep.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.core.security import redact_secrets, validate_external_url
from enzyme_x.harness.serialization import bounded_text, sanitize_payload
from enzyme_x.mcp.errors import (
    McpCircuitOpen,
    McpConcurrencyLimited,
    McpRateLimited,
    McpSsrfBlocked,
)

Resolver = Callable[[str], list[str]]
Clock = Callable[[], float]

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".in-addr.arpa")
_SAFE_ENV_KEYS = ("PATH", "PYTHONPATH", "PYTHONUNBUFFERED", "LANG", "LC_ALL", "TMPDIR", "HOME")
_EXTRA_BLOCKED_NETWORKS = (
    ipaddress.ip_network("100.64.0.0/10"),  # carrier-grade NAT
    ipaddress.ip_network("192.0.0.0/24"),  # IETF protocol assignments
    ipaddress.ip_network("198.18.0.0/15"),  # benchmarking
    ipaddress.ip_network("192.0.2.0/24"),  # TEST-NET-1 (never a real service)
    ipaddress.ip_network("198.51.100.0/24"),  # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),  # TEST-NET-3
)


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
        return True
    if ip.is_multicast or ip.is_unspecified or not ip.is_global:
        return True
    if str(ip) in {"169.254.169.254", "fd00:ec2::254"}:
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        return any(ip in network for network in _EXTRA_BLOCKED_NETWORKS)
    return False


def validate_network_target(
    url: str,
    *,
    allow_private: bool = False,
    resolver: Resolver | None = None,
) -> str:
    """Validate an outbound URL for a network-class MCP tool.

    Delegates to :func:`enzyme_x.core.security.validate_external_url` (one SSRF
    implementation for the whole project). A custom ``resolver`` may be injected
    for offline tests; it must return IP strings for a hostname.
    """
    if resolver is None:
        try:
            return validate_external_url(url, allow_private=allow_private)
        except DataValidationError as exc:
            raise McpSsrfBlocked(str(exc), details={"host": _host_of(url)}) from exc

    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise McpSsrfBlocked(f"disallowed URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise McpSsrfBlocked("URLs with embedded credentials are not allowed")
    host = parsed.hostname
    if not host:
        raise McpSsrfBlocked(f"URL has no hostname: {url!r}")
    if allow_private:
        return url
    try:
        literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_blocked_ip(literal):
            raise McpSsrfBlocked(
                f"URL host {host!r} is not a public address", details={"host": host}
            )
        return url
    if host.lower() in _BLOCKED_HOSTNAMES or host.lower().endswith(_BLOCKED_SUFFIXES):
        raise McpSsrfBlocked(f"URL host {host!r} is not allowed", details={"host": host})
    try:
        addresses = resolver(host)
    except OSError as exc:
        raise McpSsrfBlocked(f"could not resolve URL host {host!r}: {exc}") from exc
    if not addresses:
        raise McpSsrfBlocked(
            f"URL host {host!r} did not resolve to any address", details={"host": host}
        )
    for address in addresses:
        try:
            resolved = ipaddress.ip_address(address)
        except ValueError:
            raise McpSsrfBlocked(f"resolver returned a non-address {address!r}") from None
        if _is_blocked_ip(resolved):
            raise McpSsrfBlocked(
                f"URL host {host!r} resolves to non-public address {resolved}",
                details={"host": host, "resolved": str(resolved)},
            )
    return url


def system_resolver(host: str) -> list[str]:
    """Default resolver: the process resolver, mapped to plain IP strings."""
    infos = socket.getaddrinfo(host, None)
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            addresses.append(sockaddr[0])
    return addresses


def _host_of(url: str) -> str:
    try:
        return urlparse(url).hostname or ""
    except ValueError:
        return ""


@dataclass
class RateLimiter:
    """Fixed-window limiter, keyed per tool + caller."""

    limit: int
    window_seconds: float = 60.0
    clock: Clock = time.monotonic
    _windows: dict[str, tuple[float, int]] = field(default_factory=dict)

    def check(self, key: str) -> None:
        if self.limit <= 0:
            return
        now = self.clock()
        start, count = self._windows.get(key, (now, 0))
        if now - start >= self.window_seconds:
            start, count = now, 0
        count += 1
        self._windows[key] = (start, count)
        if count > self.limit:
            raise McpRateLimited(
                f"rate limit exceeded for {key}: {self.limit} per {self.window_seconds:g}s",
                details={"key": key, "limit": self.limit},
            )

    def reset(self) -> None:
        self._windows.clear()


@dataclass
class ConcurrencyLimiter:
    """Non-blocking concurrency cap: over the limit is a refusal, not a queue."""

    limit: int
    _active: dict[str, int] = field(default_factory=dict)

    @contextmanager
    def slot(self, key: str) -> Iterator[None]:
        if self.limit <= 0:
            yield
            return
        active = self._active.get(key, 0)
        if active >= self.limit:
            raise McpConcurrencyLimited(
                f"concurrency limit reached for {key}: {self.limit} in flight",
                details={"key": key, "limit": self.limit},
            )
        self._active[key] = active + 1
        try:
            yield
        finally:
            remaining = self._active.get(key, 1) - 1
            if remaining <= 0:
                self._active.pop(key, None)
            else:
                self._active[key] = remaining


@dataclass
class CircuitBreaker:
    """Per-tool breaker: repeated failures fail fast until the cooldown passes."""

    failure_threshold: int = 5
    cooldown_seconds: float = 30.0
    clock: Clock = time.monotonic
    _state: dict[str, tuple[int, float]] = field(default_factory=dict)

    def check(self, key: str) -> None:
        if self.failure_threshold <= 0:
            return
        failures, opened_at = self._state.get(key, (0, 0.0))
        if failures < self.failure_threshold:
            return
        if opened_at and self.clock() - opened_at < self.cooldown_seconds:
            raise McpCircuitOpen(
                f"circuit open for {key} after {failures} consecutive failures",
                details={"key": key, "failures": failures},
            )
        self._state.pop(key, None)

    def record_success(self, key: str) -> None:
        self._state.pop(key, None)

    def record_failure(self, key: str) -> None:
        if self.failure_threshold <= 0:
            return
        failures, _ = self._state.get(key, (0, 0.0))
        failures += 1
        self._state[key] = (failures, self.clock() if failures >= self.failure_threshold else 0.0)

    def state(self, key: str) -> dict[str, Any]:
        failures, opened_at = self._state.get(key, (0, 0.0))
        return {"key": key, "failures": failures, "open": failures >= self.failure_threshold > 0}


def cap_text(text: str, max_chars: int) -> str:
    """Bound a string, marking the cut explicitly."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"… <truncated {len(text) - max_chars} chars>"


def safe_arguments(arguments: Mapping[str, Any] | None, *, limit: int = 400) -> Any:
    """Redacted, bounded argument summary safe for logs, audit and provenance."""
    sanitized = sanitize_payload(dict(arguments or {}))
    return bounded_text(sanitized, limit)


def redact_text(text: str) -> str:
    """Redact secrets from free text (delegates to the project redactor)."""
    return redact_secrets(text)


def scoped_environment(
    allowed_names: Iterable[str],
    *,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Environment for a stdio remote server: no ambient secrets by default.

    Only the process essentials plus the explicitly configured variable *names*
    are passed. An operator who wants a secret forwarded must name it in the
    server's ``secret_scope``.
    """
    import os

    source = os.environ if base is None else base
    env = {key: source[key] for key in _SAFE_ENV_KEYS if key in source}
    for name in allowed_names:
        if name in source:
            env[name] = source[name]
    return env


__all__ = [
    "CircuitBreaker",
    "ConcurrencyLimiter",
    "RateLimiter",
    "cap_text",
    "redact_text",
    "safe_arguments",
    "scoped_environment",
    "system_resolver",
    "validate_network_target",
]
