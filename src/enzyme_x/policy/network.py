"""Egress policy: domain allowlists, SSRF validation and redirect revalidation.

The blocked-address vocabulary matches :mod:`enzyme_x.core.security` (which stays the guard
for raw URLs elsewhere in the project); this module adds what an *agent* needs on top:

* a deployment domain allowlist, matched on the registrable suffix, so a redirect to an
  unlisted host is refused even when the first hop was listed;
* redirect chains are revalidated hop by hop, and every hop must stay on a listed host;
* only http/https, no embedded credentials, no data: or file: URLs;
* an explicit denial when a caller asks to reach the loopback, a private range or a cloud
  metadata endpoint, whatever the allowlist says.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from enzyme_x.policy.semantics import NetworkBlocked, ReasonCode

Resolver = Callable[[str], Sequence[tuple[Any, ...]]]
"""A ``getaddrinfo``-shaped resolver, injectable so tests never touch DNS."""

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_BLOCKED_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".in-addr.arpa")


@dataclass(frozen=True)
class EgressPolicy:
    """What the deployment allows a tool to reach."""

    allowed_domains: tuple[str, ...] = ()
    allow_private: bool = False
    max_redirects: int = 3
    require_allowlist: bool = True
    resolve: bool = True
    """Resolve hostnames before fetching. Pinned upstream hosts skip it: they are constants."""

    resolver: Resolver | None = field(default=None, compare=False)

    # -- domain matching --------------------------------------------------
    def domain_allowed(self, host: str) -> bool:
        candidate = (host or "").strip().lower().rstrip(".")
        if not candidate:
            return False
        if not self.allowed_domains:
            return not self.require_allowlist
        for domain in self.allowed_domains:
            entry = domain.strip().lower().lstrip(".").rstrip(".")
            if not entry:
                continue
            if candidate == entry or candidate.endswith("." + entry):
                return True
        return False

    def describe(self) -> dict[str, object]:
        return {
            "allowed_domains": list(self.allowed_domains),
            "allow_private": self.allow_private,
            "max_redirects": self.max_redirects,
            "require_allowlist": self.require_allowlist,
            "resolve": self.resolve,
        }

    # -- validation -------------------------------------------------------
    def check(self, url: str) -> str:
        """Validate one hop: scheme, credentials, allowlist, SSRF rules.

        Returns the URL unchanged when it is acceptable; raises :class:`NetworkBlocked`.
        """

        parsed = urlparse(url or "")
        scheme = (parsed.scheme or "").lower()
        if scheme not in _ALLOWED_SCHEMES:
            raise NetworkBlocked(
                f"scheme {scheme or '(none)'!r} is not allowed; only http and https",
                reason=ReasonCode.DESTINATION_NOT_ALLOWED,
                action="network.fetch",
            )
        if parsed.username or parsed.password:
            raise NetworkBlocked(
                "URLs with embedded credentials are not allowed",
                reason=ReasonCode.SECRET_IN_PAYLOAD,
                action="network.fetch",
            )
        host = parsed.hostname or ""
        if not host:
            raise NetworkBlocked(
                "URL has no host", reason=ReasonCode.DESTINATION_NOT_ALLOWED, action="network.fetch"
            )
        lowered = host.lower()
        if lowered in _BLOCKED_HOSTS or lowered.endswith(_BLOCKED_SUFFIXES):
            raise NetworkBlocked(
                f"host {host!r} is a local name and is never fetched",
                reason=ReasonCode.SSRF_BLOCKED,
                action="network.fetch",
            )
        if not self.allow_private:
            # A literal address is judged before the allowlist, so an operator who lists a
            # metadata host by mistake still cannot reach it, and the reason says SSRF.
            self._reject_literal(host)
        if self.require_allowlist and not self.domain_allowed(host):
            raise NetworkBlocked(
                f"host {host!r} is not on the deployment allowlist",
                reason=ReasonCode.DESTINATION_NOT_ALLOWED,
                action="network.fetch",
            )
        if not self.allow_private:
            self._reject_resolved(host, url)
        return url

    def _reject_literal(self, host: str) -> None:
        try:
            literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(
                host
            )
        except ValueError:
            literal = None
        if literal is not None:
            if _blocked_ip(literal):
                raise NetworkBlocked(
                    f"address {host!r} is not a public destination",
                    reason=ReasonCode.SSRF_BLOCKED,
                    action="network.fetch",
                )
            return

    def _reject_resolved(self, host: str, url: str) -> None:
        """Resolve the name and refuse it when any address is not public.

        An unresolvable name is not refused here: the fetch will fail on its own, and a
        resolver hiccup must not look like a security decision.
        """

        if not self.resolve:
            return
        try:
            infos = list(self.resolver(host)) if self.resolver else socket.getaddrinfo(host, None)
        except (socket.gaierror, OSError):
            return
        for info in infos:
            address = str(info[4][0]).split("%", 1)[0]
            try:
                ip = ipaddress.ip_address(address)
            except ValueError:  # pragma: no cover - defensive
                continue
            if _blocked_ip(ip):
                raise NetworkBlocked(
                    f"host {host!r} resolves to non-public address {address}",
                    reason=ReasonCode.SSRF_BLOCKED,
                    action="network.fetch",
                    details={"host": host, "address": address},
                )
        _ = url

    def check_redirects(self, chain: Sequence[str]) -> tuple[str, ...]:
        """Validate a redirect chain hop by hop; the first bad hop fails the whole fetch."""

        hops = list(chain)
        if len(hops) > self.max_redirects + 1:
            raise NetworkBlocked(
                f"redirect chain of {len(hops)} hops exceeds the limit of {self.max_redirects}",
                reason=ReasonCode.REDIRECT_BLOCKED,
                action="network.fetch",
            )
        for index, hop in enumerate(hops):
            try:
                self.check(hop)
            except NetworkBlocked as exc:
                raise NetworkBlocked(
                    f"redirect hop {index} refused: {exc.message}",
                    reason=ReasonCode.REDIRECT_BLOCKED,
                    action="network.fetch",
                    details={"hop": index, "url": hop, "reason": exc.reason.value},
                ) from exc
        return tuple(hops)


def _blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        or not ip.is_global
        or str(ip) in {"169.254.169.254", "fd00:ec2::254"}
    )


def allowed_host(url: str, domains: Iterable[str]) -> bool:
    return EgressPolicy(allowed_domains=tuple(domains)).domain_allowed(urlparse(url).hostname or "")


__all__ = ["EgressPolicy", "allowed_host"]
