"""Shared security helpers (Phase 7): SSRF URL guard, path confinement,
artifact checksum verification and secret redaction.

These helpers are deliberately dependency-free (stdlib only) so every
subsystem — HTTP ingestion, model loading, file imports — can reuse them.
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urlparse

from enzyme_x.core.exceptions import DataValidationError, EnzymeXError

_ALLOWED_SCHEMES = {"http", "https"}
_METADATA_IPS = {"169.254.169.254", "fd00:ec2::254"}


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes (streaming)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confined_path(base: Path, relative: str | Path) -> Path:
    """Resolve ``relative`` under ``base``; reject traversal outside it.

    Returns the absolute resolved path. Raises DataValidationError when the
    result escapes the base directory (absolute paths, ``..`` segments,
    symlinks pointing outside).
    """
    base_resolved = Path(base).resolve()
    candidate = (base_resolved / relative).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise DataValidationError(f"path escapes its storage root: {relative!r}")
    return candidate


def verify_sha256(path: Path, expected: str | None, *, label: str = "artifact") -> None:
    """Verify a file's SHA-256 against a recorded checksum.

    A missing expected checksum is a hard failure for security-relevant
    artifacts (e.g. pickled models): unverifiable artifacts are not loaded.
    """
    if not expected:
        raise EnzymeXError(f"{label} has no recorded checksum; refusing unverified load: {path}")
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise EnzymeXError(
            f"{label} checksum mismatch for {path}: expected {expected}, got {actual}"
        )


def _ip_is_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    text = str(ip)
    if text in _METADATA_IPS:
        return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def validate_external_url(
    url: str,
    *,
    allow_private: bool = False,
    resolve: bool = True,
) -> str:
    """Validate a URL destined for outbound retrieval (SSRF guard).

    Rules: http/https only; no embedded credentials; hostname required;
    IP literals and resolved addresses must be public unless
    ``allow_private`` is set (loopback/private/link-local/metadata addresses
    are blocked by default). DNS results are re-checked so a name resolving
    to a private address is rejected too (TOCTOU remains possible at the
    socket layer; this is the application-level guard).

    Returns the URL unchanged on success; raises DataValidationError
    otherwise. Set ``resolve=False`` for purely structural checks (tests,
    offline construction).
    """
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise DataValidationError(f"disallowed URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise DataValidationError("URLs with embedded credentials are not allowed")
    host = parsed.hostname
    if not host:
        raise DataValidationError(f"URL has no hostname: {url!r}")
    if allow_private:
        return url

    # IP literal fast path (works fully offline).
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _ip_is_blocked(literal):
            raise DataValidationError(f"URL host {host!r} is not a public address")
        return url
    if host.lower() in {"localhost"}:
        raise DataValidationError("URL host 'localhost' is not allowed for external retrieval")

    if resolve:
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError as exc:
            raise DataValidationError(f"could not resolve URL host {host!r}: {exc}") from exc
        for info in infos:
            sockaddr = info[4]
            try:
                resolved_ip = ipaddress.ip_address(sockaddr[0])
            except (ValueError, IndexError):
                continue
            if _ip_is_blocked(resolved_ip):
                raise DataValidationError(
                    f"URL host {host!r} resolves to non-public address {resolved_ip}"
                )
    return url


_SECRET_PATTERN = re.compile(
    r"(?i)(api[_-]?key|authorization|bearer|token|secret|password|passwd)\s*[:=]\s*\S+"
)


def redact_secrets(text: str) -> str:
    """Redact ``key=value`` / ``Bearer ...`` style secrets from log text."""
    if not text:
        return text
    redacted = re.sub(r"(?i)\bbearer\s+\S+", "Bearer ***", text)
    redacted = re.sub(r"(?i)(authorization\s*[:=]\s*)\S+(?:\s+\S+)?", r"\g<1>***", redacted)
    redacted = _SECRET_PATTERN.sub(
        lambda m: m.group(0).split("=")[0].split(":")[0] + "=***", redacted
    )
    return redacted
