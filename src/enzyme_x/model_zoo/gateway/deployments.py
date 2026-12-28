"""Deployment profiles: self-hosted NIM containers vs hosted endpoints.

A *profile* is the only place a URL, an auth mode and a credential **name**
come together. Credentials are never read here except through a resolver at
call time, are never stored on the deployment object, never logged, and never
serialised into provenance — only the env-var *name* and a short key
fingerprint are ever exposed, and the fingerprint is only for debugging.

Self-hosted and hosted deployments differ in more than the hostname:

===========  =========================================  ==================================
             self-hosted                                hosted
===========  =========================================  ==================================
base URL     operator's container, e.g. ``:8000``      ``https://health.api.nvidia.com``
path         ``/biology/<model>/...`` (no ``/v1``)      ``/v1/biology/<model>/...``
auth         none for the documented inference calls    ``Authorization: Bearer <key>``
long calls   synchronous; operator controls the box     ``202`` + ``nvcf-reqid`` polling
cost         own GPU                                    per-call, trial-service terms
===========  =========================================  ==================================

The two are therefore separate classes over a shared :class:`NimDeployment`
interface, built from settings and *never* guessed from a model name.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

from enzyme_x.config import Settings
from enzyme_x.model_zoo.gateway.capabilities import DeploymentIdentity
from enzyme_x.model_zoo.gateway.errors import NimNotConfigured
from enzyme_x.model_zoo.gateway.nim_catalog import NIM_CATALOG, NimSpec

SecretResolver = Callable[[str], str | None]
"""Resolve a secret by *name* at call time (env var, file, or secret manager)."""


class DeploymentState(StrEnum):
    NOT_CONFIGURED = "not_configured"
    UNREACHABLE = "unreachable"
    NOT_READY = "not_ready"
    READY = "ready"


def env_secret_resolver(name: str) -> str | None:
    """Default resolver: read the named environment variable *now*, not at import."""
    value = os.environ.get(name)
    return value or None


def key_fingerprint(secret: str) -> str:
    """Stable 8-hex fingerprint so operators can match keys without seeing them."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:8]


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return headers safe for logs/errors: credentials are replaced by a marker."""
    redacted: dict[str, str] = {}
    for key, value in headers.items():
        lowered = key.lower()
        if lowered in {"authorization", "x-api-key", "proxy-authorization", "cookie"}:
            scheme = "Bearer" if value.lower().startswith("bearer") else "***"
            redacted[key] = f"{scheme} ***" if scheme == "Bearer" else "***"
        else:
            redacted[key] = value
    return redacted


@dataclass(frozen=True)
class NimHealth:
    """Outcome of a readiness probe; never carries a credential."""

    state: DeploymentState
    http_status: int | None = None
    latency_ms: int | None = None
    detail: str = ""
    checked_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def ready(self) -> bool:
        return self.state is DeploymentState.READY

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "http_status": self.http_status,
            "latency_ms": self.latency_ms,
            "detail": self.detail,
            "checked_at": self.checked_at,
            "ready": self.ready,
        }


@dataclass(frozen=True)
class NimDeployment:
    """A resolved profile for one NIM. ``base_url`` may be unpublished."""

    spec: NimSpec
    profile: str
    base_url: str | None
    api_key_env: str | None
    timeout_seconds: float
    reason: str | None = None

    # -- configuration -----------------------------------------------------

    @property
    def hosted(self) -> bool:
        return self.profile == "hosted"

    @property
    def configured(self) -> bool:
        return bool(self.base_url) and self.reason is None

    @property
    def endpoint_path(self) -> str:
        return self.spec.hosted_endpoint_path if self.hosted else self.spec.endpoint_path

    @property
    def auth_mode(self) -> str:
        return self.spec.auth_hosted if self.hosted else self.spec.auth_local

    def describe(self) -> dict[str, Any]:
        """Secret-free description for CLI output, docs and health reports."""
        return {
            "nim_key": self.spec.key,
            "nim_version": self.spec.nim_version,
            "capability": self.spec.capability.value,
            "profile": self.profile,
            "base_url": self.base_url,
            "endpoint_path": self.endpoint_path,
            "auth_mode": self.auth_mode,
            "api_key_env": self.api_key_env,
            "timeout_seconds": self.timeout_seconds,
            "configured": self.configured,
            "reason": self.reason,
            "verification": self.spec.verification,
            "hosted": self.hosted,
        }

    # -- URLs --------------------------------------------------------------

    def _require_base(self) -> str:
        if not self.base_url:
            raise NimNotConfigured(
                f"{self.spec.key} has no {self.profile} endpoint configured"
                + (f" ({self.reason})" if self.reason else ""),
                details={"nim_key": self.spec.key, "profile": self.profile},
            )
        return self.base_url.rstrip("/")

    def endpoint_url(self) -> str:
        return f"{self._require_base()}{self.endpoint_path}"

    def health_url(self) -> str:
        return f"{self._require_base()}{self.spec.health_path}"

    # -- auth --------------------------------------------------------------

    def headers(
        self,
        *,
        resolver: SecretResolver | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Build request headers, reading the credential at call time."""
        headers: dict[str, str] = {
            "Content-Type": self.spec.content_type,
            "Accept": "application/json",
        }
        if self.hosted or self.auth_mode == "bearer":
            resolve = resolver or env_secret_resolver
            if not self.api_key_env:
                raise NimNotConfigured(
                    f"{self.spec.key}: hosted profile but no api_key_env is configured",
                    details={"nim_key": self.spec.key},
                )
            secret = resolve(self.api_key_env)
            if not secret:
                raise NimNotConfigured(
                    f"{self.spec.key}: secret {self.api_key_env} is not set; the gateway "
                    "reads it at call time and never stores it",
                    details={"nim_key": self.spec.key, "api_key_env": self.api_key_env},
                )
            headers["Authorization"] = f"Bearer {secret}"
        if extra:
            headers.update(extra)
        return headers

    def identity(
        self, *, response_checksum: str | None = None, endpoint_url: str | None = None
    ) -> DeploymentIdentity:
        return DeploymentIdentity(
            profile=self.profile,
            nim_key=self.spec.key,
            nim_version=self.spec.nim_version,
            requested_url=endpoint_url or (self.base_url or ""),
            hosted=self.hosted,
            auth_mode=self.auth_mode,
            endpoint_path=self.endpoint_path,
            response_checksum=response_checksum,
        )

    # -- readiness ---------------------------------------------------------

    def probe(
        self,
        transport: Callable[..., tuple[int, Any]],
        *,
        timeout_seconds: float | None = None,
    ) -> NimHealth:
        """GET the NIM readiness path and interpret it.

        ``/v1/health/ready`` answers ``{"status": "ready"}`` with 200 once the
        models are loaded and 503 while they are still loading; both are handled,
        and a transport failure is reported as ``unreachable`` rather than raised.
        """
        if not self.configured:
            return NimHealth(
                state=DeploymentState.NOT_CONFIGURED, detail=self.reason or "no endpoint"
            )
        started = datetime.now(UTC)
        try:
            status, payload = transport(
                "GET",
                self.health_url(),
                self.headers_for_probe(),
                None,
                timeout_seconds or 5.0,
            )
        except Exception as exc:  # noqa: BLE001 - probe never raises to callers
            return NimHealth(
                state=DeploymentState.UNREACHABLE,
                detail=f"{type(exc).__name__}: {exc}"[:300],
            )
        latency_ms = int((datetime.now(UTC) - started).total_seconds() * 1000)
        if status == 200:
            reported = payload.get("status") if isinstance(payload, dict) else None
            expected = self.spec.health_expected.get("status")
            if reported is None or str(reported).lower() == str(expected).lower():
                return NimHealth(
                    state=DeploymentState.READY,
                    http_status=status,
                    latency_ms=latency_ms,
                    detail="ready",
                )
            return NimHealth(
                state=DeploymentState.NOT_READY,
                http_status=status,
                latency_ms=latency_ms,
                detail=f"readiness payload reports {reported!r}",
            )
        if status in {429, 503}:
            return NimHealth(
                state=DeploymentState.NOT_READY,
                http_status=status,
                latency_ms=latency_ms,
                detail="NIM is up but not ready (models still loading or queue saturated)",
            )
        return NimHealth(
            state=DeploymentState.UNREACHABLE,
            http_status=status,
            latency_ms=latency_ms,
            detail="readiness probe failed",
        )

    def headers_for_probe(self) -> dict[str, str]:
        """Probe headers: hosted services need auth, local containers do not."""
        if self.hosted or self.auth_mode == "bearer":
            try:
                return self.headers()
            except NimNotConfigured:
                return {"Accept": "application/json"}
        return {"Accept": "application/json"}


def _self_hosted(
    spec: NimSpec, base_url: str, settings: Settings, reason: str | None = None
) -> NimDeployment:
    return NimDeployment(
        spec=spec,
        profile="self-hosted",
        base_url=base_url,
        api_key_env=None,
        timeout_seconds=settings.nim_request_timeout_seconds,
        reason=reason,
    )


def _hosted(
    spec: NimSpec, base_url: str, settings: Settings, reason: str | None = None
) -> NimDeployment:
    return NimDeployment(
        spec=spec,
        profile="hosted",
        base_url=base_url,
        api_key_env=settings.nim_api_key_env,
        timeout_seconds=settings.nim_request_timeout_seconds,
        reason=reason,
    )


def _override_env_name(nim_key: str) -> str:
    suffix = nim_key.removeprefix("nim-").removeprefix("bionemo-")
    return f"ENZYME_X_NIM_{suffix.upper().replace('-', '_')}_ENDPOINT"


def spec_available(spec: NimSpec, settings: Settings) -> tuple[bool, str | None]:
    """Whether this spec may be used at all under the current policy."""
    if not spec.integrated:
        return False, spec.blocked_reason or "evaluated-not-integrated"
    if spec.scope is not None and not settings.pet_design_scope_enabled:
        return (
            False,
            f"gated to the {spec.scope!r} research scope; set "
            "ENZYME_X_PET_DESIGN_SCOPE_ENABLED=true to enable it",
        )
    if spec.verification != "verified_docs" and not settings.nim_allow_unverified_endpoints:
        return (
            False,
            "current NIM documentation could not be verified for this endpoint; set "
            "ENZYME_X_NIM_ALLOW_UNVERIFIED_ENDPOINTS=true to accept it knowingly",
        )
    return True, None


def build_deployment(
    spec: NimSpec,
    settings: Settings,
    *,
    profile: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> NimDeployment:
    """Resolve one deployment, or an unconfigured one that explains why."""
    env = os.environ if environ is None else environ
    chosen = (profile or settings.nim_profile or "self-hosted").lower()
    if chosen not in {"self-hosted", "hosted"}:
        return NimDeployment(
            spec=spec,
            profile=chosen,
            base_url=None,
            api_key_env=None,
            timeout_seconds=settings.nim_request_timeout_seconds,
            reason=f"unknown NIM profile {chosen!r}; use 'self-hosted' or 'hosted'",
        )

    available, blocked = spec_available(spec, settings)
    if not available:
        return NimDeployment(
            spec=spec,
            profile=chosen,
            base_url=None,
            api_key_env=None,
            timeout_seconds=settings.nim_request_timeout_seconds,
            reason=blocked,
        )

    override = env.get(_override_env_name(spec.key))
    if chosen == "hosted":
        if not spec.hosted_available:
            return NimDeployment(
                spec=spec,
                profile="hosted",
                base_url=None,
                api_key_env=settings.nim_api_key_env,
                timeout_seconds=settings.nim_request_timeout_seconds,
                reason=(
                    "no hosted deployment is documented for this NIM; run it "
                    "self-hosted (profile 'self-hosted')"
                ),
            )
        if override:
            return _hosted(spec, override, settings)
        if not settings.nim_hosted_endpoint:
            return NimDeployment(
                spec=spec,
                profile="hosted",
                base_url=None,
                api_key_env=settings.nim_api_key_env,
                timeout_seconds=settings.nim_request_timeout_seconds,
                reason="ENZYME_X_NIM_HOSTED_ENDPOINT is unset",
            )
        return _hosted(spec, settings.nim_hosted_endpoint, settings)

    base = (
        override
        or env.get("ENZYME_X_NIM_SELF_HOSTED_ENDPOINT")
        or settings.nim_self_hosted_endpoint
    )
    if not base:
        return NimDeployment(
            spec=spec,
            profile="self-hosted",
            base_url=None,
            api_key_env=None,
            timeout_seconds=settings.nim_request_timeout_seconds,
            reason=(
                f"ENZYME_X_NIM_SELF_HOSTED_ENDPOINT (or {_override_env_name(spec.key)}) is unset"
            ),
        )
    return _self_hosted(spec, base, settings)


@dataclass(frozen=True)
class DeploymentRegistry:
    """All deployments known to this process, keyed by NIM key."""

    deployments: Mapping[str, NimDeployment]
    settings: Settings

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        profile: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> DeploymentRegistry:
        resolved = settings or Settings()
        return cls(
            deployments={
                key: build_deployment(spec, resolved, profile=profile, environ=environ)
                for key, spec in NIM_CATALOG.items()
            },
            settings=resolved,
        )

    def get(self, nim_key: str) -> NimDeployment:
        try:
            return self.deployments[nim_key]
        except KeyError as exc:  # pragma: no cover - catalog is closed
            raise NimNotConfigured(f"unknown NIM {nim_key!r}") from exc

    def configured(self) -> list[NimDeployment]:
        return sorted(
            [dep for dep in self.deployments.values() if dep.configured],
            key=lambda dep: dep.spec.key,
        )

    def report(self) -> dict[str, Any]:
        return {
            "profile": self.settings.nim_profile,
            "configured": [dep.spec.key for dep in self.configured()],
            "deployments": [
                dep.describe()
                for dep in sorted(self.deployments.values(), key=lambda d: d.spec.key)
            ],
        }


def validate_endpoint_url(url: str) -> str:
    """Reject schemes that would leak a credential in cleartext."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("NIM endpoint URL must be http(s)")
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("plain http is only allowed for a local NIM container")
    if parsed.query or parsed.fragment:
        raise ValueError("NIM endpoint URL must not carry a query string or fragment")
    return url.rstrip("/")


__all__ = [
    "DeploymentRegistry",
    "DeploymentState",
    "NimDeployment",
    "NimHealth",
    "SecretResolver",
    "build_deployment",
    "env_secret_resolver",
    "key_fingerprint",
    "redact_headers",
    "spec_available",
    "validate_endpoint_url",
]
