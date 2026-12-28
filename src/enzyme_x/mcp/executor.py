"""One execution path for every MCP exposure.

The MCP tool handler, the MCP resource handler and the native Python wrapper all
call :meth:`ToolExecutor.execute_tool`. That is the architectural guarantee of
this milestone: validation, authorisation, the policy engine, rate/concurrency/
circuit guards, the timeout, normalisation and the audit record happen in one
place, so an exposure cannot quietly differ from its native twin.

The executor resolves each exposure's ``service`` dotted path at call time —
there is no handler copy to drift from the canonical implementation.
"""

from __future__ import annotations

import importlib
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from enzyme_x.config import Settings, get_settings
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.harness.serialization import sanitize_payload, sha256_hex, to_jsonable
from enzyme_x.mcp.audit import AuditRecord, AuditSink, JsonlAuditLog, NullAuditSink
from enzyme_x.mcp.context import McpCallContext, McpServiceError
from enzyme_x.mcp.errors import (
    McpCircuitOpen,
    McpConcurrencyLimited,
    McpError,
    McpPermissionDenied,
    McpRateLimited,
    McpTimeout,
    McpToolNotFound,
    McpValidationError,
)
from enzyme_x.mcp.policy import AccessContext, PermissionDecision, authorize
from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.results import (
    DEFAULT_MAX_ITEMS,
    DEFAULT_MAX_OUTPUT_BYTES,
    NormalizedToolResult,
    ProvenanceRecord,
    ResultStatus,
    TruncationInfo,
    normalize_service_output,
)
from enzyme_x.mcp.schemas import McpResourceSpec, McpToolSpec
from enzyme_x.mcp.security import (
    CircuitBreaker,
    ConcurrencyLimiter,
    RateLimiter,
    safe_arguments,
)

_SERVICE_CACHE: dict[str, Callable[..., Any]] = {}


def resolve_service(path: str) -> Callable[..., Any]:
    """Resolve ``module.attr`` to the canonical implementation (cached)."""
    cached = _SERVICE_CACHE.get(path)
    if cached is not None:
        return cached
    module_path, _, attribute = path.rpartition(".")
    if not module_path:
        raise McpServiceError(f"service path {path!r} is not 'module.attribute'")
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:  # pragma: no cover - misconfiguration
        raise McpServiceError(f"service module {module_path!r} cannot be imported") from exc
    try:
        target = getattr(module, attribute)
    except AttributeError as exc:
        raise McpServiceError(f"service {path!r} does not exist") from exc
    if not callable(target):
        raise McpServiceError(f"service {path!r} is not callable")
    _SERVICE_CACHE[path] = target
    return target


@dataclass
class ToolExecutor:
    """Validate → authorise → guard → run → normalise → audit."""

    registry: McpRegistry
    settings: Settings = field(default_factory=get_settings)
    policy: HarnessPolicy = field(default_factory=HarnessPolicy)
    session_factory: sessionmaker[Session] | None = None
    audit: AuditSink = field(default_factory=NullAuditSink)
    rate_limiter: RateLimiter | None = None
    concurrency: ConcurrencyLimiter | None = None
    breaker: CircuitBreaker | None = None
    max_output_bytes: int | None = None
    max_items: int | None = None
    timeout_cap_seconds: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    _pool: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=4))

    def __post_init__(self) -> None:
        settings = self.settings
        if self.rate_limiter is None:
            self.rate_limiter = RateLimiter(
                limit=int(getattr(settings, "mcp_rate_limit_per_minute", 120)),
                window_seconds=60.0,
            )
        if self.concurrency is None:
            self.concurrency = ConcurrencyLimiter(
                limit=int(getattr(settings, "mcp_max_concurrency", 4))
            )
        if self.breaker is None:
            self.breaker = CircuitBreaker(
                failure_threshold=int(getattr(settings, "mcp_circuit_failure_threshold", 5)),
                cooldown_seconds=float(getattr(settings, "mcp_circuit_cooldown_seconds", 30.0)),
            )
        if self.max_output_bytes is None:
            self.max_output_bytes = int(
                getattr(settings, "mcp_max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES)
            )
        if self.max_items is None:
            self.max_items = int(getattr(settings, "mcp_max_items", DEFAULT_MAX_ITEMS))
        if self.timeout_cap_seconds is None:
            self.timeout_cap_seconds = float(getattr(settings, "mcp_tool_timeout_seconds", 30.0))
        if self.extras.get("fetcher") is not None:
            self.extras.setdefault("fetcher", self.extras["fetcher"])

    # -- public API ----------------------------------------------------------
    def execute_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None,
        access: AccessContext,
    ) -> NormalizedToolResult:
        """Run one tool call; every failure mode becomes a normalised result."""
        execution_id = str(uuid.uuid4())
        started_at = datetime.now(UTC).isoformat()
        started = time.perf_counter()
        try:
            spec = self.registry.get_tool(name)
        except McpToolNotFound as exc:
            return self._finish_error(
                tool=name,
                status=ResultStatus.INVALID,
                error=str(exc),
                error_class=type(exc).__name__,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                server="",
                spec=None,
            )

        try:
            parsed = spec.input_model.model_validate(dict(arguments or {}))
        except ValidationError as exc:
            message = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
                for error in exc.errors()[:5]
            )
            return self._finish_error(
                tool=spec.name,
                status=ResultStatus.INVALID,
                error=f"invalid arguments: {message}",
                error_class="ValidationError",
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                server=spec.server,
                spec=spec,
            )

        decision = authorize(spec, access, policy=self.policy)
        if not decision.allowed:
            status = (
                ResultStatus.APPROVAL_REQUIRED
                if decision.decision.value == "require_approval"
                else ResultStatus.DENIED
            )
            return self._finish_denied(
                spec=spec,
                decision=decision,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                status=status,
            )

        assert self.rate_limiter and self.concurrency and self.breaker  # set in __post_init__
        try:
            self.rate_limiter.check(f"{spec.name}:{access.actor}")
            self.breaker.check(spec.name)
        except (McpRateLimited, McpCircuitOpen) as exc:
            status = (
                ResultStatus.RATE_LIMITED
                if isinstance(exc, McpRateLimited)
                else ResultStatus.CIRCUIT_OPEN
            )
            return self._finish_error(
                tool=spec.name,
                status=status,
                error=str(exc),
                error_class=type(exc).__name__,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                server=spec.server,
                spec=spec,
                decision=decision,
            )

        timeout = self._timeout_for(spec)
        try:
            with self.concurrency.slot(spec.name):
                payload = self._run_with_timeout(spec, parsed, access, execution_id, timeout)
        except McpConcurrencyLimited as exc:
            return self._finish_error(
                tool=spec.name,
                status=ResultStatus.CONCURRENCY_LIMITED,
                error=str(exc),
                error_class=type(exc).__name__,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                server=spec.server,
                spec=spec,
                decision=decision,
            )
        except McpTimeout as exc:
            self.breaker.record_failure(spec.name)
            return self._finish_error(
                tool=spec.name,
                status=ResultStatus.TIMEOUT,
                error=str(exc),
                error_class=type(exc).__name__,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                server=spec.server,
                spec=spec,
                decision=decision,
            )
        except McpError as exc:
            self.breaker.record_failure(spec.name)
            return self._finish_error(
                tool=spec.name,
                status=ResultStatus.ERROR,
                error=str(exc),
                error_class=type(exc).__name__,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                server=spec.server,
                spec=spec,
                decision=decision,
            )
        except Exception as exc:  # noqa: BLE001 - a service failure is a result, not a crash
            self.breaker.record_failure(spec.name)
            return self._finish_error(
                tool=spec.name,
                status=ResultStatus.ERROR,
                error=str(exc) or type(exc).__name__,
                error_class=type(exc).__name__,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                server=spec.server,
                spec=spec,
                decision=decision,
            )

        self.breaker.record_success(spec.name)
        content, artifacts, source_ids, warnings, truncation = normalize_service_output(
            payload,
            max_bytes=self.max_output_bytes or DEFAULT_MAX_OUTPUT_BYTES,
            max_items=self.max_items or DEFAULT_MAX_ITEMS,
        )
        provenance = ProvenanceRecord(
            tool=spec.name,
            tool_version=spec.tool_version,
            server=spec.server,
            service=spec.service,
            permission=spec.permission.value,
            data_classification=spec.data_classification.value,
            execution_id=execution_id,
            actor=access.actor,
            role=access.role,
            transport=access.transport,
            started_at=started_at,
            duration_ms=int((time.perf_counter() - started) * 1000),
            input_checksum=sha256_hex(
                {"tool": spec.name, "arguments": sanitize_payload(parsed.model_dump(mode="json"))}
            ),
            output_checksum=sha256_hex({"content": content, "source_ids": list(source_ids)}),
            approval_required=spec.approval_required,
            requirements=decision.requirements,
        )
        result = NormalizedToolResult(
            tool=spec.name,
            status=ResultStatus.OK,
            content=content,
            artifacts=artifacts,
            source_ids=source_ids,
            warnings=warnings,
            truncation=truncation,
            provenance=provenance,
        )
        self._audit(
            result=result,
            spec=spec,
            access=access,
            decision=decision,
            arguments=parsed.model_dump(mode="json"),
        )
        return result

    def read_resource(
        self,
        uri_template: str,
        variables: Mapping[str, str],
        access: AccessContext,
    ) -> NormalizedToolResult:
        """Read one resource; the same guards and audit apply as for tools."""
        spec = self.registry.get_resource(uri_template)
        uri = _fill_template(uri_template, variables)
        execution_id = str(uuid.uuid4())
        started_at = datetime.now(UTC).isoformat()
        started = time.perf_counter()
        if access.role not in spec.allowed_roles:
            return self._finish_resource_error(
                spec=spec,
                uri=uri,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                error=f"role {access.role!r} may not read {uri}",
                status=ResultStatus.DENIED,
            )
        try:
            sanitized = {key: str(value) for key, value in variables.items()}
            if any(len(value) > 200 for value in sanitized.values()):
                raise McpValidationError("resource parameter exceeds 200 characters")
            payload = self._run_with_timeout(
                spec, sanitized, access, execution_id, self._timeout_for_resource(spec), raw=True
            )
        except McpError as exc:
            return self._finish_resource_error(
                spec=spec,
                uri=uri,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                error=str(exc),
                status=ResultStatus.TIMEOUT if isinstance(exc, McpTimeout) else ResultStatus.ERROR,
            )
        except Exception as exc:  # noqa: BLE001
            return self._finish_resource_error(
                spec=spec,
                uri=uri,
                access=access,
                execution_id=execution_id,
                started_at=started_at,
                started=started,
                error=str(exc) or type(exc).__name__,
                status=ResultStatus.ERROR,
            )
        content, artifacts, source_ids, warnings, truncation = normalize_service_output(
            payload,
            max_bytes=self.max_output_bytes or DEFAULT_MAX_OUTPUT_BYTES,
            max_items=self.max_items or DEFAULT_MAX_ITEMS,
        )
        provenance = ProvenanceRecord(
            tool=uri,
            tool_version=self.registry.tool_version,
            server=spec.server,
            service=spec.service,
            permission="read",
            data_classification=spec.data_classification.value,
            execution_id=execution_id,
            actor=access.actor,
            role=access.role,
            transport=access.transport,
            started_at=started_at,
            duration_ms=int((time.perf_counter() - started) * 1000),
            input_checksum=sha256_hex({"uri": uri, "variables": dict(variables)}),
            output_checksum=sha256_hex({"content": content}),
        )
        result = NormalizedToolResult(
            tool=uri,
            status=ResultStatus.OK,
            content=content,
            artifacts=artifacts,
            source_ids=source_ids,
            warnings=warnings,
            truncation=truncation,
            provenance=provenance,
        )
        self._audit_resource(result=result, spec=spec, access=access, variables=variables)
        return result

    def describe(self) -> dict[str, Any]:
        """Guard configuration, safe to log."""
        return {
            "max_output_bytes": self.max_output_bytes,
            "max_items": self.max_items,
            "timeout_cap_seconds": self.timeout_cap_seconds,
            "rate_limit_per_minute": self.rate_limiter.limit if self.rate_limiter else None,
            "max_concurrency": self.concurrency.limit if self.concurrency else None,
            "circuit_failure_threshold": (self.breaker.failure_threshold if self.breaker else None),
            "circuit_cooldown_seconds": self.breaker.cooldown_seconds if self.breaker else None,
            "network_tools_enabled": self.policy.allow_network,
            "audit_sink": type(self.audit).__name__,
        }

    @classmethod
    def from_settings(
        cls,
        registry: McpRegistry,
        settings: Settings | None = None,
        *,
        session_factory: sessionmaker[Session] | None = None,
        policy: HarnessPolicy | None = None,
        **kwargs: Any,
    ) -> ToolExecutor:
        effective = settings or get_settings()
        audit = kwargs.pop("audit", None)
        if audit is None:
            # Audit is on by default: an MCP call without a record is a gap.
            path = getattr(effective, "resolved_mcp_audit_path", None)
            audit = JsonlAuditLog(path) if path else NullAuditSink()
        return cls(
            registry=registry,
            settings=effective,
            policy=policy or HarnessPolicy.from_settings(effective),
            session_factory=session_factory,
            audit=audit,
            **kwargs,
        )

    # -- internals -----------------------------------------------------------
    def _timeout_for(self, spec: McpToolSpec) -> float:
        cap = self.timeout_cap_seconds or spec.timeout_seconds
        return max(0.1, min(spec.timeout_seconds, cap))

    def _timeout_for_resource(self, spec: McpResourceSpec) -> float:
        cap = self.timeout_cap_seconds or spec.timeout_seconds
        return max(0.1, min(spec.timeout_seconds, cap))

    def _run_with_timeout(
        self,
        spec: McpToolSpec | McpResourceSpec,
        arguments: Any,
        access: AccessContext,
        execution_id: str,
        timeout: float,
        *,
        raw: bool = False,
    ) -> Any:
        def _work() -> Any:
            function = resolve_service(spec.service)
            with self._session(spec) as db:
                ctx = McpCallContext(
                    settings=self.settings,
                    db=db,
                    access=access,
                    server=spec.server,
                    transport=access.transport,
                    execution_id=execution_id,
                    session_id=access.session_id,
                    extras=self.extras,
                )
                return function(arguments, ctx)

        future = self._pool.submit(_work)
        try:
            return future.result(timeout=timeout)
        except FutureTimeout:
            future.cancel()
            label = spec.name if isinstance(spec, McpToolSpec) else spec.uri_template
            raise McpTimeout(
                f"{label} exceeded its {timeout:g}s timeout",
                details={"timeout_seconds": timeout},
            ) from None

    @contextmanager
    def _session(self, spec: McpToolSpec | McpResourceSpec) -> Iterator[Session | None]:
        if not spec.needs_db or self.session_factory is None:
            yield None
            return
        session = self.session_factory()
        try:
            yield session
        finally:
            session.close()

    def _audit(
        self,
        *,
        result: NormalizedToolResult,
        spec: McpToolSpec,
        access: AccessContext,
        decision: PermissionDecision,
        arguments: Any,
    ) -> None:
        provenance = result.provenance
        self.audit.record(
            AuditRecord(
                execution_id=provenance.execution_id if provenance else "",
                tool=spec.name,
                tool_version=spec.tool_version,
                server=spec.server,
                transport=access.transport,
                actor=access.actor,
                role=access.role,
                permission=spec.permission.value,
                decision=decision.decision.value,
                decision_reason=decision.reason,
                status=result.status.value,
                duration_ms=provenance.duration_ms if provenance else 0,
                arguments_summary=safe_arguments(arguments),
                output_checksum=provenance.output_checksum if provenance else None,
                error_class=None,
                requirements=decision.requirements,
            )
        )

    def _audit_resource(
        self,
        *,
        result: NormalizedToolResult,
        spec: McpResourceSpec,
        access: AccessContext,
        variables: Mapping[str, str],
    ) -> None:
        provenance = result.provenance
        self.audit.record(
            AuditRecord(
                execution_id=provenance.execution_id if provenance else "",
                tool=result.tool,
                tool_version=self.registry.tool_version,
                server=spec.server,
                transport=access.transport,
                actor=access.actor,
                role=access.role,
                permission="read",
                decision="allow",
                decision_reason="read-only resource",
                status=result.status.value,
                duration_ms=provenance.duration_ms if provenance else 0,
                arguments_summary=safe_arguments(dict(variables)),
                output_checksum=provenance.output_checksum if provenance else None,
            )
        )

    def _finish_error(
        self,
        *,
        tool: str,
        status: ResultStatus,
        error: str,
        error_class: str,
        access: AccessContext,
        execution_id: str,
        started_at: str,
        started: float,
        server: str,
        spec: McpToolSpec | None,
        decision: PermissionDecision | None = None,
    ) -> NormalizedToolResult:
        provenance = ProvenanceRecord(
            tool=tool,
            tool_version=spec.tool_version if spec else "unknown",
            server=server,
            service=spec.service if spec else "unknown",
            permission=spec.permission.value if spec else "unknown",
            data_classification=spec.data_classification.value if spec else "unknown",
            execution_id=execution_id,
            actor=access.actor,
            role=access.role,
            transport=access.transport,
            started_at=started_at,
            duration_ms=int((time.perf_counter() - started) * 1000),
            input_checksum="",
            approval_required=bool(spec and spec.approval_required),
            requirements=decision.requirements if decision else (),
        )
        result = NormalizedToolResult(
            tool=tool,
            status=status,
            truncation=TruncationInfo(),
            provenance=provenance,
            error=error,
        )
        if spec is not None:
            self.audit.record(
                AuditRecord(
                    execution_id=execution_id,
                    tool=spec.name,
                    tool_version=spec.tool_version,
                    server=spec.server,
                    transport=access.transport,
                    actor=access.actor,
                    role=access.role,
                    permission=spec.permission.value,
                    decision=decision.decision.value if decision else "deny",
                    decision_reason=decision.reason if decision else "not evaluated",
                    status=status.value,
                    duration_ms=provenance.duration_ms,
                    arguments_summary="",
                    error_class=error_class,
                    requirements=decision.requirements if decision else (),
                )
            )
        return result

    def _finish_denied(
        self,
        *,
        spec: McpToolSpec,
        decision: PermissionDecision,
        access: AccessContext,
        execution_id: str,
        started_at: str,
        started: float,
        status: ResultStatus,
    ) -> NormalizedToolResult:
        error = f"permission denied: {decision.reason}"
        if status is ResultStatus.APPROVAL_REQUIRED:
            error = f"approval required: {decision.reason}"
        return self._finish_error(
            tool=spec.name,
            status=status,
            error=error,
            error_class=McpPermissionDenied.__name__,
            access=access,
            execution_id=execution_id,
            started_at=started_at,
            started=started,
            server=spec.server,
            spec=spec,
            decision=decision,
        )

    def _finish_resource_error(
        self,
        *,
        spec: McpResourceSpec,
        uri: str,
        access: AccessContext,
        execution_id: str,
        started_at: str,
        started: float,
        error: str,
        status: ResultStatus,
    ) -> NormalizedToolResult:
        provenance = ProvenanceRecord(
            tool=uri,
            tool_version=self.registry.tool_version,
            server=spec.server,
            service=spec.service,
            permission="read",
            data_classification=spec.data_classification.value,
            execution_id=execution_id,
            actor=access.actor,
            role=access.role,
            transport=access.transport,
            started_at=started_at,
            duration_ms=int((time.perf_counter() - started) * 1000),
            input_checksum="",
        )
        return NormalizedToolResult(
            tool=uri,
            status=status,
            provenance=provenance,
            error=error,
        )


def _fill_template(template: str, variables: Mapping[str, str]) -> str:
    result = template
    for key, value in variables.items():
        result = result.replace(f"{{{key}}}", str(value))
    return result


__all__ = ["ToolExecutor", "resolve_service", "to_jsonable"]
