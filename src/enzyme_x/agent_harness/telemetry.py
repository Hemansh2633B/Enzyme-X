"""Structured runtime events with redaction and optional OpenTelemetry export.

Default behaviour is event-only: events are appended to an in-process buffer so
``stream_events`` can replay them and a caller-supplied sink can persist them.
OpenTelemetry is *optional*: importing this module never imports it, and spans
are only created when the SDK is installed **and** telemetry mode enables it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from enzyme_x.agent_harness.config import TelemetryConfig
from enzyme_x.agent_harness.context import redact_text, safe_metadata
from enzyme_x.agent_harness.schemas import EventType, HarnessEvent

logger = logging.getLogger("enzyme_x.agent_harness")

EventSink = Callable[[HarnessEvent], None]


class Tracer:
    """No-op tracing base; ``OpenTelemetryTracer`` optionally subclasses it."""

    enabled = False

    def span(self, name: str, attributes: dict[str, Any]) -> Any:
        return _NullSpan()

    def event(self, name: str, attributes: dict[str, Any]) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {"enabled": False, "backend": "none"}


class _NullSpan:
    def __enter__(self) -> _NullSpan:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def set_attribute(self, key: str, value: Any) -> None:
        return None


class _OtelSpanScope:
    """Enter a span deterministically so attributes are attached to *it*."""

    def __init__(self, factory: Any, attributes: dict[str, Any]) -> None:
        self._factory = factory
        self._attributes = attributes
        self._entered: Any = None

    def __enter__(self) -> Any:
        self._entered = self._factory.__enter__()
        for key, value in self._attributes.items():
            self._entered.set_attribute(f"enzyme_x.{key}", value)
        return self._entered

    def __exit__(self, *exc: object) -> None:
        if self._entered is not None:
            self._factory.__exit__(*exc)

    def set_attribute(self, key: str, value: Any) -> None:
        if self._entered is not None:
            self._entered.set_attribute(key, value)


class OpenTelemetryTracer(Tracer):
    """Thin wrapper over the OTel API when it is installed and enabled."""

    def __init__(self, *, service_name: str) -> None:
        try:
            from opentelemetry import trace
        except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
            raise ModuleNotFoundError(
                "opentelemetry-api is required for telemetry mode 'events+otel'"
            ) from exc
        self._trace: Any = trace
        self._tracer: Any = trace.get_tracer(service_name)
        self.enabled = True

    def span(self, name: str, attributes: dict[str, Any]) -> Any:
        safe = safe_metadata(attributes, 2000)
        return _OtelSpanScope(self._tracer.start_as_current_span(name), safe)

    def event(self, name: str, attributes: dict[str, Any]) -> None:
        span = self._trace.get_current_span()
        span.add_event(name, attributes=safe_metadata(attributes, 2000))

    def describe(self) -> dict[str, Any]:
        return {"enabled": True, "backend": "opentelemetry"}


def build_tracer(config: TelemetryConfig) -> Tracer:
    if config.mode != "events+otel":
        return Tracer()
    return OpenTelemetryTracer(service_name=config.service_name)


class EventRecorder:
    """Per-runtime event recorder: sequence numbers, redaction, bounded buffer."""

    def __init__(
        self,
        *,
        tracer: Tracer | None = None,
        sinks: Iterable[EventSink] = (),
        max_buffered_events: int = 1000,
        logger_: logging.Logger | None = None,
    ) -> None:
        self.tracer = tracer or Tracer()
        self._sinks: list[EventSink] = list(sinks)
        self.max_buffered_events = max(1, max_buffered_events)
        self._buffer: dict[str, list[HarnessEvent]] = {}
        self._sequences: dict[str, int] = {}
        self._lock = threading.Lock()
        self._logger = logger_ or logger

    def add_sink(self, sink: EventSink) -> None:
        with self._lock:
            self._sinks.append(sink)

    def emit(
        self,
        event_type: EventType,
        *,
        task_id: str,
        thread_id: str,
        message: str = "",
        payload: dict[str, Any] | None = None,
        role: Any = None,
        severity: str = "info",
    ) -> HarnessEvent:
        with self._lock:
            sequence = self._sequences.get(thread_id, 0) + 1
            self._sequences[thread_id] = sequence
            event = HarnessEvent(
                task_id=task_id,
                thread_id=thread_id,
                sequence=sequence,
                event_type=event_type,
                role=role,
                severity=severity,
                message=redact_text(message)[:500],
                payload=safe_metadata(payload or {}),
            )
            buffer = self._buffer.setdefault(thread_id, [])
            buffer.append(event)
            if len(buffer) > self.max_buffered_events:
                del buffer[: len(buffer) - self.max_buffered_events]
            sinks = list(self._sinks)
        # Logging and tracing happen outside the lock (sinks may be slow).
        self._logger.info(
            "agent_harness event=%s task=%s thread=%s seq=%d %s",
            event.event_type.value,
            task_id,
            thread_id,
            event.sequence,
            event.message,
        )
        if self.tracer.enabled:
            self.tracer.event(
                f"agent_harness.{event.event_type.value}",
                {
                    "task_id": task_id,
                    "thread_id": thread_id,
                    "sequence": event.sequence,
                    "role": event.role.value if event.role else None,
                    **(event.payload or {}),
                },
            )
        for sink in sinks:
            try:
                sink(event)
            except Exception:  # pragma: no cover - a broken sink must not kill a run
                self._logger.warning("agent_harness event sink failed", exc_info=True)
        return event

    def events(self, thread_id: str) -> list[HarnessEvent]:
        with self._lock:
            return list(self._buffer.get(thread_id, []))

    def stream(self, thread_id: str, *, after_sequence: int = 0) -> Iterator[HarnessEvent]:
        for event in self.events(thread_id):
            if event.sequence > after_sequence:
                yield event

    def last_sequence(self, thread_id: str) -> int:
        with self._lock:
            return self._sequences.get(thread_id, 0)


__all__ = [
    "EventRecorder",
    "EventSink",
    "OpenTelemetryTracer",
    "Tracer",
    "build_tracer",
]
