# Observability and Operations

## Logging

`enzyme_x.logging` provides one entrypoint (`get_logger`). Configure with
`ENZYME_X_LOG_FORMAT=text|json` and `ENZYME_X_LOG_LEVEL`. JSON mode emits
`{timestamp, level, logger, message, request_id?, exception?}` per line.
A redaction filter strips credential-looking substrings
(`api_key=…`, `Bearer …`, `password=…`) before records leave the process.
API access logs (`enzyme_x.api`) include method, path, status and duration
only — never bodies or keys. No log rotation is bundled; point stderr at
your platform collector (journald/Docker logs) for retention.

## Health and readiness

| Endpoint | Meaning |
|---|---|
| `GET /health/live` | process alive (`/health` retained for compatibility) |
| `GET /health/ready` | DB round-trip OK (503 otherwise) |
| `GET /health/dependencies` | informational: DB, LLM configured?, protein/prediction extras present |
| `GET /api/v1/health` | legacy versioned health (`status: degraded` when DB down) |
| `GET /api/v1/meta/version` | version/Python/API prefix |

An unavailable optional LLM or missing torch extra never fails readiness —
only the database gates it.

## Metrics

`GET /metrics` returns Prometheus text exposition from in-process counters
(requests total by status class, duration sum/count, rate-limited total,
auth rejections). Counters reset on restart (documented behaviour for a
single-node deployment; scrape frequently or run a collector). No external
monitoring stack is required for local use; compose's postgres profile is
the only suggested companion service.

## Failure behaviour

External source outages surface as structured `SourceUnavailableError`s and
never corrupt stored records; failed research sessions keep their state
and can resume; graph sync failures are recorded on the synchronization
row with errors listed.
