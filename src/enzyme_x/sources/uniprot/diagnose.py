"""UniProt HTTP-500 triage (WP1).

The recorded Kaggle run skipped UniProt enrichment after "systematic HTTP 500 retries from
``rest.uniprot.org``" (``ENZYME_X_EVIDENCE_STATUS.md`` §3). "Systematic 500" has several very
different causes and they must not be guessed at:

* the upstream service is failing for everyone (retry later, nothing to fix in our code);
* the request shape is wrong (bad accession, oversized batch, a query the API rejects);
* we are being throttled and the 500 is a dressed-up 429 (honour ``Retry-After``, slow down);
* we never reached the service at all (DNS/TLS/proxy) — a *local* network block, which must be
  reported as ``blocked`` and never counted as an upstream failure.

:func:`diagnose` issues a small, fixed set of probes and returns a structured verdict with the
exact ``curl`` command for a human to repeat. It never retries its way to a fake success: a probe
that cannot connect produces ``blocked_network``, and the report says the upstream cause is
**unknown** rather than inventing one.

Run it where the failure happened (``enzyme-x sources uniprot-diagnose Q6A0I4``); the JSON report is
what belongs in an issue or a run log.
"""

from __future__ import annotations

import re
import time
from typing import Any

from enzyme_x.core.identifiers import is_plausible_accession, normalize_accession
from enzyme_x.sources.uniprot.client import UNIPROT_BASE_URL, UniProtAdapter

DIAGNOSIS_SCHEMA = "enzyme-x.uniprot-diagnosis/1"

_HTTP_CODE = re.compile(r"HTTP (\d{3})")


def _classify_failure(exc: BaseException) -> dict[str, Any]:
    """Turn a retry-exhausted failure into an outcome.

    The HTTP client raises after its retries are spent, so a diagnosis sees one exception rather
    than a response. The exception message records the last HTTP status when there was one;
    a message without a status is a transport failure (DNS/TLS/proxy/connection).
    """

    text = f"{type(exc).__name__}: {exc}"
    match = _HTTP_CODE.search(text)
    if match:
        return {"outcome": "http_error", "status_code": int(match.group(1)), "error": text[:300]}
    return {"outcome": "transport_error", "status_code": None, "error": text[:300]}


def _probe_plan(accession: str) -> list[dict[str, Any]]:
    """The fixed probe set: single entry, FASTA, and a one-record search."""

    return [
        {"label": "entry", "path": f"/{accession}", "params": {"format": "json"}},
        {"label": "fasta", "path": f"/{accession}.fasta", "params": {}},
        {
            "label": "search_one",
            "path": "/stream",
            "params": {"query": f"accession:{accession}", "size": 1},
        },
    ]


def curl_repro(accession: str) -> list[str]:
    """Paste-ready reproduction commands (run them from the failing host)."""

    commands = []
    for probe in _probe_plan(accession):
        query = "&".join(f"{key}={value}" for key, value in probe["params"].items())
        url = f"{UNIPROT_BASE_URL}{probe['path']}" + (f"?{query}" if query else "")
        fmt = "%{http_code} %{time_total}s"
        commands.append(f"curl -sS -o /dev/null -w '{probe['label']} {fmt}\\n' '{url}'")
    return commands


async def diagnose(accession: str, *, adapter: UniProtAdapter | None = None) -> dict[str, Any]:
    """Probe UniProt for one accession and classify the outcome; never fabricates a cause."""

    normalized = normalize_accession(accession) or ""
    report: dict[str, Any] = {
        "schema": DIAGNOSIS_SCHEMA,
        "base_url": UNIPROT_BASE_URL,
        "accession": {
            "input": accession,
            "normalized": normalized or None,
            "valid_format": is_plausible_accession(normalized),
        },
        "probes": [],
        "curl_repro": curl_repro(normalized or accession),
        "conclusion": None,
        "upstream_cause": "unknown",
        "blocked_reason": None,
    }
    if not normalized or not is_plausible_accession(normalized):
        report["conclusion"] = "invalid_accession"
        report["detail"] = (
            "The input is not a plausible UniProt accession, so it was never sent: a 500 for a "
            "request like this would be the API rejecting the request, not an outage."
        )
        return report

    source = adapter or UniProtAdapter()
    transport_errors = 0
    for probe in _probe_plan(normalized):
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "label": probe["label"],
            "path": probe["path"],
            "params": probe["params"],
            "outcome": None,
            "status_code": None,
            "retry_after": None,
            "body_head": None,
            "error": None,
        }
        try:
            response = await source.client.request(probe["path"], params=probe["params"])
            entry["outcome"] = "ok"
            entry["status_code"] = response.status_code
            entry["retry_after"] = response.headers.get("Retry-After")
            entry["body_head"] = (response.text or "")[:200]
        except Exception as exc:  # noqa: BLE001 - a diagnostic reports, it does not raise
            entry.update(_classify_failure(exc))
            if entry["outcome"] == "transport_error":
                transport_errors += 1
        entry["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
        report["probes"].append(entry)

    codes = [p["status_code"] for p in report["probes"] if p["status_code"] is not None]
    if transport_errors == len(report["probes"]):
        report["conclusion"] = "blocked_network"
        report["blocked_reason"] = (
            "no probe reached rest.uniprot.org from this host "
            f"({report['probes'][0]['error']}); this is a local network/proxy block, "
            "not evidence about the upstream service"
        )
        return report
    if any(code == 200 for code in codes):
        report["conclusion"] = "reachable"
        report["detail"] = (
            "at least one probe succeeded, so the service is reachable from here; a 500 on a "
            "specific query is then about that query (batch shape, fields, cursor), not an outage"
        )
        return report
    if any(code == 429 for code in codes):
        report["conclusion"] = "rate_limited"
        report["detail"] = "honour Retry-After, reduce batch size and add per-accession spacing"
        return report
    if any(code is not None and 500 <= code < 600 for code in codes):
        report["conclusion"] = "upstream_5xx"
        report["detail"] = (
            "every probe failed with 5xx from this host; repeat the curl_repro block on another "
            "network to separate 'upstream outage' from 'this host is being blocked upstream'"
        )
        return report
    if any(code == 400 for code in codes):
        report["conclusion"] = "request_rejected"
        return report
    report["conclusion"] = "inconclusive"
    return report


def render(report: dict[str, Any]) -> str:
    """Short text rendering for a terminal or a run log."""

    lines = [
        f"UniProt diagnosis for {report['accession']['input']} "
        f"(normalized: {report['accession']['normalized']})",
        f"conclusion: {report['conclusion']}",
    ]
    if report.get("detail"):
        lines.append(f"detail: {report['detail']}")
    if report.get("blocked_reason"):
        lines.append(f"blocked: {report['blocked_reason']}")
    for probe in report["probes"]:
        status = probe["status_code"] if probe["status_code"] is not None else probe["error"]
        lines.append(f"  {probe['label']:<11} {status} ({probe['elapsed_ms']} ms)")
    lines.append("reproduce from the failing host:")
    lines.extend(f"  {command}" for command in report["curl_repro"])
    return "\n".join(lines)
