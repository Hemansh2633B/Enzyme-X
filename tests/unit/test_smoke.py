"""The smoke report: it proves what ran, and says what it could not prove."""

from __future__ import annotations

from enzyme_x.smoke import Check, SmokeReport, run_smoke


def test_the_report_covers_every_layer(tmp_path) -> None:
    report = run_smoke(keep=tmp_path / "smoke")
    payload = report.as_dict()
    names = {check["name"] for check in payload["checks"]}
    assert {"database", "research session", "harness run", "run report", "terminal board"} <= names
    assert {"api", "policy", "tool registry", "cli"} <= names
    assert payload["schema"] == "enzyme-x.smoke/1"
    assert payload["failed"] == 0, [c for c in payload["checks"] if c["status"] == "fail"]


def test_the_text_is_quotable_and_names_the_layers(tmp_path) -> None:
    text = run_smoke(keep=tmp_path / "smoke").render()
    assert text.startswith("Enzyme-X smoke report")
    assert "[PASS] harness run" in text
    assert "passed," in text and "failed," in text
    # The report must never let a GPU-less host look like a GPU result.
    assert "do not quote this report as a GPU result" in text


def test_a_failure_is_printed_as_a_finding_not_swallowed() -> None:
    report = SmokeReport(
        started_at="2026-01-01T00:00:00+00:00",
        package={"version": "0.0.0", "commit": "deadbeef"},
        runtime={"python": "3.11.0", "platform": "test", "hardware": "no GPU visible"},
        checks=[
            Check("database", "pass", "tables"),
            Check("api", "fail", "/health/ready returned 500"),
            Check("gpu", "skip", "no torch"),
        ],
        facts={"gpu": {"verified": False, "reason": "no torch"}},
    )
    text = report.render()
    assert report.ok is False
    assert "[FAIL] api" in text and "/health/ready returned 500" in text
    assert "[SKIP] gpu" in text
    assert "Failures are findings" in text
    assert report.as_dict()["failed"] == 1
