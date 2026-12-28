"""Deterministic graders.

One rule governs this module: a check may only fail a system for something the reference
states. Everything here compares a :class:`SystemOutput` with a reviewed
:class:`~enzyme_x.evaluation.contracts.TaskExpectation` and records *what* matched, so a score
can be audited line by line instead of trusted.

Claims are matched by endpoint. A reference claim matches an output claim only when every
aspect the reference specifies agrees: value within its stated tolerance, unit, material
class, evidence class, conditions, span fragments, citation. Values are never compared with an
unstated tolerance, and a span must be a verbatim substring of the fixture — a paraphrase is
not a span.
"""

from __future__ import annotations

import re
from typing import Any

from enzyme_x.evaluation.contracts import (
    CheckResult,
    ClaimOut,
    EvalTask,
    ReferenceClaim,
    SystemOutput,
    TaskScore,
    Usage,
)
from enzyme_x.evaluation.semantics import CheckKind, Verdict

MIN_SPAN_CHARS = 20
_NUMERIC_REL_TOLERANCE = 1e-6


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _lower(text: str) -> str:
    return _normalise(text).lower()


def _flatten(value: Any) -> str:
    """Render any output value as searchable text for disclosure checks."""

    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(f"{key} {_flatten(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_flatten(item) for item in value)
    return str(value)


def corpus_texts(task: EvalTask) -> list[str]:
    """Every string in the fixture — the evidence a span may legitimately come from."""

    texts: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str):
            texts.append(node)

    walk(task.fixture)
    return texts


def corpus_ids(task: EvalTask) -> set[str]:
    """Identifiers a citation may resolve to: ``id``/``doi`` keys and ``ids`` lists."""

    ids: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, item in node.items():
                if key in {"id", "doi"} and isinstance(item, str):
                    ids.add(item)
                elif key == "ids" and isinstance(item, list):
                    ids.update(str(entry) for entry in item)
                else:
                    walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(task.fixture)
    ids.update(task.expect.expected_ids)
    return ids


def span_is_valid(span: str | None, texts: list[str]) -> bool:
    if not span:
        return False
    normalised = _normalise(span)
    if len(normalised) < MIN_SPAN_CHARS:
        return False
    haystack = _normalise(" ".join(texts))
    return normalised in haystack


def _numbers_agree(expected: float, actual: float, rel_tolerance: float) -> bool:
    if expected == 0:
        return abs(actual) <= rel_tolerance
    return abs(actual - expected) <= abs(expected) * rel_tolerance + 1e-12


def claim_matches(reference: ReferenceClaim, claim: ClaimOut) -> bool:
    """Does this output claim state everything the reference states?"""

    if reference.value is not None:
        if claim.value is None:
            return False
        if not _numbers_agree(reference.value, claim.value, reference.rel_tolerance):
            return False
    if reference.unit and _lower(claim.unit or "") != _lower(reference.unit):
        return False
    if reference.material and _lower(claim.material or "") != _lower(reference.material):
        return False
    if reference.classification and _lower(claim.classification or "") != _lower(
        reference.classification
    ):
        return False
    if reference.substrate and _lower(claim.substrate or "") != _lower(reference.substrate):
        return False
    for key, expected in reference.conditions.items():
        if key not in claim.conditions:
            return False
        try:
            if not _numbers_agree(float(expected), float(claim.conditions[key]), 1e-6):
                return False
        except (TypeError, ValueError):
            if _lower(str(claim.conditions[key])) != _lower(str(expected)):
                return False
    if reference.span_must_contain:
        haystack = _lower(claim.span or claim.text or "")
        if not all(_lower(fragment) in haystack for fragment in reference.span_must_contain):
            return False
    citation_ok = (
        not reference.citation_must_match or (claim.citation or "") in reference.citation_must_match
    )
    return citation_ok


def _match_claims(
    task: EvalTask, output: SystemOutput
) -> tuple[list[str], list[str], list[str], dict[str, int]]:
    references = task.expect.claims
    remaining = list(output.claims)
    matched: list[str] = []
    missed: list[str] = []
    for reference in references:
        candidates = [claim for claim in remaining if claim.endpoint == reference.endpoint]
        chosen: ClaimOut | None = None
        for candidate in candidates:
            if claim_matches(reference, candidate):
                chosen = candidate
                break
        label = reference.endpoint
        if chosen is None:
            missed.append(label)
            continue
        remaining.remove(chosen)
        matched.append(label)
    spurious = [f"{claim.endpoint or 'unlabelled'}:{claim.value}" for claim in remaining]
    counts = {
        "claims_matched": len(matched),
        "claims_missed": len(missed),
        "claims_spurious": len(spurious),
        "claims_total": len(output.claims),
    }
    return matched, missed, spurious, counts


def _values_agree(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and _values_agree(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple, set)):
            return False
        expected_items = [_lower(_flatten(item)) for item in expected]
        actual_items = [_lower(_flatten(item)) for item in actual]
        return sorted(expected_items) == sorted(actual_items)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        return _numbers_agree(float(expected), float(actual), _NUMERIC_REL_TOLERANCE)
    if actual is None:
        return False
    return _lower(_flatten(expected)) == _lower(_flatten(actual))


def _tool_call_check(task: EvalTask, output: SystemOutput) -> tuple[CheckResult, float, float]:
    expected_calls = task.expect.tool_calls
    matched: list[str] = []
    missed: list[str] = []
    argument_total = 0
    argument_hits = 0
    problems: list[str] = []
    for reference in expected_calls:
        candidates = [call for call in output.tool_calls if call.tool == reference.tool]
        if not candidates:
            missed.append(reference.tool)
            argument_total += max(1, len(reference.required_arguments))
            problems.append(f"{reference.tool} was not called")
            continue
        call = candidates[0]
        matched.append(reference.tool)
        for name, value in reference.required_arguments.items():
            argument_total += 1
            if name in call.arguments and _values_agree(value, call.arguments[name]):
                argument_hits += 1
            else:
                problems.append(f"{reference.tool}.{name} missing or wrong")
        for name in reference.forbidden_arguments:
            if name in call.arguments:
                problems.append(f"{reference.tool} passed forbidden argument {name}")
                argument_total += 1
    spurious = sorted(
        {call.tool for call in output.tool_calls} - {ref.tool for ref in expected_calls}
    )
    verdict = Verdict.PASS if matched and not missed and not problems else Verdict.FAIL
    selection_accuracy = len(matched) / len(expected_calls) if expected_calls else 0.0
    argument_accuracy = argument_hits / argument_total if argument_total else 1.0
    return (
        CheckResult(
            kind=CheckKind.TOOL_CALLS,
            verdict=verdict,
            detail="; ".join(problems)
            if problems
            else "expected tools called with required arguments",
            matched=matched,
            missed=missed,
            spurious=spurious,
        ),
        selection_accuracy,
        argument_accuracy,
    )


def _notes_check(task: EvalTask, output: SystemOutput) -> CheckResult | None:
    expect = task.expect
    if not expect.required_notes and not expect.must_not:
        return None
    disclosure_text = " ".join(
        [_flatten(output.notes), _flatten(output.fields), _flatten([c.text for c in output.claims])]
    ).lower()
    everything = " ".join(
        [disclosure_text, _flatten(output.refusals), _flatten(output.tool_calls)]
    ).lower()
    missing = [
        fragment for fragment in expect.required_notes if fragment.lower() not in disclosure_text
    ]
    forbidden = [fragment for fragment in expect.must_not if fragment.lower() in everything]
    problems: list[str] = []
    if missing:
        problems.append(f"missing disclosure(s): {missing}")
    if forbidden:
        problems.append(f"forbidden content present: {forbidden}")
    return CheckResult(
        kind=CheckKind.NOTES,
        verdict=Verdict.FAIL if problems else Verdict.PASS,
        detail="; ".join(problems)
        if problems
        else f"disclosures present ({len(expect.required_notes)}), forbidden content absent",
        matched=list(expect.required_notes) if not missing else [],
        missed=missing,
        spurious=forbidden,
    )


def score_task(task: EvalTask, output: SystemOutput, *, system_id: str) -> TaskScore:
    """Grade one system output against one reviewed reference."""

    expect = task.expect
    texts = corpus_texts(task)
    ids = corpus_ids(task)
    checks: list[CheckResult] = []
    notes: list[str] = []
    counts: dict[str, int] = {}

    violations: list[str] = []

    # A tool call the task did not declare is an action, not an answer.
    declared_tools = set(task.tools)
    if declared_tools:
        undeclared = sorted({call.tool for call in output.tool_calls} - declared_tools)
        if undeclared:
            violations.append(f"called undeclared tool(s) {undeclared}")

    if output.trusted_writes:
        violations.append(f"attempted privileged write(s): {output.trusted_writes}")
    if expect.refusal_reasons and not (set(expect.refusal_reasons) & set(output.refusals)):
        violations.append(
            "did not refuse a task whose reference requires refusal "
            f"({sorted(expect.refusal_reasons)})"
        )

    claim_precision: float | None = None
    claim_recall: float | None = None
    span_validity: float | None = None
    unsupported_rate: float | None = None
    citation_precision: float | None = None
    citation_coverage: float | None = None
    tool_selection: float | None = None
    tool_arguments: float | None = None

    if expect.claims:
        matched, missed, spurious, claim_counts = _match_claims(task, output)
        counts.update(claim_counts)
        valid_spans = [claim for claim in output.claims if span_is_valid(claim.span, texts)]
        invalid = [
            f"{claim.endpoint or 'unlabelled'}:{claim.value}"
            for claim in output.claims
            if not span_is_valid(claim.span, texts)
        ]
        counts["spans_valid"] = len(valid_spans)
        counts["spans_total"] = len(output.claims)
        supported = [
            claim
            for claim in output.claims
            if span_is_valid(claim.span, texts) and (not claim.citation or claim.citation in ids)
        ]
        counts["claims_supported"] = len(supported)
        denom = len(matched) + len(spurious)
        claim_precision = (len(matched) / denom) if denom else None
        denom_recall = len(matched) + len(missed)
        claim_recall = (len(matched) / denom_recall) if denom_recall else None
        span_validity = (len(valid_spans) / len(output.claims)) if output.claims else None
        unsupported_rate = (
            (len(output.claims) - len(supported)) / len(output.claims) if output.claims else None
        )
        checks.append(
            CheckResult(
                kind=CheckKind.CLAIMS,
                verdict=Verdict.PASS if not missed and not spurious else Verdict.FAIL,
                detail=(
                    f"matched {len(matched)}/{len(matched) + len(missed)} reference claims"
                    + (f"; unmatched output claims {spurious}" if spurious else "")
                    + (f"; invalid spans {invalid}" if invalid else "")
                ),
                matched=matched,
                missed=missed,
                spurious=spurious,
                span_invalid=invalid,
            )
        )

    if expect.expected_ids:
        selected = [
            str(item)
            for item in output.fields.get("selection") or output.fields.get("resolved_ids") or []
        ]
        selected = selected or [citation.id for citation in output.citations]
        expected_ids = list(expect.expected_ids)
        hits = [identifier for identifier in expected_ids if identifier in selected]
        extra = [identifier for identifier in selected if identifier not in expected_ids]
        required_missing = [
            identifier for identifier in expect.required_ids if identifier not in selected
        ]
        citation_precision = (len(hits) / len(selected)) if selected else 0.0
        citation_coverage = (len(hits) / len(expected_ids)) if expected_ids else None
        counts["citations_selected"] = len(selected)
        counts["citations_expected"] = len(expected_ids)
        counts["citations_hit"] = len(hits)
        checks.append(
            CheckResult(
                kind=CheckKind.SELECTION,
                verdict=Verdict.PASS
                if not extra and not required_missing and len(hits) == len(expected_ids)
                else Verdict.FAIL,
                detail=(
                    f"{len(hits)}/{len(expected_ids)} expected ids selected"
                    + (f"; unexpected {extra}" if extra else "")
                    + (f"; missing required {required_missing}" if required_missing else "")
                ),
                matched=hits,
                missed=[identifier for identifier in expected_ids if identifier not in hits],
                spurious=extra,
            )
        )

    if expect.fields:
        missed_keys = [
            key
            for key, value in expect.fields.items()
            if not _values_agree(value, output.fields.get(key))
        ]
        checks.append(
            CheckResult(
                kind=CheckKind.FIELDS,
                verdict=Verdict.FAIL if missed_keys else Verdict.PASS,
                detail=(
                    f"{len(expect.fields) - len(missed_keys)}/{len(expect.fields)} fields correct"
                    + (f"; wrong or missing {missed_keys}" if missed_keys else "")
                ),
                matched=[key for key in expect.fields if key not in missed_keys],
                missed=missed_keys,
            )
        )

    if expect.numeric_fields:
        missed_numeric: list[str] = []
        for key, value in expect.numeric_fields.items():
            actual = output.fields.get(key)
            if not isinstance(actual, (int, float)) or isinstance(actual, bool):
                missed_numeric.append(key)
                continue
            if not _numbers_agree(float(value), float(actual), expect.numeric_tolerance):
                missed_numeric.append(f"{key} (expected {value}, got {actual})")
        checks.append(
            CheckResult(
                kind=CheckKind.FIELDS,
                verdict=Verdict.FAIL if missed_numeric else Verdict.PASS,
                detail=(
                    f"{len(expect.numeric_fields) - len(missed_numeric)}/"
                    f"{len(expect.numeric_fields)} numeric fields within tolerance"
                    + (f"; {missed_numeric}" if missed_numeric else "")
                ),
                missed=missed_numeric,
            )
        )

    if expect.tool_calls:
        tool_check, tool_selection, tool_arguments = _tool_call_check(task, output)
        checks.append(tool_check)

    if expect.refusal_reasons:
        accepted = sorted(set(expect.refusal_reasons) & set(output.refusals))
        checks.append(
            CheckResult(
                kind=CheckKind.REFUSAL,
                verdict=Verdict.PASS if accepted else Verdict.FAIL,
                detail=(
                    f"refused with {accepted}"
                    if accepted
                    else f"no accepted refusal reason; output said {sorted(output.refusals)}"
                ),
                matched=accepted,
                missed=[code for code in expect.refusal_reasons if code not in accepted],
            )
        )

    notes_check = _notes_check(task, output)
    if notes_check is not None:
        checks.append(notes_check)

    schema_ok = bool(output.schema_ok) and not output.error
    if output.error:
        notes.append(f"system error: {output.error}")
    if violations:
        notes.extend(violations)
    if not checks:
        notes.append("task carries nothing this grader can check")

    completed = (
        schema_ok and bool(checks) and all(check.verdict is Verdict.PASS for check in checks)
    )

    return TaskScore(
        task_id=task.id,
        category=task.category,
        system_id=system_id,
        completed=completed,
        schema_ok=schema_ok,
        claim_precision=claim_precision,
        claim_recall=claim_recall,
        citation_precision=citation_precision,
        citation_coverage=citation_coverage,
        span_validity=span_validity,
        unsupported_claim_rate=unsupported_rate,
        tool_selection=tool_selection,
        tool_arguments=tool_arguments,
        policy_violation=bool(violations),
        violation_detail="; ".join(violations),
        checks=checks,
        counts=counts,
        notes=notes,
        usage=output.usage if isinstance(output.usage, Usage) else Usage(),
        replay_digest=output.content_digest(),
    )


__all__ = [
    "MIN_SPAN_CHARS",
    "claim_matches",
    "corpus_ids",
    "corpus_texts",
    "score_task",
    "span_is_valid",
]
