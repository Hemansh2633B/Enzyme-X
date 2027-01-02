"""Offline claim-annotation matching and scoring.

The annotation kit is deliberately separate from paper selection: this module
scores claims supplied by a caller and never creates gold labels.  Claim
matching is conservative and one-to-one.  A matched claim counts towards
precision/recall even when its reported unit or numeric value is wrong; those
errors are measured separately as unit and value accuracy.

No unit conversion is performed.  Numeric comparison is exact by default and
can be made explicitly tolerant by the caller.  The F1 interval is a
Wilson-score interval for the equivalent ratio ``2*TP/(2*TP+FP+FN)``; F1 is
not itself a binomial proportion, so that interval is descriptive rather than
a calibrated confidence interval.  Precision, recall, and the accuracy rates
use the repository's Wilson score intervals normally.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from enzyme_x.evaluation.metrics import wilson_interval

ANNOTATION_SCORE_SCHEMA_VERSION = "enzyme-x.annotation-score/1"
DEFAULT_Z = 1.959963984540054


def _as_dict(claim: Any) -> dict[str, Any]:
    if isinstance(claim, Mapping):
        return dict(claim)
    model_dump = getattr(claim, "model_dump", None)
    if callable(model_dump):
        value = model_dump(mode="json")
        if isinstance(value, Mapping):
            return dict(value)
    raise TypeError("each annotation claim must be a mapping or Pydantic model")


def _present(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _first(claim: Mapping[str, Any], names: Iterable[str]) -> Any:
    # ExtractedClaim stores measurement details in ``content``; accept that
    # existing representation without requiring a lossy conversion first.
    sources = [claim]
    content = claim.get("content")
    if isinstance(content, Mapping):
        sources.append(content)
    for source in sources:
        for name in names:
            value = source.get(name)
            if _present(value):
                return value
    return None


def _text(value: Any) -> str | None:
    if not _present(value):
        return None
    return " ".join(str(value).split()).casefold()


def _identifier(value: Any, *, doi: bool = False) -> str | None:
    text = _text(value)
    if text is None:
        return None
    if not doi:
        return text
    # DOI prefixes are formatting, not different publications.  Keep other
    # identifier strings untouched after whitespace/case normalization.
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    return text.rstrip(".") or None


def _json_key(value: Any) -> str:
    """Stable JSON representation for optional condition dictionaries."""

    if value is None:
        return "null"
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return str(value)


def claim_match_key(claim: Mapping[str, Any] | Any) -> str | None:
    """Return a conservative identity key, excluding value and unit.

    ``match_key`` (or ``dedup_key``) is the explicit escape hatch for repeated
    measurements in one paper.  Otherwise the key uses publication, protein,
    claim type, substrate, endpoint, and conditions.  Value and unit are
    intentionally excluded so a wrong measurement can still be scored for
    value/unit accuracy.  Claims without enough identity information receive
    no key and therefore cannot accidentally match one another.
    """

    data = _as_dict(claim)
    explicit = _first(data, ("match_key", "dedup_key"))
    if explicit is not None:
        return "explicit:" + (_text(explicit) or "")

    publication = _identifier(
        _first(
            data,
            (
                "publication_id",
                "paper_id",
                "document_id",
                "publication_doi",
                "doi",
                "pmcid",
                "pmid",
            ),
        ),
        doi=True,
    )
    protein = _text(
        _first(
            data,
            (
                "protein_id",
                "protein_source_id",
                "protein_uniprot_accession",
                "uniprot_accession",
            ),
        )
    )
    claim_type = _text(_first(data, ("claim_type",))) or "unspecified"
    substrate = _text(_first(data, ("substrate", "substrate_name", "substrate_abbreviation")))
    endpoint = _text(_first(data, ("endpoint", "metric_type", "metric", "analyte")))
    conditions = data.get("conditions")
    content = data.get("content")
    if conditions is None and isinstance(content, Mapping):
        conditions = content.get("conditions")
    if any(value is not None for value in (publication, protein, substrate, endpoint)):
        return "semantic:" + json.dumps(
            [publication, protein, claim_type, substrate, endpoint, _json_key(conditions)],
            separators=(",", ":"),
        )

    # An explicitly assigned ID is enough when no semantic fields are present.
    claim_id = _first(data, ("claim_id", "annotation_id", "id"))
    if claim_id is not None:
        return "id:" + (_text(claim_id) or "")
    return None


def _claim_label(claim: Mapping[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "claim_id": _first(claim, ("claim_id", "annotation_id", "id")),
        "match_key": claim_match_key(claim),
    }


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _unit_key(value: Any) -> str | None:
    if not _present(value):
        return None
    # Whitespace is formatting; case is retained because units such as mM and
    # MM must not be silently conflated.  No chemical/unit conversion is done.
    return " ".join(str(value).split())


def _rate(successes: int, total: int, *, z: float = DEFAULT_Z) -> dict[str, Any]:
    low, high = wilson_interval(successes, total, z=z)
    return {
        "value": (successes / total) if total else None,
        "low": low,
        "high": high,
        "n": total,
        "successes": successes,
        "method": "wilson_score",
    }


def _f1(tp: int, fp: int, fn: int, *, z: float) -> dict[str, Any]:
    denominator = 2 * tp + fp + fn
    numerator = 2 * tp
    result = _rate(numerator, denominator, z=z)
    result["interval_note"] = (
        "Wilson score bounds for the equivalent F1 ratio; F1 is not a "
        "binomial proportion, so this is descriptive rather than a "
        "calibrated F1 confidence interval."
    )
    return result


def score_annotations(
    predicted: Iterable[Any],
    gold: Iterable[Any],
    *,
    value_tolerance: float = 0.0,
    relative_tolerance: float = 0.0,
    z: float = DEFAULT_Z,
) -> dict[str, Any]:
    """Score predicted claims against caller-supplied reviewed gold claims.

    The result contains one-to-one matches, unmatched claims, claim-level
    precision/recall/F1, and unit/value accuracy over matched claims.  Gold
    claims without a unit or finite numeric value are excluded from the
    corresponding accuracy denominator and counted as skipped.  Missing
    predicted values count as incorrect when the gold field is present.
    """

    if value_tolerance < 0 or relative_tolerance < 0:
        raise ValueError("value tolerances must be non-negative")
    if not math.isfinite(value_tolerance) or not math.isfinite(relative_tolerance):
        raise ValueError("value tolerances must be finite")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a positive finite number")

    predicted_claims = [_as_dict(claim) for claim in predicted]
    gold_claims = [_as_dict(claim) for claim in gold]
    predicted_keys = [claim_match_key(claim) for claim in predicted_claims]
    gold_keys = [claim_match_key(claim) for claim in gold_claims]

    predicted_by_key: dict[str, list[int]] = defaultdict(list)
    gold_by_key: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(predicted_keys):
        if key is not None:
            predicted_by_key[key].append(index)
    for index, key in enumerate(gold_keys):
        if key is not None:
            gold_by_key[key].append(index)

    matches: list[dict[str, Any]] = []
    used_predicted: set[int] = set()
    used_gold: set[int] = set()
    # Pair identical explicit claim IDs first within a semantic bucket, then
    # use stable input order.  This keeps repeated measurements deterministic.
    for key in sorted(set(predicted_by_key) | set(gold_by_key)):
        p_indices = predicted_by_key.get(key, [])
        g_indices = gold_by_key.get(key, [])
        for p_index in p_indices:
            p_id = _text(_first(predicted_claims[p_index], ("claim_id", "annotation_id", "id")))
            available = [g for g in g_indices if g not in used_gold]
            same_id = [
                g
                for g in available
                if p_id is not None
                and _text(_first(gold_claims[g], ("claim_id", "annotation_id", "id"))) == p_id
            ]
            if not available:
                break
            g_index = (same_id or available)[0]
            used_predicted.add(p_index)
            used_gold.add(g_index)
            p_claim = predicted_claims[p_index]
            g_claim = gold_claims[g_index]

            gold_unit = _unit_key(_first(g_claim, ("unit", "reported_unit")))
            predicted_unit = _unit_key(_first(p_claim, ("unit", "reported_unit")))
            unit_match = predicted_unit == gold_unit if gold_unit is not None else None

            gold_value = _number(_first(g_claim, ("value", "numeric_value", "reported_value")))
            predicted_value = _number(_first(p_claim, ("value", "numeric_value", "reported_value")))
            value_match = None
            if gold_value is not None:
                value_match = bool(
                    predicted_value is not None
                    and math.isclose(
                        predicted_value,
                        gold_value,
                        rel_tol=relative_tolerance,
                        abs_tol=value_tolerance,
                    )
                )
            matches.append(
                {
                    "predicted_index": p_index,
                    "gold_index": g_index,
                    "predicted_claim_id": _first(p_claim, ("claim_id", "annotation_id", "id")),
                    "gold_claim_id": _first(g_claim, ("claim_id", "annotation_id", "id")),
                    "match_key": key,
                    "unit_match": unit_match,
                    "value_match": value_match,
                }
            )

    unmatched_predicted = [
        _claim_label(claim, index)
        for index, claim in enumerate(predicted_claims)
        if index not in used_predicted
    ]
    unmatched_gold = [
        _claim_label(claim, index)
        for index, claim in enumerate(gold_claims)
        if index not in used_gold
    ]
    tp = len(matches)
    fp = len(unmatched_predicted)
    fn = len(unmatched_gold)

    unit_results = [match["unit_match"] for match in matches if match["unit_match"] is not None]
    value_results = [match["value_match"] for match in matches if match["value_match"] is not None]
    unit_correct = sum(value is True for value in unit_results)
    value_correct = sum(value is True for value in value_results)
    precision = _rate(tp, tp + fp, z=z)
    recall = _rate(tp, tp + fn, z=z)
    f1 = _f1(tp, fp, fn, z=z)
    unit_accuracy = _rate(unit_correct, len(unit_results), z=z)
    value_accuracy = _rate(value_correct, len(value_results), z=z)
    unit_accuracy["skipped"] = len(matches) - len(unit_results)
    value_accuracy["skipped"] = len(matches) - len(value_results)

    return {
        "schema_version": ANNOTATION_SCORE_SCHEMA_VERSION,
        "counts": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "predicted": len(predicted_claims),
            "gold": len(gold_claims),
        },
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "unit_accuracy": unit_accuracy,
        "value_accuracy": value_accuracy,
        "matches": matches,
        "unmatched_predicted": unmatched_predicted,
        "unmatched_gold": unmatched_gold,
        "metadata": {
            "matching": "one_to_one_conservative_claim_identity",
            "value_comparison": {
                "absolute_tolerance": value_tolerance,
                "relative_tolerance": relative_tolerance,
                "unit_conversion": False,
            },
            "gold_labels_created": False,
        },
    }


# A descriptive alias for callers using the longer name from the annotation kit.
score_annotation_claims = score_annotations


__all__ = [
    "ANNOTATION_SCORE_SCHEMA_VERSION",
    "claim_match_key",
    "score_annotation_claims",
    "score_annotations",
]
