"""Relative activity against a reference enzyme (WP2b): a new governed target.

Most PET-hydrolase papers report activity *relative to a reference* in the same experiment
("IsPETase WT = 100 %"). Those numbers are only comparable inside the publication + assay +
condition block that produced them, so they are a different target from an absolute concentration —
never merged into `tpa_release`.

Rules implemented here (and tested):

* the reference is resolved **by sequence**, not by name: a configured reference matches a block
  member only when sequence identity clears the threshold (default 0.95, i.e. the same protein);
  the method and the identity actually achieved are recorded on every row;
* a block is ``(publication, assay method, normalised conditions)``; a row with no resolved
  reference in its block is **refused** (``no_reference_in_block``), never given a guessed
  denominator;
* the reference value must be a single measurement in the block; a tie or a missing reference value
  is refused (``ambiguous_reference_value`` / ``missing_reference_value``);
* outputs carry the reference label, its accession, the identity, the method and the block key, so a
  reviewer can check one row by hand.

Reference list is configuration, not code: ``relative_activity_references`` in settings (list of
``{"label": ..., "accession": ..., "sequence": ...}``) — e.g. IsPETase WT, LCC-ICCG, PHL7. It ships
empty: no sequence was invented here, and an empty list means "nothing resolves", which is exactly
what the report says.

Phase-4 deprecation: this module has no production builder/CLI caller and its
live relative-activity target is BLOCKED_LIVE under WP0.  It is retained only
for the existing offline contract tests; do not use it to create or merge a
real dataset target until WP4 supplies a verified corpus and governed references.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from enzyme_x.prediction.splits.clustering import alignment_identity, kmer_jaccard


@dataclass(frozen=True)
class Reference:
    label: str
    accession: str | None = None
    sequence: str | None = None
    notes: str = ""


@dataclass(slots=True)
class RelativeRow:
    row_key: str
    value: float
    block_key: str
    reference_label: str | None = None
    reference_accession: str | None = None
    reference_identity: float | None = None
    identity_method: str | None = None
    relative_value: float | None = None
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "row_key": self.row_key,
            "value": self.value,
            "block_key": self.block_key,
            "reference_label": self.reference_label,
            "reference_accession": self.reference_accession,
            "reference_identity": (
                round(self.reference_identity, 4) if self.reference_identity is not None else None
            ),
            "identity_method": self.identity_method,
            "relative_value": (
                round(self.relative_value, 6) if self.relative_value is not None else None
            ),
            "reason": self.reason,
        }


@dataclass(slots=True)
class RelativeActivityReport:
    rows: list[RelativeRow] = field(default_factory=list)
    blocks: int = 0
    refused_by_reason: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "enzyme-x.relative-activity/1",
            "blocks": self.blocks,
            "rows": [row.as_dict() for row in self.rows],
            "refused_by_reason": self.refused_by_reason,
            "usable": sum(1 for row in self.rows if row.relative_value is not None),
        }

    def rows_for_target(self) -> list[dict[str, Any]]:
        """Rows with a computed relative value, in the shape a dataset builder consumes."""

        return [
            {
                "row_key": row.row_key,
                "relative_activity": row.relative_value,
                "block_key": row.block_key,
                "reference_label": row.reference_label,
                "reference_identity": row.reference_identity,
                "identity_method": row.identity_method,
            }
            for row in self.rows
            if row.relative_value is not None
        ]


def _identity(sequence_a: str | None, sequence_b: str | None) -> tuple[float | None, str | None]:
    if not sequence_a or not sequence_b:
        return None, None
    identity = alignment_identity(sequence_a, sequence_b)
    if identity is not None:
        return float(identity), "global_alignment_identity"
    return float(kmer_jaccard(_kmer_set(sequence_a), _kmer_set(sequence_b))), "kmer5_jaccard"


def _kmer_set(sequence: str, k: int = 5) -> set[str]:
    text = sequence.strip().upper()
    return {text[i : i + k] for i in range(max(0, len(text) - k + 1))}


def resolve_reference(
    sequence: str | None,
    references: list[Reference],
    *,
    min_identity: float = 0.95,
) -> tuple[Reference | None, float | None, str | None]:
    """Best reference above ``min_identity`` (sequence identity, never a name match)."""

    best: tuple[Reference, float, str] | None = None
    for reference in references:
        identity, method = _identity(sequence, reference.sequence)
        if identity is None or identity < min_identity:
            continue
        if best is None or identity > best[1]:
            best = (reference, identity, method or "unknown_method")
    if best is None:
        return None, None, None
    return best


def compute_relative_activity(
    rows: list[dict[str, Any]],
    references: list[Reference],
    *,
    min_identity: float = 0.95,
    exact_identity: float = 0.999,
) -> RelativeActivityReport:
    """Compute value / reference value inside each publication+assay+condition block.

    The denominator is the block's **exact** reference measurement (sequence identity ≈ 1 to a
    configured reference). Variants are divided by it; a block with no exact reference is refused
    (``no_reference_in_block``) rather than dividing by the nearest relative.

    ``rows`` need: ``row_key``, ``value``, ``sequence``, ``publication_id``, ``assay_method`` and
    ``conditions`` (a dict; only its present keys participate in the block key).
    """

    report = RelativeActivityReport()
    blocks: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        conditions = row.get("conditions") or {}
        condition_key = "|".join(f"{key}={conditions[key]}" for key in sorted(conditions))
        block_key = (
            f"{row.get('publication_id') or 'unknown_publication'}"
            f"::{row.get('assay_method') or 'unknown_assay'}"
            f"::{condition_key}"
        )
        blocks.setdefault(block_key, []).append(row)
    report.blocks = len(blocks)

    def refuse(reason: str) -> None:
        report.refused_by_reason[reason] = report.refused_by_reason.get(reason, 0) + 1

    for block_key, block_rows in blocks.items():
        # 1. Which reference does each row look like, and is it the reference itself?
        matches: dict[str, tuple[Reference, float, str]] = {}
        exact: dict[str, list[dict[str, Any]]] = {}
        for row in block_rows:
            reference, identity, method = resolve_reference(
                row.get("sequence"), references, min_identity=min_identity
            )
            if reference is None:
                continue
            matches[str(row["row_key"])] = (reference, identity or 0.0, method or "")
            if identity is not None and identity >= exact_identity:
                exact.setdefault(reference.label, []).append(row)

        # 2. Denominator per reference label from the exact measurements only.
        denominators: dict[str, float] = {}
        ambiguous: set[str] = set()
        for label, reference_rows in exact.items():
            values = {
                round(float(row["value"]), 9)
                for row in reference_rows
                if row.get("value") is not None
            }
            if len(values) > 1:
                ambiguous.add(label)
            elif values:
                denominators[label] = values.pop()

        for row in block_rows:
            row_key = str(row["row_key"])
            try:
                value = float(row["value"])
            except (KeyError, TypeError, ValueError):
                report.rows.append(
                    RelativeRow(
                        row_key=row_key,
                        value=float("nan"),
                        block_key=block_key,
                        reason="non_numeric_value",
                    )
                )
                refuse("non_numeric_value")
                continue

            match = matches.get(row_key)
            if match is None:
                report.rows.append(
                    RelativeRow(
                        row_key=row_key,
                        value=value,
                        block_key=block_key,
                        reason="no_reference_in_block",
                    )
                )
                refuse("no_reference_in_block")
                continue
            reference, identity, method = match

            if reference.label in ambiguous:
                report.rows.append(
                    RelativeRow(
                        row_key=row_key,
                        value=value,
                        block_key=block_key,
                        reference_label=reference.label,
                        reference_accession=reference.accession,
                        reference_identity=identity,
                        identity_method=method,
                        reason="ambiguous_reference_value",
                    )
                )
                refuse("ambiguous_reference_value")
                continue
            denominator = denominators.get(reference.label)
            if denominator is None:
                report.rows.append(
                    RelativeRow(
                        row_key=row_key,
                        value=value,
                        block_key=block_key,
                        reference_label=reference.label,
                        reference_accession=reference.accession,
                        reference_identity=identity,
                        identity_method=method,
                        reason="no_reference_in_block",
                    )
                )
                refuse("no_reference_in_block")
                continue
            if denominator == 0:
                report.rows.append(
                    RelativeRow(
                        row_key=row_key,
                        value=value,
                        block_key=block_key,
                        reference_label=reference.label,
                        reference_accession=reference.accession,
                        reference_identity=identity,
                        identity_method=method,
                        reason="zero_reference_value",
                    )
                )
                refuse("zero_reference_value")
                continue
            report.rows.append(
                RelativeRow(
                    row_key=row_key,
                    value=value,
                    block_key=block_key,
                    reference_label=reference.label,
                    reference_accession=reference.accession,
                    reference_identity=identity,
                    identity_method=method,
                    relative_value=value / denominator,
                )
            )
    return report


def references_from_settings(settings: Any) -> list[Reference]:
    """Load the configured reference list (empty by default — nothing is assumed)."""

    raw = getattr(settings, "relative_activity_references", None) or []
    references: list[Reference] = []
    for item in raw:
        if isinstance(item, dict) and item.get("label"):
            references.append(
                Reference(
                    label=str(item["label"]),
                    accession=item.get("accession"),
                    sequence=item.get("sequence"),
                    notes=str(item.get("notes", "")),
                )
            )
    return references
