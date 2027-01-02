"""Offline static geometry, motif, and reference-match fixtures.

All inputs are explicit.  Coordinates must be supplied under known atom keys;
motif patterns and family reference sequences must be supplied by the caller.
No catalytic residue is inferred from geometry, and no family is assigned from
a sequence alone.  Real structure retrieval and family enrichment remain behind
the Phase-3 live-environment gates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from enzyme_x.prediction.splits.clustering import alignment_identity, kmer_jaccard, kmer_set
from enzyme_x.protein_intelligence.sequence.validation import normalize_sequence_for_analysis
from enzyme_x.simulation.schemas import PROVENANCE_RECORD_TYPE

STATIC_FEATURE_SCHEMA_VERSION = "static-features/1"


def _point(value: Sequence[float], name: str) -> tuple[float, float, float]:
    try:
        point = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"coordinate {name!r} must contain three numbers") from exc
    if len(point) != 3 or not all(math.isfinite(item) for item in point):
        raise ValueError(f"coordinate {name!r} must contain three finite numbers")
    return point  # type: ignore[return-value]


def _distance(first: Sequence[float], second: Sequence[float]) -> float:
    a = _point(first, "first")
    b = _point(second, "second")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def geometry_features(
    coordinates: Mapping[str, Sequence[float]],
    *,
    ser_og: str,
    his_ne2: str,
    asp_od2: str,
    oxyanion_atoms: Sequence[str] = (),
    oxyanion_donors: Sequence[str] = (),
) -> dict[str, Any]:
    """Measure distances between explicitly selected atoms.

    Missing atom keys produce masked features and a ``missing_atoms`` list.
    Malformed coordinates raise instead of being silently converted to zero.
    """

    required = {"ser_og": ser_og, "his_ne2": his_ne2, "asp_od2": asp_od2}
    missing = [key for key in required.values() if key not in coordinates]
    if list(oxyanion_atoms) or list(oxyanion_donors):
        missing.extend(key for key in [*oxyanion_atoms, *oxyanion_donors] if key not in coordinates)
    names = (
        "ser_his_distance_angstrom",
        "his_asp_distance_angstrom",
        "ser_asp_distance_angstrom",
        "oxyanion_hole.distance_angstrom",
    )
    features: dict[str, float | None] = dict.fromkeys(names)
    if ser_og in coordinates and his_ne2 in coordinates:
        features["ser_his_distance_angstrom"] = _distance(coordinates[ser_og], coordinates[his_ne2])
    if his_ne2 in coordinates and asp_od2 in coordinates:
        features["his_asp_distance_angstrom"] = _distance(
            coordinates[his_ne2], coordinates[asp_od2]
        )
    if ser_og in coordinates and asp_od2 in coordinates:
        features["ser_asp_distance_angstrom"] = _distance(coordinates[ser_og], coordinates[asp_od2])
    if (
        oxyanion_atoms
        and oxyanion_donors
        and all(key in coordinates for key in [*oxyanion_atoms, *oxyanion_donors])
    ):
        features["oxyanion_hole.distance_angstrom"] = min(
            _distance(coordinates[acceptor], coordinates[donor])
            for acceptor in oxyanion_atoms
            for donor in oxyanion_donors
        )
    availability = {name: features[name] is not None for name in names}
    return {
        "schema_version": STATIC_FEATURE_SCHEMA_VERSION,
        "record_type": PROVENANCE_RECORD_TYPE,
        "features": features,
        "availability": availability,
        "masks": {name: not available for name, available in availability.items()},
        "missing_atoms": sorted(set(missing)),
        "metadata": {
            "residue_selection": "explicit_coordinate_keys",
            "catalytic_residues_inferred": False,
            "experimental_validation": False,
        },
    }


def find_sequence_motifs(sequence: str | None, motifs: Mapping[str, str]) -> dict[str, list[int]]:
    """Find overlapping exact motifs; ``X`` is an explicit one-residue wildcard.

    Returned positions are 1-based.  No motif is invented when the caller does
    not provide a pattern.
    """

    normalized = normalize_sequence_for_analysis(sequence) or ""
    result: dict[str, list[int]] = {}
    for name, pattern in sorted(motifs.items()):
        pattern = pattern.upper()
        if not pattern or any(
            char != "X" and char not in "ACDEFGHIKLMNPQRSTVWY" for char in pattern
        ):
            raise ValueError(f"motif {name!r} must use amino-acid letters or X wildcard")
        positions: list[int] = []
        if normalized:
            for index in range(len(normalized) - len(pattern) + 1):
                window = normalized[index : index + len(pattern)]
                if all(
                    expected == "X" or expected == observed
                    for expected, observed in zip(pattern, window, strict=True)
                ):
                    positions.append(index + 1)
        result[name] = positions
    return result


def motif_feature_set(sequence: str | None, motifs: Mapping[str, str]) -> dict[str, Any]:
    """Convert supplied motif patterns to count features plus position metadata."""

    positions = find_sequence_motifs(sequence, motifs)
    available = normalize_sequence_for_analysis(sequence) is not None
    return {
        "schema_version": STATIC_FEATURE_SCHEMA_VERSION,
        "record_type": PROVENANCE_RECORD_TYPE,
        "features": {
            name: float(len(items)) if available else None for name, items in positions.items()
        },
        "availability": dict.fromkeys(positions, available),
        "masks": dict.fromkeys(positions, not available),
        "metadata": {
            "positions_1based": positions,
            "wildcard": "X",
            "experimental_validation": False,
        },
    }


def family_reference_matches(
    sequence: str | None,
    references: Mapping[str, str],
    *,
    threshold: float = 0.95,
) -> dict[str, Any]:
    """Report reference matches without assigning a family label.

    Global alignment identity is used when Biopython is available; otherwise
    5-mer Jaccard is reported explicitly.  Empty references yield
    ``insufficient_data``, never an invented family.
    """

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between zero and one")
    normalized = normalize_sequence_for_analysis(sequence)
    usable_references = {
        label: reference
        for label, reference in references.items()
        if normalize_sequence_for_analysis(reference)
    }
    if not normalized or not usable_references:
        return {
            "schema_version": STATIC_FEATURE_SCHEMA_VERSION,
            "record_type": PROVENANCE_RECORD_TYPE,
            "status": "insufficient_data",
            "matches": [],
            "metadata": {"experimental_validation": False},
        }
    matches: list[dict[str, Any]] = []
    methods: set[str] = set()
    for label, reference in sorted(usable_references.items()):
        identity = alignment_identity(normalized, reference)
        if identity is None:
            identity = kmer_jaccard(kmer_set(normalized), kmer_set(reference))
            method = "kmer5_jaccard"
        else:
            method = "global_alignment_identity"
        methods.add(method)
        if identity >= threshold:
            matches.append({"reference": label, "identity": float(identity), "method": method})
    matches.sort(key=lambda item: (-item["identity"], item["reference"]))
    return {
        "schema_version": STATIC_FEATURE_SCHEMA_VERSION,
        "record_type": PROVENANCE_RECORD_TYPE,
        "status": "matches" if matches else "no_matches",
        "threshold": threshold,
        "matches": matches,
        "metadata": {
            "identity_methods": sorted(methods),
            "family_assignment": False,
            "experimental_validation": False,
        },
    }


__all__ = [
    "STATIC_FEATURE_SCHEMA_VERSION",
    "family_reference_matches",
    "find_sequence_motifs",
    "geometry_features",
    "motif_feature_set",
]
