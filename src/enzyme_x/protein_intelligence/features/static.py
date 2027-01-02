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
STATIC_GEOMETRY_NAMES = (
    "ser_his_distance_angstrom",
    "his_asp_distance_angstrom",
    "ser_asp_distance_angstrom",
    "oxyanion_hole.distance_angstrom",
)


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


def build_static_feature_set(
    sequence: str | None,
    *,
    coordinates: Mapping[str, Sequence[float]] | None = None,
    motifs: Mapping[str, str] | None = None,
    atom_selection: Mapping[str, Any] | None = None,
    references: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one explicit static-geometry/motif feature payload.

    Catalytic atom names are never inferred.  A caller that supplies an atom
    selection must name SER OG, HIS NE2 and ASP OD2; otherwise geometry is
    reported as unavailable rather than guessed.  Motif patterns and family
    references are likewise caller-supplied.  The reference-match result is
    provenance metadata, not a family assignment or a model feature.
    """

    supplied_metadata = dict(metadata or {})
    if supplied_metadata.get("experimental_validation") is True:
        raise ValueError("static fixture cannot be marked experimentally validated")
    motif_map = dict(motifs or {})
    motif_payload = motif_feature_set(sequence, motif_map)
    geometry_names = list(STATIC_GEOMETRY_NAMES)
    geometry: dict[str, Any]
    if atom_selection is None:
        geometry = {
            "features": dict.fromkeys(geometry_names),
            "availability": dict.fromkeys(geometry_names, False),
            "masks": dict.fromkeys(geometry_names, True),
            "missing_atoms": [],
        }
    else:
        required = ("ser_og", "his_ne2", "asp_od2")
        missing_selection = [key for key in required if not atom_selection.get(key)]
        if missing_selection:
            raise ValueError(
                "atom_selection must explicitly provide " + ", ".join(missing_selection)
            )
        geometry = geometry_features(
            coordinates or {},
            ser_og=str(atom_selection["ser_og"]),
            his_ne2=str(atom_selection["his_ne2"]),
            asp_od2=str(atom_selection["asp_od2"]),
            oxyanion_atoms=list(atom_selection.get("oxyanion_atoms") or ()),
            oxyanion_donors=list(atom_selection.get("oxyanion_donors") or ()),
        )

    features: dict[str, float | None] = {}
    availability: dict[str, bool] = {}
    masks: dict[str, bool] = {}
    for name in geometry_names:
        key = f"geometry.{name}"
        features[key] = geometry["features"].get(name)
        availability[key] = bool(geometry["availability"].get(name, False))
        masks[key] = not availability[key]
    for name in sorted(motif_payload["features"]):
        key = f"motif.{name}.count"
        features[key] = motif_payload["features"][name]
        availability[key] = bool(motif_payload["availability"].get(name, False))
        masks[key] = not availability[key]

    reference_payload = None
    if references is not None:
        reference_payload = family_reference_matches(sequence, references)
    return {
        "schema_version": STATIC_FEATURE_SCHEMA_VERSION,
        "record_type": PROVENANCE_RECORD_TYPE,
        "features": features,
        "availability": availability,
        "masks": masks,
        "feature_names": list(features),
        "metadata": {
            **supplied_metadata,
            "geometry_missing_atoms": geometry.get("missing_atoms", []),
            "motif_positions_1based": motif_payload["metadata"]["positions_1based"],
            "catalytic_residues_inferred": False,
            "family_reference_matches": reference_payload,
            "experimental_validation": False,
        },
        "provenance": {
            "record_type": PROVENANCE_RECORD_TYPE,
            "experimental_validation": False,
            "source": "explicit_fixture",
        },
    }


def static_row_features(extraction: Mapping[str, Any]) -> dict[str, Any]:
    """Project a static payload into dataset-row values and explicit masks.

    Only values marked available and not missing are exposed.  The flags stay
    in row metadata and are never assembled as model inputs.  Invalid or
    contradictory payloads raise instead of being silently zero-filled.
    """

    if extraction.get("record_type") != PROVENANCE_RECORD_TYPE:
        raise ValueError("static row requires computational_prediction provenance")
    provenance = extraction.get("provenance") or {}
    if provenance.get("record_type", PROVENANCE_RECORD_TYPE) != PROVENANCE_RECORD_TYPE:
        raise ValueError("static provenance has a non-computational record type")
    if isinstance(provenance, dict) and provenance.get("experimental_validation") is True:
        raise ValueError("static output cannot be experimentally validated")
    features = extraction.get("features") or {}
    availability = extraction.get("availability") or {}
    masks = extraction.get("masks") or {}
    names = list(extraction.get("feature_names") or features.keys())
    result: dict[str, Any] = {
        "static_feature_names": names,
        "static_record_type": PROVENANCE_RECORD_TYPE,
    }
    for name in names:
        key = f"static_{name}"
        value = features.get(name)
        available = availability.get(name, False)
        missing = masks.get(name, not available)
        if not isinstance(available, bool) or not isinstance(missing, bool):
            raise ValueError(f"static feature {name!r} requires boolean availability/mask flags")
        if available == missing:
            raise ValueError(f"static feature {name!r} has contradictory availability/mask flags")
        present = available and not missing
        if present:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"available static feature {name!r} must be finite numeric")
            result[key] = float(value)
        else:
            if value is not None:
                raise ValueError(f"unavailable static feature {name!r} must have value=None")
            result[key] = None
        result[f"static_available_{name}"] = present
        result[f"static_missing_{name}"] = not present
    return result


def static_feature_names(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the union of static schema names carried by dataset rows."""

    names: set[str] = set()
    for row in rows:
        structure = row.get("structure") or {}
        declared = structure.get("static_feature_names") or []
        if isinstance(declared, (list, tuple)):
            names.update(str(name) for name in declared)
        # A small compatibility fallback for hand-built rows.  Provenance and
        # flags are deliberately excluded from this numeric feature namespace.
        names.update(
            key[len("static_") :]
            for key in structure
            if isinstance(key, str)
            and key.startswith("static_")
            and not key.startswith(
                ("static_available_", "static_missing_", "static_record_type", "static_provenance")
            )
            and key != "static_feature_names"
        )
    return sorted(names)


__all__ = [
    "STATIC_FEATURE_SCHEMA_VERSION",
    "STATIC_GEOMETRY_NAMES",
    "build_static_feature_set",
    "family_reference_matches",
    "find_sequence_motifs",
    "geometry_features",
    "motif_feature_set",
    "static_feature_names",
    "static_row_features",
]
