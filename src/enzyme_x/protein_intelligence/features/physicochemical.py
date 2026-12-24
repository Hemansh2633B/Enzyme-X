"""Sequence-derived physicochemical descriptors (Phase 2 §4).

Biopython's ``ProtParam`` is used where appropriate; composition-style
features are counted directly (identical arithmetic, no hidden magic).
Every value carries name, unit, computation method, software version,
sequence checksum, and timestamp. Descriptors that cannot be computed
(e.g. ProtParam on a sequence with ambiguous residues) are returned as
``None`` with an explanatory note — never guessed.
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from typing import Any

from enzyme_x.core.enums import FeatureCategory
from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.protein_intelligence.features.registry import get_feature_definition
from enzyme_x.protein_intelligence.sequence.validation import (
    STANDARD_AA,
    normalize_sequence_for_analysis,
    sequence_sha256,
)

FEATURE_SCHEMA_VERSION = "1.0.0"

_HYDROPHOBIC = frozenset("AVILMFWY")
_CHARGED = frozenset("DEKRH")
_POSITIVE = frozenset("KRH")
_NEGATIVE = frozenset("DE")
_AROMATIC = frozenset("FWY")
_POLAR = frozenset("STNQCY")
_NONPOLAR = frozenset("AVILMFWPG")


def _biopython_version() -> str:
    try:
        return importlib_metadata.version("biopython")
    except importlib_metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


class FeatureValue(NormalizedModel):
    """One computed descriptor with full provenance."""

    name: str
    category: FeatureCategory = FeatureCategory.SEQUENCE_DESCRIPTOR
    value: float | None = None
    unit: str | None = None
    method: str
    software: str
    software_version: str
    sequence_sha256: str | None = None
    engineered_at: datetime | None = None
    note: str | None = None


def _fraction(counts: Counter[str], total: int, residues: frozenset[str]) -> float:
    if total == 0:
        return 0.0
    return sum(counts[r] for r in residues) / total


def extract_physicochemical_features(
    sequence: str | None,
    *,
    engineered_at: datetime | None = None,
    include_protparam: bool = True,
) -> list[FeatureValue]:
    """Compute sequence descriptors. Invalid/empty input yields None values.

    The returned list always has a consistent schema (same names/order) so
    exports and regression datasets are reproducible.
    """
    now = engineered_at or datetime.now(UTC)
    normalized = normalize_sequence_for_analysis(sequence)
    digest = sequence_sha256(normalized)
    biopython_version = _biopython_version()

    def make(name: str, value: float | None, note: str | None = None) -> FeatureValue:
        definition = get_feature_definition(name)
        return FeatureValue(
            name=name,
            category=FeatureCategory.SEQUENCE_DESCRIPTOR,
            value=value,
            unit=definition.unit if definition else None,
            method=definition.extraction_method if definition else "direct counting",
            software="biopython"
            if (definition and "ProtParam" in definition.extraction_method)
            else "enzyme-x",
            software_version=biopython_version
            if (definition and "ProtParam" in definition.extraction_method)
            else "1.0.0",
            sequence_sha256=digest,
            engineered_at=now,
            note=note,
        )

    if not normalized:
        names = [
            "sequence_length",
            "fraction_hydrophobic",
            "fraction_charged",
            "fraction_positive",
            "fraction_negative",
            "fraction_aromatic",
            "fraction_polar",
            "fraction_nonpolar",
            "fraction_proline",
            "fraction_glycine",
            "fraction_cysteine",
            "fraction_histidine",
            "distinct_residue_count",
            "sequence_entropy",
            "compression_ratio",
            "low_complexity_fraction",
            "molecular_weight",
            "theoretical_pi",
            "gravy",
            "instability_index",
            "aromaticity",
            "extinction_coefficient_reduced",
            "extinction_coefficient_oxidized",
        ] + [f"aa_fraction_{aa.lower()}" for aa in "ACDEFGHIKLMNPQRSTVWY"]
        return [make(name, None, note="no sequence available") for name in names]

    counts: Counter[str] = Counter(normalized)
    total = len(normalized)
    values: dict[str, float | None] = {}
    notes: dict[str, str] = {}

    values["sequence_length"] = float(total)
    values["fraction_hydrophobic"] = _fraction(counts, total, _HYDROPHOBIC)
    values["fraction_charged"] = _fraction(counts, total, _CHARGED)
    values["fraction_positive"] = _fraction(counts, total, _POSITIVE)
    values["fraction_negative"] = _fraction(counts, total, _NEGATIVE)
    values["fraction_aromatic"] = _fraction(counts, total, _AROMATIC)
    values["fraction_polar"] = _fraction(counts, total, _POLAR)
    values["fraction_nonpolar"] = _fraction(counts, total, _NONPOLAR)
    values["fraction_proline"] = counts.get("P", 0) / total
    values["fraction_glycine"] = counts.get("G", 0) / total
    values["fraction_cysteine"] = counts.get("C", 0) / total
    values["fraction_histidine"] = counts.get("H", 0) / total
    values["distinct_residue_count"] = float(len([r for r in counts if r in STANDARD_AA]))
    entropy = 0.0
    for residue, count in counts.items():
        if residue in STANDARD_AA and count:
            p = count / total
            entropy -= p * math.log(p)
    values["sequence_entropy"] = entropy
    values["compression_ratio"] = len(zlib.compress(normalized.encode("utf-8"))) / total
    window = 12
    if total >= window:
        low = 0
        for start in range(0, total - window + 1):
            if len(set(normalized[start : start + window])) <= 3:
                low += 1
        values["low_complexity_fraction"] = low / (total - window + 1)
    else:
        values["low_complexity_fraction"] = 1.0 if len(set(normalized)) <= 3 else 0.0
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        values[f"aa_fraction_{aa.lower()}"] = counts.get(aa, 0) / total

    protparam_names = [
        "molecular_weight",
        "theoretical_pi",
        "gravy",
        "instability_index",
        "aromaticity",
        "extinction_coefficient_reduced",
        "extinction_coefficient_oxidized",
    ]
    for name in protparam_names:
        values[name] = None
    if include_protparam:
        if set(normalized) <= STANDARD_AA:
            try:
                from Bio.SeqUtils.ProtParam import ProteinAnalysis

                analysis = ProteinAnalysis(normalized)
                values["molecular_weight"] = float(analysis.molecular_weight())
                values["theoretical_pi"] = float(analysis.isoelectric_point())
                values["gravy"] = float(analysis.gravy())
                values["instability_index"] = float(analysis.instability_index())
                values["aromaticity"] = float(analysis.aromaticity())
                reduced, oxidized = analysis.molar_extinction_coefficient()
                values["extinction_coefficient_reduced"] = (
                    float(reduced[0]) if isinstance(reduced, tuple) else float(reduced)
                )  # type: ignore[arg-type]
                values["extinction_coefficient_oxidized"] = (
                    float(oxidized[0]) if isinstance(oxidized, tuple) else float(oxidized)
                )  # type: ignore[arg-type]
            except Exception as exc:  # noqa: BLE001 - descriptor unavailable, never guessed
                for name in protparam_names:
                    notes[name] = f"Biopython ProtParam failed: {exc}"
        else:
            for name in protparam_names:
                notes[name] = (
                    "ProtParam requires standard residues only; sequence contains "
                    "ambiguous/non-standard residues"
                )
    else:
        for name in protparam_names:
            notes[name] = "ProtParam descriptors disabled by caller"

    ordered = [
        "sequence_length",
        "fraction_hydrophobic",
        "fraction_charged",
        "fraction_positive",
        "fraction_negative",
        "fraction_aromatic",
        "fraction_polar",
        "fraction_nonpolar",
        "fraction_proline",
        "fraction_glycine",
        "fraction_cysteine",
        "fraction_histidine",
        "distinct_residue_count",
        "sequence_entropy",
        "compression_ratio",
        "low_complexity_fraction",
        "molecular_weight",
        "theoretical_pi",
        "gravy",
        "instability_index",
        "aromaticity",
        "extinction_coefficient_reduced",
        "extinction_coefficient_oxidized",
    ] + [f"aa_fraction_{aa.lower()}" for aa in "ACDEFGHIKLMNPQRSTVWY"]
    return [make(name, values.get(name), note=notes.get(name)) for name in ordered]


def features_as_dict(features: list[FeatureValue]) -> dict[str, Any]:
    """Tabular view: descriptor name -> value (None preserved)."""
    return {feature.name: feature.value for feature in features}
