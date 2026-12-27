"""Structural feature engine (Sprint 2/3 Phase H).

Turns a stored structure (experimental or predicted) into versioned,
provenance-rich descriptors plus per-residue records:

- structure-level descriptors (coverage, resolved residues, atom count,
  unresolved-region burden, best-chain composition fractions);
- confidence descriptors kept in their own namespace — pLDDT bands for
  predicted models, B-factor summary for experimental structures, never
  blended or compared;
- optional external-tool layers (DSSP secondary structure, FreeSASA
  surface area) merged only when the tools actually ran.

Experimental and predicted structures are never conflated: the
classification is stamped on every descriptor, per-structure schema
versions (``structural-features-v1:<source>:<checksum-prefix>``) keep
feature sets for different structures in different rows, and missing
regions stay missing (never imputed).

Catalytic residues are **not** inferred from geometry alone; this engine
reports structure-derived quantities with explicit methods so downstream
consumers can judge applicability themselves.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enzyme_x.core.enums import FeatureCategory
from enzyme_x.protein_intelligence.features.physicochemical import FeatureValue
from enzyme_x.protein_intelligence.structures.analysis import (
    STRUCTURE_ANALYSIS_VERSION,
    analyze_structure_file,
)

STRUCTURAL_FEATURES_VERSION = "structural-features-v1"
SOFTWARE = "enzyme-x-structural-features"

_HYDROPHOBIC = frozenset("AVILMFYW")
_POSITIVE = frozenset("KRH")
_NEGATIVE = frozenset("DE")
_POLAR = frozenset("STNQCY")


def structural_feature_schema_version(*, source: str, coordinate_checksum: str) -> str:
    """Per-structure schema version (keeps experimental/predicted distinct)."""
    prefix = (coordinate_checksum or "unknown")[:12]
    return f"{STRUCTURAL_FEATURES_VERSION}:{source}:{prefix}"


def _desc(
    name: str,
    value: float | None,
    *,
    category: FeatureCategory,
    unit: str | None,
    method: str,
    software: str,
    software_version: str,
    sequence_sha256: str | None,
    note: str | None = None,
) -> FeatureValue:
    return FeatureValue(
        name=name,
        category=category,
        value=value,
        unit=unit,
        method=method,
        software=software,
        software_version=software_version,
        sequence_sha256=sequence_sha256,
        engineered_at=datetime.now(UTC),
        note=note,
    )


def compute_structural_features(
    *,
    structure_path: str | Path,
    classification: str,
    target_sequence: str,
    sequence_sha256: str | None = None,
    dssp_result: dict[str, Any] | None = None,
    freesasa_result: dict[str, Any] | None = None,
    pae_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute descriptors + residue records for one structure file.

    Pure computation (no DB): ``analyze_structure_file`` does the parsing,
    alignment and confidence summary; this function shapes versioned
    descriptors and merges optional tool layers.
    """
    analysis = analyze_structure_file(
        structure_path,
        target_sequence=target_sequence,
        classification=classification,
        pae_path=pae_path,
    )
    chains = analysis["chains"]
    best = next(c for c in chains if c["chain_id"] == analysis["best_chain"])
    mapping: list[dict[str, Any]] = analysis.get("best_chain_mapping", [])
    confidence: dict[str, Any] = analysis.get("confidence", {}) or {}
    kind = str(analysis.get("confidence_kind") or confidence.get("kind") or "unknown")
    is_predicted = classification.lower() == "predicted"
    sw_version = STRUCTURE_ANALYSIS_VERSION
    descriptors: list[FeatureValue] = []
    warnings: list[str] = []

    def add(
        name: str,
        value: float | None,
        *,
        unit: str | None = None,
        category: FeatureCategory = FeatureCategory.STRUCTURAL_DESCRIPTOR,
        method: str = "structural-feature-engine",
        software: str = SOFTWARE,
        sw: str = STRUCTURAL_FEATURES_VERSION,
        note: str | None = None,
    ) -> None:
        descriptors.append(
            _desc(
                name,
                value,
                category=category,
                unit=unit,
                method=method,
                software=software,
                software_version=sw,
                sequence_sha256=sequence_sha256,
                note=note,
            )
        )

    target_len = len(target_sequence)
    add("structure_resolved_residues", float(best["resolved_residue_count"]), unit="residues")
    add("structure_atom_count", float(best["atom_count"]), unit="atoms")
    add("structure_chain_count", float(len(chains)), unit="chains")
    add(
        "sequence_coverage",
        float(analysis["best_chain_coverage"]),
        unit="fraction",
        note="fraction of target sequence mapped onto the best chain",
    )
    add(
        "sequence_identical_coverage",
        float(analysis["best_chain_identical_coverage"]),
        unit="fraction",
    )
    missing_ranges = best.get("missing_ranges_1based", [])
    missing_count = sum(int(r[1]) - int(r[0]) + 1 for r in missing_ranges)
    add(
        "structure_missing_residue_count",
        float(missing_count),
        unit="residues",
        note=f"unresolved ranges (1-based): {missing_ranges}" if missing_ranges else "none",
    )
    add(
        "structure_unresolved_fraction",
        (missing_count / target_len) if target_len else None,
        unit="fraction",
    )
    if analysis["best_chain_coverage"] < 1.0:
        warnings.append(
            "Best chain does not cover the full sequence; descriptors describe the "
            "resolved/mapped region only (missing regions are not imputed)."
        )

    # Composition of the mapped chain sequence (structure-derived, not sequence-only).
    chain_aas = [str(m.get("chain_aa") or "") for m in mapping]
    total = len(chain_aas) or 1

    def frac(residues: frozenset[str]) -> float:
        return sum(1 for a in chain_aas if a in residues) / total

    add("mapped_hydrophobic_fraction", frac(_HYDROPHOBIC), unit="fraction")
    add("mapped_positive_fraction", frac(_POSITIVE), unit="fraction")
    add("mapped_negative_fraction", frac(_NEGATIVE), unit="fraction")
    add("mapped_polar_fraction", frac(_POLAR), unit="fraction")
    add("mapped_glycine_fraction", frac(frozenset("G")), unit="fraction")
    add("mapped_proline_fraction", frac(frozenset("P")), unit="fraction")

    # Confidence: namespace is kind-specific and never blended with the other.
    conf_names = {
        "mean": f"confidence_{kind}_mean",
        "median": f"confidence_{kind}_median",
        "min": f"confidence_{kind}_min",
        "max": f"confidence_{kind}_max",
    }
    for key, name in conf_names.items():
        value = confidence.get(key)
        add(
            name,
            float(value) if isinstance(value, (int, float)) else None,
            unit="pLDDT (0-100)" if kind == "plddt" else "B-factor (A^2)",
            category=FeatureCategory.STRUCTURAL_CONFIDENCE,
            method=f"analyze_structure_file[{kind}]",
            sw=sw_version,
            note=confidence.get("note"),
        )
    if is_predicted and kind == "plddt":
        for band_key, band_name in (
            ("fraction_lt50", "plddt_fraction_lt50"),
            ("fraction_50_70", "plddt_fraction_50_70"),
            ("fraction_70_90", "plddt_fraction_70_90"),
            ("fraction_gt90", "plddt_fraction_gt90"),
        ):
            value = confidence.get(band_key)
            add(
                band_name,
                float(value) if isinstance(value, (int, float)) else None,
                unit="fraction",
                category=FeatureCategory.STRUCTURAL_CONFIDENCE,
                method="analyze_structure_file[plddt]",
                sw=sw_version,
                note="pLDDT band fraction (predicted-model confidence, not experimental)",
            )

    # Optional DSSP layer.
    ss_by_auth: dict[str, str] = {}
    if dssp_result:
        for residue in dssp_result.get("residues", []):
            auth = residue.get("auth_seq_id")
            if auth is not None:
                ss_by_auth[str(auth)] = str(residue.get("secondary_structure") or "C")
        add(
            "dssp_helix_fraction",
            _f(dssp_result.get("helix_fraction")),
            unit="fraction",
            method="mkdssp",
            software="DSSP (external)",
            sw="external",
            note="secondary-structure assignment by DSSP; GPL-3.0 binary invoked as subprocess",
        )
        add(
            "dssp_sheet_fraction",
            _f(dssp_result.get("sheet_fraction")),
            unit="fraction",
            method="mkdssp",
            software="DSSP (external)",
            sw="external",
        )
        add(
            "dssp_coil_fraction",
            _f(dssp_result.get("coil_fraction")),
            unit="fraction",
            method="mkdssp",
            software="DSSP (external)",
            sw="external",
        )

    # Optional FreeSASA layer.
    if freesasa_result:
        add(
            "sasa_total",
            _f(freesasa_result.get("total_area")),
            unit="angstrom^2",
            method="freesasa",
            software="FreeSASA (external)",
            sw="external",
            note="solvent-accessible surface area of the deposited coordinates",
        )
        add(
            "sasa_mean_relative",
            _f(freesasa_result.get("mean_rel_area")),
            unit="fraction",
            method="freesasa",
            software="FreeSASA (external)",
            sw="external",
        )

    # PAE summary (predicted only, when a PAE sidecar was supplied).
    pae = analysis.get("pae_summary")
    if pae and pae.get("available"):
        add(
            "pae_mean",
            _f(pae.get("mean_pae")),
            unit="angstrom",
            category=FeatureCategory.STRUCTURAL_CONFIDENCE,
            method="analyze_structure_file[pae]",
            sw=sw_version,
            note="mean predicted aligned error (not an experimental error)",
        )

    # Per-residue records (mapped residues; SS/SASA merged when available).
    sasa_by_auth: dict[str, Any] = {}
    if freesasa_result:
        for residue in freesasa_result.get("per_residue", []):
            num = residue.get("residue_number")
            if num is not None:
                sasa_by_auth[str(num)] = residue.get("rel_area")
    residue_records: list[dict[str, Any]] = []
    for entry in mapping:
        auth = str(entry.get("auth_seq_id")) if entry.get("auth_seq_id") is not None else None
        residue_records.append(
            {
                "sequence_position": entry.get("sequence_position"),
                "aa": entry.get("chain_aa"),
                "target_aa": entry.get("target_aa"),
                "identical": entry.get("identical"),
                "auth_seq_id": entry.get("auth_seq_id"),
                "insertion_code": entry.get("insertion_code"),
                "confidence": entry.get("ca_b_factor"),
                "confidence_kind": kind,
                "secondary_structure": ss_by_auth.get(auth) if auth else None,
                "relative_asa": sasa_by_auth.get(auth) if auth else None,
            }
        )
    if dssp_result and ss_by_auth:
        matched = sum(1 for r in residue_records if r["secondary_structure"] is not None)
        if matched < len(residue_records):
            warnings.append(
                f"DSSP secondary structure matched {matched}/{len(residue_records)} mapped "
                "residues by author numbering; unmatched residues keep SS=null (never guessed)."
            )

    return {
        "feature_engine_version": STRUCTURAL_FEATURES_VERSION,
        "analysis_version": STRUCTURE_ANALYSIS_VERSION,
        "classification": classification,
        "confidence_kind": kind,
        "best_chain": analysis["best_chain"],
        "coverage": analysis["best_chain_coverage"],
        "identical_coverage": analysis["best_chain_identical_coverage"],
        "descriptors": [d.model_dump(mode="json") for d in descriptors],
        "descriptor_values": {d.name: d.value for d in descriptors},
        "residues": residue_records,
        "missing_ranges_1based": missing_ranges,
        "warnings": warnings,
        "tools_used": {
            "dssp": bool(dssp_result),
            "freesasa": bool(freesasa_result),
            "gnus": "DSSP/FreeSASA are external binaries; present only when they ran",
        },
        "scientific_notes": [
            (
                "Structural descriptors are computed from coordinates; "
                "they are not experimental measurements."
            ),
            (
                "Confidence namespace is "
                + ("pLDDT (predicted)" if kind == "plddt" else "experimental B-factor")
                + "; it is never compared across kinds."
            ),
            "Catalytic competence cannot be inferred from geometry/composition alone.",
        ],
    }


def _f(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def feature_artifact_payload(
    *,
    protein_id: str,
    sequence_sha256: str | None,
    schema_version: str,
    structure_source: str,
    external_id: str,
    coordinate_checksum: str,
    classification: str,
    computed: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Serialize the artifact deterministically; return (text, payload)."""
    payload: dict[str, Any] = {
        "protein_id": protein_id,
        "sequence_sha256": sequence_sha256,
        "feature_schema_version": schema_version,
        "category": FeatureCategory.STRUCTURAL_DESCRIPTOR.value,
        "structure": {
            "source": structure_source,
            "external_id": external_id,
            "coordinate_checksum_sha256": coordinate_checksum,
            "classification": classification,
        },
        "computed_at": datetime.now(UTC).isoformat(),
        "features": computed["descriptors"],
        "residues": computed["residues"],
        "summary": {
            "coverage": computed["coverage"],
            "identical_coverage": computed["identical_coverage"],
            "confidence_kind": computed["confidence_kind"],
            "descriptor_values": computed["descriptor_values"],
            "warnings": computed["warnings"],
            "tools_used": computed["tools_used"],
            "scientific_notes": computed["scientific_notes"],
        },
    }
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    return text, payload


def feature_artifact_checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
