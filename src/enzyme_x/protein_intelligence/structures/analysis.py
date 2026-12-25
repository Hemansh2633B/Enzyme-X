"""Lightweight structural analysis (Phase 2 §8) using Biopython only.

* Chains are extracted from PDB/mmCIF (first model).
* Structural residues are mapped to the target sequence with an explicit
  global pairwise alignment — residue numbering is never assumed to match.
* Unresolved/missing regions are preserved as ranges.
* AlphaFold pLDDT (stored in the B-factor column of predicted models) is
  summarized as *confidence*; experimental B-factors are summarized in a
  separate namespace and never compared against pLDDT.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import StructureError
from enzyme_x.protein_intelligence.sequence.validation import normalize_sequence_for_analysis

STRUCTURE_ANALYSIS_VERSION = "1.0.0"


def _three_to_one(resname: str) -> str:
    try:
        from Bio.Data.IUPACData import protein_letters_3to1

        return protein_letters_3to1.get(resname.capitalize(), "X")
    except Exception:  # noqa: BLE001
        return "X"


def parse_structure_chains(path: str | Path) -> list[dict[str, Any]]:
    """Parse chains from a PDB/mmCIF file (first model only)."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    try:
        from Bio.PDB import MMCIFParser, PDBParser

        parser: Any
        if suffix in {".cif", ".mmcif"}:
            parser = MMCIFParser(QUIET=True)
        elif suffix in {".pdb", ".ent"}:
            parser = PDBParser(QUIET=True)
        else:
            raise StructureError(f"unsupported structure format for {file_path}")
        structure = parser.get_structure("structure", str(file_path))
    except StructureError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise StructureError(f"could not parse structure file {file_path}: {exc}") from exc

    models = list(structure)
    if not models:
        return []
    model = models[0]
    chains: list[dict[str, Any]] = []
    for chain in model:
        residues: list[dict[str, Any]] = []
        sequence_chars: list[str] = []
        atom_count = 0
        for residue in chain:
            if residue.id[0] != " ":
                continue  # hetero/water
            atoms = list(residue.get_atoms())
            atom_count += len(atoms)
            aa = _three_to_one(residue.get_resname())
            sequence_chars.append(aa)
            b_factors = [float(atom.get_bfactor()) for atom in atoms]
            ca_b = float(residue["CA"].get_bfactor()) if "CA" in residue else None
            residues.append(
                {
                    "auth_seq_id": residue.id[1],
                    "insertion_code": (residue.id[2] or "").strip(),
                    "resname": residue.get_resname(),
                    "aa": aa,
                    "b_factor_mean": statistics.fmean(b_factors) if b_factors else None,
                    "ca_b_factor": ca_b,
                    "has_ca": "CA" in residue,
                }
            )
        chains.append(
            {
                "chain_id": chain.id,
                "sequence": "".join(sequence_chars),
                "residues": residues,
                "atom_count": atom_count,
                "resolved_residue_count": len(residues),
            }
        )
    return chains


def _merge_ranges(positions: list[int]) -> list[list[int]]:
    if not positions:
        return []
    ranges: list[list[int]] = []
    start = prev = positions[0]
    for pos in positions[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        ranges.append([start, prev])
        start = prev = pos
    ranges.append([start, prev])
    return ranges  # 0-based inclusive, documented in records


def map_chain_to_sequence(
    target: str, chain_sequence: str, residues: list[dict[str, Any]]
) -> dict[str, Any]:
    """Globally align a parsed chain sequence onto the target sequence."""
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner(mode="global", match_score=2.0, mismatch_score=-1.0)
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -1.0
    target = normalize_sequence_for_analysis(target) or ""
    chain_sequence = normalize_sequence_for_analysis(chain_sequence) or ""
    mapping: list[dict[str, Any]] = []
    if target and chain_sequence:
        alignment = aligner.align(target, chain_sequence)[0]
        coordinates = alignment.coordinates
        chain_index = 0
        for segment in range(len(coordinates[0]) - 1):
            t_start, t_end = int(coordinates[0][segment]), int(coordinates[0][segment + 1])
            c_start, c_end = int(coordinates[1][segment]), int(coordinates[1][segment + 1])
            if t_end <= t_start or c_end <= c_start:
                continue
            for offset in range(t_end - t_start):
                t_pos = t_start + offset
                c_pos = c_start + offset
                if c_pos < len(residues):
                    residue = residues[c_pos]
                    mapping.append(
                        {
                            "sequence_position": t_pos + 1,  # 1-based for humans
                            "target_aa": target[t_pos],
                            "chain_aa": chain_sequence[c_pos],
                            "identical": target[t_pos] == chain_sequence[c_pos],
                            "chain_id": residue.get("_chain_id"),
                            "auth_seq_id": residue.get("auth_seq_id"),
                            "insertion_code": residue.get("insertion_code"),
                            "ca_b_factor": residue.get("ca_b_factor"),
                        }
                    )
                chain_index += 1
    mapped_positions = {entry["sequence_position"] for entry in mapping}
    missing = [pos for pos in range(1, len(target) + 1) if pos not in mapped_positions]
    identical = sum(1 for entry in mapping if entry["identical"])
    return {
        "mapping": mapping,
        "mapped_residue_count": len(mapping),
        "identical_residue_count": identical,
        "missing_positions_1based_ranges": _merge_ranges(missing),
        "coverage": (len(mapped_positions) / len(target)) if target else 0.0,
        "identical_coverage": (identical / len(target)) if target else 0.0,
    }


def summarize_confidence(values: list[float], kind: str) -> dict[str, Any]:
    """kind: 'plddt' (AlphaFold) or 'bfactor' (experimental) — namespaces differ."""
    if not values:
        return {"kind": kind, "count": 0}
    summary: dict[str, Any] = {
        "kind": kind,
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }
    if kind == "plddt":
        total = len(values)
        summary["fraction_lt50"] = sum(1 for v in values if v < 50) / total
        summary["fraction_50_70"] = sum(1 for v in values if 50 <= v < 70) / total
        summary["fraction_70_90"] = sum(1 for v in values if 70 <= v < 90) / total
        summary["fraction_gt90"] = sum(1 for v in values if v >= 90) / total
        summary["note"] = (
            "pLDDT is predicted-model confidence, not an experimental B-factor or resolution."
        )
    else:
        summary["note"] = "Experimental B-factors; not comparable to AlphaFold pLDDT."
    return summary


def low_confidence_regions(
    per_position: dict[int, float], *, threshold: float = 50.0
) -> list[list[int]]:
    low = sorted(pos for pos, value in per_position.items() if value < threshold)
    return _merge_ranges(low)


def summarize_pae(path: str | Path) -> dict[str, Any]:
    """Summarize an AlphaFold PAE JSON (matrix) without fabricating values."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    matrix = data.get("predicted_aligned_error") if isinstance(data, dict) else data
    if not isinstance(matrix, list) or not matrix or not isinstance(matrix[0], list):
        return {"available": False, "note": "PAE payload had no matrix"}
    flat = [float(v) for row in matrix for v in row]
    return {
        "available": True,
        "shape": [len(matrix), len(matrix[0])],
        "mean_pae": statistics.fmean(flat),
        "max_pae": max(flat),
        "note": "PAE values are predicted aligned errors (Angstrom), not experimental errors.",
    }


def analyze_structure_file(
    path: str | Path,
    *,
    target_sequence: str,
    classification: str,
    pae_path: str | Path | None = None,
) -> dict[str, Any]:
    """Full per-chain analysis + best-chain confidence/coverage summary."""
    chains = parse_structure_chains(path)
    if not chains:
        raise StructureError(f"no chains found in structure file {path}")
    target = normalize_sequence_for_analysis(target_sequence) or ""
    is_predicted = classification.lower() == "predicted"
    chain_results: list[dict[str, Any]] = []
    for chain in chains:
        residues = [{**r, "_chain_id": chain["chain_id"]} for r in chain["residues"]]
        mapped = map_chain_to_sequence(target, chain["sequence"], residues)
        per_position: dict[int, float] = {}
        for entry in mapped["mapping"]:
            value = entry.get("ca_b_factor")
            if value is not None:
                per_position[int(entry["sequence_position"])] = float(value)
        confidence_kind = "plddt" if is_predicted else "bfactor"
        summary = summarize_confidence(list(per_position.values()), confidence_kind)
        if is_predicted:
            summary["low_confidence_regions_1based"] = low_confidence_regions(per_position)
        chain_results.append(
            {
                "chain_id": chain["chain_id"],
                "chain_sequence_length": len(chain["sequence"]),
                "resolved_residue_count": chain["resolved_residue_count"],
                "atom_count": chain["atom_count"],
                "sequence_length": len(target),
                "coverage": mapped["coverage"],
                "identical_coverage": mapped["identical_coverage"],
                "mapped_residue_count": mapped["mapped_residue_count"],
                "identical_residue_count": mapped["identical_residue_count"],
                "missing_ranges_1based": mapped["missing_positions_1based_ranges"],
                "mapping": mapped["mapping"],
                "confidence": summary,
                "confidence_kind": confidence_kind,
            }
        )
    best = max(chain_results, key=lambda c: (c["identical_coverage"], c["coverage"]))
    result: dict[str, Any] = {
        "analysis_version": STRUCTURE_ANALYSIS_VERSION,
        "chains": [{k: v for k, v in chain.items() if k != "mapping"} for chain in chain_results],
        "best_chain": best["chain_id"],
        "best_chain_mapping": best["mapping"],
        "best_chain_coverage": best["coverage"],
        "best_chain_identical_coverage": best["identical_coverage"],
        "confidence": best["confidence"],
        "confidence_kind": best["confidence_kind"],
        "classification": classification,
    }
    if pae_path is not None:
        result["pae_summary"] = summarize_pae(pae_path)
    return result
