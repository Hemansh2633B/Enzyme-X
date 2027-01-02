"""Deterministic mechanistic features from ensembles and trajectories.

Canonical trajectory frames are mappings of atom key -> ``[x, y, z]``.  Atom
keys may be simple (``"OG"``) or fully qualified (``"A:SER:42:OG"``).  The
loader also accepts atom-record lists and NPZ files.  Every output feature has
an availability flag and a missing mask; absent evidence is never converted to
zero.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel, Field

from enzyme_x.simulation.errors import SimulationValidationError
from enzyme_x.simulation.schemas import PROVENANCE_RECORD_TYPE

FEATURE_SCHEMA_VERSION = "simulation.mechanistic/1"
FEATURE_CATEGORY = "simulation_mechanistic"

FEATURE_NAMES: tuple[str, ...] = (
    "catalytic_triad.ser_his_distance_angstrom",
    "catalytic_triad.his_asp_distance_angstrom",
    "catalytic_triad.hbond_persistence",
    "oxyanion_hole.distance_angstrom",
    "oxyanion_hole.hbond_persistence",
    "substrate.contact_frequency",
    "substrate.mean_contact_distance_angstrom",
    "backbone.rmsd_angstrom",
    "backbone.rmsf_angstrom",
    "stability.delta_g",
    "flexibility.loop_rmsf_angstrom",
    "pose.score",
    "pose.contact_persistence",
)


class FeatureExtractionConfig(BaseModel):
    """Atom selection and physical cutoffs for deterministic extraction."""

    model_config = {"extra": "forbid"}

    ser_og: str = "SER:OG"
    his_ne2: str = "HIS:NE2"
    asp_od2: str = "ASP:OD2"
    oxyanion_atoms: list[str] = Field(default_factory=list)
    oxyanion_donors: list[str] = Field(default_factory=list)
    substrate_atoms: list[str] = Field(default_factory=list)
    protein_atoms: list[str] = Field(default_factory=list)
    backbone_atoms: list[str] = Field(default_factory=list)
    loop_residues: list[int] = Field(default_factory=list)
    hbond_distance_angstrom: float = Field(default=3.5, gt=0)
    contact_distance_angstrom: float = Field(default=4.5, gt=0)


def _xyz(value: Any) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        return None
    return array


def _distance(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def _finite_number(value: Any) -> float | None:
    """Return a finite float, or an explicit missing value for invalid output."""

    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _parse_key(key: str) -> dict[str, str]:
    """Extract residue/atom hints from common atom-key spellings."""

    text = str(key)
    parts = [part for part in re.split(r"[:/_-]", text) if part]
    atom = parts[-1] if parts else text
    residue = next(
        (
            part.upper()
            for part in parts
            if part.upper()
            in {
                "ALA",
                "ARG",
                "ASN",
                "ASP",
                "CYS",
                "GLN",
                "GLU",
                "GLY",
                "HIS",
                "ILE",
                "LEU",
                "LYS",
                "MET",
                "PHE",
                "PRO",
                "SER",
                "THR",
                "TRP",
                "TYR",
                "VAL",
            }
        ),
        "",
    )
    residue_id = next((part for part in parts if part.isdigit()), "")
    chain = (
        parts[0]
        if len(parts) >= 4
        and parts[0].upper()
        not in {
            "ALA",
            "ARG",
            "ASN",
            "ASP",
            "CYS",
            "GLN",
            "GLU",
            "GLY",
            "HIS",
            "ILE",
            "LEU",
            "LYS",
            "MET",
            "PHE",
            "PRO",
            "SER",
            "THR",
            "TRP",
            "TYR",
            "VAL",
        }
        else ""
    )
    return {"atom": atom.upper(), "residue": residue, "residue_id": residue_id, "chain": chain}


def _frame_atoms(frame: Any, atom_names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Normalize the supported frame representations to an atom mapping."""

    if isinstance(frame, Mapping) and "coordinates" in frame:
        coordinates = frame["coordinates"]
        names = frame.get("atom_names", atom_names)
        if isinstance(coordinates, Mapping):
            result: dict[str, np.ndarray] = {}
            for key, value in coordinates.items():
                point = _xyz(value)
                if point is not None:
                    result[str(key)] = point
            return result
        array = np.asarray(coordinates, dtype=float)
        if array.ndim == 2 and array.shape[1] == 3 and names is not None:
            return {
                str(name): point
                for name, point in zip(names, array, strict=False)
                if _xyz(point) is not None
            }
    if isinstance(frame, Mapping) and "atoms" in frame:
        return _frame_atoms(frame["atoms"], atom_names=atom_names)
    if isinstance(frame, Mapping):
        result = {}
        for key, value in frame.items():
            if key in {"atom_names", "residue_names", "metadata"}:
                continue
            point = _xyz(value)
            if point is not None:
                result[str(key)] = point
        if result:
            return result
    if isinstance(frame, Sequence) and not isinstance(frame, (str, bytes)):
        # A list of atom records: {name, residue_name, residue_id, coord}.
        if frame and isinstance(frame[0], Mapping):
            result = {}
            for index, record in enumerate(frame):
                if not isinstance(record, Mapping):
                    continue
                point = _xyz(record.get("coord", record.get("position", record.get("xyz"))))
                if point is None:
                    continue
                name = str(record.get("name", record.get("atom_name", index)))
                residue = str(record.get("residue_name", record.get("resname", "")))
                residue_id = str(record.get("residue_id", record.get("resid", "")))
                chain = str(record.get("chain", record.get("chain_id", "")))
                key = ":".join(part for part in (chain, residue, residue_id, name) if part)
                result[key or name] = point
            return result
        array = np.asarray(frame, dtype=float)
        if array.ndim == 2 and array.shape[1] == 3 and atom_names is not None:
            return {
                str(name): point
                for name, point in zip(atom_names, array, strict=False)
                if _xyz(point) is not None
            }
    return {}


def _resolve_key(atoms: Mapping[str, np.ndarray], requested: str) -> str | None:
    if requested in atoms:
        return requested
    wanted = _parse_key(requested)
    matches = []
    for key in atoms:
        parsed = _parse_key(key)
        if wanted["atom"] and parsed["atom"] != wanted["atom"]:
            continue
        if wanted["chain"] and parsed["chain"] != wanted["chain"]:
            continue
        if wanted["residue"] and parsed["residue"] != wanted["residue"]:
            continue
        if wanted["residue_id"] and parsed["residue_id"] != wanted["residue_id"]:
            continue
        matches.append(key)
    if len(matches) == 1:
        return matches[0]
    # A bare atom name is allowed only when it is unambiguous in this frame.
    if not wanted["residue"] and not wanted["residue_id"] and len(matches) == 1:
        return matches[0]
    return None


def _positions(
    frames: Sequence[Any], key: str, atom_names: Sequence[str] | None = None
) -> list[np.ndarray]:
    positions = []
    for frame in frames:
        atoms = _frame_atoms(frame, atom_names)
        resolved = _resolve_key(atoms, key)
        if resolved is not None:
            positions.append(atoms[resolved])
    return positions


def _pair_series(
    frames: Sequence[Any], first: str, second: str, atom_names: Sequence[str] | None = None
) -> list[float]:
    values = []
    for frame in frames:
        atoms = _frame_atoms(frame, atom_names)
        a_key = _resolve_key(atoms, first)
        b_key = _resolve_key(atoms, second)
        if a_key is not None and b_key is not None:
            values.append(_distance(atoms[a_key], atoms[b_key]))
    return values


def catalytic_triad_features(
    frames: Sequence[Any],
    *,
    ser_og: str = "SER:OG",
    his_ne2: str = "HIS:NE2",
    asp_od2: str = "ASP:OD2",
    hbond_distance_angstrom: float = 3.5,
    atom_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute heavy-atom triad distances and H-bond persistence.

    The persistence fraction is the fraction of frames with both pairs within
    the supplied heavy-atom cutoff.  Frames missing an atom are counted as
    unavailable, not assigned a zero distance.
    """

    ser_his = _pair_series(frames, ser_og, his_ne2, atom_names)
    his_asp = _pair_series(frames, his_ne2, asp_od2, atom_names)
    paired = []
    for frame in frames:
        atoms = _frame_atoms(frame, atom_names)
        keys = [_resolve_key(atoms, key) for key in (ser_og, his_ne2, asp_od2)]
        if all(key is not None for key in keys):
            a, b, c = (atoms[key] for key in keys if key is not None)
            paired.append(
                _distance(a, b) <= hbond_distance_angstrom
                and _distance(b, c) <= hbond_distance_angstrom
            )
    frame_count = len(frames)
    values = {
        "catalytic_triad.ser_his_distance_angstrom": float(np.mean(ser_his)) if ser_his else None,
        "catalytic_triad.his_asp_distance_angstrom": float(np.mean(his_asp)) if his_asp else None,
        "catalytic_triad.hbond_persistence": float(np.mean(paired)) if paired else None,
    }
    availability = {
        # Partial trajectories are explicitly masked rather than presenting a
        # valid-frame-only statistic as a complete trajectory measurement.
        "catalytic_triad.ser_his_distance_angstrom": len(ser_his) == frame_count and bool(ser_his),
        "catalytic_triad.his_asp_distance_angstrom": len(his_asp) == frame_count and bool(his_asp),
        "catalytic_triad.hbond_persistence": len(paired) == frame_count and bool(paired),
    }
    for name, available in availability.items():
        if not available:
            values[name] = None
    return {
        **values,
        "availability": availability,
        "metadata": {
            "paired_frames": len(paired),
            "ser_his_frames": len(ser_his),
            "his_asp_frames": len(his_asp),
            "frames": frame_count,
        },
    }


def _kabsch_rotate(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return the optimal row-vector rotation for mobile -> reference."""

    mobile_centered = mobile - mobile.mean(axis=0, keepdims=True)
    reference_centered = reference - reference.mean(axis=0, keepdims=True)
    covariance = mobile_centered.T @ reference_centered
    u, _singular, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation


def rmsd_per_frame(reference: Sequence[float] | np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Kabsch-aligned RMSD for one reference and an ``(frame, atom, xyz)`` array."""

    ref = np.asarray(reference, dtype=float)
    trajectory = np.asarray(coordinates, dtype=float)
    if (
        ref.ndim != 2
        or ref.shape[1] != 3
        or trajectory.ndim != 3
        or trajectory.shape[1:] != ref.shape
    ):
        raise ValueError("reference and trajectory must have shape (atom, 3) and (frame, atom, 3)")
    values = []
    for frame in trajectory:
        rotation = _kabsch_rotate(frame, ref)
        mobile_centered = frame - frame.mean(axis=0, keepdims=True)
        ref_centered = ref - ref.mean(axis=0, keepdims=True)
        aligned = mobile_centered @ rotation
        values.append(float(np.sqrt(np.mean(np.sum((aligned - ref_centered) ** 2, axis=1)))))
    return np.asarray(values, dtype=float)


def rmsd(reference: Sequence[float] | np.ndarray, coordinates: np.ndarray) -> float | None:
    values = rmsd_per_frame(reference, coordinates)
    return float(np.mean(values)) if values.size else None


def rmsf(coordinates: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Per-atom RMSF, optionally after aligning every frame to ``reference``."""

    trajectory = np.asarray(coordinates, dtype=float)
    if trajectory.ndim != 3 or trajectory.shape[-1] != 3 or trajectory.shape[0] == 0:
        raise ValueError("coordinates must have shape (frame, atom, 3)")
    if reference is not None and trajectory.shape[0] > 1:
        ref = np.asarray(reference, dtype=float)
        aligned = []
        for frame in trajectory:
            rotation = _kabsch_rotate(frame, ref)
            centered = frame - frame.mean(axis=0, keepdims=True)
            aligned.append(centered @ rotation)
        trajectory = np.asarray(aligned)
    centered = trajectory - trajectory.mean(axis=0, keepdims=True)
    return np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=0))


def _backbone_keys(
    frames: Sequence[Any], requested: Sequence[str], atom_names: Sequence[str] | None
) -> list[str]:
    if requested:
        atoms = _frame_atoms(frames[0], atom_names) if frames else {}
        return [key for key in (_resolve_key(atoms, item) for item in requested) if key is not None]
    atoms = _frame_atoms(frames[0], atom_names) if frames else {}
    keys = []
    for key in atoms:
        if _parse_key(key)["atom"] in {"CA", "N", "C", "O"}:
            keys.append(key)
    return keys


def _backbone_features(
    frames: Sequence[Any], config: FeatureExtractionConfig, atom_names: Sequence[str] | None
) -> dict[str, Any]:
    if not frames:
        return {"backbone.rmsd_angstrom": None, "backbone.rmsf_angstrom": None}
    keys = _backbone_keys(frames, config.backbone_atoms, atom_names)
    if not keys:
        return {"backbone.rmsd_angstrom": None, "backbone.rmsf_angstrom": None}
    arrays = []
    for frame in frames:
        atoms = _frame_atoms(frame, atom_names)
        if not all(key in atoms for key in keys):
            return {"backbone.rmsd_angstrom": None, "backbone.rmsf_angstrom": None}
        arrays.append(np.asarray([atoms[key] for key in keys], dtype=float))
    if not arrays:
        return {"backbone.rmsd_angstrom": None, "backbone.rmsf_angstrom": None}
    trajectory = np.asarray(arrays)
    reference = trajectory[0]
    rmsd_value = rmsd(reference, trajectory)
    rmsf_value = None
    if len(trajectory) > 1:
        rmsf_value = float(np.mean(rmsf(trajectory, reference=reference)))
    return {"backbone.rmsd_angstrom": rmsd_value, "backbone.rmsf_angstrom": rmsf_value}


def _contact_features(
    frames: Sequence[Any], config: FeatureExtractionConfig, atom_names: Sequence[str] | None
) -> dict[str, Any]:
    if not config.substrate_atoms:
        return {
            "substrate.contact_frequency": None,
            "substrate.mean_contact_distance_angstrom": None,
        }
    substrate_keys = config.substrate_atoms
    protein_keys = config.protein_atoms
    contacts = []
    minimum_distances = []
    for frame in frames:
        atoms = _frame_atoms(frame, atom_names)
        resolved_substrate = cast(
            list[str],
            [
                key
                for key in (_resolve_key(atoms, item) for item in substrate_keys)
                if key is not None
            ],
        )
        if len(resolved_substrate) != len(config.substrate_atoms) or not resolved_substrate:
            return {
                "substrate.contact_frequency": None,
                "substrate.mean_contact_distance_angstrom": None,
            }
        if protein_keys:
            resolved_protein = cast(
                list[str],
                [
                    key
                    for key in (_resolve_key(atoms, item) for item in protein_keys)
                    if key is not None
                ],
            )
        else:
            resolved_protein = [key for key in atoms if key not in resolved_substrate]
        if not resolved_protein or (protein_keys and len(resolved_protein) != len(protein_keys)):
            return {
                "substrate.contact_frequency": None,
                "substrate.mean_contact_distance_angstrom": None,
            }
        distances = [
            _distance(atoms[sub], atoms[protein])
            for sub in resolved_substrate
            for protein in resolved_protein
        ]
        if not distances:
            return {
                "substrate.contact_frequency": None,
                "substrate.mean_contact_distance_angstrom": None,
            }
        minimum = min(distances)
        minimum_distances.append(minimum)
        contacts.append(minimum <= config.contact_distance_angstrom)
    return {
        "substrate.contact_frequency": float(np.mean(contacts)) if contacts else None,
        "substrate.mean_contact_distance_angstrom": (
            float(np.mean(minimum_distances)) if minimum_distances else None
        ),
    }


def _oxyanion_features(
    frames: Sequence[Any], config: FeatureExtractionConfig, atom_names: Sequence[str] | None
) -> dict[str, Any]:
    if not config.oxyanion_atoms or not config.oxyanion_donors:
        return {
            "oxyanion_hole.distance_angstrom": None,
            "oxyanion_hole.hbond_persistence": None,
        }
    distances = []
    persistent = []
    for frame in frames:
        atoms = _frame_atoms(frame, atom_names)
        acceptors = cast(
            list[str],
            [
                key
                for key in (_resolve_key(atoms, item) for item in config.oxyanion_atoms)
                if key is not None
            ],
        )
        donors = cast(
            list[str],
            [
                key
                for key in (_resolve_key(atoms, item) for item in config.oxyanion_donors)
                if key is not None
            ],
        )
        if (
            not acceptors
            or not donors
            or len(acceptors) != len(config.oxyanion_atoms)
            or len(donors) != len(config.oxyanion_donors)
        ):
            return {
                "oxyanion_hole.distance_angstrom": None,
                "oxyanion_hole.hbond_persistence": None,
            }
        values = [_distance(atoms[a], atoms[d]) for a in acceptors for d in donors]
        if not values:
            return {
                "oxyanion_hole.distance_angstrom": None,
                "oxyanion_hole.hbond_persistence": None,
            }
        distances.extend(values)
        persistent.append(any(value <= config.hbond_distance_angstrom for value in values))
    return {
        "oxyanion_hole.distance_angstrom": float(np.mean(distances)) if distances else None,
        "oxyanion_hole.hbond_persistence": float(np.mean(persistent)) if persistent else None,
    }


def _empty_features() -> dict[str, Any]:
    return dict.fromkeys(FEATURE_NAMES)


def extract_mechanistic_features(
    frames: Sequence[Any],
    *,
    config: FeatureExtractionConfig | None = None,
    atom_names: Sequence[str] | None = None,
    pose_scores: Sequence[float] | None = None,
    pose_contacts: Sequence[Any] | None = None,
    stability_delta_g: float | None = None,
    residue_rmsf: Sequence[float] | None = None,
    engine: str = "unknown",
) -> dict[str, Any]:
    """Extract a versioned feature payload with explicit availability/masks."""

    extraction = config or FeatureExtractionConfig()
    frames = list(frames)
    values = _empty_features()
    availability: dict[str, bool] = dict.fromkeys(FEATURE_NAMES, False)
    warnings: list[str] = []
    if not frames:
        warnings.append("no trajectory frames were supplied")
    triad = catalytic_triad_features(
        frames,
        ser_og=extraction.ser_og,
        his_ne2=extraction.his_ne2,
        asp_od2=extraction.asp_od2,
        hbond_distance_angstrom=extraction.hbond_distance_angstrom,
        atom_names=atom_names,
    )
    values.update({key: value for key, value in triad.items() if key in values})
    availability.update(triad["availability"])
    values.update(_oxyanion_features(frames, extraction, atom_names))
    values.update(_contact_features(frames, extraction, atom_names))
    values.update(_backbone_features(frames, extraction, atom_names))
    for name in (
        "oxyanion_hole.distance_angstrom",
        "oxyanion_hole.hbond_persistence",
        "substrate.contact_frequency",
        "substrate.mean_contact_distance_angstrom",
        "backbone.rmsd_angstrom",
        "backbone.rmsf_angstrom",
    ):
        availability[name] = values.get(name) is not None
    finite_delta_g = _finite_number(stability_delta_g)
    values["stability.delta_g"] = finite_delta_g
    availability["stability.delta_g"] = finite_delta_g is not None
    loop_rmsf = None
    if residue_rmsf is not None and extraction.loop_residues:
        array = np.asarray(residue_rmsf, dtype=float)
        valid = [index for index in extraction.loop_residues if 0 <= index < len(array)]
        if len(valid) == len(extraction.loop_residues) and valid:
            candidate = float(np.mean(array[valid]))
            loop_rmsf = candidate if np.isfinite(candidate) else None
    values["flexibility.loop_rmsf_angstrom"] = loop_rmsf
    availability["flexibility.loop_rmsf_angstrom"] = loop_rmsf is not None
    if pose_scores is not None and len(pose_scores) > 0:
        score_array = np.asarray(pose_scores, dtype=float)
        finite_scores = score_array[np.isfinite(score_array)]
        values["pose.score"] = (
            float(np.mean(finite_scores)) if finite_scores.size == score_array.size else None
        )
        availability["pose.score"] = values["pose.score"] is not None
    if pose_contacts is not None and len(pose_contacts) > 0:
        # Each item can be a boolean or a collection of contacting atom pairs.
        # None means missing evidence, not a observed non-contact.
        if any(item is None for item in pose_contacts):
            values["pose.contact_persistence"] = None
            availability["pose.contact_persistence"] = False
        else:
            normalized = [bool(item) for item in pose_contacts]
            values["pose.contact_persistence"] = float(np.mean(normalized))
            availability["pose.contact_persistence"] = True
    for name in FEATURE_NAMES:
        if not availability[name]:
            # Never expose a valid-frame-only statistic as a complete feature.
            values[name] = None
        if not availability[name]:
            warnings.append(f"{name} unavailable; missing mask is set")
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "record_type": PROVENANCE_RECORD_TYPE,
        "features": values,
        "availability": availability,
        "masks": {name: not available for name, available in availability.items()},
        "metadata": {
            "engine": engine,
            "frame_count": len(frames),
            "extraction_config": extraction.model_dump(mode="json"),
            "atom_names": list(atom_names) if atom_names is not None else None,
        },
        "warnings": warnings,
    }


class MechanisticFeatureExtractor:
    """Compatibility facade; new callers should use ``extract_mechanistic_features``."""

    def __init__(self, config: FeatureExtractionConfig | None = None) -> None:
        self.config = config or FeatureExtractionConfig()

    def extract(self, frames: Sequence[Any], **kwargs: Any) -> dict[str, Any]:
        return extract_mechanistic_features(frames, config=self.config, **kwargs)


def load_trajectory(
    path: str | Path, *, topology: str | Path | None = None
) -> tuple[list[Any], list[str] | None]:
    """Load JSON, NPZ, PDB, mmCIF, or an mdtraj-readable PDB/XTC pair."""

    source = Path(path)
    if not source.is_file():
        raise SimulationValidationError(f"trajectory file does not exist: {source}")
    suffix = source.suffix.lower()
    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "frames" in payload:
            return list(payload["frames"]), payload.get("atom_names")
        if isinstance(payload, list):
            return payload, payload[0].get("atom_names") if payload and isinstance(
                payload[0], dict
            ) else None
        raise SimulationValidationError("JSON trajectory must be a frame list or contain frames")
    if suffix == ".npz":
        data = np.load(source, allow_pickle=False)
        coordinates = data["coordinates"]
        names = data["atom_names"].tolist() if "atom_names" in data else None
        frames = [{"coordinates": frame, "atom_names": names} for frame in coordinates]
        return frames, names
    if suffix == ".xtc":
        try:
            import mdtraj
        except ImportError as exc:
            raise SimulationValidationError("XTC trajectory loading needs mdtraj") from exc
        topology_path = Path(topology) if topology else None
        if topology_path is None:
            candidates = [
                source.with_name("topology.pdb"),
                source.with_name("prepared.pdb"),
                source.with_suffix(".pdb"),
            ]
            topology_path = next(
                (candidate for candidate in candidates if candidate.is_file()), None
            )
        if topology_path is None or not topology_path.is_file():
            raise SimulationValidationError("XTC loading requires a matching topology PDB")
        try:
            ensemble = mdtraj.load_xtc(str(source), top=str(topology_path))
        except Exception as exc:  # noqa: BLE001 - normalize optional reader failures
            raise SimulationValidationError(f"could not load XTC trajectory: {exc}") from exc
        names = []
        for atom in ensemble.topology.atoms():
            residue = atom.residue
            chain = residue.chain.chain_id or str(residue.chain.index)
            names.append(f"{chain}:{residue.name}:{residue.resSeq}:{atom.name}")
        # mdtraj uses nanometres; the canonical feature representation uses Å.
        frames = [
            {"coordinates": np.asarray(frame, dtype=float) * 10.0, "atom_names": names}
            for frame in ensemble.xyz
        ]
        return frames, names
    if suffix in {".pdb", ".ent"}:
        return _load_pdb(source), None
    if suffix in {".cif", ".mmcif", ".pdbx"}:
        try:
            from Bio.PDB.MMCIFParser import MMCIFParser
        except ImportError as exc:
            raise SimulationValidationError("mmCIF trajectory loading needs Biopython") from exc
        structure = MMCIFParser(QUIET=True).get_structure(source.stem, str(source))
        frames = []
        for model in structure:
            atoms = {}
            for residue in model.get_residues():
                for atom in residue:
                    key = (
                        f"{residue.get_parent().id}:{residue.get_resname()}:"
                        f"{residue.id[1]}:{atom.get_name()}"
                    )
                    atoms[key] = atom.get_coord().tolist()
            frames.append({"coordinates": atoms})
        return frames, None
    raise SimulationValidationError(f"unsupported trajectory format: {suffix}")


def _load_pdb(path: Path) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    current: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MODEL") and current:
            frames.append({"coordinates": current})
            current = {}
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        try:
            point = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        chain = line[21:22].strip() or "_"
        residue = line[17:20].strip()
        residue_id = line[22:26].strip()
        atom = line[12:16].strip()
        current[f"{chain}:{residue}:{residue_id}:{atom}"] = np.asarray(point)
    if current:
        frames.append({"coordinates": current})
    return frames


def write_phase2_features(
    db: Any,
    *,
    protein_id: str,
    sequence_sha256: str,
    extraction: Mapping[str, Any],
    artifact_path: str | None = None,
    artifact_checksum: str | None = None,
    engine: str = "unknown",
    config_hash: str | None = None,
    run_id: str | None = None,
    commit: bool = True,
) -> Any:
    """Insert or update one run's versioned simulation feature set.

    A run-linked row is idempotent on retry.  Different runs never overwrite
    one another, and runless CLI extractions always receive a new version row.
    """

    from sqlalchemy import select

    from enzyme_x.database.simulation_models import SimulationFeatureSet, SimulationRun

    if extraction.get("record_type", PROVENANCE_RECORD_TYPE) != PROVENANCE_RECORD_TYPE:
        raise SimulationValidationError(
            "refusing to persist non-computational simulation features"
        )
    extraction_provenance = extraction.get("provenance") or {}
    if not isinstance(extraction_provenance, Mapping):
        raise SimulationValidationError("simulation feature provenance must be an object")
    if (
        extraction_provenance.get("record_type", PROVENANCE_RECORD_TYPE)
        != PROVENANCE_RECORD_TYPE
        or extraction_provenance.get("experimental_validation") is True
    ):
        raise SimulationValidationError(
            "simulation features require computational, non-experimental provenance"
        )
    features = dict(extraction.get("features") or {})
    availability = dict(extraction.get("availability") or {})
    masks = dict(extraction.get("masks") or {})
    for name in set(features) | set(availability) | set(masks):
        value = features.get(name)
        available = availability.get(name)
        missing = masks.get(name)
        if not isinstance(available, bool) or not isinstance(missing, bool):
            raise SimulationValidationError(
                f"feature {name!r} requires boolean availability/mask flags"
            )
        if available == missing:
            raise SimulationValidationError(
                f"feature {name!r} has contradictory availability/mask flags"
            )
        if available and value is None:
            raise SimulationValidationError(f"available feature {name!r} must have a value")
        if not available and value is not None:
            raise SimulationValidationError(f"unavailable feature {name!r} must have value=None")
    ensemble_value = extraction.get("ensemble")
    if ensemble_value is None:
        ensemble = {}
    elif not isinstance(ensemble_value, Mapping):
        raise SimulationValidationError("ensemble feature payload must be an object")
    else:
        ensemble = dict(ensemble_value)
    if ensemble:
        from enzyme_x.simulation.ensemble import validate_ensemble_payload

        validate_ensemble_payload(ensemble)
    metadata = {
        "record_type": PROVENANCE_RECORD_TYPE,
        "engine": engine,
        "config_hash": config_hash,
        "run_id": run_id,
        # Keep values in the row as well as in the optional artifact.  Without
        # an artifact, availability metadata alone would lose the result.
        "features": features,
        "availability": availability,
        "masks": masks,
        "ensemble": ensemble,
        "provenance": dict(extraction_provenance),
        "extraction": dict(extraction.get("metadata") or {}),
        "warnings": list(extraction.get("warnings") or []),
    }
    row = None
    if run_id is not None:
        run_row = db.get(SimulationRun, run_id)
        if run_row is None:
            raise SimulationValidationError(f"simulation run does not exist: {run_id}")
        if run_row.protein_id != protein_id:
            raise SimulationValidationError("run_id is linked to a different protein")
        if config_hash is not None and run_row.config_hash != config_hash:
            raise SimulationValidationError("run_id configuration hash does not match")
        row = db.scalar(select(SimulationFeatureSet).where(SimulationFeatureSet.run_id == run_id))
        if row is not None and (
            row.protein_id != protein_id
            or row.sequence_sha256 != sequence_sha256
            or row.feature_schema_version != FEATURE_SCHEMA_VERSION
            or row.category != FEATURE_CATEGORY
        ):
            raise SimulationValidationError("run_id is already linked to different features")
    values = {
        "artifact_path": artifact_path,
        "artifact_checksum": artifact_checksum,
        "config_hash": config_hash,
        "descriptor_count": sum(
            1
            for name, available in availability.items()
            if available
            and isinstance(features.get(name), (int, float))
            and not isinstance(features.get(name), bool)
            and np.isfinite(features[name])
        ),
        "extraction_software_version": "enzyme-x-simulation/1",
        "record_type": PROVENANCE_RECORD_TYPE,
        "metadata_": metadata,
    }
    if row is None:
        row = SimulationFeatureSet(
            protein_id=protein_id,
            sequence_sha256=sequence_sha256,
            run_id=run_id,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            category=FEATURE_CATEGORY,
            **values,
        )
        db.add(row)
    else:
        for key, value in values.items():
            setattr(row, key, value)
    if commit:
        db.commit()
    return row


def simulation_row_features(extraction: Mapping[str, Any]) -> dict[str, Any]:
    """Project a feature payload into canonical Phase 3 row metadata.

    Only a finite value with ``available=true`` and ``missing=false`` is
    exposed as a value.  Missing values stay ``None``; a numeric zero is kept.
    The availability/missing flags remain row metadata, not implicit zeros.
    """

    if extraction.get("record_type", PROVENANCE_RECORD_TYPE) != PROVENANCE_RECORD_TYPE:
        raise SimulationValidationError(
            "simulation row requires computational_prediction provenance"
        )
    provenance = extraction.get("provenance") or {}
    if not isinstance(provenance, Mapping):
        raise SimulationValidationError("simulation provenance must be an object")
    if provenance.get("record_type", PROVENANCE_RECORD_TYPE) != PROVENANCE_RECORD_TYPE:
        raise SimulationValidationError("simulation provenance has a non-computational record type")
    if provenance.get("experimental_validation") is True:
        raise SimulationValidationError("simulation output cannot be experimentally validated")
    result: dict[str, Any] = {}
    features = extraction.get("features") or {}
    availability = extraction.get("availability") or {}
    masks = extraction.get("masks") or {}
    for name in FEATURE_NAMES:
        key = f"sim_{name}"
        value = features.get(name)
        available = availability.get(name, False)
        missing = masks.get(name, not available)
        if not isinstance(available, bool) or not isinstance(missing, bool):
            raise SimulationValidationError(
                f"feature {name!r} requires boolean availability/mask flags"
            )
        if available == missing:
            raise SimulationValidationError(
                f"feature {name!r} has contradictory availability/mask flags"
            )
        present = available and not missing
        if present:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise SimulationValidationError(
                    f"available feature {name!r} must have a finite numeric value"
                )
            result[key] = float(value)
        else:
            if value is not None:
                raise SimulationValidationError(
                    f"unavailable feature {name!r} must have value=None"
                )
            result[key] = None
        result[f"sim_available_{name}"] = present
        result[f"sim_missing_{name}"] = not present
    result["sim_record_type"] = PROVENANCE_RECORD_TYPE
    return result


def attach_simulation_to_row(row: dict[str, Any], extraction: Mapping[str, Any]) -> dict[str, Any]:
    """Add simulation values without overwriting existing structure features."""

    row["simulation"] = simulation_row_features(extraction)
    return row


def validate_simulation_split(
    rows: Sequence[Mapping[str, Any]],
    train_indices: Iterable[int],
    test_indices: Iterable[int],
    *,
    strategy: str,
) -> dict[str, Any]:
    """Audit that simulation features did not weaken Phase 3 group isolation."""

    train = list(train_indices)
    test = list(test_indices)
    if strategy not in {"sequence_cluster", "publication", "combined_strict"}:
        raise SimulationValidationError(
            "simulation leakage audit requires a grouped split strategy"
        )
    train_rows = [rows[index] for index in train]
    test_rows = [rows[index] for index in test]
    checks: dict[str, bool] = {}
    if strategy in {"sequence_cluster", "combined_strict"}:
        train_groups = {
            row.get("cluster_key") or row.get("sequence_sha256") or row.get("protein_id")
            for row in train_rows
        }
        test_groups = {
            row.get("cluster_key") or row.get("sequence_sha256") or row.get("protein_id")
            for row in test_rows
        }
        checks["sequence_disjoint"] = not (train_groups & test_groups)
    if strategy in {"publication", "combined_strict"}:
        # Match Phase 3 row_groups: missing publication ids form the explicit
        # ``unknown_publication`` group and therefore cannot straddle folds.
        train_publications = {
            row.get("publication_id") or "unknown_publication" for row in train_rows
        }
        test_publications = {
            row.get("publication_id") or "unknown_publication" for row in test_rows
        }
        checks["publication_disjoint"] = not (train_publications & test_publications)
    if not all(checks.values()):
        raise SimulationValidationError(f"simulation split leakage detected: {checks}")
    return {"strategy": strategy, "checks": checks, "record_type": PROVENANCE_RECORD_TYPE}


__all__ = [
    "FEATURE_CATEGORY",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "FeatureExtractionConfig",
    "MechanisticFeatureExtractor",
    "attach_simulation_to_row",
    "catalytic_triad_features",
    "extract_mechanistic_features",
    "load_trajectory",
    "rmsd",
    "rmsd_per_frame",
    "rmsf",
    "simulation_row_features",
    "validate_simulation_split",
    "write_phase2_features",
]
