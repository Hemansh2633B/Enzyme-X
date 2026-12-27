"""Protein interaction hypotheses via Boltz-2 (external subprocess runner).

Boltz-2 jointly predicts complex structures and binding affinities
(MIT-licensed code and weights). This module builds a Boltz YAML input
for either a protein–ligand hypothesis (protein sequence + ligand
SMILES, with affinity properties) or a protein–protein hypothesis (two
protein sequences), runs ``boltz predict`` with a fixed argv (no shell),
and registers the predicted complex structure plus a ``ModelExecution``
provenance record carrying the parsed confidence/affinity outputs.
Predictions are computational hypotheses — never reported as measured
binding. Without a ``boltz`` executable the service fails honestly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from sqlalchemy.orm import Session

from enzyme_x.config import Settings
from enzyme_x.core.exceptions import (
    DataValidationError,
    ModelInferenceError,
    ModelNotInstalledError,
)
from enzyme_x.logging import get_logger
from enzyme_x.protein_intelligence.structure_prediction import (
    _finish_execution,
    _new_execution,
    get_protein,
    register_predicted_structure,
)

logger = get_logger(__name__)


def locate_boltz(settings: Settings, executable: str | None = None) -> Path:
    """Resolve the boltz executable or raise an actionable error."""
    candidates = [executable, settings.boltz_path, "boltz"]
    for candidate in candidates:
        if not candidate:
            continue
        resolved = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if resolved:
            return Path(resolved)
    raise ModelNotInstalledError(
        "Boltz executable not found. Install it with `pip install boltz` "
        "(or set ENZYME_X_BOLTZ_PATH). See "
        "docs/protein-intelligence/advanced-models.md."
    )


def _protein_entry(chain_id: str, sequence: str, *, use_msa_server: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {"id": chain_id, "sequence": sequence}
    if not use_msa_server:
        entry["msa"] = "empty"
    return {"protein": entry}


def build_boltz_input(
    *,
    target_sequence: str,
    ligand_smiles: str | None = None,
    partner_sequence: str | None = None,
    use_msa_server: bool = False,
) -> dict[str, Any]:
    """Build the Boltz-2 YAML payload (schema v1) for one hypothesis."""
    if (ligand_smiles is None) == (partner_sequence is None):
        raise DataValidationError("provide exactly one of ligand_smiles or partner_sequence")
    sequences: list[dict[str, Any]] = [
        _protein_entry("A", target_sequence, use_msa_server=use_msa_server)
    ]
    payload: dict[str, Any] = {"version": 1, "sequences": sequences}
    if ligand_smiles is not None:
        sequences.append({"ligand": {"id": "L", "smiles": ligand_smiles}})
        payload["properties"] = [{"affinity": {"binder": "L", "target": "A"}}]
    else:
        assert partner_sequence is not None  # narrowed by the check above
        sequences.append(_protein_entry("B", partner_sequence, use_msa_server=use_msa_server))
    return payload


def _read_json_candidates(out_dir: Path, marker: str) -> dict[str, Any]:
    for candidate in sorted(out_dir.rglob(f"*{marker}*.json")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def parse_boltz_outputs(out_dir: Path) -> dict[str, Any]:
    """Extract confidence/affinity summaries + first predicted structure."""
    confidence = _read_json_candidates(out_dir, "confidence")
    affinity = _read_json_candidates(out_dir, "affinity")
    structures = sorted(out_dir.rglob("*.cif")) + sorted(out_dir.rglob("*.pdb"))
    return {
        "confidence": {
            key: confidence[key]
            for key in ("confidence_score", "ptm", "iptm", "ligand_iptm")
            if key in confidence
        },
        "affinity": (
            {
                "affinity_pred_value": affinity.get("affinity_pred_value"),
                "affinity_probability_binary": affinity.get("affinity_probability_binary"),
            }
            if affinity
            else None
        ),
        "structure_file": structures[0] if structures else None,
    }


def predict_interaction(
    session: Session,
    settings: Settings,
    identifier: str,
    *,
    ligand_smiles: str | None = None,
    partner_identifier: str | None = None,
    executable: str | None = None,
    use_msa_server: bool | None = None,
    timeout_seconds: float | None = None,
    engine: str = "boltz2",
) -> dict[str, Any]:
    """Run one interaction hypothesis (Boltz-2 default; Chai-1 optional).

    ``engine="boltz2"`` preserves the original behaviour exactly.
    ``engine="chai1"`` delegates to :func:`predict_interaction_chai`.
    Both engines' outputs are computational hypotheses — soluble-oligomer
    binding/complex geometry only, never polymer-degradation evidence.
    """
    if engine.lower() == "chai1":
        return predict_interaction_chai(
            session,
            settings,
            identifier,
            ligand_smiles=ligand_smiles,
            partner_identifier=partner_identifier,
            executable=executable,
            use_msa_server=use_msa_server,
            timeout_seconds=timeout_seconds,
        )
    if engine.lower() != "boltz2":
        raise DataValidationError(
            f"unknown interaction engine {engine!r}; available: boltz2, chai1"
        )
    if (ligand_smiles is None) == (partner_identifier is None):
        raise DataValidationError("provide exactly one of ligand_smiles or partner_identifier")
    protein = get_protein(session, identifier)
    target_sequence = (protein.sequence or "").strip()
    if not target_sequence:
        raise DataValidationError(f"protein {identifier} has no sequence to model")
    partner_sequence: str | None = None
    partner_accession: str | None = None
    if partner_identifier is not None:
        partner = get_protein(session, partner_identifier)
        partner_sequence = (partner.sequence or "").strip()
        partner_accession = partner.uniprot_accession
        if not partner_sequence:
            raise DataValidationError(
                f"partner protein {partner_identifier} has no sequence to model"
            )
    exe = locate_boltz(settings, executable)
    msa_server = settings.boltz_use_msa_server if use_msa_server is None else use_msa_server
    timeout = timeout_seconds or settings.structure_tool_timeout_seconds

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    label = protein.uniprot_accession or protein.id
    external_id = f"{label}-boltz2-{stamp}"
    work_dir = settings.structures_dir / "_runs" / f"boltz2-{protein.id[:8]}-{stamp}"
    out_dir = work_dir / "output"
    work_dir.mkdir(parents=True, exist_ok=True)
    payload = build_boltz_input(
        target_sequence=target_sequence,
        ligand_smiles=ligand_smiles,
        partner_sequence=partner_sequence,
        use_msa_server=msa_server,
    )
    input_path = work_dir / "input.yaml"
    input_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    cache_dir = settings.protein_models_dir / "boltz"
    cache_dir.mkdir(parents=True, exist_ok=True)

    execution = _new_execution(
        session,
        model_name="boltz2",
        configuration={
            "engine": "boltz2",
            "executable": str(exe),
            "protein_id": protein.id,
            "accession": protein.uniprot_accession,
            "sequence_length": len(target_sequence),
            "ligand_smiles": ligand_smiles,
            "partner_accession": partner_accession,
            "use_msa_server": msa_server,
            "timeout_seconds": timeout,
        },
    )
    session.commit()
    argv = [
        str(exe),
        "predict",
        str(input_path),
        "--out_dir",
        str(out_dir),
        "--cache",
        str(cache_dir),
    ]
    if msa_server:
        argv.append("--use_msa_server")
    logger.info("running Boltz-2 for %s: %s", label, " ".join(argv))
    try:
        completed = subprocess.run(
            argv,
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={"event": "timeout", "timeout_seconds": timeout},
            error=f"Boltz-2 timed out after {timeout} seconds",
        )
        raise ModelInferenceError(
            f"Boltz-2 timed out after {timeout} seconds for protein {label}"
        ) from exc
    except OSError as exc:
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={"event": "launch_error", "error": str(exc)},
            error=str(exc),
        )
        raise ModelInferenceError(f"failed to launch Boltz-2: {exc}") from exc

    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "")[-2000:]
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={
                "event": "nonzero_exit",
                "returncode": completed.returncode,
                "output_tail": tail,
            },
            error=f"Boltz-2 exited with code {completed.returncode}: {tail[-500:]}",
        )
        raise ModelInferenceError(f"Boltz-2 failed (exit {completed.returncode}): {tail[-500:]}")

    parsed = parse_boltz_outputs(out_dir)
    structure_file: Path | None = parsed.pop("structure_file")
    structure_id = None
    if structure_file is not None:
        data = structure_file.read_bytes()
        fmt = "mmcif" if structure_file.suffix == ".cif" else "pdb"
        row = register_predicted_structure(
            session,
            settings,
            protein,
            source="boltz2",
            external_id=external_id,
            model_version="boltz-2",
            data=data,
            fmt=fmt,
            metadata={
                "executable": str(exe),
                "ligand_smiles": ligand_smiles,
                "partner_accession": partner_accession,
                "confidence": parsed["confidence"],
                "affinity": parsed["affinity"],
            },
        )
        structure_id = row.id
    _finish_execution(
        session,
        execution,
        ok=True,
        log_entry={
            "event": "completed",
            "structure_id": structure_id,
            "confidence": parsed["confidence"],
            "affinity": parsed["affinity"],
            "note": "computational hypothesis; not a measured binding event",
        },
    )
    return {
        "execution_id": execution.id,
        "status": "completed",
        "engine": "boltz2",
        "structure_id": structure_id,
        "external_id": external_id if structure_id else None,
        "confidence": parsed["confidence"],
        "affinity": parsed["affinity"],
        "interpretation": "computational prediction (Boltz-2); not experimental evidence",
    }


def predict_interaction_chai(
    session: Session,
    settings: Settings,
    identifier: str,
    *,
    ligand_smiles: str | None = None,
    partner_identifier: str | None = None,
    executable: str | None = None,
    use_msa_server: bool | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Run one Chai-1 complex hypothesis and register the results.

    Mirrors the Boltz-2 runner's contract (execution provenance row +
    predicted-structure registration labelled ``chai1``) while driving
    the gated ``chai-lab fold`` CLI through the model-zoo adapter.
    Aggregate scores are recorded verbatim; no affinity claim is made
    (Chai-1 does not emit a Boltz-style affinity head).
    """
    from enzyme_x.model_zoo.interaction.chai1 import Chai1Adapter
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest

    if (ligand_smiles is None) == (partner_identifier is None):
        raise DataValidationError("provide exactly one of ligand_smiles or partner_identifier")
    protein = get_protein(session, identifier)
    target_sequence = (protein.sequence or "").strip()
    if not target_sequence:
        raise DataValidationError(f"protein {identifier} has no sequence to model")
    partner_sequence: str | None = None
    partner_accession: str | None = None
    if partner_identifier is not None:
        partner = get_protein(session, partner_identifier)
        partner_sequence = (partner.sequence or "").strip()
        partner_accession = partner.uniprot_accession
        if not partner_sequence:
            raise DataValidationError(
                f"partner protein {partner_identifier} has no sequence to model"
            )
    timeout = timeout_seconds or settings.structure_tool_timeout_seconds
    msa_server = settings.boltz_use_msa_server if use_msa_server is None else use_msa_server
    adapter = Chai1Adapter(
        executable=executable or settings.chai_lab_path,
        timeout_seconds=timeout,
        use_msa_server=msa_server,
    )
    info = adapter.load()  # honest ModelNotInstalledError when gated out

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    label = protein.uniprot_accession or protein.id
    external_id = f"{label}-chai1-{stamp}"
    work_dir = settings.structures_dir / "_runs" / f"chai1-{protein.id[:8]}-{stamp}"
    work_dir.mkdir(parents=True, exist_ok=True)
    execution = _new_execution(
        session,
        model_name="chai1",
        configuration={
            "engine": "chai1",
            "executable": info.get("executable"),
            "protein_id": protein.id,
            "accession": protein.uniprot_accession,
            "sequence_length": len(target_sequence),
            "ligand_smiles": ligand_smiles,
            "partner_accession": partner_accession,
            "use_msa_server": msa_server,
            "timeout_seconds": timeout,
        },
    )
    session.commit()
    entities: list[dict[str, Any]] = [{"id": "A", "kind": "protein", "sequence": target_sequence}]
    if ligand_smiles is not None:
        entities.append({"id": "L", "kind": "ligand", "smiles": ligand_smiles})
    else:
        entities.append({"id": "B", "kind": "protein", "sequence": partner_sequence})
    request = StructurePredictionRequest(sequences=entities)
    try:
        result = adapter.predict(request, work_dir=work_dir, output_name="input")
    except ModelInferenceError as exc:
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={"event": "inference_failed", "error": str(exc)},
            error=str(exc),
        )
        raise
    fmt = "mmcif" if result.format == "mmcif" else "pdb"
    row = register_predicted_structure(
        session,
        settings,
        protein,
        source="chai1",
        external_id=external_id,
        model_version="chai1",
        data=result.coordinates.encode("utf-8"),
        fmt=fmt,
        metadata={
            "executable": info.get("executable"),
            "ligand_smiles": ligand_smiles,
            "partner_accession": partner_accession,
            "scores": result.confidence.get("scores"),
            "candidate_files": result.provenance.get("candidate_files"),
        },
    )
    if result.confidence:
        row.confidence_metadata = result.confidence
        session.flush()
    _finish_execution(
        session,
        execution,
        ok=True,
        log_entry={
            "event": "completed",
            "structure_id": row.id,
            "confidence": result.confidence,
            "note": "computational hypothesis; not a measured binding event",
        },
    )
    return {
        "execution_id": execution.id,
        "status": "completed",
        "engine": "chai1",
        "structure_id": row.id,
        "external_id": external_id,
        "confidence": result.confidence,
        "affinity": None,
        "interpretation": "computational prediction (Chai-1); not experimental evidence",
    }


__all__ = [
    "build_boltz_input",
    "locate_boltz",
    "parse_boltz_outputs",
    "predict_interaction",
    "predict_interaction_chai",
]
