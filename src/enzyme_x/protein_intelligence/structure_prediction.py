"""Structure prediction via OpenFold3 (external subprocess runner).

OpenFold3 is an open-source AlphaFold3 reproduction (Apache-2.0). It is
invoked as an external binary (``run_openfold predict --query_json=...``)
with an AlphaFold3-format JSON input; this module owns the input
generation, the fixed-argv subprocess call (no shell), output discovery,
and registration of the result as a predicted ``ProteinStructure`` plus
a ``ModelExecution`` provenance record. When no executable is available
the service fails honestly with install instructions — it never
fabricates coordinates.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings
from enzyme_x.core.enums import ModelExecutionStatus
from enzyme_x.core.exceptions import (
    DataValidationError,
    ModelInferenceError,
    ModelNotInstalledError,
    NotFoundError,
)
from enzyme_x.database.models import Protein
from enzyme_x.database.protein_models import ModelExecution, ProteinStructure
from enzyme_x.logging import get_logger
from enzyme_x.protein_intelligence.service import _software_versions
from enzyme_x.protein_intelligence.structures.store import StructureStore

logger = get_logger(__name__)


def get_protein(session: Session, identifier: str) -> Protein:
    """Resolve a protein by internal id or UniProt accession."""
    protein = session.get(Protein, identifier)
    if protein is None:
        protein = session.query(Protein).filter(Protein.uniprot_accession == identifier).first()
    if protein is None:
        raise NotFoundError("Protein", identifier)
    return protein


def locate_openfold3(settings: Settings, executable: str | None = None) -> Path:
    """Resolve the run_openfold executable or raise an actionable error."""
    candidates = [executable, settings.openfold3_path, "run_openfold", "openfold3"]
    for candidate in candidates:
        if not candidate:
            continue
        resolved = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if resolved:
            return Path(resolved)
    raise ModelNotInstalledError(
        "OpenFold3 executable not found. Install it with `pip install openfold3` "
        "and run `setup_openfold` once (or set ENZYME_X_OPENFOLD3_PATH). "
        "See docs/protein-intelligence/advanced-models.md."
    )


def register_predicted_structure(
    session: Session,
    settings: Settings,
    protein: Protein,
    *,
    source: str,
    external_id: str,
    model_version: str,
    data: bytes,
    fmt: str,
    metadata: dict[str, Any],
) -> ProteinStructure:
    """Persist predicted coordinates + register the ProteinStructure row.

    Shared by the OpenFold3 and Boltz runners. Predicted structures are
    stored distinctly from experimental/downloaded ones (source +
    classification make provenance unambiguous downstream).
    """
    store = StructureStore(settings.structures_dir)
    stored = store.save_bytes(
        source=source,
        external_id=external_id,
        model_version=model_version,
        kind="coordinate",
        data=data,
        format=fmt,
    )
    row = ProteinStructure(
        protein_id=protein.id,
        external_id=external_id,
        source=source,
        classification="predicted",
        model_version=model_version,
        coordinate_path=stored["relative_path"],
        coordinate_checksum=stored["checksum_sha256"],
        coordinate_format=fmt,
        sequence_mapping_status="predicted_unmapped",
        experimental_metadata={"engine": source, **metadata},
        confidence_metadata={},
    )
    session.add(row)
    session.flush()
    return row


def _new_execution(
    session: Session, *, model_name: str, configuration: dict[str, Any]
) -> ModelExecution:
    execution = ModelExecution(
        model_name=model_name,
        status=ModelExecutionStatus.RUNNING.value,
        input_count=1,
        configuration=configuration,
        software_versions=_software_versions(),
        started_at=datetime.now(UTC),
        log=[],
    )
    session.add(execution)
    session.flush()
    return execution


def _finish_execution(
    session: Session,
    execution: ModelExecution,
    *,
    ok: bool,
    log_entry: dict[str, Any],
    error: str | None = None,
) -> None:
    execution.status = (
        ModelExecutionStatus.COMPLETED.value if ok else ModelExecutionStatus.FAILED.value
    )
    execution.success_count = 1 if ok else 0
    execution.failed_count = 0 if ok else 1
    execution.error = error
    execution.log = [*(execution.log or []), log_entry]
    execution.ended_at = datetime.now(UTC)
    session.commit()


def predict_structure_openfold3(
    session: Session,
    settings: Settings,
    identifier: str,
    *,
    executable: str | None = None,
    timeout_seconds: float | None = None,
    seeds: tuple[int, ...] = (1,),
) -> dict[str, Any]:
    """Predict one protein's structure with OpenFold3 and register it.

    ``seeds`` become the AF3-format ``modelSeeds`` (deterministic given a
    fixed checkpoint/environment); every seed value is recorded in the
    execution configuration so reruns are reproducible and comparable.
    """
    protein = get_protein(session, identifier)
    sequence = (protein.sequence or "").strip()
    if not sequence:
        raise DataValidationError(f"protein {identifier} has no sequence to predict")
    exe = locate_openfold3(settings, executable)
    timeout = timeout_seconds or settings.structure_tool_timeout_seconds

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    label = protein.uniprot_accession or protein.id
    external_id = f"{label}-of3-{stamp}"
    work_dir = settings.structures_dir / "_runs" / f"openfold3-{protein.id[:8]}-{stamp}"
    out_dir = work_dir / "output"
    work_dir.mkdir(parents=True, exist_ok=True)
    query = {
        "name": f"enzyme_x_{label}",
        "modelSeeds": [int(seed) for seed in seeds] or [1],
        "sequences": [{"proteinChain": {"sequence": sequence, "count": 1}}],
    }
    query_path = work_dir / "query.json"
    query_path.write_text(json.dumps(query), encoding="utf-8")

    execution = _new_execution(
        session,
        model_name="openfold3",
        configuration={
            "engine": "openfold3",
            "executable": str(exe),
            "protein_id": protein.id,
            "accession": protein.uniprot_accession,
            "sequence_length": len(sequence),
            "timeout_seconds": timeout,
            "seeds": [int(seed) for seed in seeds],
        },
    )
    session.commit()
    argv = [
        str(exe),
        "predict",
        f"--query_json={query_path}",
        f"--output_dir={out_dir}",
    ]
    logger.info("running OpenFold3 for %s: %s", label, " ".join(argv))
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
            error=f"OpenFold3 timed out after {timeout} seconds",
        )
        raise ModelInferenceError(
            f"OpenFold3 timed out after {timeout} seconds for protein {label}"
        ) from exc
    except OSError as exc:
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={"event": "launch_error", "error": str(exc)},
            error=str(exc),
        )
        raise ModelInferenceError(f"failed to launch OpenFold3: {exc}") from exc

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
            error=f"OpenFold3 exited with code {completed.returncode}: {tail[-500:]}",
        )
        raise ModelInferenceError(f"OpenFold3 failed (exit {completed.returncode}): {tail[-500:]}")

    candidates = sorted(out_dir.rglob("*.cif")) + sorted(out_dir.rglob("*.pdb"))
    if not candidates:
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={"event": "no_output", "output_dir": str(out_dir)},
            error=f"OpenFold3 produced no .cif/.pdb output under {out_dir}",
        )
        raise ModelInferenceError(f"OpenFold3 produced no structure output under {out_dir}")
    preferred = next((c for c in candidates if "model" in c.name.lower()), candidates[0])
    data = preferred.read_bytes()
    fmt = "mmcif" if preferred.suffix == ".cif" else "pdb"
    row = register_predicted_structure(
        session,
        settings,
        protein,
        source="openfold3",
        external_id=external_id,
        model_version="openfold3",
        data=data,
        fmt=fmt,
        metadata={
            "executable": str(exe),
            "query_file": str(query_path),
            "output_file": preferred.name,
            "seeds": [int(seed) for seed in seeds],
        },
    )
    confidence = _harvest_confidence_jsons(out_dir)
    if confidence:
        row.confidence_metadata = confidence
        session.flush()
    _finish_execution(
        session,
        execution,
        ok=True,
        log_entry={
            "event": "completed",
            "structure_id": row.id,
            "external_id": external_id,
            "coordinate_path": row.coordinate_path,
            "coordinate_checksum": row.coordinate_checksum,
        },
    )
    session.refresh(row)
    return {
        "structure_id": row.id,
        "external_id": external_id,
        "source": "openfold3",
        "classification": "predicted",
        "coordinate_path": row.coordinate_path,
        "coordinate_checksum": row.coordinate_checksum,
        "execution_id": execution.id,
        "status": "completed",
    }


def _harvest_confidence_jsons(out_dir: Path) -> dict[str, Any]:
    """Merge scalar confidence values from any JSON sidecars in ``out_dir``.

    AlphaFold-family runners emit varying filenames; this harvester only
    keeps JSON scalars (never lists of per-residue arrays) so the
    ``confidence_metadata`` column stays a compact summary.
    """
    merged: dict[str, Any] = {}
    for candidate in sorted(out_dir.rglob("*.json")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            if isinstance(value, (int, float)) and key not in merged:
                merged[key] = value
    return merged


def _protein_sequence(session: Session, identifier: str) -> tuple[Any, str]:
    protein = get_protein(session, identifier)
    sequence = (protein.sequence or "").strip()
    if not sequence:
        raise DataValidationError(f"protein {identifier} has no sequence to predict")
    return protein, sequence


def predict_structure_esmfold2(
    session: Session,
    settings: Settings,
    identifier: str,
    *,
    variant: str = "esmfold2-fast",
    seeds: tuple[int, ...] = (1,),
    num_loops: int = 20,
    num_sampling_steps: int = 100,
    num_diffusion_samples: int = 1,
    device: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Predict with ESMFold2 (in-process Biohub adapter) and register it.

    The heavy lifting lives in
    :class:`enzyme_x.model_zoo.structure.esmfold2.ESMFold2Adapter`;
    this runner owns DB registration/provenance exactly like OpenFold3.
    Missing ``esm`` package/weights fail loudly before any row exists
    beyond the execution record.
    """
    from enzyme_x.model_zoo.storage.cache import (
        sequence_sha256,
        structure_cache_key,
    )
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest
    from enzyme_x.model_zoo.structure.esmfold2 import ESMFold2Adapter

    protein, sequence = _protein_sequence(session, identifier)
    resolved_device = device or (
        settings.protein_device if settings.protein_device != "auto" else "cuda"
    )
    adapter = ESMFold2Adapter(variant, device=resolved_device, model_id=model_id)
    info = adapter.load()  # raises ModelNotInstalledError with guidance if gated out
    cache_key = structure_cache_key(
        sequence_digest=sequence_sha256(sequence),
        model_id=str(info["model_id"]),
        model_revision=info.get("model_revision"),
        settings={
            "num_loops": num_loops,
            "num_sampling_steps": num_sampling_steps,
            "num_diffusion_samples": num_diffusion_samples,
            "device": resolved_device,
        },
        seeds=tuple(int(seed) for seed in seeds),
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    label = protein.uniprot_accession or protein.id
    external_id = f"{label}-{adapter.model_key}-{stamp}"
    execution = _new_execution(
        session,
        model_name=adapter.model_key,
        configuration={
            "engine": adapter.model_key,
            "model_id": str(info["model_id"]),
            "model_revision": info.get("model_revision"),
            "protein_id": protein.id,
            "accession": protein.uniprot_accession,
            "sequence_length": len(sequence),
            "seeds": [int(seed) for seed in seeds],
            "num_loops": num_loops,
            "num_sampling_steps": num_sampling_steps,
            "num_diffusion_samples": num_diffusion_samples,
            "device": resolved_device,
            "structure_cache_key": cache_key,
        },
    )
    session.commit()
    request = StructurePredictionRequest(
        sequences=[{"id": "A", "kind": "protein", "sequence": sequence}],
        seeds=tuple(int(seed) for seed in seeds),
        num_diffusion_samples=num_diffusion_samples,
        num_loops=num_loops,
        num_sampling_steps=num_sampling_steps,
    )
    try:
        result = adapter.predict(request)
    except (ModelInferenceError, DataValidationError) as exc:
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={"event": "inference_failed", "error": str(exc)},
            error=str(exc),
        )
        raise
    source = adapter.model_key.replace("-", "_")
    row = register_predicted_structure(
        session,
        settings,
        protein,
        source=source,
        external_id=external_id,
        model_version=str(info["model_id"]),
        data=result.coordinates.encode("utf-8"),
        fmt=result.format,
        metadata={
            "variant": adapter.model_key,
            "model_revision": info.get("model_revision"),
            "seeds": [int(seed) for seed in seeds],
            "structure_cache_key": cache_key,
            "provenance": result.provenance,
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
            "external_id": external_id,
            "coordinate_path": row.coordinate_path,
            "coordinate_checksum": row.coordinate_checksum,
            "confidence": result.confidence,
        },
    )
    session.refresh(row)
    return {
        "structure_id": row.id,
        "external_id": external_id,
        "source": source,
        "classification": "predicted",
        "coordinate_path": row.coordinate_path,
        "coordinate_checksum": row.coordinate_checksum,
        "execution_id": execution.id,
        "status": "completed",
        "model_version": str(info["model_id"]),
        "confidence": result.confidence,
        "structure_cache_key": cache_key,
    }


def predict_structure_alphafold3(
    session: Session,
    settings: Settings,
    identifier: str,
    *,
    seeds: tuple[int, ...] = (1,),
    checkout_path: str | Path | None = None,
    model_dir: str | Path | None = None,
    db_dir: str | Path | None = None,
    timeout_seconds: float | None = None,
    extra_argv: list[str] | None = None,
) -> dict[str, Any]:
    """Predict with the official AlphaFold 3 checkout and register it.

    Weights/databases are operator-supplied (request-gated terms, never
    bundled). Missing checkout/parameters raise ``ModelNotInstalledError``
    with provisioning guidance before any execution row is created.
    """
    from enzyme_x.model_zoo.storage.cache import sequence_sha256, structure_cache_key
    from enzyme_x.model_zoo.structure.alphafold3 import AlphaFold3Adapter
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest

    protein, sequence = _protein_sequence(session, identifier)
    adapter = AlphaFold3Adapter(
        checkout_path=checkout_path or settings.alphafold3_path,
        model_dir=model_dir or settings.alphafold3_model_dir,
        db_dir=db_dir or settings.alphafold3_db_dir,
        timeout_seconds=timeout_seconds or settings.structure_tool_timeout_seconds,
    )
    info = adapter.load()  # validates checkout + parameter dir presence
    cache_key = structure_cache_key(
        sequence_digest=sequence_sha256(sequence),
        model_id="alphafold3",
        model_revision=None,
        settings={"engine": "alphafold3-official"},
        seeds=tuple(int(seed) for seed in seeds),
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    label = protein.uniprot_accession or protein.id
    external_id = f"{label}-alphafold3-{stamp}"
    work_dir = settings.structures_dir / "_runs" / f"alphafold3-{protein.id[:8]}-{stamp}"
    work_dir.mkdir(parents=True, exist_ok=True)
    execution = _new_execution(
        session,
        model_name="alphafold3",
        configuration={
            "engine": "alphafold3",
            "runner": str(info.get("runner")),
            "protein_id": protein.id,
            "accession": protein.uniprot_accession,
            "sequence_length": len(sequence),
            "seeds": [int(seed) for seed in seeds],
            "timeout_seconds": timeout_seconds or settings.structure_tool_timeout_seconds,
            "structure_cache_key": cache_key,
            "weights_terms": "AlphaFold 3 Model Parameters Terms of Use (operator-supplied)",
        },
    )
    session.commit()
    request = StructurePredictionRequest(
        sequences=[{"id": "A", "kind": "protein", "sequence": sequence}],
        seeds=tuple(int(seed) for seed in seeds),
    )
    try:
        result = adapter.predict(
            request,
            work_dir=work_dir,
            name=f"enzyme_x_{label}",
            extra_argv=extra_argv,
        )
    except ModelInferenceError as exc:
        _finish_execution(
            session,
            execution,
            ok=False,
            log_entry={"event": "inference_failed", "error": str(exc)},
            error=str(exc),
        )
        raise
    row = register_predicted_structure(
        session,
        settings,
        protein,
        source="alphafold3",
        external_id=external_id,
        model_version="alphafold3",
        data=result.coordinates.encode("utf-8"),
        fmt=result.format,
        metadata={
            "runner": str(info.get("runner")),
            "seeds": [int(seed) for seed in seeds],
            "structure_cache_key": cache_key,
            "weights_terms": "AlphaFold 3 Model Parameters Terms of Use (operator-supplied)",
            "provenance": result.provenance,
        },
    )
    confidence = {k: v for k, v in result.confidence.items() if k != "raw_summary"}
    if confidence:
        row.confidence_metadata = confidence
        session.flush()
    _finish_execution(
        session,
        execution,
        ok=True,
        log_entry={
            "event": "completed",
            "structure_id": row.id,
            "external_id": external_id,
            "coordinate_path": row.coordinate_path,
            "coordinate_checksum": row.coordinate_checksum,
            "confidence": confidence,
        },
    )
    session.refresh(row)
    return {
        "structure_id": row.id,
        "external_id": external_id,
        "source": "alphafold3",
        "classification": "predicted",
        "coordinate_path": row.coordinate_path,
        "coordinate_checksum": row.coordinate_checksum,
        "execution_id": execution.id,
        "status": "completed",
        "model_version": "alphafold3",
        "confidence": confidence,
        "structure_cache_key": cache_key,
    }


__all__ = [
    "get_protein",
    "locate_openfold3",
    "predict_structure_alphafold3",
    "predict_structure_esmfold2",
    "predict_structure_openfold3",
    "register_predicted_structure",
]
