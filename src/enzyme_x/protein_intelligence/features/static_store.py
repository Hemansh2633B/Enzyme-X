"""Checksummed persistence for explicit static geometry/motif fixtures.

The general protein feature-set table already has the required provenance and
uniqueness fields.  A content-derived schema suffix keeps successive payloads
immutable instead of overwriting a previous structure's features.  No live
structure retrieval or chemistry engine is performed here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.config import Settings
from enzyme_x.core.enums import FeatureCategory
from enzyme_x.database.protein_models import ProteinFeatureSet
from enzyme_x.protein_intelligence.features.static import (
    STATIC_FEATURE_SCHEMA_VERSION,
    static_row_features,
)
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
)
from enzyme_x.simulation.schemas import PROVENANCE_RECORD_TYPE

STATIC_FEATURE_CATEGORY = FeatureCategory.STRUCTURAL_DESCRIPTOR.value


def _json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _artifact_path(settings: Settings, path: Path) -> str:
    try:
        return str(path.relative_to(settings.data_dir))
    except ValueError:
        return str(path)


def _resolve_artifact(settings: Settings, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else settings.data_dir / path


def validate_static_payload(payload: Mapping[str, Any], sequence: str | None) -> str:
    """Validate provenance and return the normalized sequence digest."""

    normalized = normalize_sequence_for_analysis(sequence)
    if not normalized:
        raise ValueError("static features require a non-empty protein sequence")
    if payload.get("record_type") != PROVENANCE_RECORD_TYPE:
        raise ValueError("static features must be computational_prediction records")
    metadata = payload.get("metadata") or {}
    provenance = payload.get("provenance") or {}
    if provenance.get("record_type", PROVENANCE_RECORD_TYPE) != PROVENANCE_RECORD_TYPE:
        raise ValueError("static provenance has a non-computational record type")
    if (
        metadata.get("experimental_validation") is True
        or provenance.get("experimental_validation") is True
    ):
        raise ValueError("static features cannot be marked experimentally validated")
    static_row_features(payload)
    digest = sequence_sha256(normalized)
    if digest is None:  # defensive: normalized was checked as non-empty above
        raise ValueError("static features require a non-empty protein sequence")
    supplied = provenance.get("sequence_sha256")
    if supplied is not None and supplied != digest:
        raise ValueError("static payload sequence digest does not match the protein")
    return digest


def write_static_feature_set(
    db: Session,
    settings: Settings,
    *,
    protein: Any,
    payload: Mapping[str, Any],
    structure: Any | None = None,
    commit: bool = True,
) -> ProteinFeatureSet:
    """Persist one immutable static payload and its feature-set row.

    ``protein`` and ``structure`` are ORM objects supplied by the service.  A
    caller may use a synthetic structure row in a fixture; no coordinates are
    downloaded or inferred.  Repeating identical content is idempotent, while
    different content receives a different schema suffix and row.
    """

    digest = validate_static_payload(payload, getattr(protein, "sequence", None))
    document = copy.deepcopy(dict(payload))
    provenance = dict(document.get("provenance") or {})
    provenance.update(
        {
            "record_type": PROVENANCE_RECORD_TYPE,
            "experimental_validation": False,
            "sequence_sha256": digest,
        }
    )
    if structure is not None:
        provenance["structure"] = {
            "id": structure.id,
            "source": structure.source,
            "external_id": structure.external_id,
            "coordinate_checksum": structure.coordinate_checksum,
            "classification": structure.classification,
        }
    document["provenance"] = provenance
    text = _json_text(document)
    content_hash = _digest_text(text)
    # Keep the DB String(50) field within its bound while making the full
    # checksum available in metadata and the artifact filename.
    schema_version = f"{STATIC_FEATURE_SCHEMA_VERSION}:{content_hash[:24]}"
    artifact_dir = settings.feature_sets_dir / digest
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"static_{content_hash[:20]}.json"
    temporary = artifact_path.with_suffix(".tmp.json")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(artifact_path)
    actual_hash = _digest_text(artifact_path.read_text(encoding="utf-8"))
    if actual_hash != content_hash:  # pragma: no cover - defensive I/O check
        raise ValueError("static artifact checksum changed while writing")

    statement = select(ProteinFeatureSet).where(
        ProteinFeatureSet.protein_id == protein.id,
        ProteinFeatureSet.sequence_sha256 == digest,
        ProteinFeatureSet.feature_schema_version == schema_version,
        ProteinFeatureSet.category == STATIC_FEATURE_CATEGORY,
    )
    row = db.scalar(statement)
    metadata = {
        "schema": STATIC_FEATURE_SCHEMA_VERSION,
        "record_type": PROVENANCE_RECORD_TYPE,
        "sequence_sha256": digest,
        "payload_sha256": content_hash,
        "experimental_validation": False,
        "provenance": provenance,
        # Retain a readable copy for service responses and recovery audits.
        # The builder still requires and verifies the immutable artifact.
        "payload": document,
    }
    available_count = sum(
        1
        for name, available in (document.get("availability") or {}).items()
        if available
        and isinstance((document.get("features") or {}).get(name), (int, float))
        and not isinstance((document.get("features") or {}).get(name), bool)
        and math.isfinite((document.get("features") or {})[name])
    )
    values = {
        "artifact_path": _artifact_path(settings, artifact_path),
        "artifact_checksum": content_hash,
        "descriptor_count": available_count,
        "extraction_software_version": "enzyme-x-static/1",
        "metadata_": metadata,
    }
    if row is None:
        row = ProteinFeatureSet(
            protein_id=protein.id,
            sequence_sha256=digest,
            feature_schema_version=schema_version,
            category=STATIC_FEATURE_CATEGORY,
            **values,
        )
        db.add(row)
    else:
        for key, value in values.items():
            setattr(row, key, value)
    if commit:
        db.commit()
    else:
        db.flush()
    return row


def load_static_feature_set(
    row: ProteinFeatureSet, settings: Settings, *, expected_digest: str | None = None
) -> dict[str, Any]:
    """Load and verify one persisted static artifact for the builder."""

    if not row.artifact_path or not row.artifact_checksum:
        raise ValueError("static feature set has no checksummed artifact")
    if expected_digest is not None and row.sequence_sha256 != expected_digest:
        raise ValueError("static feature set sequence digest mismatch")
    path = _resolve_artifact(settings, row.artifact_path)
    if not path.is_file():
        raise ValueError(f"static feature artifact is missing: {path}")
    actual = _digest_text(path.read_text(encoding="utf-8"))
    if actual != row.artifact_checksum:
        raise ValueError("static feature artifact checksum mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("static feature artifact must contain a JSON object")
    metadata = row.metadata_ if isinstance(row.metadata_, dict) else {}
    if metadata.get("schema") != STATIC_FEATURE_SCHEMA_VERSION:
        raise ValueError("feature set is not a static geometry/motif payload")
    if metadata.get("record_type") != PROVENANCE_RECORD_TYPE:
        raise ValueError("static feature set has non-computational provenance")
    if metadata.get("experimental_validation") is True:
        raise ValueError("static feature set cannot be experimentally validated")
    static_row_features(payload)
    return payload


__all__ = [
    "STATIC_FEATURE_CATEGORY",
    "load_static_feature_set",
    "validate_static_payload",
    "write_static_feature_set",
]
