"""Consolidated protein intelligence profiles (Phase 2 §9).

A profile keeps categories separate — sequence descriptors, embeddings,
structural descriptors/confidence, database annotations, experimental
annotations — and never merges everything into one untyped vector.
Exports always carry provenance (method, version, checksum, model
revision) so every value can be reconstructed to its origin.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from enzyme_x.core.enums import FeatureCategory
from enzyme_x.protein_intelligence.features.physicochemical import (
    FEATURE_SCHEMA_VERSION,
    FeatureValue,
)

PROFILE_VERSION = "1.0.0"


def build_profile(
    *,
    protein: dict[str, Any],
    validation: dict[str, Any] | None = None,
    descriptors: Iterable[FeatureValue] | None = None,
    embeddings: Iterable[dict[str, Any]] | None = None,
    structures: Iterable[dict[str, Any]] | None = None,
    feature_sets: Iterable[dict[str, Any]] | None = None,
    structural_features: Iterable[dict[str, Any]] | None = None,
    interaction_hypotheses: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    descriptor_rows = [f.model_dump(mode="json") for f in (descriptors or [])]
    categories: dict[str, Any] = {
        FeatureCategory.SEQUENCE_DESCRIPTOR.value: descriptor_rows,
        FeatureCategory.PROTEIN_EMBEDDING.value: list(embeddings or []),
        FeatureCategory.STRUCTURAL_DESCRIPTOR.value: list(structures or []),
    }
    # Sprint 2/3: structural-feature sets and interaction hypotheses are
    # separate, labelled categories (added only when supplied so legacy
    # profile shapes are unchanged).
    if structural_features is not None:
        categories["structural_features"] = list(structural_features)
    if interaction_hypotheses is not None:
        categories["interaction_hypotheses"] = list(interaction_hypotheses)
    return {
        "profile_version": PROFILE_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "protein": protein,
        "categories": categories,
        "sequence_validation": validation,
        "feature_sets": list(feature_sets or []),
        "scientific_notes": [
            (
                "Sequence descriptors are computed from sequence; they are not experimental "
                "measurements."
            ),
            "Embeddings are computational representations, not enzyme activities.",
            (
                "Predicted structures are not experimentally determined structures; "
                "pLDDT is not an "
                "experimental B-factor."
            ),
        ],
    }


def export_profile_json(profile: dict[str, Any], output_path: str | Path) -> dict[str, Any]:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(profile, indent=2, sort_keys=True, default=str)
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "checksum_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "bytes": len(text.encode("utf-8")),
    }


def export_descriptors_csv(
    descriptors: Iterable[FeatureValue], output_path: str | Path
) -> dict[str, Any]:
    """Long-format labelled CSV: one row per descriptor with provenance."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "feature_name",
        "category",
        "value",
        "unit",
        "method",
        "software",
        "software_version",
        "sequence_sha256",
        "engineered_at",
        "note",
    ]
    rows = list(descriptors)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for feature in rows:
            writer.writerow(
                {
                    "feature_name": feature.name,
                    "category": feature.category.value,
                    "value": feature.value,
                    "unit": feature.unit,
                    "method": feature.method,
                    "software": feature.software,
                    "software_version": feature.software_version,
                    "sequence_sha256": feature.sequence_sha256,
                    "engineered_at": feature.engineered_at.isoformat()
                    if feature.engineered_at
                    else None,
                    "note": feature.note,
                }
            )
    data = path.read_bytes()
    return {
        "path": str(path),
        "checksum_sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "descriptor_count": len(rows),
    }


def export_embedding_bundle(
    embedding_record: dict[str, Any],
    store_root: Path,
    destination_dir: str | Path,
) -> dict[str, Any]:
    """Copy a pooled embedding .npy + metadata.json into a labelled bundle."""
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    source = Path(store_root) / embedding_record["artifact_path"]
    if not source.exists():
        raise FileNotFoundError(f"embedding artifact not found: {source}")
    target = destination / "pooled.npy"
    shutil.copyfile(source, target)
    metadata = {
        "embedding_id": embedding_record.get("id"),
        "protein_id": embedding_record.get("protein_id"),
        "sequence_sha256": embedding_record.get("sequence_sha256"),
        "model_name": embedding_record.get("model_name"),
        "model_id": embedding_record.get("model_id"),
        "model_revision": embedding_record.get("model_revision"),
        "tokenizer_revision": embedding_record.get("tokenizer_revision"),
        "dimension": embedding_record.get("dimension"),
        "pooling": embedding_record.get("pooling"),
        "layer_index": embedding_record.get("layer_index"),
        "dtype": embedding_record.get("dtype"),
        "model_type": embedding_record.get("model_type"),
        "artifact_checksum_sha256": embedding_record.get("artifact_checksum"),
        "category": FeatureCategory.PROTEIN_EMBEDDING.value,
        "label": "protein_embedding (computational representation, not experimental activity)",
    }
    meta_path = destination / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return {"directory": str(destination), "metadata": str(meta_path), "pooled": str(target)}
