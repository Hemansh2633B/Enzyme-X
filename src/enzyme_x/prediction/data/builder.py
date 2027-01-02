"""PAZy experimental dataset engine (Phase 3 §5).

Builds immutable, versioned modelling datasets from Phase 1 ``Experiment``
records for one registered target at a time. Rules enforced here:

- Original values/units preserved; normalized values are *added* with a
  recorded conversion method (see ``data.units``).
- Distinct endpoints/targets are never merged; oligomer-material assays are
  ineligible for polymer targets (target registry).
- Unknown/incompatible units and non-numeric/censored values are excluded
  with explicit reasons — never guessed.
- Replicates (same protein + publication + normalized conditions) are
  aggregated into one observation with full provenance; they are never
  treated as independent proteins.
- Sequence clusters are computed for leakage-safe grouping (§7).
- Cached Phase 2 embeddings are reused read-only; this module never runs
  a transformer (generate embeddings first via the Phase 2 CLI/service).
- Eligibility gates (minimum observations / proteins / publications) are
  evaluated and stored; an ineligible build is still persisted with its
  reasons so the decision trail is auditable.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from enzyme_x.config import Settings
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.database.models import Experiment, ImportedDataset, Publication
from enzyme_x.database.prediction_models import DatasetObservation, PredictionDataset
from enzyme_x.database.repositories import PredictionRepository, ProteinIntelligenceRepository
from enzyme_x.database.simulation_models import SimulationFeatureSet
from enzyme_x.prediction.data.conditions import (
    CONDITION_FEATURE_SCHEMA_VERSION,
    extract_conditions,
)
from enzyme_x.prediction.data.units import convert
from enzyme_x.prediction.splits.clustering import cluster_sequences
from enzyme_x.prediction.targets.registry import (
    get_target,
    map_endpoint,
    rate_derivation_formula,
)
from enzyme_x.protein_intelligence.features.static import (
    STATIC_FEATURE_SCHEMA_VERSION,
    static_row_features,
)
from enzyme_x.protein_intelligence.features.static_store import (
    STATIC_FEATURE_CATEGORY,
    load_static_feature_set,
)
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
)
from enzyme_x.simulation.ensemble import ensemble_row_features
from enzyme_x.simulation.features import FEATURE_NAMES as SIMULATION_FEATURE_NAMES
from enzyme_x.simulation.features import FEATURE_SCHEMA_VERSION as SIMULATION_FEATURE_SCHEMA_VERSION
from enzyme_x.simulation.features import simulation_row_features
from enzyme_x.simulation.schemas import PROVENANCE_RECORD_TYPE

BUILDER_VERSION = "prediction-dataset-2.1.0"
SIMULATION_PAYLOAD_SCHEMA_VERSION = "prediction.simulation/1"
AGGREGATIONS = ("median", "mean", "first")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _substrate_abbreviation(experiment: Experiment) -> str | None:
    substrate = experiment.substrate
    if substrate is not None:
        abbr = abbreviation_of(substrate)
        if abbr:
            return str(abbr)
    props = experiment.substrate_properties or {}
    for key in ("abbreviation", "substrate_abbreviation", "material_abbreviation"):
        if props.get(key):
            return str(props[key])
    material = str(experiment.material_name or "").upper()
    if re.search(r"\bPET\b", material):
        return "PET"
    return None


def abbreviation_of(substrate: Any) -> str | None:
    return getattr(substrate, "abbreviation", None)


def _numeric_value(experiment: Experiment) -> tuple[float | None, str | None]:
    """Return (value, unit) to normalize, preferring stored normalized fields."""
    if experiment.normalized_value is not None and experiment.normalized_unit:
        return float(experiment.normalized_value), str(experiment.normalized_unit)
    if experiment.value is not None:
        return float(experiment.value), experiment.unit
    if experiment.value_text:
        try:
            return float(str(experiment.value_text).strip()), experiment.unit
        except ValueError:
            return None, experiment.unit  # censored/free-text: excluded by caller
    return None, experiment.unit


def _replicate_key(
    *,
    protein_id: str,
    publication_id: str | None,
    conditions: dict[str, Any],
) -> str:
    def rounded(value: Any) -> Any:
        return round(float(value), 6) if isinstance(value, (int, float)) else value

    def loading_value(*keys: str) -> Any:
        # Do not use `or`: a real zero is a value, not a missing field.
        for key in keys:
            value = conditions.get(key)
            if value is not None:
                return rounded(value)
        return None

    signature = {
        "protein_id": protein_id,
        "publication_id": publication_id or "unknown_publication",
        "temperature_c": rounded(conditions.get("temperature_c")),
        "ph": rounded(conditions.get("ph")),
        "duration_hours": rounded(conditions.get("duration_hours")),
        "enzyme_loading": (
            loading_value(
                "enzyme_loading_mg_ml",
                "enzyme_loading_molar_mm",
                "enzyme_loading_percent",
            ),
            conditions.get("enzyme_loading_dimension"),
        ),
        "substrate_concentration": (
            loading_value(
                "substrate_loading_mass_mg_ml",
                "substrate_loading_molar_mm",
                "substrate_loading_percent",
            ),
            conditions.get("substrate_loading_dimension"),
        ),
        "assay_method": conditions.get("assay_method"),
        "material_name": conditions.get("material_name"),
        "material_category": conditions.get("material_category"),
    }
    payload = json.dumps(signature, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _aggregate(values: list[float], method: str) -> float:
    if method == "mean":
        return float(statistics.fmean(values))
    if method == "first":
        return float(values[0])
    return float(statistics.median(values))


def _derive_rate_value(
    *,
    target: Any,
    base_target: Any,
    base_value: float,
    base_conversion_method: str,
    conditions: dict[str, Any],
) -> tuple[float | None, str | None, dict[str, Any] | None]:
    """Derive one rate from a single base endpoint, or return an exclusion."""

    formula = rate_derivation_formula(target)
    if formula is None:
        return None, "unknown_rate_derivation", None
    try:
        numeric_base = float(base_value)
    except (TypeError, ValueError):
        return None, "non_numeric_or_missing_value", None
    if not math.isfinite(numeric_base):
        return None, "non_numeric_or_missing_value", None

    duration = conditions.get("duration_hours")
    if duration is None:
        return None, "missing_duration_for_rate", None
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        return None, "missing_duration_for_rate", None
    if not math.isfinite(duration) or duration <= 0.0:
        return None, "invalid_duration_for_rate", None
    prerequisites: dict[str, float] = {"duration_hours": duration}
    derived = numeric_base / duration
    if "enzyme_loading_mg_ml" in target.rate_requires:
        loading = conditions.get("enzyme_loading_mg_ml")
        if loading is None:
            return None, "missing_enzyme_loading_for_rate", None
        try:
            loading = float(loading)
        except (TypeError, ValueError):
            return None, "missing_enzyme_loading_for_rate", None
        if not math.isfinite(loading) or loading <= 0.0:
            return None, "invalid_enzyme_loading_for_rate", None
        prerequisites["enzyme_loading_mg_ml"] = loading
        derived = derived / loading
    derivation = {
        "derived_from_target": base_target.id,
        "rate_target": target.id,
        "derivation_formula": formula,
        "base_value_normalized": numeric_base,
        "base_unit_canonical": base_target.canonical_unit,
        "base_conversion_method": base_conversion_method,
        "prerequisite_values": prerequisites,
        # A short alias is convenient for artifact consumers; both names carry
        # the same immutable values, never a second interpretation.
        "prerequisites": prerequisites,
    }
    return derived, None, derivation


class DatasetBuilder:
    """Builds versioned per-target datasets from stored experiments."""

    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.prediction_repo = PredictionRepository(session)
        self.intelligence_repo = ProteinIntelligenceRepository(session)
        self._descriptor_cache: dict[str, tuple[dict[str, float], str]] = {}
        self._structure_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._embedding_cache: dict[tuple[str, str], np.ndarray | None] = {}
        self._simulation_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._static_cache: dict[tuple[str, str], dict[str, Any]] = {}

    # -- Phase 3 simulation lookup ---------------------------------------------
    def _simulation_for(self, protein_id: str, digest: str | None) -> dict[str, Any]:
        """Return one exact protein+sequence feature-set payload, if valid.

        Dataset artifacts are immutable snapshots.  Later simulation runs do
        not alter an already-built dataset; a rebuild selects the newest valid
        exact-digest row deterministically and records its provenance.
        """

        cache_key = (protein_id, digest or "")
        if cache_key in self._simulation_cache:
            return self._simulation_cache[cache_key]
        payload: dict[str, Any] = {
            "schema_version": SIMULATION_PAYLOAD_SCHEMA_VERSION,
            "feature_schema_version": SIMULATION_FEATURE_SCHEMA_VERSION,
            "record_type": PROVENANCE_RECORD_TYPE,
            "features": {},
            "ensemble": {},
            "availability": {},
            "masks": {},
            "metadata": {},
            "warnings": [],
            "provenance": {
                "status": "missing",
                "feature_set_id": None,
                "run_id": None,
                "sequence_sha256": digest,
                "record_type": PROVENANCE_RECORD_TYPE,
                "experimental_validation": False,
            },
        }
        if not digest:
            self._simulation_cache[cache_key] = payload
            return payload

        candidates = list(
            self.session.query(SimulationFeatureSet)
            .filter(
                SimulationFeatureSet.protein_id == protein_id,
                SimulationFeatureSet.sequence_sha256 == digest,
                SimulationFeatureSet.record_type == PROVENANCE_RECORD_TYPE,
            )
            .order_by(SimulationFeatureSet.created_at.desc(), SimulationFeatureSet.id.desc())
            .all()
        )
        rejected: list[dict[str, str]] = []
        for candidate in candidates:
            metadata = candidate.metadata_ if isinstance(candidate.metadata_, dict) else {}
            reason: str | None = None
            if metadata.get("record_type", PROVENANCE_RECORD_TYPE) != PROVENANCE_RECORD_TYPE:
                reason = "non_computational_metadata"
            elif metadata.get("experimental_validation") is True:
                reason = "experimental_validation_is_not_permitted"
            extraction = {
                "record_type": metadata.get("record_type", PROVENANCE_RECORD_TYPE),
                "provenance": metadata.get("provenance") or {},
                "features": metadata.get("features") or {},
                "ensemble": metadata.get("ensemble") or {},
                "availability": metadata.get("availability") or {},
                "masks": metadata.get("masks") or {},
                "metadata": metadata.get("extraction") or {},
                "warnings": metadata.get("warnings") or [],
            }
            if reason is None:
                try:
                    if any(
                        not isinstance(extraction[key], dict)
                        for key in ("features", "ensemble", "availability", "masks")
                    ):
                        raise TypeError("feature payload maps must be JSON objects")
                    # Validate before selecting; never expose a partial or
                    # contradictory payload as a model-ready simulation block.
                    simulation_row_features(extraction)
                    ensemble_row_features(extraction)
                except (EnzymeXError, TypeError, ValueError) as exc:
                    reason = str(exc)
            if reason is not None:
                rejected.append({"feature_set_id": candidate.id, "reason": reason})
                continue

            payload.update(
                {
                    "feature_schema_version": candidate.feature_schema_version,
                    "features": extraction["features"],
                    "ensemble": extraction["ensemble"],
                    "availability": extraction["availability"],
                    "masks": extraction["masks"],
                    "metadata": extraction["metadata"],
                    "warnings": extraction["warnings"],
                    "provenance": {
                        "status": "loaded",
                        "selection": "exact_protein_and_sequence_sha256_latest_valid",
                        "feature_set_id": candidate.id,
                        "feature_set_sequence_sha256": candidate.sequence_sha256,
                        "run_id": candidate.run_id,
                        "config_hash": candidate.config_hash,
                        "artifact_path": candidate.artifact_path,
                        "artifact_checksum": candidate.artifact_checksum,
                        "extraction_software_version": candidate.extraction_software_version,
                        "engine": metadata.get("engine"),
                        "record_type": candidate.record_type,
                        "experimental_validation": False,
                        "rejected_feature_sets": rejected,
                    },
                }
            )
            break
        else:
            payload["provenance"].update(
                {
                    "status": "invalid" if rejected else "missing",
                    "rejected_feature_sets": rejected,
                }
            )
        self._simulation_cache[cache_key] = payload
        return payload

    # -- Phase 2 lookups --------------------------------------------------------
    def _descriptors_for(self, protein: Any) -> tuple[dict[str, float], str]:
        if protein.id in self._descriptor_cache:
            return self._descriptor_cache[protein.id]
        descriptors: dict[str, float] = {}
        source = "unavailable"
        normalized = normalize_sequence_for_analysis(protein.sequence)
        digest = sequence_sha256(normalized) if normalized else None
        # 1) Stored Phase 2 feature-set artifact.
        if digest:
            from enzyme_x.core.enums import FeatureCategory
            from enzyme_x.protein_intelligence.features.physicochemical import (
                FEATURE_SCHEMA_VERSION,
            )

            row = self.intelligence_repo.feature_set(
                protein.id,
                digest,
                FEATURE_SCHEMA_VERSION,
                FeatureCategory.SEQUENCE_DESCRIPTOR.value,
            )
            if row is not None and row.artifact_path:
                path = self.settings.data_dir / row.artifact_path
                if path.exists():
                    data = json.loads(path.read_text(encoding="utf-8"))
                    for item in data.get("features", []):
                        value = item.get("value")
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            descriptors[item["name"]] = float(value)
                    if descriptors:
                        source = "stored_feature_set"
        # 2) Deterministic on-the-fly extraction (pure function; not persisted).
        if not descriptors and normalized:
            from enzyme_x.protein_intelligence.features.physicochemical import (
                extract_physicochemical_features,
                features_as_dict,
            )

            computed = features_as_dict(extract_physicochemical_features(normalized))
            descriptors = {
                k: float(v)
                for k, v in computed.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if descriptors:
                source = "computed_on_fly"
        result = (descriptors, source)
        self._descriptor_cache[protein.id] = result
        return result

    def _static_for(self, protein_id: str, digest: str | None) -> dict[str, Any]:
        """Load the newest valid exact-digest static feature artifact."""

        cache_key = (protein_id, digest or "")
        if cache_key in self._static_cache:
            return self._static_cache[cache_key]
        missing: dict[str, Any] = {
            "schema_version": STATIC_FEATURE_SCHEMA_VERSION,
            "record_type": PROVENANCE_RECORD_TYPE,
            "features": {},
            "availability": {},
            "masks": {},
            "feature_names": [],
            "metadata": {},
            "provenance": {
                "status": "missing",
                "feature_set_id": None,
                "sequence_sha256": digest,
                "record_type": PROVENANCE_RECORD_TYPE,
                "experimental_validation": False,
            },
        }
        if not digest:
            self._static_cache[cache_key] = missing
            return missing
        try:
            candidates = self.intelligence_repo.feature_sets_for(protein_id)
        except Exception:  # noqa: BLE001 - static block is optional
            candidates = []
        rejected: list[dict[str, str]] = []
        for candidate in candidates:
            if candidate.sequence_sha256 != digest or candidate.category != STATIC_FEATURE_CATEGORY:
                continue
            metadata = candidate.metadata_ if isinstance(candidate.metadata_, dict) else {}
            if metadata.get("schema") != STATIC_FEATURE_SCHEMA_VERSION:
                continue
            try:
                if metadata.get("record_type") != PROVENANCE_RECORD_TYPE:
                    raise ValueError("non_computational_static_metadata")
                if metadata.get("experimental_validation") is True:
                    raise ValueError("experimental_static_validation_is_not_permitted")
                payload = load_static_feature_set(
                    candidate, self.settings, expected_digest=digest
                )
                supplied = (payload.get("provenance") or {}).get("sequence_sha256")
                if supplied is not None and supplied != digest:
                    raise ValueError("static payload sequence digest mismatch")
                static_row_features(payload)
            except Exception as exc:  # noqa: BLE001 - reject only this optional artifact
                rejected.append({"feature_set_id": candidate.id, "reason": str(exc)})
                continue
            provenance = dict(payload.get("provenance") or {})
            provenance.update(
                {
                    "status": "loaded",
                    "selection": "exact_protein_and_sequence_sha256_latest_valid",
                    "feature_set_id": candidate.id,
                    "artifact_path": candidate.artifact_path,
                    "artifact_checksum": candidate.artifact_checksum,
                    "record_type": PROVENANCE_RECORD_TYPE,
                    "experimental_validation": False,
                    "rejected_feature_sets": rejected,
                }
            )
            payload["provenance"] = provenance
            self._static_cache[cache_key] = payload
            return payload
        missing["provenance"].update(
            {"status": "invalid" if rejected else "missing", "rejected_feature_sets": rejected}
        )
        self._static_cache[cache_key] = missing
        return missing

    def _structure_for(self, protein_id: str, digest: str | None = None) -> dict[str, Any]:
        cache_key = (protein_id, digest or "")
        if cache_key in self._structure_cache:
            return self._structure_cache[cache_key]
        features: dict[str, Any] = {
            "structure_coverage": None,
            "mean_plddt": None,
            "bfactor_mean": None,
        }
        try:
            structures = self.intelligence_repo.structures_for(protein_id)
        except Exception:  # noqa: BLE001 - structure block is optional
            structures = []
        for structure in structures:
            analyses = self.intelligence_repo.structure_analyses_for(structure.id)
            chosen = next(
                (a for a in analyses if a.coverage is not None), analyses[0] if analyses else None
            )
            if chosen is None:
                continue
            features["structure_coverage"] = chosen.coverage
            summary = chosen.confidence_summary or {}
            mean = summary.get("mean")
            if summary.get("kind") == "plddt" and isinstance(mean, (int, float)):
                features["mean_plddt"] = float(mean)
            elif summary.get("kind") == "bfactor" and isinstance(mean, (int, float)):
                features["bfactor_mean"] = float(mean)
            break
        static_payload = self._static_for(protein_id, digest)
        features.update(static_row_features(static_payload))
        features["static_provenance"] = static_payload.get("provenance") or {}
        self._structure_cache[cache_key] = features
        return features

    def _embedding_for(
        self, protein: Any, *, model_name: str | None, expected_dim: int | None
    ) -> np.ndarray | None:
        if not model_name:
            return None
        cache_key = (protein.id, model_name)
        if cache_key in self._embedding_cache:
            cached = self._embedding_cache[cache_key]
            if cached is not None and expected_dim is not None and cached.shape[0] != expected_dim:
                return None
            return cached
        vector: np.ndarray | None = None
        rows = self.intelligence_repo.embeddings_for(protein.id)
        from enzyme_x.protein_intelligence.sequence.validation import (
            normalize_sequence_for_analysis as _norm,
        )

        digest = sequence_sha256(_norm(protein.sequence))
        for row in rows:
            if row.model_name != model_name:
                continue
            if digest and row.sequence_sha256 != digest:
                continue
            try:
                from enzyme_x.protein_intelligence.embeddings.store import EmbeddingStore

                store = EmbeddingStore(self.settings.embeddings_dir)
                loaded = np.asarray(store.load_pooled(row.artifact_path), dtype=float)
            except Exception:  # noqa: BLE001 - missing/corrupt artifact -> missing embedding
                continue
            if expected_dim is not None and loaded.shape[0] != expected_dim:
                continue
            vector = loaded
            break
        self._embedding_cache[cache_key] = vector
        return vector

    # -- main build ---------------------------------------------------------------------
    def build(
        self,
        target_key: str,
        *,
        aggregation: str = "median",
        embedding_model_name: str | None = None,
        cluster_threshold: float | None = None,
    ) -> dict[str, Any]:
        target = get_target(target_key)
        if target is None or not target.enabled:
            raise EnzymeXError(f"unknown or disabled prediction target {target_key!r}")
        endpoint_target = get_target(target.rate_of) if target.rate_of else target
        if endpoint_target is None or not endpoint_target.enabled:
            raise EnzymeXError(f"unknown or disabled base target for {target_key!r}")
        derivation_formula = rate_derivation_formula(target) if target.rate_of else None
        if target.rate_of and derivation_formula is None:
            raise EnzymeXError(f"rate target {target_key!r} has no recorded derivation formula")
        if aggregation not in AGGREGATIONS:
            raise EnzymeXError(f"unsupported aggregation {aggregation!r}; expected {AGGREGATIONS}")
        threshold = (
            cluster_threshold
            if cluster_threshold is not None
            else float(self.settings.prediction_sequence_identity_threshold)
        )
        self.prediction_repo.upsert_target(
            target_key=target.id,
            name=target.name,
            description=target.description,
            dimension=target.dimension,
            canonical_unit=target.canonical_unit,
            definition=target.model_dump(mode="json"),
            enabled=target.enabled,
        )
        self.session.flush()

        experiments = self.session.query(Experiment).order_by(Experiment.id).all()
        exclusions: list[dict[str, Any]] = []
        exclusion_counter: Counter[str] = Counter()
        other_target_count = 0

        def exclude(experiment: Experiment, reason: str) -> None:
            exclusion_counter[reason.split(":")[0]] += 1
            exclusions.append(
                {
                    "experiment_id": experiment.id,
                    "reason": reason,
                    "endpoint": experiment.endpoint,
                    "protein_id": experiment.protein_id,
                }
            )

        # Pass 1: eligibility + normalization.
        prepared: list[dict[str, Any]] = []
        for experiment in experiments:
            mapped, reason = map_endpoint(
                experiment.endpoint,
                substrate_abbreviation=_substrate_abbreviation(experiment),
                material_category=experiment.material_category,
            )
            if mapped is None:
                if reason.startswith("material_category_ineligible") or (
                    mapped is None
                    and _looks_like_target_endpoint(experiment.endpoint, endpoint_target)
                ):
                    exclude(experiment, reason)
                else:
                    other_target_count += 1
                continue
            if mapped.id != endpoint_target.id:
                other_target_count += 1
                continue
            evidence_type = str(experiment.evidence_type or "").lower()
            if evidence_type and "experiment" not in evidence_type:
                exclude(experiment, f"non_experimental_evidence:{evidence_type}")
                continue
            value, unit = _numeric_value(experiment)
            if value is None:
                exclude(experiment, "non_numeric_or_missing_value")
                continue
            conversion = convert(
                value,
                unit,
                expected_dimension=endpoint_target.dimension,
                expected_canonical_unit=endpoint_target.canonical_unit,
                molar_mass_g_mol=endpoint_target.molar_mass_g_mol,
            )
            if not conversion.ok:
                exclude(experiment, conversion.reason or "unit_conversion_failed")
                continue
            if conversion.normalized_value is None:
                exclude(experiment, "missing_normalized_value")
                continue
            protein: Any = experiment.protein
            if protein is None:
                exclude(experiment, "missing_protein")
                continue
            normalized_seq = normalize_sequence_for_analysis(protein.sequence)
            if not normalized_seq:
                exclude(experiment, "missing_sequence")
                continue
            # Reuse the same per-protein descriptor cache for the v3 condition
            # derivation.  In particular, no MW is inferred from an accession.
            descriptors, descriptor_source = self._descriptors_for(protein)
            # A sequence-derived MW is not a cached experimental descriptor.
            # Use it for the loading derivation only when the descriptor artifact
            # was actually stored; retain on-the-fly descriptors for other features.
            protein_mw = (
                descriptors.get("molecular_weight")
                if descriptor_source == "stored_feature_set"
                else None
            )
            conditions = extract_conditions(
                experiment,
                protein_molecular_weight_da=protein_mw,
            )
            value_normalized: float | None = conversion.normalized_value
            derivation = None
            if target.rate_of:
                value_normalized, rate_exclusion, derivation = _derive_rate_value(
                    target=target,
                    base_target=endpoint_target,
                    base_value=float(conversion.normalized_value),
                    base_conversion_method=conversion.method_id,
                    conditions=conditions,
                )
                if rate_exclusion:
                    exclude(experiment, rate_exclusion)
                    continue
            prepared_item = {
                "experiment": experiment,
                "protein": protein,
                "sequence": normalized_seq,
                "sequence_sha256": sequence_sha256(normalized_seq),
                "value_normalized": value_normalized,
                "conversion_method": conversion.method_id,
                "conversion_method_description": conversion.method_description,
                "conditions": conditions,
                "descriptors": descriptors,
                "descriptor_source": descriptor_source,
            }
            if derivation is not None:
                prepared_item["derivation"] = derivation
            prepared.append(prepared_item)

        # Pass 2: replicate grouping + aggregation.
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in prepared:
            experiment = item["experiment"]
            key = _replicate_key(
                protein_id=experiment.protein_id,
                publication_id=experiment.publication_id,
                conditions=item["conditions"],
            )
            groups.setdefault(key, []).append(item)

        aggregated: list[dict[str, Any]] = []
        for key in sorted(groups):
            items = sorted(
                groups[key],
                key=lambda i: str(i["experiment"].source_record_id or i["experiment"].id),
            )
            values = [float(i["value_normalized"]) for i in items]
            first = items[0]
            experiment = first["experiment"]
            group_descriptors: dict[str, float] | None = first.get("descriptors")
            group_descriptor_source: str | None = first.get("descriptor_source")
            if group_descriptors is None or group_descriptor_source is None:
                group_descriptors, group_descriptor_source = self._descriptors_for(first["protein"])
            derivation = first.get("derivation")
            aggregation_info = {
                "method": aggregation,
                "n_replicates": len(items),
                "values": values,
                "experiment_ids": [i["experiment"].id for i in items],
            }
            if first.get("conversion_method_description"):
                aggregation_info["conversion_method_description"] = first[
                    "conversion_method_description"
                ]
            if derivation is not None:
                derivation = dict(derivation)
                base_values = [float(item["derivation"]["base_value_normalized"]) for item in items]
                derivation["base_value_normalized"] = _aggregate(base_values, aggregation)
                derivation["base_values"] = base_values
                derivation["base_conversion_methods"] = [
                    item["derivation"]["base_conversion_method"] for item in items
                ]
                aggregation_info["target_derivation"] = derivation
            aggregated_row = {
                "replicate_group_key": key,
                "protein": first["protein"],
                "sequence": first["sequence"],
                "sequence_sha256": first["sequence_sha256"],
                "publication_id": experiment.publication_id,
                "value_normalized": _aggregate(values, aggregation),
                "conversion_method": first["conversion_method"],
                "conversion_method_description": first.get("conversion_method_description", ""),
                "endpoint_raw": experiment.endpoint,
                "value_raw": experiment.value,
                "unit_raw": experiment.unit,
                "conditions": first["conditions"],
                "descriptors": group_descriptors,
                "descriptor_source": group_descriptor_source,
                "structure": self._structure_for(
                    experiment.protein_id, first["sequence_sha256"]
                ),
                "aggregation": aggregation_info,
                "experiment_id": experiment.id,
            }
            if derivation is not None:
                aggregated_row["derivation"] = derivation
            aggregated.append(aggregated_row)
        # Publication years (additive; enables chronological evaluation).
        _pub_ids = {r["publication_id"] for r in aggregated if r.get("publication_id")}
        _pub_years: dict[str, int | None] = {}
        if _pub_ids:
            for pub_id, pub_year in (
                self.session.query(Publication.id, Publication.publication_year)
                .filter(Publication.id.in_(_pub_ids))
                .all()
            ):
                _pub_years[str(pub_id)] = pub_year
        for row in aggregated:
            row["publication_year"] = _pub_years.get(str(row.get("publication_id")))

        aggregated.sort(
            key=lambda r: (
                r["protein"].uniprot_accession or r["protein"].id,
                r["replicate_group_key"],
            )
        )

        # Simulation features are an immutable dataset snapshot.  The raw
        # payload is persisted for provenance; the canonical row block retains
        # values and masks but is the only source of sim_* model inputs.
        for row in aggregated:
            row["simulation_features"] = self._simulation_for(
                row["protein"].id, row["sequence_sha256"]
            )
            row["simulation"] = simulation_row_features(row["simulation_features"])
            row["ensemble"] = ensemble_row_features(row["simulation_features"])
        simulation_feature_counts = dict.fromkeys(SIMULATION_FEATURE_NAMES, 0)
        simulation_rows_with_values = 0
        simulation_feature_set_ids: set[str] = set()
        simulation_rejected_count = 0
        for row in aggregated:
            simulation = row["simulation"]
            row_has_value = False
            for name in SIMULATION_FEATURE_NAMES:
                if (
                    simulation.get(f"sim_available_{name}") is True
                    and simulation.get(f"sim_missing_{name}") is False
                    and simulation.get(f"sim_{name}") is not None
                ):
                    simulation_feature_counts[name] += 1
                    row_has_value = True
            simulation_rows_with_values += int(row_has_value)
            provenance = row["simulation_features"].get("provenance") or {}
            if provenance.get("feature_set_id"):
                simulation_feature_set_ids.add(str(provenance["feature_set_id"]))
            simulation_rejected_count += len(provenance.get("rejected_feature_sets") or [])
        observation_total = len(aggregated)
        simulation_coverage = (
            float(simulation_rows_with_values / observation_total) if observation_total else None
        )
        simulation_report = {
            "schema_version": SIMULATION_PAYLOAD_SCHEMA_VERSION,
            "record_type": PROVENANCE_RECORD_TYPE,
            "experimental_validation": False,
            "observation_count": observation_total,
            "rows_with_values": simulation_rows_with_values,
            "rows_missing": observation_total - simulation_rows_with_values,
            "coverage": simulation_coverage,
            "feature_coverage": {
                name: (
                    float(simulation_feature_counts[name] / observation_total)
                    if observation_total
                    else None
                )
                for name in SIMULATION_FEATURE_NAMES
            },
            "distinct_feature_sets": len(simulation_feature_set_ids),
            "rejected_feature_sets": simulation_rejected_count,
            "model_inputs": "sim_* values only",
            "masks": "canonical row and artifact metadata",
        }

        # Clustering (leakage-safe grouping).
        sequences_by_protein: dict[str, str] = {}
        for row in aggregated:
            sequences_by_protein[row["protein"].id] = row["sequence"]
        clustering = cluster_sequences(
            sequences_by_protein,
            threshold=threshold,
            mmseqs_path=self.settings.prediction_mmseqs2_path,
        )

        # Embeddings (cached Phase 2 artifacts only).
        embedding_dim: int | None = None
        embedding_matrix: np.ndarray | None = None
        if embedding_model_name:
            probe: np.ndarray | None = None
            for row in aggregated:
                probe = self._embedding_for(
                    row["protein"], model_name=embedding_model_name, expected_dim=None
                )
                if probe is not None:
                    embedding_dim = int(probe.shape[0])
                    break
            if embedding_dim is not None:
                embedding_matrix = np.full(
                    (len(aggregated), embedding_dim), np.nan, dtype=np.float32
                )
                for index, row in enumerate(aggregated):
                    vec = self._embedding_for(
                        row["protein"],
                        model_name=embedding_model_name,
                        expected_dim=embedding_dim,
                    )
                    row["has_embedding"] = vec is not None
                    if vec is not None:
                        embedding_matrix[index] = vec.astype(np.float32)
            else:
                for row in aggregated:
                    row["has_embedding"] = False
        else:
            for row in aggregated:
                row["has_embedding"] = False

        # Eligibility gates.
        protein_ids = {r["protein"].id for r in aggregated}
        publication_ids = {r["publication_id"] for r in aggregated if r["publication_id"]}
        unknown_publication_rows = sum(1 for r in aggregated if not r["publication_id"])
        embedding_coverage = (
            float(np.mean([r["has_embedding"] for r in aggregated]))
            if aggregated and embedding_model_name
            else None
        )
        reasons: list[str] = []
        if len(aggregated) < int(self.settings.prediction_min_observations):
            reasons.append(
                f"insufficient_aggregated_observations:{len(aggregated)}"
                f"<{self.settings.prediction_min_observations}"
            )
        if len(protein_ids) < int(self.settings.prediction_min_proteins):
            reasons.append(
                f"insufficient_independent_proteins:{len(protein_ids)}"
                f"<{self.settings.prediction_min_proteins}"
            )
        if len(publication_ids) < int(self.settings.prediction_min_publications):
            reasons.append(
                f"insufficient_linked_publications:{len(publication_ids)}"
                f"<{self.settings.prediction_min_publications}"
            )
        if clustering["cluster_count"] < 3:
            reasons.append(f"insufficient_sequence_clusters:{clustering['cluster_count']}<3")
        status = "not_eligible" if reasons else "ready"
        eligibility = {
            "status": status,
            "reasons": reasons,
            "thresholds": {
                "min_aggregated_observations": int(self.settings.prediction_min_observations),
                "min_independent_proteins": int(self.settings.prediction_min_proteins),
                "min_linked_publications": int(self.settings.prediction_min_publications),
                "min_sequence_clusters": 3,
            },
            "counts": {
                "aggregated_observations": len(aggregated),
                "independent_proteins": len(protein_ids),
                "linked_publications": len(publication_ids),
                "sequence_clusters": int(clustering["cluster_count"]),
                "unknown_publication_rows": unknown_publication_rows,
                "rows_with_simulation_values": simulation_rows_with_values,
            },
        }

        source_set = {str(item["experiment"].source) for group in groups.values() for item in group}
        is_synthetic = source_set == {"synthetic_test"} and bool(source_set)

        version = self.prediction_repo.latest_dataset_version(target.id) + 1
        dataset = PredictionDataset(
            target_key=target.id,
            version=version,
            status=status,
            aggregation_method=aggregation,
            embedding_model_name=embedding_model_name,
            embedding_dim=embedding_dim,
            observation_count=len(aggregated),
            raw_experiment_count=len(experiments),
            protein_count=len(protein_ids),
            publication_count=len(publication_ids),
            cluster_count=int(clustering["cluster_count"]),
            embedding_coverage=embedding_coverage,
            simulation_coverage=simulation_coverage,
            eligibility=eligibility,
            summary={
                "exclusion_reasons": dict(exclusion_counter.most_common()),
                "exclusions": exclusions[:50],
                "exclusion_count": len(exclusions),
                "other_target_experiments_ignored": other_target_count,
                "replicate_groups": len(groups),
                "descriptor_sources": dict(Counter(r["descriptor_source"] for r in aggregated)),
                "sources": sorted(source_set),
                "simulation": simulation_report,
            },
            manifest={},
            is_synthetic=is_synthetic,
        )
        self.session.add(dataset)
        self.session.flush()

        for index, row in enumerate(aggregated):
            self.session.add(
                DatasetObservation(
                    dataset_id=dataset.id,
                    row_index=index,
                    experiment_id=row["experiment_id"],
                    protein_id=row["protein"].id,
                    protein_accession=row["protein"].uniprot_accession,
                    publication_id=row["publication_id"],
                    sequence_sha256=row["sequence_sha256"],
                    cluster_key=clustering["assignments"].get(row["protein"].id),
                    replicate_group_key=row["replicate_group_key"],
                    endpoint_raw=row["endpoint_raw"],
                    value_raw=row["value_raw"],
                    unit_raw=row["unit_raw"],
                    value_normalized=float(row["value_normalized"]),
                    unit_canonical=target.canonical_unit,
                    conversion_method=row["conversion_method"],
                    aggregation=row["aggregation"],
                    conditions=row["conditions"],
                    descriptors=row["descriptors"],
                    structure_features=row["structure"],
                    simulation_features=row["simulation_features"],
                    has_embedding=bool(row.get("has_embedding")),
                )
            )

        # Artifacts (rows JSON.gz + optional embedding matrix .npy).
        out_dir = self.settings.prediction_datasets_dir / target.id / f"v{version}"
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact_rows = []
        for index, row in enumerate(aggregated):
            artifact_row = {
                "row_index": index,
                "protein_id": row["protein"].id,
                "protein_accession": row["protein"].uniprot_accession,
                "publication_id": row["publication_id"],
                "experiment_id": row["experiment_id"],
                "sequence_sha256": row["sequence_sha256"],
                "cluster_key": clustering["assignments"].get(row["protein"].id),
                "replicate_group_key": row["replicate_group_key"],
                "y": float(row["value_normalized"]),
                "unit_canonical": target.canonical_unit,
                "endpoint_raw": row["endpoint_raw"],
                "value_raw": row["value_raw"],
                "unit_raw": row["unit_raw"],
                "conversion_method": row["conversion_method"],
                "conversion_method_description": row.get("conversion_method_description", ""),
                "aggregation": row["aggregation"],
                "conditions": row["conditions"],
                "descriptors": row["descriptors"],
                "structure": row["structure"],
                "simulation": row["simulation"],
                "ensemble": row["ensemble"],
                "simulation_provenance": row["simulation_features"].get("provenance") or {},
                "ensemble_provenance": row["ensemble"].get("ensemble_provenance") or {},
                "has_embedding": bool(row.get("has_embedding")),
            }
            if row.get("derivation") is not None:
                artifact_row["derivation"] = row["derivation"]
                # Top-level aliases make the derivation visible to existing artifact readers;
                # the nested object retains the complete, non-duplicated provenance document.
                artifact_row.update(row["derivation"])
            artifact_rows.append(artifact_row)
        # Sprint 1 (Task 5): complete versioning/provenance for the manifest.
        source_versions = Counter(
            str(e.dataset_version) if e.dataset_version else "unknown" for e in experiments
        )
        source_checksums: dict[str, str] = {}
        if source_set:
            imported_rows: list[ImportedDataset] = list(
                self.session.query(ImportedDataset)
                .filter(ImportedDataset.source.in_(sorted(source_set)))
                .all()
            )
            for imported in imported_rows:
                source_checksums[str(imported.source)] = str(imported.checksum)
        manifest = {
            "builder_version": BUILDER_VERSION,
            "transformation_version": BUILDER_VERSION,
            "feature_schema_version": CONDITION_FEATURE_SCHEMA_VERSION,
            "conditions_schema_version": CONDITION_FEATURE_SCHEMA_VERSION,
            "replicate_grouping_note": (
                "exp-conditions-v3 rebuilds may regroup replicates relative to v2; "
                "this is expected because loading dimensions are now fingerprinted explicitly"
            ),
            "source_version": source_versions.most_common(1)[0][0] if source_versions else None,
            "source_versions": dict(source_versions),
            "source_checksums": source_checksums,
            "provenance": {
                "sources": sorted(source_set),
                "source_checksums": source_checksums,
                "builder_version": BUILDER_VERSION,
                "feature_schema_version": CONDITION_FEATURE_SCHEMA_VERSION,
                "conditions_schema_version": CONDITION_FEATURE_SCHEMA_VERSION,
                "replicate_grouping_note": (
                    "v3 rebuilds may regroup replicates versus v2; expected, not a bug"
                ),
                "simulation": {
                    "join": "protein_id and exact sequence_sha256",
                    "selection": "newest valid feature set at build time",
                    "record_type": PROVENANCE_RECORD_TYPE,
                    "experimental_validation": False,
                },
            },
            "included_observation_count": len(aggregated),
            "excluded_count": len(exclusions),
            "raw_experiment_count": len(experiments),
            "built_at": datetime.now(UTC).isoformat(),
            "target": target.model_dump(mode="json"),
            "aggregation_method": aggregation,
            "embedding_model_name": embedding_model_name,
            "embedding_dim": embedding_dim,
            "simulation": simulation_report,
            "cluster_threshold": threshold,
            "clustering_method": clustering["method"],
            "cluster_assignments_protein_id": clustering["assignments"],
            "observation_count": len(aggregated),
            "exclusion_reasons": dict(exclusion_counter.most_common()),
            "is_synthetic": is_synthetic,
            "row_count": len(artifact_rows),
        }
        if target.rate_of:
            manifest.update(
                {
                    "derived_from_target": endpoint_target.id,
                    "rate_target": target.id,
                    "derivation_formula": derivation_formula,
                    "rate_requires": list(target.rate_requires),
                    "base_target": endpoint_target.id,
                    "base_target_definition": endpoint_target.model_dump(mode="json"),
                }
            )
            manifest["provenance"].update(
                {
                    "derived_from_target": endpoint_target.id,
                    "derivation_formula": derivation_formula,
                    "rate_requires": list(target.rate_requires),
                }
            )
        artifact_path = out_dir / "dataset.json.gz"
        payload = json.dumps({"manifest": manifest, "rows": artifact_rows}, sort_keys=True).encode(
            "utf-8"
        )
        with gzip.open(artifact_path, "wb") as handle:
            handle.write(payload)
        dataset.artifact_path = str(artifact_path.relative_to(self.settings.data_dir))
        dataset.artifact_checksum = _sha256_file(artifact_path)
        # Dataset checksum = artifact checksum (recorded in the DB manifest;
        # it cannot be embedded in the artifact payload itself).
        manifest["dataset_checksum"] = dataset.artifact_checksum
        if embedding_matrix is not None:
            emb_path = out_dir / "embeddings.npy"
            np.save(emb_path, embedding_matrix, allow_pickle=False)
            dataset.embedding_artifact_path = str(emb_path.relative_to(self.settings.data_dir))
            dataset.embedding_artifact_checksum = _sha256_file(emb_path)
        dataset.manifest = manifest
        self.session.commit()
        self.session.refresh(dataset)
        return dataset_summary(dataset, self.session)


def _looks_like_target_endpoint(endpoint: str | None, target: Any) -> bool:
    aliases = {a.lower().replace("_", " ") for a in target.endpoint_aliases}
    normalized = " ".join(str(endpoint or "").strip().lower().replace("_", " ").split())
    return normalized in aliases


def dataset_summary(dataset: PredictionDataset, session: Session) -> dict[str, Any]:
    return {
        "id": dataset.id,
        "target_key": dataset.target_key,
        "version": dataset.version,
        "status": dataset.status,
        "aggregation_method": dataset.aggregation_method,
        "embedding_model_name": dataset.embedding_model_name,
        "embedding_dim": dataset.embedding_dim,
        "observation_count": dataset.observation_count,
        "raw_experiment_count": dataset.raw_experiment_count,
        "protein_count": dataset.protein_count,
        "publication_count": dataset.publication_count,
        "cluster_count": dataset.cluster_count,
        "embedding_coverage": dataset.embedding_coverage,
        "simulation_coverage": dataset.simulation_coverage,
        "eligibility": dataset.eligibility,
        "summary": dataset.summary,
        "artifact_path": dataset.artifact_path,
        "artifact_checksum": dataset.artifact_checksum,
        "embedding_artifact_path": dataset.embedding_artifact_path,
        "is_synthetic": dataset.is_synthetic,
        "created_at": dataset.created_at.isoformat() if dataset.created_at else None,
    }


def load_dataset_rows(
    session: Session, settings: Settings, dataset: PredictionDataset
) -> list[dict[str, Any]]:
    """Load modelling rows (artifact preferred, DB observations as fallback)."""
    rows: list[dict[str, Any]] | None = None
    if dataset.artifact_path:
        path = settings.data_dir / dataset.artifact_path
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                payload = json.loads(handle.read())
            rows = payload["rows"]
    if rows is None:
        observations = PredictionRepository(session).observations_for(dataset.id)
        _pub_years_fb: dict[str, int | None] = {}
        _pub_ids_fb = {str(o.publication_id) for o in observations if o.publication_id}
        if _pub_ids_fb:
            from enzyme_x.database.models import Publication as _Publication

            for _pid, _pyear in (
                session.query(_Publication.id, _Publication.publication_year)
                .filter(_Publication.id.in_(_pub_ids_fb))
                .all()
            ):
                _pub_years_fb[str(_pid)] = _pyear
        rows = [
            {
                "row_index": obs.row_index,
                "protein_id": obs.protein_id,
                "protein_accession": obs.protein_accession,
                "publication_id": obs.publication_id,
                "publication_year": _pub_years_fb.get(str(obs.publication_id)),
                "experiment_id": obs.experiment_id,
                "sequence_sha256": obs.sequence_sha256,
                "cluster_key": obs.cluster_key,
                "replicate_group_key": obs.replicate_group_key,
                "y": obs.value_normalized,
                "unit_canonical": obs.unit_canonical,
                "endpoint_raw": obs.endpoint_raw,
                "value_raw": obs.value_raw,
                "unit_raw": obs.unit_raw,
                "conversion_method": obs.conversion_method,
                "conversion_method_description": (obs.aggregation or {}).get(
                    "conversion_method_description", ""
                ),
                "aggregation": obs.aggregation,
                "conditions": obs.conditions,
                "descriptors": obs.descriptors,
                "structure": obs.structure_features,
                "simulation": simulation_row_features(obs.simulation_features or {}),
                "ensemble": ensemble_row_features(obs.simulation_features or {}),
                "ensemble_provenance": ensemble_row_features(obs.simulation_features or {}).get(
                    "ensemble_provenance"
                )
                or {},
                "simulation_provenance": (obs.simulation_features or {}).get("provenance")
                or {
                    "status": "missing",
                    "feature_set_id": None,
                    "record_type": PROVENANCE_RECORD_TYPE,
                    "experimental_validation": False,
                },
                "has_embedding": obs.has_embedding,
            }
            for obs in observations
        ]
        for row, obs in zip(rows, observations, strict=True):
            derivation = (obs.aggregation or {}).get("target_derivation")
            if derivation is not None:
                row["derivation"] = derivation
                row.update(derivation)
    # Pre-WP1 artifacts have no simulation key.  Treat them as all-missing,
    # never as a live join or as an implicit backfill from feature sets.
    for row in rows:
        if not isinstance(row.get("simulation"), dict):
            payload = row.get("simulation_features") or {}
            row["simulation"] = simulation_row_features(payload)
            row["simulation_provenance"] = payload.get("provenance") or {
                "status": "missing",
                "feature_set_id": None,
                "record_type": PROVENANCE_RECORD_TYPE,
                "experimental_validation": False,
            }
        else:
            row.setdefault("simulation_provenance", {})
        if not isinstance(row.get("ensemble"), dict):
            # Artifacts written before WP3 have no ensemble observations.  Do
            # not reconstruct them from a later feature-set selection.
            row["ensemble"] = ensemble_row_features({})
            row["ensemble_provenance"] = row["ensemble"]["ensemble_provenance"]
        else:
            row.setdefault(
                "ensemble_provenance", row["ensemble"].get("ensemble_provenance") or {}
            )
    # Attach embeddings by row order.
    matrix: np.ndarray | None = None
    if dataset.embedding_artifact_path:
        emb_path = settings.data_dir / dataset.embedding_artifact_path
        if emb_path.exists():
            matrix = np.load(emb_path, allow_pickle=False)
    for index, row in enumerate(rows):
        if matrix is not None and index < matrix.shape[0]:
            vec: np.ndarray = matrix[index].astype(float)
            row["embedding"] = None if np.all(np.isnan(vec)) else vec
        else:
            row["embedding"] = None
    return rows
