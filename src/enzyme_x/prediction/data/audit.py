"""Experimental-data audit (Phase 3 §0/§3): ground truth about what Phase 1 stored.

The audit is deliberately read-only and descriptive: it counts stored
experiments by endpoint/unit/evidence, linkage coverage, and condition
presence so dataset-readiness decisions rest on evidence, not assumptions.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.database.models import Experiment, Protein, Publication
from enzyme_x.prediction.targets.registry import map_endpoint


def audit_experiments(session: Session) -> dict[str, Any]:
    experiments = session.query(Experiment).all()
    proteins_with_seq = (
        session.query(Protein).filter(Protein.sequence.is_not(None)).count()
    )
    report: dict[str, Any] = {
        "total_experiments": len(experiments),
        "experiments_with_numeric_value": 0,
        "experiments_with_unit": 0,
        "experiments_with_protein": 0,
        "experiments_with_publication": 0,
        "experiments_with_substrate": 0,
        "proteins_total": session.query(Protein).count(),
        "proteins_with_sequence": proteins_with_seq,
        "publications_total": session.query(Publication).count(),
        "endpoints": {},
        "units": {},
        "evidence_status": {},
        "sources": {},
        "material_categories": {},
        "condition_presence": {
            "temperature_c": 0,
            "ph": 0,
            "duration": 0,
            "enzyme_concentration": 0,
        },
        "target_mapping_preview": {},
        "notes": [],
    }
    target_counts: Counter[str] = Counter()
    for exp in experiments:
        if exp.value is not None:
            report["experiments_with_numeric_value"] += 1
        if exp.unit:
            report["experiments_with_unit"] += 1
        if exp.protein_id:
            report["experiments_with_protein"] += 1
        if exp.publication_id:
            report["experiments_with_publication"] += 1
        if exp.substrate_id:
            report["experiments_with_substrate"] += 1
        _bump(report["endpoints"], exp.endpoint)
        _bump(report["units"], exp.unit)
        _bump(report["evidence_status"], exp.evidence_status)
        _bump(report["sources"], exp.source)
        _bump(report["material_categories"], exp.material_category)
        if exp.temperature_c is not None:
            report["condition_presence"]["temperature_c"] += 1
        if exp.ph is not None:
            report["condition_presence"]["ph"] += 1
        if exp.duration_value is not None:
            report["condition_presence"]["duration"] += 1
        if exp.enzyme_concentration_value is not None:
            report["condition_presence"]["enzyme_concentration"] += 1
        substrate = exp.substrate
        abbr = substrate.abbreviation if substrate is not None else None
        target, reason = map_endpoint(
            exp.endpoint,
            substrate_abbreviation=abbr,
            material_category=exp.material_category,
        )
        key = target.id if target else f"unmapped:{reason}"
        target_counts[key] += 1
    report["target_mapping_preview"] = dict(target_counts.most_common())
    if report["total_experiments"] == 0:
        report["notes"].append(
            "No experiment records stored. Run a Phase 1 sync with assays "
            "(e.g. `enzyme-x prediction data import-pazy`) before building datasets."
        )
    if report["experiments_with_numeric_value"] == 0 and experiments:
        report["notes"].append(
            "Experiments exist but none carry numeric values; quantitative "
            "regression targets cannot be built from these records."
        )
    report["endpoints"] = dict(sorted(report["endpoints"].items()))
    return report


def _bump(counter: dict[str, int], key: Any) -> None:
    label = str(key) if key is not None else "<null>"
    counter[label] = counter.get(label, 0) + 1
