"""Endpoint audit (WP2): what the corpus throws away, and what could be recovered.

The recorded PAZy build excluded 4,975 records as ``ambiguous_endpoint_tpa_and_mhet`` and 6,020 as
``no_target_definition_for_endpoint``. This module produces the table that decides what to do about
them — **per endpoint string**: count, unit dimension, what it maps to today, and a *proposal*.

Two rules make the output usable rather than wishful:

* a proposal is a proposal. ``proposed_target`` is advisory text plus a machine flag; nothing is
  renamed, merged or re-mapped by this audit. Recovering a record is a *new target* and a **new
  dataset version** (`prediction.targets.registry`), never an edit of an existing one;
* the dimension comes from ``prediction.data.units.classify``, so a rate or a per-enzyme quantity is
  reported as such instead of "unknown". A rate stays a rate.

Run it on a host that holds the database:

    enzyme-x prediction data endpoint-audit --json > endpoint_audit.json
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.database.models import Experiment
from enzyme_x.prediction.data.units import classify
from enzyme_x.prediction.targets.registry import (
    get_target,
    list_targets,
    map_endpoint,
    normalize_endpoint,
)

AUDIT_SCHEMA = "enzyme-x.endpoint-audit/1"

# Advisory proposals for the classes the corpus keeps discarding. Keys are reasons or feature
# probes; the values are what a reviewer should check, never an automatic mapping.
_PROPOSALS: dict[str, dict[str, Any]] = {
    "ambiguous_endpoint_tpa_and_mhet": {
        "proposed_target": "aromatic_release_total",
        "requires": (
            "row-level check that the record reports the TPA and MHET components separately (or "
            "states a sum); without components the mixture cannot be summed without inventing "
            "weights"
        ),
        "automatic": False,
    },
    "no_target_definition_for_endpoint": {
        "proposed_target": None,
        "requires": (
            "endpoint string review: name the quantity, then register a NEW governed target "
            "(rates and per-enzyme yields are separate endpoints, not concentrations)"
        ),
        "automatic": False,
    },
    "non_convertible_mass_rate": {
        "proposed_target": "activity_rate",
        "requires": (
            "register an activity/rate target with the study's own unit (mass-specific rate); do "
            "not convert into a concentration"
        ),
        "automatic": False,
    },
    "non_convertible_per_enzyme": {
        "proposed_target": "enzyme_normalised_yield",
        "requires": (
            "register a per-enzyme-yield target; needs enzyme loading to become a concentration"
        ),
        "automatic": False,
    },
    "mass_without_basis": {
        "proposed_target": None,
        "requires": "the record must state the basis (per litre of assay, or per gram of material)",
        "automatic": False,
    },
}


def _probe(endpoint: str, unit: str | None, reason: str) -> str:
    """Pick the advisory proposal key for one (endpoint, unit) group."""

    normalized = normalize_endpoint(endpoint)
    info = classify(unit)
    dimension = info.get("dimension")
    if dimension == "mass_rate_per_enzyme_mass":
        return "non_convertible_mass_rate"
    if dimension == "molar_per_enzyme_amount":
        return "non_convertible_per_enzyme"
    if dimension == "mass_unspecified":
        return "mass_without_basis"
    if any(marker in normalized for marker in ("tm", "melting", "topt", "optimal temp")):
        return "thermostability"
    return reason.split(":")[0]


_THERMOSTABILITY = {
    "proposed_target": "melting_temperature | optimal_temperature (both registered, disabled)",
    "requires": (
        "audit the exact PAZy endpoint strings, then enable the registered target; these are "
        "auxiliary endpoints, never PET-degradation labels"
    ),
    "automatic": False,
}


def audit_endpoints(session: Session, *, examples: int = 3) -> dict[str, Any]:
    """Summarise every stored experiment by endpoint string and unit dimension."""

    groups: dict[tuple[str, str], dict[str, Any]] = {}
    reason_counts: Counter[str] = Counter()
    target_counts: Counter[str] = Counter()
    target_units: defaultdict[str, set[str]] = defaultdict(set)
    target_proteins: defaultdict[str, set[str]] = defaultdict(set)
    target_publications: defaultdict[str, set[str]] = defaultdict(set)

    for experiment in session.query(Experiment).order_by(Experiment.id).all():
        endpoint = str(experiment.endpoint or "")
        unit = str(experiment.unit or "")
        key = (normalize_endpoint(endpoint), unit)
        entry = groups.setdefault(
            key,
            {
                "endpoint": endpoint,
                "endpoint_normalized": key[0],
                "unit": unit,
                "records": 0,
                "proteins": set(),
                "publications": set(),
                "examples": [],
                "mapped_target": None,
                "reason": None,
                "dimension": classify(unit)["dimension"],
                "unit_convertible": classify(unit)["convertible"],
                "unit_reason": classify(unit)["reason"],
            },
        )
        entry["records"] += 1
        if experiment.protein_id:
            entry["proteins"].add(str(experiment.protein_id))
        if experiment.publication_id:
            entry["publications"].add(str(experiment.publication_id))
        if len(entry["examples"]) < examples:
            entry["examples"].append(str(experiment.id))

        substrate = getattr(experiment.substrate, "abbreviation", None)
        target, reason = map_endpoint(
            endpoint,
            substrate_abbreviation=substrate,
            material_category=experiment.material_category,
        )
        if target is not None:
            entry["mapped_target"] = target.id
            entry["reason"] = reason
            target_counts[target.id] += 1
            target_units[target.id].add(unit)
            if experiment.protein_id:
                target_proteins[target.id].add(str(experiment.protein_id))
            if experiment.publication_id:
                target_publications[target.id].add(str(experiment.publication_id))
        else:
            entry["reason"] = reason
            reason_counts[reason.split(":")[0]] += 1

    rows: list[dict[str, Any]] = []
    for entry in groups.values():
        proposal_key = _probe(entry["endpoint"], entry["unit"], entry["reason"] or "")
        proposal = (
            _THERMOSTABILITY
            if proposal_key == "thermostability"
            else _PROPOSALS.get(
                proposal_key, {"proposed_target": None, "requires": "review", "automatic": False}
            )
        )
        rows.append(
            {
                "endpoint": entry["endpoint"],
                "unit": entry["unit"],
                "records": entry["records"],
                "proteins": len(entry["proteins"]),
                "publications": len(entry["publications"]),
                "dimension": entry["dimension"],
                "unit_convertible": entry["unit_convertible"],
                "unit_reason": entry["unit_reason"],
                "mapped_target": entry["mapped_target"],
                "reason": entry["reason"],
                "proposed_target": proposal["proposed_target"],
                "proposal_requires": proposal["requires"],
                "automatic": proposal["automatic"],
                "example_experiment_ids": entry["examples"],
            }
        )
    rows.sort(key=lambda row: (-row["records"], row["endpoint"]))

    enabled = list_targets(enabled_only=True)
    gates = {
        "min_observations": 30,
        "min_proteins": 10,
        "min_publications": 3,
        "min_sequence_clusters": 3,
    }
    return {
        "schema": AUDIT_SCHEMA,
        "corpus": {
            "experiments": sum(row["records"] for row in rows),
            "distinct_endpoints": len(rows),
        },
        "rows": rows,
        "excluded_by_reason": dict(reason_counts.most_common()),
        "mapped_to_enabled_targets": dict(target_counts.most_common()),
        "per_target": [
            {
                "target": target.id,
                # Candidate counts, not dataset counts: replicate aggregation, unit conversion and
                # eligibility are decided by the builder, whose gates this audit does not touch.
                "candidate_records": target_counts.get(target.id, 0),
                "candidate_proteins": len(target_proteins.get(target.id, set())),
                "candidate_publications": len(target_publications.get(target.id, set())),
                "units_seen": sorted(target_units.get(target.id, set())),
                "registered": True,
            }
            for target in enabled
        ],
        "gates": gates,
        "notes": [
            "Eligibility is decided by the dataset builder with the unchanged gates; this audit "
            "counts candidate records only.",
            "A proposal is advisory. Recovering a class of records means registering a NEW target "
            "and rebuilding a NEW dataset version — never editing rows in place.",
            "Unknown-unit counts here still need the unit audit: a string this repository has "
            "never seen cannot be proposed for, only listed.",
        ],
    }


def render(report: dict[str, Any], *, limit: int = 40) -> str:
    """Fixed-width text table: endpoint → records → dimension → target/proposal."""

    lines = [
        "endpoint audit",
        f"experiments {report['corpus']['experiments']} · "
        f"distinct endpoints {report['corpus']['distinct_endpoints']}",
        "",
        f"{'records':>8}  {'endpoint':<38} {'unit':<22} {'dimension':<26} target / reason",
    ]
    for row in report["rows"][:limit]:
        verdict = row["mapped_target"] or f"excluded: {row['reason']}"
        if row["proposed_target"]:
            verdict += f" → propose {row['proposed_target']} (advisory)"
        lines.append(
            f"{row['records']:>8}  {row['endpoint'][:38]:<38} {row['unit'][:22]:<22} "
            f"{str(row['dimension'])[:26]:<26} {verdict}"
        )
    if len(report["rows"]) > limit:
        lines.append(f"… {len(report['rows']) - limit} more endpoint/unit groups (--json for all)")
    proposals = [
        row
        for row in report["rows"]
        if row["proposed_target"] or row["reason"] == "no_target_definition_for_endpoint"
    ]
    if proposals:
        lines.append("")
        lines.append("proposals — advisory only, none is applied automatically:")
        for row in proposals[:limit]:
            requires = row["proposal_requires"]
            lines.append(
                f"  {row['endpoint'][:34]:<34} → {row['proposed_target'] or 'no target yet'}"
                f"\n      requires: {requires}"
            )
    lines.append("")
    if report["excluded_by_reason"]:
        lines.append("excluded by reason:")
        for reason, count in report["excluded_by_reason"].items():
            lines.append(f"  {reason:<44} {count}")
    else:
        lines.append("excluded by reason: none (no experiments in this database)")
    return "\n".join(lines)


def target_of(endpoint: str) -> Any:
    """Small helper for tests and callers that only have the endpoint string."""

    target, _ = map_endpoint(endpoint, substrate_abbreviation="PET", material_category="polymer")
    return target


def target_definition(target_id: str) -> Any:
    return get_target(target_id)
