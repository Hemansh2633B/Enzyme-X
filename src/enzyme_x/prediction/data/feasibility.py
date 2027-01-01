"""WP3 feasibility gate: are there enough variant pairs for a within-family ranking task?

T2 ("rank mutants of the same parent") is only admissible if the corpus actually contains
families: several proteins that are near-identical variants of one parent, observed in several
publications. This module answers that question from sequences alone — no labels, no modelling —
so the answer arrives *before* anyone builds a pairwise model.

Decision rule (pre-registered in ``docs/science/PROTOCOL_t2_feasibility.md``):

* ``feasible`` — at least ``min_parents`` parents carry at least ``min_variants_per_parent``
  variants each, and those variants span at least ``min_publications`` publications;
* ``infeasible`` — sequences cluster but no parent has enough variants (the corpus is a collection
  of unrelated enzymes, so there is nothing to rank *within*);
* ``insufficient_data`` — fewer than ``min_proteins`` sequences with usable digests.

Identity is measured with the repository's own helpers (global alignment identity when Biopython is
available, 5-mer Jaccard otherwise); the method actually used is reported, never assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from enzyme_x.prediction.splits.clustering import alignment_identity, kmer_jaccard, kmer_set


@dataclass(frozen=True)
class VariantAuditPolicy:
    cluster_identity: float = 0.95  # proteins this similar are one family
    variant_identity: float = 0.95  # family members this similar (but not identical) are variants
    # At/above this the sequences are treated as the same protein (duplicate/truncation), not a
    # variant: a single-residue mutant in a 120-aa protein is 0.992 similar and *is* a variant.
    identical_identity: float = 0.999
    min_proteins: int = 10
    min_parents: int = 3
    min_variants_per_parent: int = 5
    min_publications: int = 3

    def as_dict(self) -> dict[str, Any]:
        return {
            "cluster_identity": self.cluster_identity,
            "variant_identity": self.variant_identity,
            "identical_identity": self.identical_identity,
            "min_proteins": self.min_proteins,
            "min_parents": self.min_parents,
            "min_variants_per_parent": self.min_variants_per_parent,
            "min_publications": self.min_publications,
        }


def _identity_tool(sequences: list[str]) -> str:
    if len(sequences) >= 2:
        method = alignment_identity(sequences[0], sequences[1])
        return "global_alignment_identity" if method is not None else "kmer5_jaccard"
    return "kmer5_jaccard"


def _identity(a: str, b: str) -> tuple[float, str]:
    value = alignment_identity(a, b)
    if value is not None:
        return float(value), "global_alignment_identity"
    return float(kmer_jaccard(kmer_set(a), kmer_set(b))), "kmer5_jaccard"


def variant_audit(
    sequences_by_protein: dict[str, str],
    *,
    publications_by_protein: dict[str, set[str]] | None = None,
    policy: VariantAuditPolicy | None = None,
) -> dict[str, Any]:
    """Group proteins into families by identity and count variant pairs per parent."""

    policy = policy or VariantAuditPolicy()
    publications_by_protein = publications_by_protein or {}
    usable = {
        key: value.strip().upper()
        for key, value in sequences_by_protein.items()
        if value and len(value.strip()) >= 3
    }
    if len(usable) < policy.min_proteins:
        return {
            "schema": "enzyme-x.variant-audit/1",
            "decision": "insufficient_data",
            "reasons": [f"{len(usable)} usable sequences < min_proteins={policy.min_proteins}"],
            "proteins": len(usable),
            "identity_method": None,
            "policy": policy.as_dict(),
            "families": [],
            "families_total": 0,
            "qualifying_parents": 0,
            "variant_pairs_available": 0,
            "publications_covered": 0,
            "note": "No sequences to audit: run this on a host holding the protein corpus.",
        }

    keys = sorted(usable)
    method = _identity_tool([usable[key] for key in keys])
    # Greedy families by identity to the family representative (first member in key order).
    families: list[dict[str, Any]] = []
    assigned: set[str] = set()
    for index, parent_key in enumerate(keys):
        if parent_key in assigned:
            continue
        members: list[tuple[str, float]] = []
        for other_key in keys[index:]:
            if other_key in assigned:
                continue
            identity, _ = _identity(usable[parent_key], usable[other_key])
            if other_key == parent_key or identity >= policy.cluster_identity:
                members.append((other_key, identity))
        for member_key, _ in members:
            assigned.add(member_key)
        variants = [
            {"protein_id": member_key, "identity_to_parent": round(identity, 4)}
            for member_key, identity in members[1:]
            if policy.variant_identity <= identity < policy.identical_identity
        ]
        publications = sorted(
            {
                pub
                for member_key, _ in members
                for pub in publications_by_protein.get(member_key, set())
            }
        )
        families.append(
            {
                "parent": parent_key,
                "members": len(members),
                "variants": len(variants),
                "variant_publications": len(publications),
                "publications": publications,
                "variant_list": variants,
            }
        )

    qualifying = [
        family
        for family in families
        if family["variants"] >= policy.min_variants_per_parent
        and family["variant_publications"] >= 1
    ]
    publications_covered = sorted({pub for family in qualifying for pub in family["publications"]})
    total_pairs = sum(family["variants"] * (family["variants"] - 1) // 2 for family in qualifying)

    decision = "infeasible"
    reasons: list[str] = []
    if (
        len(qualifying) >= policy.min_parents
        and len(publications_covered) >= policy.min_publications
    ):
        decision = "feasible"
    else:
        reasons.append(
            f"{len(qualifying)} parents with >= {policy.min_variants_per_parent} variants "
            f"(need {policy.min_parents})"
        )
        reasons.append(
            f"{len(publications_covered)} publications span those variants "
            f"(need {policy.min_publications})"
        )

    return {
        "schema": "enzyme-x.variant-audit/1",
        "decision": decision,
        "reasons": reasons,
        "proteins": len(usable),
        "identity_method": method,
        "policy": policy.as_dict(),
        "families": sorted(families, key=lambda family: -family["variants"])[:20],
        "families_total": len(families),
        "qualifying_parents": len(qualifying),
        "variant_pairs_available": total_pairs,
        "publications_covered": len(publications_covered),
        "note": (
            "Sequence-only gate. 'feasible' means a within-family ranking task (T2) can be "
            "attempted; it says nothing about whether the labels carry signal."
        ),
    }
