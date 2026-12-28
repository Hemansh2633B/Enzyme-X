"""WP3 gate: T2 is only admissible when the corpus really contains families of variants."""

from __future__ import annotations

import random

from enzyme_x.prediction.data.feasibility import VariantAuditPolicy, variant_audit

AA = "ACDEFGHIKLMNPQRSTVWY"


def _family(seed: int, variants: int) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    parent = "".join(rng.choice(AA) for _ in range(120))
    mutants = []
    for index in range(variants):
        residues = list(parent)
        position = 20 + index
        residues[position] = AA[(AA.index(residues[position]) + 1) % len(AA)]
        mutants.append("".join(residues))
    return parent, mutants


def _corpus(parents: int, variants: int, publications: int = 3) -> tuple[dict, dict]:
    sequences: dict[str, str] = {}
    publications_by_protein: dict[str, set[str]] = {}
    for parent_index in range(parents):
        parent, mutants = _family(100 + parent_index, variants)
        sequences[f"P{parent_index}"] = parent
        publications_by_protein[f"P{parent_index}"] = {f"pub-{parent_index}"}
        for index, mutant in enumerate(mutants):
            key = f"P{parent_index}_v{index}"
            sequences[key] = mutant
            publications_by_protein[key] = {f"pub-{index % publications}"}
    return sequences, publications_by_protein


def test_enough_families_makes_t2_feasible() -> None:
    sequences, publications = _corpus(parents=3, variants=5)
    report = variant_audit(sequences, publications_by_protein=publications)
    assert report["decision"] == "feasible"
    assert report["qualifying_parents"] == 3
    assert report["variant_pairs_available"] == 3 * (5 * 4 // 2)
    assert report["identity_method"] == "global_alignment_identity"
    family = report["families"][0]
    assert family["members"] == 6 and family["variants"] == 5
    assert 0.95 <= family["variant_list"][0]["identity_to_parent"] < 0.999


def test_an_identical_duplicate_is_not_a_variant() -> None:
    parent, mutants = _family(1, 2)
    sequences = {"parent": parent, "duplicate": parent, "v0": mutants[0], "v1": mutants[1]}
    report = variant_audit(sequences, policy=VariantAuditPolicy(min_proteins=3))
    family = report["families"][0]
    assert family["members"] == 4
    assert family["variants"] == 2  # the exact duplicate is the parent, not a variant


def test_unrelated_enzymes_mean_t2_is_infeasible() -> None:
    rng = random.Random(7)
    sequences = {
        f"S{index}": "".join(rng.choice(AA) for _ in range(120)) for index in range(12)
    }
    report = variant_audit(sequences)
    assert report["decision"] == "infeasible"
    assert report["qualifying_parents"] == 0
    assert "need 3" in " ".join(report["reasons"])


def test_a_single_variant_family_is_not_enough() -> None:
    sequences, publications = _corpus(parents=3, variants=3)
    report = variant_audit(sequences, publications_by_protein=publications)
    assert report["decision"] == "infeasible"
    assert report["qualifying_parents"] == 0


def test_too_few_publications_is_not_enough() -> None:
    sequences: dict[str, str] = {}
    publications: dict[str, set[str]] = {}
    for parent_index in range(3):
        parent, mutants = _family(200 + parent_index, 5)
        sequences[f"P{parent_index}"] = parent
        publications[f"P{parent_index}"] = {"pub-single"}
        for index, mutant in enumerate(mutants):
            key = f"P{parent_index}_v{index}"
            sequences[key] = mutant
            publications[key] = {"pub-single"}
    report = variant_audit(sequences, publications_by_protein=publications)
    assert report["decision"] == "infeasible"
    assert report["publications_covered"] == 1


def test_too_few_sequences_reports_insufficient_data() -> None:
    report = variant_audit({"a": AA * 5, "b": AA * 5})
    assert report["decision"] == "insufficient_data"
    assert report["families"] == []
    assert report["proteins"] == 2
