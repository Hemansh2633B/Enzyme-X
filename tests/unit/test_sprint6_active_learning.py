"""Sprint 6 active-learning tests: strategies, constraints, simulator isolation."""

from __future__ import annotations

import dataclasses
import random

import pytest

from enzyme_x.active_learning.acquisition.functions import rank_candidates
from enzyme_x.active_learning.acquisition.strategies import (
    candidate_cost,
    committee_spread,
    cost_aware_score,
    expected_improvement,
    gap_components_v2,
)
from enzyme_x.active_learning.candidates import build_candidate_pool, kmer_set
from enzyme_x.active_learning.simulator import CandidateView, run_benchmark, select_batch
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate

AA = "ACDEFGHIKLMNPQRSTVWY"


def _sequence(seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(AA) for _ in range(120))


# -- acquisition mathematics ---------------------------------------------------


def test_expected_improvement_math() -> None:
    # Certain prediction below best: no improvement possible.
    assert expected_improvement(0.5, 0.0, best_observed=1.0, maximize=True) == 0.0
    # Higher mean + uncertainty both increase EI.
    ei_low = expected_improvement(0.5, 0.2, best_observed=1.0, maximize=True)
    ei_high = expected_improvement(1.5, 0.2, best_observed=1.0, maximize=True)
    ei_unc = expected_improvement(0.5, 1.0, best_observed=1.0, maximize=True)
    assert ei_high > ei_low
    assert ei_unc > ei_low
    assert ei_low > 0.0
    # Minimization mirror.
    assert expected_improvement(0.5, 0.2, best_observed=1.0, maximize=False) > 0.0


def test_candidate_cost_ordering() -> None:
    cheap = candidate_cost(
        {"embedding_models": ["esmc-300m"], "structure_count": 2, "_prediction": 0.1}
    )
    expensive = candidate_cost({"embedding_models": [], "structure_count": 0})
    assert cheap["total_cost_units"] < expensive["total_cost_units"]
    assert expensive["needs_structure_prediction"] is True
    assert expensive["needs_embedding_generation"] is True
    assert cheap["cheapest_next_step"] in cheap["breakdown"]


def test_cost_aware_score_monotone() -> None:
    assert cost_aware_score(1.0, 1.0) > cost_aware_score(1.0, 50.0)
    assert cost_aware_score(2.0, 1.0) > cost_aware_score(1.0, 1.0)


def test_committee_family_collapse() -> None:
    spread = committee_spread({"tree": [1.0, 3.0], "linear": [2.0], "kernel": [5.0]})
    # Tree configs collapse to their mean (2.0) -> families {2,2,5}.
    assert spread["families"] == ["kernel", "linear", "tree"]
    assert spread["family_means"]["tree"] == 2.0
    assert spread["disagreement"] is not None and spread["disagreement"] > 0
    single = committee_spread({"tree": [1.0, 9.0]})
    assert single["disagreement"] is None  # one family = one voice, no spread claim


def test_gap_components_v2_signals() -> None:
    candidate = {
        "gap_refs": [{"priority_score": 0.8}],
        "reasons": ["conflicting_records", "incomplete_conditions"],
        "structure_count": 0,
        "embedding_models": [],
        "experiment_count": 0,
        "family_experiments": 0,
    }
    out = gap_components_v2(candidate)
    sig = out["gap_signals"]
    assert sig["open_gap_priority"] == 0.8
    assert sig["conflicting_records"] == 1.0
    assert sig["missing_structure"] == 1.0
    assert out["gap_relevance_v2"] > 0.5


# -- batch constraints + new strategies ----------------------------------------


def _cands(n: int = 8) -> list[dict]:
    return [
        {
            "protein_id": f"p{i}",
            "cluster_id": i % 2,
            "combined_score": 1.0 - i * 0.05,
            "components": {
                "uncertainty": 1.0 - i * 0.05,
                "expected_improvement": 1.0 - i * 0.05,
                "cost_units": 3.0,
                "novelty": 0.5,
                "scarcity": 0.5,
                "gap_relevance": 0.5,
                "disagreement": 0.5,
            },
        }
        for i in range(n)
    ]


def test_rank_expected_improvement_and_cost_aware() -> None:
    sel_ei = rank_candidates(_cands(), strategy="expected_improvement", batch_size=3)
    assert [c["protein_id"] for c in sel_ei] == ["p0", "p1", "p2"]
    sel_ca = rank_candidates(_cands(), strategy="cost_aware", batch_size=3)
    assert sel_ca[0]["protein_id"] == "p0"


def test_rank_cluster_cap_and_cost_budget() -> None:
    capped = rank_candidates(_cands(), strategy="combined", batch_size=6, max_per_cluster=2)
    clusters = [c["cluster_id"] for c in capped]
    assert clusters.count(0) <= 2 and clusters.count(1) <= 2
    budgeted = rank_candidates(_cands(), strategy="combined", batch_size=6, cost_budget=7.0)
    assert len(budgeted) == 2  # 3 units each: two fit, third would reach 9 > 7


def test_rank_random_reproducible() -> None:
    a = rank_candidates(_cands(), strategy="random", batch_size=4, seed=7)
    b = rank_candidates(_cands(), strategy="random", batch_size=4, seed=7)
    assert [c["protein_id"] for c in a] == [c["protein_id"] for c in b]


def test_pool_candidate_context_is_factual_only(db) -> None:
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    pub = Publication(doi="10.1/s6ctx", title="ctx", source="synthetic_test")
    db.add_all([substrate, pub])
    db.flush()
    protein = Protein(
        name="Ctx",
        uniprot_accession="P60601",
        sequence=_sequence(5),
        sequence_length=120,
        source="synthetic_test",
        source_id="s6-ctx",
    )
    db.add(protein)
    db.flush()
    # Non-numeric experiment: protein is NOT target-measured, so it stays
    # in the actionable pool with factual context (PET, 70C/pH 8 observed).
    db.add(
        Experiment(
            protein_id=protein.id,
            publication_id=pub.id,
            substrate_id=substrate.id,
            endpoint="TPA_concentration",
            value=None,
            unit="mM",
            temperature_c=70.0,
            ph=8.0,
            material_category="polymer",
            source="synthetic_test",
            source_record_id="s6-ctx-exp",
            evidence_type="experimental",
        )
    )
    db.commit()
    pool = build_candidate_pool(db, target_key="tpa_release")
    row = next((c for c in pool if c["protein_id"] == protein.id), None)
    assert row is not None
    ctx = row["candidate_context"]
    assert ctx["target_key"] == "tpa_release"
    assert "PET" in ctx["polymer_classes"]
    assert ctx["conditions_observed"]["temperature_c"] == [70.0]
    assert ctx["evidence_summary"]["target_already_measured"] is False
    assert "protocol" not in ctx  # never invented lab protocol


# -- simulator: isolation + benchmark -------------------------------------------


def _history_db(db, *, n_proteins: int = 24, mutate_query_labels: bool = False):
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    db.add(substrate)
    db.flush()
    pubs = []
    for pi in range(6):
        pub = Publication(doi=f"10.1/s6sim{pi}", title=f"sim {pi}", source="synthetic_test")
        db.add(pub)
        pubs.append(pub)
    db.flush()
    rng = random.Random(11)
    for i in range(n_proteins):
        sequence = _sequence(200 + i)
        base = sum(ord(ch) for ch in sequence) % 10
        pub = pubs[i % 6]
        protein = Protein(
            name=f"Sim6 {i}",
            uniprot_accession=f"P888{i:02d}",
            sequence=sequence,
            sequence_length=len(sequence),
            source="synthetic_test",
            source_id=f"s6sim-{i}",
        )
        db.add(protein)
        db.flush()
        for j in range(2):
            value = 0.1 * base + 0.05 * j + rng.random() * 0.01
            if mutate_query_labels:
                value = 999.0  # absurd labels: acquisition must be unaffected
            db.add(
                Experiment(
                    protein_id=protein.id,
                    publication_id=pub.id,
                    substrate_id=substrate.id,
                    endpoint="TPA_concentration",
                    value=value,
                    unit="mM",
                    temperature_c=60.0 + j,
                    ph=8.0,
                    material_category="polymer",
                    source="synthetic_test",
                    source_record_id=f"s6sim-exp-{i}-{j}",
                    evidence_type="experimental",
                )
            )
    db.commit()


def test_simulator_view_has_no_label_fields() -> None:
    fields = {f.name for f in dataclasses.fields(CandidateView)}
    forbidden = {"label", "labels", "value", "y", "target_value", "outcome"}
    assert not (fields & forbidden)


def test_simulator_inconclusive_on_empty_db(db) -> None:
    result = run_benchmark(db, target_key="tpa_release", seeds=(42,))
    assert result["status"] == "inconclusive"


def test_benchmark_completed_and_hidden_label_isolation(db) -> None:
    pytest.importorskip("sklearn")
    _history_db(db)
    result = run_benchmark(
        db,
        target_key="tpa_release",
        strategies=("random", "uncertainty", "expected_improvement", "cost_aware"),
        seeds=(42,),
        rounds=2,
        batch_size=2,
    )
    assert result["status"] == "completed", result.get("reason")
    assert result["proteins"] >= 12
    for name in ("random", "uncertainty", "expected_improvement", "cost_aware"):
        block = result["strategies"][name]
        assert block["status"] == "completed"
        assert len(block["curve"]) >= 2
        assert block["curve"][0]["mae_mean"] is not None
    # Baseline reported alongside every strategy.
    assert result["comparison_vs_random"]["uncertainty"]["final_mae_mean"] is not None

    # Isolation proof: scramble ONLY the hidden query-pool labels (the
    # partition is recomputed with the same seed) and confirm the FIRST
    # acquisition batch is unchanged: at that point acquisition has seen
    # only revealed training labels + label-free views, so hidden labels
    # cannot influence it. (Later rounds legitimately change once the
    # revealed batch's labels enter training.)
    from enzyme_x.active_learning.candidates import leader_clusters as _lc
    from enzyme_x.active_learning.simulation import _eligible_rows as _elig
    from enzyme_x.active_learning.simulator import _components, _partition
    from enzyme_x.database.models import Experiment as _Exp

    proteins, by_protein = _elig(db, "tpa_release")
    pubs_by_protein: dict[str, set[str]] = {}
    for exp in db.query(_Exp).all():
        if exp.publication_id:
            pubs_by_protein.setdefault(exp.protein_id, set()).add(str(exp.publication_id))
    protein_ids = sorted(by_protein)
    components = _components(protein_ids, _lc(proteins), pubs_by_protein)
    obs = {pid: len(by_protein[pid]) for pid in protein_ids}
    _initial, query_ids, _eval = _partition(protein_ids, components, obs_by_protein=obs, seed=42)
    assert query_ids
    for exp in db.query(_Exp).all():
        if exp.protein_id in set(query_ids):
            exp.value = 999.0 - float(exp.value or 0.0)
    db.commit()

    first_history = result["strategies"]["uncertainty"]["seed_runs"][0]["history"]
    rerun = run_benchmark(
        db,
        target_key="tpa_release",
        strategies=("uncertainty",),
        seeds=(42,),
        rounds=2,
        batch_size=2,
    )
    assert rerun["status"] == "completed"
    second_history = rerun["strategies"]["uncertainty"]["seed_runs"][0]["history"]
    assert second_history[1]["acquired_protein_ids"] == first_history[1]["acquired_protein_ids"]


def test_select_batch_deterministic_given_signals() -> None:
    views = [
        CandidateView(
            protein_id=f"v{i}",
            kmers=kmer_set(_sequence(i)),
            cluster_id=i,
            publication_ids=(),
            n_observations_known=2,
            has_embedding=True,
            has_structure=False,
        )
        for i in range(6)
    ]
    signals = {
        v.protein_id: {
            "prediction": 1.0,
            "uncertainty": 0.1 * (i + 1),
            "committee": 0.2,
            "novelty": 0.5,
            "scarcity": 0.5,
            "best_observed_revealed": 0.5,
        }
        for i, v in enumerate(views)
    }
    a = select_batch("uncertainty", views, signals, batch_size=2, seed=1)
    b = select_batch("uncertainty", views, signals, batch_size=2, seed=1)
    assert a == b == ["v5", "v4"]
