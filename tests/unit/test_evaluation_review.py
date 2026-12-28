"""Blinded human review: blinding, agreement and adjudication."""

from __future__ import annotations

import json

import pytest

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import (
    HumanReview,
    ReviewStatus,
)
from enzyme_x.evaluation.review import (
    apply_review_state,
    build_packet,
    cohens_kappa,
    ingest_reviews,
    load_packet,
    load_rubric,
    save_packet,
)
from enzyme_x.evaluation.runner import EvaluationRunner, RunSpec
from enzyme_x.evaluation.suite import load_suite
from enzyme_x.evaluation.systems import deterministic_baseline


@pytest.fixture()
def run_with_raw(tmp_path):  # type: ignore[no-untyped-def]
    loaded = load_suite()
    runner = EvaluationRunner(loaded, workspace=tmp_path / "ws")
    output = runner.execute(RunSpec(system=deterministic_baseline(), repetitions=1))
    return output.record, output.raw


def test_rubric_loads_with_disagreement_rule() -> None:
    rubric = load_rubric()
    assert rubric.version == "1.0.0"
    assert rubric.blinded
    assert rubric.items
    assert any(item.id == "claim_supported" for item in rubric.items)
    assert "kappa" in rubric.disagreement_rule.lower()


def test_packet_is_blinded_and_carries_only_the_mapping_digest(run_with_raw) -> None:
    record, raw = run_with_raw
    packet, mapping = build_packet(record, raw, max_cases=10, seed=1)
    assert packet.cases
    assert all(case.system_label.startswith("system-") for case in packet.cases)
    assert mapping[record.manifest.system_id] in {case.system_label for case in packet.cases}

    serialised = packet.model_dump_json()
    assert record.manifest.system_id not in serialised
    assert "deterministic-baseline" not in serialised
    assert packet.blind_map_digest and len(packet.blind_map_digest) == 64


def test_packet_seed_makes_sampling_reproducible(run_with_raw) -> None:
    record, raw = run_with_raw
    first, _ = build_packet(record, raw, max_cases=5, seed=7)
    second, _ = build_packet(record, raw, max_cases=5, seed=7)
    assert [case.case_id for case in first.cases] == [case.case_id for case in second.cases]
    third, _ = build_packet(record, raw, max_cases=5, seed=8)
    assert [case.case_id for case in first.cases] != [case.case_id for case in third.cases]


def test_packet_round_trips_through_json(tmp_path, run_with_raw) -> None:
    record, raw = run_with_raw
    packet, _ = build_packet(record, raw, max_cases=3)
    path = save_packet(packet, tmp_path / "packet.json")
    assert load_packet(path).packet_id == packet.packet_id


def test_kappa_is_one_for_identical_reviewers() -> None:
    assert cohens_kappa([(1, 1), (0, 0), (1, 1), (0, 0)]) == pytest.approx(1.0)
    assert cohens_kappa([(1, 1)]) is None


def test_kappa_is_low_when_reviewers_disagree() -> None:
    value = cohens_kappa([(1, 0), (0, 1), (1, 0), (0, 1)])
    assert value is not None and value <= 0.0


def _review(case_id: str, reviewer: str, **scores: int) -> HumanReview:
    return HumanReview(
        case_id=case_id,
        reviewer=reviewer,
        role="reviewer",
        reviewed_at="2026-12-27T12:00:00Z",
        scores=dict(scores),
        blinded=True,
    )


def test_ingestion_reports_coverage_kappa_and_adjudication(run_with_raw) -> None:
    record, raw = run_with_raw
    packet, _ = build_packet(record, raw, max_cases=4, seed=2)
    case_ids = [case.case_id for case in packet.cases]

    agreeable = []
    for case_id in case_ids:
        agreeable.append(_review(case_id, "dr-a", claim_supported=1, span_fidelity=1))
        agreeable.append(_review(case_id, "dr-b", claim_supported=1, span_fidelity=1))
    ingestion = ingest_reviews(packet, agreeable)
    assert ingestion.coverage == pytest.approx(1.0)
    assert ingestion.kappa == pytest.approx(1.0)
    assert ingestion.needs_adjudication == []
    assert ingestion.unblinded == []
    assert "almost perfect" in ingestion.kappa_interpretation

    disagreeing = []
    for index, case_id in enumerate(case_ids):
        disagreeing.append(_review(case_id, "dr-a", claim_supported=1))
        disagreeing.append(_review(case_id, "dr-b", claim_supported=0 if index % 2 == 0 else 1))
    # A one-step difference is resolved by the mean under the published rubric, so the
    # default gap does not escalate it; the disagreement still shows up as zero agreement.
    by_mean = ingest_reviews(packet, disagreeing)
    assert by_mean.needs_adjudication == []
    assert by_mean.kappa is not None and by_mean.kappa <= 0.0
    assert set(by_mean.consensus.values()) - {1.0}

    # A stricter gap escalates every difference, which is what a stricter rubric would ask.
    escalated = ingest_reviews(packet, disagreeing, adjudication_gap=0)
    assert escalated.disagreements
    assert escalated.needs_adjudication


def test_partial_coverage_is_reported(run_with_raw) -> None:
    record, raw = run_with_raw
    packet, _ = build_packet(record, raw, max_cases=6, seed=3)
    partial = ingest_reviews(packet, [_review(packet.cases[0].case_id, "dr-a", claim_supported=1)])
    assert partial.coverage < 1.0
    assert apply_review_state(ReviewStatus.PENDING, partial) is ReviewStatus.IN_REVIEW


def test_unblinded_and_out_of_range_reviews_are_flagged(run_with_raw) -> None:
    record, raw = run_with_raw
    packet, _ = build_packet(record, raw, max_cases=2, seed=4)
    case_id = packet.cases[0].case_id
    unblinded = HumanReview(
        case_id=case_id,
        reviewer="dr-x",
        reviewed_at="2026-12-27T12:00:00Z",
        scores={"claim_supported": 7},
        blinded=False,
    )
    ingestion = ingest_reviews(packet, [unblinded])
    assert ingestion.unblinded
    assert apply_review_state(ReviewStatus.PENDING, ingestion) is ReviewStatus.IN_REVIEW


def test_unknown_case_ids_are_rejected(run_with_raw) -> None:
    record, raw = run_with_raw
    packet, _ = build_packet(record, raw, max_cases=2, seed=5)
    with pytest.raises(DataValidationError):
        ingest_reviews(packet, [_review("not-a-case", "dr-a", claim_supported=1)])


def test_review_state_never_skips_adjudication() -> None:
    from enzyme_x.evaluation.contracts import ReviewIngestion

    clean = ReviewIngestion(
        packet_id="p", n_cases=4, n_reviews=8, coverage=1.0, kappa=0.9, consensus={}
    )
    assert apply_review_state(ReviewStatus.PENDING, clean) is ReviewStatus.REVIEWED
    contested = clean.model_copy(update={"needs_adjudication": ["case-1"]})
    assert apply_review_state(ReviewStatus.PENDING, contested) is ReviewStatus.IN_REVIEW
    low_agreement = clean.model_copy(update={"kappa": 0.2})
    assert apply_review_state(ReviewStatus.PENDING, low_agreement) is ReviewStatus.IN_REVIEW


def test_packet_for_a_single_task_carries_its_cases(tmp_path) -> None:
    loaded = load_suite()
    runner = EvaluationRunner(loaded, workspace=tmp_path / "ws")
    output = runner.execute(
        RunSpec(system=deterministic_baseline(), task_ids=["cite-span-01"], repetitions=1)
    )
    raw = output.raw
    packet, mapping = build_packet(output.record, raw, max_cases=50)
    assert {case.task_id for case in packet.cases} == {"cite-span-01"}
    assert json.dumps(mapping)  # the mapping stays with the operator
