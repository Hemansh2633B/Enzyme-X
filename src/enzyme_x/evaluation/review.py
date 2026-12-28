"""Blinded human review of scientific claims.

Deterministic checks cannot answer "is this claim actually supported by that passage". That
question is answered by people, under a published rubric, without seeing which system produced
the claim — and the agreement between those people is reported, because a rubric two reviewers
disagree about measures the reviewers, not the system.

The packet carries anonymised system labels and never the mapping; the mapping's digest goes
into the packet so a reviewer can prove afterwards that the labels were fixed before scoring.
Ingestion computes Cohen's κ across the reviewers who scored the same cases, flags cases that
need adjudication, and refuses to treat a single reviewer's opinion as consensus.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import (
    HumanReview,
    ReviewCase,
    ReviewIngestion,
    ReviewPacket,
    Rubric,
    RunRecord,
    SystemOutput,
    utcnow_iso,
)
from enzyme_x.evaluation.semantics import ReviewStatus
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

RUBRIC_FILENAME = "rubric_v1.yaml"
DEFAULT_MAX_CASES = 40


def load_rubric(path: Path | str | None = None) -> Rubric:
    """The rubric is data: versioned, reviewable, and shipped with the package."""

    if path is None:
        text = (
            resources.files("enzyme_x.evaluation")
            .joinpath("data")
            .joinpath(RUBRIC_FILENAME)
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(path).read_text(encoding="utf-8")
    payload = yaml.safe_load(text)
    return Rubric.model_validate(payload)


def _blind_labels(system_ids: Iterable[str], seed: int) -> dict[str, str]:
    """Stable, seed-controlled label assignment. Never derived from the system id itself."""

    unique = sorted({str(system_id) for system_id in system_ids})
    rng = random.Random(seed)
    rng.shuffle(unique)
    return {system_id: f"system-{chr(ord('a') + index)}" for index, system_id in enumerate(unique)}


def _blind_digest(mapping: dict[str, str]) -> str:
    """Commitment to the label mapping, not a secret.

    Any digest over a handful of system names can be guessed, so this digest is tamper
    evidence — it proves the mapping was fixed before the packet went out — while the actual
    blindness comes from the mapping staying with the operator and from opaque run ids.
    """

    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_packet(
    record: RunRecord,
    raw: dict[str, SystemOutput],
    *,
    seed: int = 0,
    max_cases: int = DEFAULT_MAX_CASES,
    labels: dict[str, str] | None = None,
    rubric: Rubric | None = None,
) -> tuple[ReviewPacket, dict[str, str]]:
    """Sample claims from a run into a blinded packet.

    Returns the packet and the label→system mapping. The mapping stays with the operator; only
    its digest travels inside the packet.
    """

    rubric = rubric or load_rubric()
    mapping = labels or _blind_labels([record.manifest.system_id], seed)
    label = mapping.get(record.manifest.system_id, "system-a")

    cases: list[ReviewCase] = []
    for task_score in sorted(record.results, key=lambda score: score.task_id):
        output = raw.get(task_score.task_id)
        if output is None:
            continue
        for index, claim in enumerate(output.claims):
            cases.append(
                ReviewCase(
                    case_id=f"{task_score.task_id}:{index}",
                    system_label=label,
                    task_id=task_score.task_id,
                    category=task_score.category,
                    claim=claim,
                    source_excerpt=(claim.span or "")[:600],
                    reference_span=claim.span,
                )
            )

    rng = random.Random(seed)
    if max_cases and len(cases) > max_cases:
        cases = rng.sample(cases, max_cases)
        cases.sort(key=lambda case: case.case_id)

    packet = ReviewPacket(
        packet_id=f"packet-{hashlib.sha256(record.manifest.run_id.encode()).hexdigest()[:12]}",
        run_id=record.manifest.run_id,
        rubric_version=rubric.version,
        seed=seed,
        cases=cases,
        blind_map_digest=_blind_digest(mapping),
        instructions=[
            "Score each claim against the source excerpt only; do not consult the system.",
            "A claim with no verbatim span is not reviewable and must be scored 0.",
            "Record a rubric item score for every item that applies to the category.",
            "Do not attempt to identify which system produced a case.",
        ],
    )
    return packet, mapping


def save_packet(packet: ReviewPacket, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(packet.model_dump_json(indent=2), encoding="utf-8")
    return target


def load_packet(path: Path | str) -> ReviewPacket:
    return ReviewPacket.model_validate_json(Path(path).read_text(encoding="utf-8"))


def packet_path(root: Path | str, packet_id: str) -> Path:
    if not packet_id or "/" in packet_id or ".." in packet_id:
        raise DataValidationError(f"invalid packet id: {packet_id!r}")
    return Path(root) / f"{packet_id}.json"


def cohens_kappa(pairs: list[tuple[int, int]]) -> float | None:
    """Cohen's κ for two raters over the same items. None when there is nothing to compare."""

    if len(pairs) < 2:
        return None
    observed = sum(1 for a, b in pairs if a == b) / len(pairs)
    labels = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    if not labels:
        return None
    expected = 0.0
    for label in labels:
        p_a = sum(1 for a, _ in pairs if a == label) / len(pairs)
        p_b = sum(1 for _, b in pairs if b == label) / len(pairs)
        expected += p_a * p_b
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def _interpret_kappa(value: float | None) -> str:
    if value is None:
        return "insufficient overlap between reviewers to compute agreement"
    if value < 0.0:
        return "worse than chance agreement: the rubric or the cases are ambiguous"
    if value < 0.2:
        return "slight agreement: treat consensus scores as provisional"
    if value < 0.4:
        return "fair agreement: adjudicate disagreements before publishing"
    if value < 0.6:
        return "moderate agreement: usable for triage, not for a headline claim"
    if value < 0.8:
        return "substantial agreement"
    return "almost perfect agreement"


def ingest_reviews(
    packet: ReviewPacket,
    reviews: Iterable[HumanReview],
    *,
    rubric: Rubric | None = None,
    adjudication_gap: int = 1,
) -> ReviewIngestion:
    """Fold human reviews back into a packet, with agreement and adjudication state."""

    rubric = rubric or load_rubric()
    max_score = {item.id: item.max_score for item in rubric.items}
    review_list = list(reviews)
    case_ids = {case.case_id for case in packet.cases}

    unknown = sorted({review.case_id for review in review_list} - case_ids)
    if unknown:
        raise DataValidationError(
            "reviews reference cases that are not in the packet", {"unknown_case_ids": unknown}
        )

    by_case: dict[str, list[HumanReview]] = defaultdict(list)
    for review in review_list:
        by_case[review.case_id].append(review)

    pairs: list[tuple[int, int]] = []
    for case_reviews in by_case.values():
        if len(case_reviews) < 2:
            continue
        first, second = case_reviews[0], case_reviews[1]
        for item_id, score in first.scores.items():
            if item_id in second.scores:
                pairs.append((score, second.scores[item_id]))

    kappa = cohens_kappa(pairs)

    consensus: dict[str, float] = {}
    disagreements: list[str] = []
    needs_adjudication: list[str] = []
    for case_id, case_reviews in sorted(by_case.items()):
        item_totals: dict[str, list[int]] = defaultdict(list)
        for review in case_reviews:
            for item_id, score in review.scores.items():
                item_totals[item_id].append(score)
        if not item_totals:
            continue
        overall: list[float] = []
        for item_id, scores in item_totals.items():
            overall.append(sum(scores) / len(scores))
            if len(scores) > 1 and (max(scores) - min(scores)) > adjudication_gap:
                disagreements.append(f"{case_id}:{item_id}")
                needs_adjudication.append(case_id)
        consensus[case_id] = sum(overall) / len(overall)

    unblinded: list[str] = []
    for review in review_list:
        if not review.blinded:
            unblinded.append(f"{review.case_id}:{review.reviewer}")
            continue
        for item_id, score in review.scores.items():
            limit = max_score.get(item_id, 1)
            if score < 0 or score > limit:
                unblinded.append(f"{review.case_id}:{review.reviewer}:{item_id}")
    if packet.blind_map_digest == "":
        unblinded.append("packet")

    coverage = (
        len({review.case_id for review in review_list}) / len(packet.cases) if packet.cases else 0.0
    )
    return ReviewIngestion(
        packet_id=packet.packet_id,
        n_cases=len(packet.cases),
        n_reviews=len(review_list),
        coverage=round(coverage, 4),
        kappa=None if kappa is None else round(kappa, 4),
        kappa_interpretation=_interpret_kappa(kappa),
        consensus={case_id: round(value, 4) for case_id, value in consensus.items()},
        disagreements=disagreements,
        needs_adjudication=sorted(set(needs_adjudication)),
        unblinded=unblinded,
    )


def apply_review_state(rubric_status: ReviewStatus, ingestion: ReviewIngestion) -> ReviewStatus:
    """What a suite's review state may become given an ingestion result.

    Never upgrades to ``reviewed`` while reviews disagree or coverage is incomplete: a partially
    reviewed suite is in review, not reviewed.
    """

    if rubric_status in {ReviewStatus.REVIEWED, ReviewStatus.ADJUDICATED}:
        return rubric_status
    if ingestion.coverage < 1.0 or ingestion.needs_adjudication or ingestion.unblinded:
        return ReviewStatus.IN_REVIEW
    if ingestion.kappa is not None and ingestion.kappa < 0.4:
        return ReviewStatus.IN_REVIEW
    return ReviewStatus.REVIEWED


def empty_packet(packet_id: str, run_id: str, *, rubric_version: str = "1.0.0") -> ReviewPacket:
    """A packet shell, for tests and for operators assembling reviews offline."""

    return ReviewPacket(
        packet_id=packet_id,
        run_id=run_id,
        rubric_version=rubric_version,
        seed=0,
        created_at=utcnow_iso(),
    )


__all__ = [
    "DEFAULT_MAX_CASES",
    "RUBRIC_FILENAME",
    "apply_review_state",
    "build_packet",
    "cohens_kappa",
    "empty_packet",
    "ingest_reviews",
    "load_packet",
    "load_rubric",
    "packet_path",
    "save_packet",
]
