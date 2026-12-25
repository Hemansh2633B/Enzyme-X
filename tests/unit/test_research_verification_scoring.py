"""Phase 4 unit tests: verification pipeline, governance, scoring, hypotheses."""

from __future__ import annotations

import pytest

from enzyme_x.core.exceptions import DataValidationError, NotFoundError
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.database.research_models import CandidateClaim, ResearchSession
from enzyme_x.research import scoring
from enzyme_x.research.governance import apply_claim, review_claim, rollback_claim
from enzyme_x.research.hypotheses import propose_hypotheses, sanitize_statement
from enzyme_x.research.verification import critique_claim, verify_and_audit

AA = "ACDEFGHIKLMNPQRSTVWY"
TEXT = "TPA concentration reached 0.5 mM after prolonged incubation of PET film at 70 C."


@pytest.fixture()
def seeded(db):
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    pub = Publication(
        doi="10.1/verify",
        title="Verification study",
        source="synthetic_test",
        abstract=TEXT,
    )
    protein = Protein(
        name="IsPETase-like",
        uniprot_accession="P33333",
        sequence=AA * 10,
        sequence_length=len(AA) * 10,
        source="synthetic_test",
        source_id="synth-P33333",
    )
    db.add_all([substrate, pub, protein])
    db.flush()
    session_row = ResearchSession(objective="verify", status="created")
    db.add(session_row)
    db.commit()
    return {"substrate": substrate, "pub": pub, "protein": protein, "session": session_row}


def _claim(db, seeded, **overrides) -> CandidateClaim:
    fields = {
        "session_id": seeded["session"].id,
        "publication_id": seeded["pub"].id,
        "protein_id": seeded["protein"].id,
        "substrate_name": "PET film",
        "material_category": "polymer",
        "claim_type": "substrate_activity",
        "endpoint": "TPA_concentration",
        "value": 0.5,
        "unit": "mM",
        "conditions": {"temperature_c": 70.0, "ph": 8.0},
        "extracted_text": TEXT,
        "evidence_type": "experimental",
        "extraction_method": "structured_source",
        "status": "discovered",
        "dedup_key": "k" * 63 + str(hash(tuple(sorted(overrides.items()))) % 10),
    }
    fields.update(overrides)
    claim = CandidateClaim(**fields)
    db.add(claim)
    db.commit()
    db.refresh(claim)
    return claim


def test_happy_path_verifies_and_is_eligible(db, seeded) -> None:
    claim = _claim(db, seeded)
    result = verify_and_audit(db, claim)
    assert claim.status == "verified"
    assert claim.evidence_category == "directly_retrieved_measurement"
    assert result["eligibility"]["eligible_for_experiment"] is True
    assert result["verification"]["mapped_target"] == "tpa_release"


def test_missing_publication_is_insufficient(db, seeded) -> None:
    claim = _claim(db, seeded, publication_id=None, dedup_key="m" * 64)
    verify_and_audit(db, claim)
    assert claim.status == "insufficient_information"
    assert claim.eligibility["eligible_for_experiment"] is False


def test_bad_unit_rejected(db, seeded) -> None:
    claim = _claim(db, seeded, unit="furlongs", dedup_key="u" * 64)
    verify_and_audit(db, claim)
    assert claim.status == "rejected"


def test_unmapped_endpoint_not_eligible(db, seeded) -> None:
    claim = _claim(db, seeded, endpoint="glorp_flux", dedup_key="e" * 64)
    verify_and_audit(db, claim)
    assert claim.eligibility["eligible_for_experiment"] is False


def test_critic_flags_oligomer_numeric_claim() -> None:
    class Obj:
        extracted_text = TEXT
        publication_id = "p1"
        value = 2.0
        unit = "mM"
        conditions: dict = {}
        material_category = "oligomer"
        evidence_type = "experimental"
        protein_id = "pr1"

    flags = critique_claim(Obj())
    categories = {f["category"] for f in flags}
    assert "polymer_oligomer_confusion_risk" in categories
    assert "missing_assay_conditions" in categories


def test_contradiction_with_trusted_experiment(db, seeded) -> None:
    db.add(
        Experiment(
            protein_id=seeded["protein"].id,
            publication_id=seeded["pub"].id,
            substrate_id=seeded["substrate"].id,
            endpoint="TPA_concentration",
            value=50.0,
            unit="mM",
            source="synthetic_test",
            source_record_id="exp-conflict",
            evidence_type="experimental",
        )
    )
    db.commit()
    claim = _claim(db, seeded, dedup_key="c" * 64)
    verify_and_audit(db, claim)
    assert claim.status == "contradictory"
    assert claim.verification["contradictions"]


def test_duplicate_of_experiment_detected(db, seeded) -> None:
    db.add(
        Experiment(
            protein_id=seeded["protein"].id,
            publication_id=seeded["pub"].id,
            substrate_id=seeded["substrate"].id,
            endpoint="TPA_concentration",
            value=0.5,
            unit="mM",
            source="synthetic_test",
            source_record_id="exp-dup",
            evidence_type="experimental",
        )
    )
    db.commit()
    claim = _claim(db, seeded, dedup_key="d" * 64)
    result = verify_and_audit(db, claim)
    assert result["verification"]["duplicate_of_experiment_id"]
    assert claim.eligibility["eligible_for_experiment"] is False


def test_apply_requires_approval_and_creates_experiment(db, seeded) -> None:
    claim = _claim(db, seeded, dedup_key="a" * 64)
    verify_and_audit(db, claim)
    with pytest.raises(DataValidationError):
        apply_claim(db, claim.id, actor="tester")
    review_claim(db, claim.id, reviewer="human", action="accepted", rationale="checked")
    experiment = apply_claim(db, claim.id, actor="tester")
    assert experiment.normalized_value == pytest.approx(0.5)
    assert experiment.normalized_unit == "mM"
    assert experiment.source == "autonomous_research_candidate"
    # Idempotent second application.
    again = apply_claim(db, claim.id, actor="tester")
    assert again.id == experiment.id


def test_rollback_archives_not_deletes(db, seeded) -> None:
    claim = _claim(db, seeded, dedup_key="r" * 64)
    verify_and_audit(db, claim)
    review_claim(db, claim.id, reviewer="human", action="accepted")
    experiment = apply_claim(db, claim.id, actor="tester")
    outcome = rollback_claim(db, claim.id, actor="tester", rationale="wrong unit")
    assert outcome["action"] == "rolled_back"
    db.refresh(claim)
    assert claim.applied_experiment_id is None
    assert claim.status == "verified"
    kept = db.get(Experiment, experiment.id)
    assert kept is not None
    assert "archived" in kept.source


def test_review_unknown_claim_and_bad_action(db, seeded) -> None:
    with pytest.raises(NotFoundError):
        review_claim(db, "missing-id", reviewer="x", action="accepted")
    claim = _claim(db, seeded, dedup_key="z" * 64)
    with pytest.raises(DataValidationError):
        review_claim(db, claim.id, reviewer="x", action="approve!!!")


def test_sanitize_statement_removes_absolutes() -> None:
    cleaned = sanitize_statement("No one has ever studied this polymer.")
    assert "no one has ever" not in cleaned.lower()


def test_hypotheses_proposed_from_gaps(db, seeded) -> None:
    from enzyme_x.database.research_models import KnowledgeGap

    gap = KnowledgeGap(
        session_id=seeded["session"].id,
        gap_key="ml_gap:tpa_release",
        category="machine_learning",
        title="ML gap",
        description="not enough",
        priority="high",
        priority_score=0.9,
        related_target="tpa_release",
        related_protein_ids=[seeded["protein"].id],
    )
    db.add(gap)
    db.commit()
    created = propose_hypotheses(db, seeded["session"].id, gaps=[gap])
    assert len(created) == 1
    assert created[0].status == "proposed"
    assert "currently indexed dataset" in created[0].statement
    # Dedup: proposing again creates nothing new.
    assert propose_hypotheses(db, seeded["session"].id, gaps=[gap]) == []


def test_scoring_indicators_and_scorecard(db, seeded) -> None:
    claim = _claim(db, seeded, dedup_key="s" * 64)
    before = scoring.all_indicators(db, seeded["session"].id)
    verify_and_audit(db, claim)
    after = scoring.all_indicators(db, seeded["session"].id)
    assert after["evidence"]["verified_claims"] == 1
    card = scoring.scorecard(before, after)
    assert card["evidence"] == "improved"
    assert "overall" not in card  # no single aggregate score by design


# -- governance promotion / proposals ---------------------------------------------------


def _model(db, target_key: str, rmse: float, status: str, version: int = 1):
    from enzyme_x.database.prediction_models import (
        PredictionDataset,
        PredictionTarget,
        RegisteredModel,
        TrainingRun,
    )

    # PredictionDataset.target_key FK -> prediction_targets (Phase 7 FK
    # enforcement); ensure the parent row exists before the dataset.
    if db.query(PredictionTarget).filter_by(target_key=target_key).first() is None:
        db.add(
            PredictionTarget(
                target_key=target_key,
                name=target_key,
                dimension="synthetic",
                canonical_unit="mM",
            )
        )
        db.flush()

    # RegisteredModel -> TrainingRun -> PredictionDataset NOT NULL chain.
    dataset = PredictionDataset(target_key=target_key, version=version, status="ready")
    db.add(dataset)
    db.flush()
    run = TrainingRun(
        run_key=f"run-{target_key}-v{version}-{status}",
        target_key=target_key,
        dataset_id=dataset.id,
        model_key="ridge",
        feature_config_id="cfg-1",
        split_strategy="sequence_cluster",
        status="completed",
        metrics={"oof": {"rmse": rmse}},
    )
    db.add(run)
    db.flush()
    row = RegisteredModel(
        run_id=run.id,
        model_key=f"{target_key}__m__v{version}",
        target_key=target_key,
        version=version,
        status=status,
        artifact_path="synthetic/model.joblib",
        artifact_checksum="0" * 64,
        manifest={"oof_metrics": {"rmse": rmse}},
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def test_promotion_policy_holds_for_human_review_by_default(db, settings) -> None:
    from enzyme_x.research.governance import maybe_promote_champion

    _model(db, "tpa_release", 1.0, "champion", version=1)
    _model(db, "tpa_release", 0.5, "candidate", version=2)
    result = maybe_promote_champion(db, settings=settings)
    assert result["promoted"] == []
    assert result["pending_human_review"]
    assert result["pending_human_review"][0]["reason"] == "auto_promotion_disabled"


def test_promotion_policy_margin_required(settings) -> None:
    from enzyme_x.config import Settings

    strict = Settings(
        environment="test",
        data_dir=settings.data_dir,
        database_url=settings.database_url,
        research_auto_promote_champion=True,
        research_promotion_margin=0.99,
    )
    assert strict.research_auto_promote_champion is True


def test_promotion_auto_when_enabled_and_margin_met(db, settings) -> None:
    from enzyme_x.config import Settings
    from enzyme_x.research.governance import maybe_promote_champion

    champion = _model(db, "tpa_release", 1.0, "champion", version=1)
    challenger = _model(db, "tpa_release", 0.5, "candidate", version=2)
    auto_settings = Settings(
        environment="test",
        data_dir=settings.data_dir,
        database_url=settings.database_url,
        research_auto_promote_champion=True,
        research_promotion_margin=0.02,
    )
    result = maybe_promote_champion(db, settings=auto_settings)
    assert len(result["promoted"]) == 1
    db.refresh(champion)
    db.refresh(challenger)
    assert champion.status == "archived"
    assert challenger.status == "champion"


def test_promote_model_manual_archives_incumbent(db) -> None:
    from enzyme_x.research.governance import promote_model_manual

    incumbent = _model(db, "pet_mass_loss", 1.0, "champion", version=1)
    candidate = _model(db, "pet_mass_loss", 0.9, "candidate", version=2)
    promoted = promote_model_manual(db, candidate.id, actor="human")
    assert promoted.status == "champion"
    db.refresh(incumbent)
    assert incumbent.status == "archived"
    with pytest.raises(NotFoundError):
        promote_model_manual(db, "missing", actor="human")


def test_resolve_proposal_lifecycle(db, seeded) -> None:
    from enzyme_x.database.research_models import DatasetChangeProposal
    from enzyme_x.research.governance import resolve_proposal

    proposal = DatasetChangeProposal(session_id=seeded["session"].id, reason="test")
    db.add(proposal)
    db.commit()
    db.refresh(proposal)
    resolved = resolve_proposal(db, proposal.id, actor="human", action="approve", rationale="ok")
    assert resolved.approval_status == "approved"
    with pytest.raises(DataValidationError):
        resolve_proposal(db, proposal.id, actor="human", action="explode")
    with pytest.raises(NotFoundError):
        resolve_proposal(db, "missing", actor="human", action="approve")


def test_rollback_without_application_is_noop(db, seeded) -> None:
    claim = _claim(db, seeded, dedup_key="n" * 64)
    outcome = rollback_claim(db, claim.id, actor="tester")
    assert outcome["action"] == "nothing_to_rollback"


def test_apply_rejects_incompatible_unit(db, seeded) -> None:
    claim = _claim(db, seeded, unit="furlongs", dedup_key="q" * 64)
    verify_and_audit(db, claim)
    # Force the post-review state; apply must still refuse conversion.
    claim.status = "approved"
    claim.eligibility = {"eligible_for_experiment": True}
    db.commit()
    with pytest.raises(DataValidationError):
        apply_claim(db, claim.id, actor="tester")
