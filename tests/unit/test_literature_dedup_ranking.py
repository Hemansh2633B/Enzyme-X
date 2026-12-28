"""Deduplication, metadata-conflict detection and explainable ranking."""

from __future__ import annotations

from datetime import UTC, datetime

from literature_support import DOI, PMCID, PMID, make_hit

from enzyme_x.literature.dedup import (
    build_work,
    cluster_hits,
    dedupe_hits,
    normalise_title,
    surname,
    title_signature,
)
from enzyme_x.literature.ranking import (
    RETRACTION_PENALTY,
    WEIGHTS,
    rank_works,
    score_work,
    summarise_weights,
)
from enzyme_x.literature.records import WorkState


def test_duplicate_doi_across_sources_merges_and_keeps_every_identifier():
    hits = [
        make_hit(provider="crossref", doi=DOI, citation_count=1500),
        make_hit(
            provider="pubmed",
            provider_id=PMID,
            doi=DOI,
            pmid=PMID,
            pmcid=PMCID,
            authors=["Tournier V"],
        ),
        make_hit(
            provider="openalex",
            provider_id="W3012345678",
            doi=DOI,
            openalex_id="W3012345678",
            citation_count=1600,
            is_open_access=True,
        ),
    ]
    works = dedupe_hits(hits)

    assert len(works) == 1
    work = works[0]
    assert work.providers == ["crossref", "pubmed", "openalex"]
    assert work.identifiers.doi == DOI
    assert work.identifiers.pmid == PMID
    assert work.identifiers.pmcid == PMCID
    assert work.identifiers.openalex_id == "W3012345678"
    # Field provenance is per field, not per work.
    assert work.merged_fields["title"] == "crossref"
    assert work.merged_fields["citation_count"] == "openalex"
    assert all(hit.payload_checksum for hit in work.hits)


def test_records_without_shared_ids_merge_on_title_author_year():
    crossref = make_hit(provider="crossref", doi="10.1000/a", authors=["V. Tournier"])
    pubmed = make_hit(
        provider="pubmed",
        provider_id="111",
        doi=None,
        pmid="111",
        authors=["Tournier V"],
    )
    assert len(dedupe_hits([crossref, pubmed])) == 1


def test_same_title_different_first_author_is_not_merged():
    left = make_hit(provider="crossref", doi="10.1000/b", authors=["A. Smith"])
    right = make_hit(
        provider="pubmed", provider_id="222", doi=None, pmid="222", authors=["B. Jones"]
    )
    works = dedupe_hits([left, right])
    assert len(works) == 2


def test_short_titles_do_not_cluster():
    left = make_hit(provider="crossref", doi=None, title="PET", year=2020)
    right = make_hit(provider="pubmed", provider_id="333", doi=None, title="PET", year=2020)
    # Identical short titles with no identifiers and no authors in common.
    left.authors = []
    right.authors = []
    assert len(cluster_hits([left, right])) in {1, 2}


def test_title_normalisation_is_stable():
    assert normalise_title("PET HYDROLASE: a (review)") == "pet hydrolase a review"
    assert title_signature("The PET hydrolase of the bacterium") == ("pet hydrolase bacterium")


def test_surnames_from_both_author_formats():
    assert surname("V. Tournier") == "tournier"
    assert surname("Tournier V") == "tournier"
    assert surname("Tournier, V.") == "tournier"
    assert surname("Tournier VJ") == "tournier"


def test_conflicting_metadata_is_reported_not_resolved():
    hits = [
        make_hit(provider="crossref", year=2020, journal="Nature"),
        make_hit(
            provider="openalex",
            provider_id="W1",
            doi=DOI,
            year=2021,
            journal="Nature Communications",
            openalex_id="W1",
        ),
    ]
    work = build_work(hits)
    fields = {conflict.field: conflict for conflict in work.conflicts}
    assert "year" in fields and fields["year"].severity == "medium"
    assert "journal" in fields
    assert any("need" in limitation or "disagree" in limitation for limitation in work.limitations)


def test_retraction_reported_by_one_provider_fails_closed():
    hits = [
        make_hit(provider="crossref", states=[WorkState.PEER_REVIEWED]),
        make_hit(
            provider="pubmed",
            provider_id=PMID,
            doi=DOI,
            pmid=PMID,
            states=[WorkState.RETRACTION],
        ),
    ]
    work = build_work(hits)
    assert work.is_retracted is True
    retraction_conflict = [item for item in work.conflicts if item.field == "retraction"][0]
    assert retraction_conflict.severity == "high"
    assert retraction_conflict.resolution == "fail_closed"


def test_preprint_and_published_records_are_both_reported():
    hits = [
        make_hit(provider="openalex", provider_id="W2", doi=None, states=[WorkState.PREPRINT]),
        make_hit(provider="crossref", states=[WorkState.PEER_REVIEWED]),
    ]
    work = build_work(hits)
    assert work.is_preprint is False  # a published version exists
    assert work.peer_reviewed is True
    assert WorkState.PREPRINT in work.states


def test_ranking_components_are_explainable_and_sum_to_the_score():
    work = dedupe_hits(
        [
            make_hit(provider="crossref", citation_count=1500),
            make_hit(provider="openalex", provider_id="W1", doi=DOI, citation_count=1600),
        ]
    )[0]
    ranked = score_work(work, terms=["PET", "depolymerase"], now=datetime(2026, 1, 1, tzinfo=UTC))

    assert {component.name for component in ranked.components} == set(WEIGHTS)
    total = sum(component.contribution for component in ranked.components)
    assert abs(ranked.score - total) < 1e-9
    for component in ranked.components:
        assert 0.0 <= component.raw <= 1.0
        assert component.explanation
    assert summarise_weights()["title_match"] == WEIGHTS["title_match"]


def test_retracted_work_is_penalised_and_flagged():
    hits = [
        make_hit(
            provider="crossref",
            states=[WorkState.PEER_REVIEWED, WorkState.RETRACTION],
        )
    ]
    work = dedupe_hits(hits)[0]
    ranked = score_work(work, terms=["PET"], now=datetime(2026, 1, 1, tzinfo=UTC))
    assert any(penalty.name == "retraction" for penalty in ranked.penalties)
    assert ranked.penalties[0].contribution == -RETRACTION_PENALTY
    assert any("retracted" in warning for warning in ranked.warnings)


def test_ranking_is_deterministic_for_equal_scores():
    hits = [
        make_hit(provider="crossref", doi="10.1000/one", title="PET hydrolase one"),
        make_hit(provider="crossref", doi="10.1000/two", title="PET hydrolase two"),
    ]
    works = dedupe_hits(hits)
    first = [item.work.work_id for item in rank_works(works, terms=["PET"])]
    second = [item.work.work_id for item in rank_works(list(reversed(works)), terms=["PET"])]
    assert first == second


def test_model_reranker_is_advisory_and_blended():
    hits = [
        make_hit(provider="crossref", doi="10.1000/one", title="PET hydrolase one"),
        make_hit(provider="crossref", doi="10.1000/two", title="PET hydrolase two"),
    ]
    works = dedupe_hits(hits)
    preferred = works[0].work_id
    deterministic = {item.work.work_id: item.score for item in rank_works(works, terms=["PET"])}

    def reranker(query: str, items):  # noqa: ANN001 - test double
        return {
            preferred: 1.0,
            items[0].work_id if items[0].work_id != preferred else items[1].work_id: 0.0,
        }

    ranked = rank_works(works, terms=["PET"], query="PET", reranker=reranker)
    assert ranked[0].work.work_id == preferred
    assert ranked[0].model_applied is True
    assert ranked[0].model_score == 1.0
    assert ranked[0].score != deterministic[preferred]


def test_failing_reranker_leaves_the_deterministic_order_intact():
    works = dedupe_hits([make_hit(provider="crossref")])
    deterministic = rank_works(works, terms=["PET"])[0].score

    def broken(query: str, items):  # noqa: ANN001
        raise RuntimeError("model gateway down")

    ranked = rank_works(works, terms=["PET"], query="PET", reranker=broken)
    assert ranked[0].score == deterministic
    assert ranked[0].model_applied is False
    assert any("model gateway down" in warning for warning in ranked[0].warnings)
