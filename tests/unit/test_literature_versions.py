"""Version tracking: preprints, corrections, retractions and version diffs."""

from __future__ import annotations

import pytest
from literature_support import DOI, make_hit

from enzyme_x.literature.dedup import build_work
from enzyme_x.literature.errors import VersionConflictError
from enzyme_x.literature.records import WorkState
from enzyme_x.literature.versions import (
    compare_versions,
    compare_work_versions,
    publication_versions,
)


def test_preprint_and_published_versions_are_listed_separately():
    work = build_work(
        [
            make_hit(
                provider="crossref",
                provider_id="10.1000/vor",
                doi="10.1000/vor",
                states=[WorkState.PEER_REVIEWED],
            ),
            make_hit(
                provider="openalex",
                provider_id="W9",
                doi="10.1101/2020.01.01.000001",
                openalex_id="W9",
                states=[WorkState.PREPRINT],
            ),
        ]
    )
    versions = publication_versions(work)

    assert versions.has_preprint is True
    assert versions.has_published is True
    assert {item.kind for item in versions.versions} == {"preprint", "published"}
    assert versions.conflicts and versions.conflicts[0]["kind"] == "preprint_and_published_versions"
    assert "cite the published version" in (versions.conflicts[0]["resolution"] or "")
    assert "10.1000/vor" in (versions.recommended_citation or "")
    assert versions.to_dict()["requires_review"] is True


def test_retraction_blocks_citation_and_is_high_severity():
    work = build_work(
        [
            make_hit(provider="crossref", states=[WorkState.PEER_REVIEWED]),
            make_hit(
                provider="pubmed",
                provider_id="999",
                doi=DOI,
                pmid="999",
                states=[WorkState.RETRACTION],
            ),
        ]
    )
    versions = publication_versions(work)
    payload = versions.to_dict()

    assert versions.retracted is True
    assert payload["requires_review"] is True
    assert any(item["severity"] == "high" for item in payload["conflicts"])
    assert any("retracted" in warning for warning in versions.warnings)


def test_correction_is_tracked():
    work = build_work(
        [
            make_hit(
                provider="crossref",
                states=[WorkState.PEER_REVIEWED, WorkState.CORRECTION],
            )
        ]
    )
    versions = publication_versions(work)
    assert versions.corrections
    assert any("correction" in warning for warning in versions.warnings)


def test_metadata_conflicts_flow_into_the_version_view():
    work = build_work(
        [
            make_hit(provider="crossref", year=2020),
            make_hit(provider="openalex", provider_id="W1", doi=DOI, year=2022, openalex_id="W1"),
        ]
    )
    versions = publication_versions(work)
    kinds = {item["kind"] for item in versions.conflicts}
    assert "metadata_conflict_year" in kinds


def test_identical_versions_compare_clean():
    hit = make_hit(provider="crossref")
    payload = compare_versions(hit, hit)
    assert payload["changes"] == []
    assert payload["flags"] == ["identical"]
    assert payload["requires_review"] is False


def test_material_change_requires_review():
    left = make_hit(provider="crossref", title="An engineered PET depolymerase")
    right = make_hit(
        provider="openalex",
        provider_id="W1",
        doi=DOI,
        title="A corrected engineered PET depolymerase",
        openalex_id="W1",
    )
    payload = compare_versions(left, right)
    fields = {change["field"]: change for change in payload["changes"]}
    assert fields["title"]["material"] is True
    assert "material_change" in payload["flags"]
    assert payload["requires_review"] is True


def test_preprint_becoming_peer_reviewed_is_flagged():
    left = make_hit(provider="openalex", provider_id="W2", states=[WorkState.PREPRINT])
    right = make_hit(
        provider="crossref",
        provider_id="10.1000/vor",
        doi="10.1000/vor",
        states=[WorkState.PEER_REVIEWED],
    )
    payload = compare_versions(left, right)
    assert "preprint_became_peer_reviewed" in payload["flags"]


def test_compare_unknown_version_ids_raise():
    work = build_work([make_hit(provider="crossref")])
    with pytest.raises(VersionConflictError):
        compare_work_versions(work, "crossref:10.1000/nope", "crossref:10.1000/other")
