"""Version, preprint and retraction tracking.

Three questions this module answers, all from provider data rather than
guesswork:

1. *Is this a preprint, a peer-reviewed version, or both?* — a work with a
   preprint DOI and a journal DOI has two versions; that is normal and is
   reported as two rows, not as a conflict.
2. *Has it been corrected, retracted or flagged?* — retraction and correction
   state come from Europe PMC comment/correction lists, PubMed publication types,
   Crossref ``updated-by`` and OpenAlex ``is_retracted``. If one provider reports
   a retraction, the work is treated as retracted (fail closed) and the
   disagreement is listed as a high-severity conflict.
3. *Do two versions disagree?* — comparing versions reports field-level changes
   and separates metadata noise from material changes (title, abstract, DOI,
   retraction state).

Nothing here decides that a claim is valid; it decides which *version* a claim
must cite, and whether that version is withdrawn.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from enzyme_x.core.identifiers import content_checksum
from enzyme_x.literature.errors import VersionConflictError
from enzyme_x.literature.records import (
    LiteratureModel,
    LiteratureWork,
    ProviderHit,
    WorkState,
)

_VERSION_ORDER = {
    WorkState.PREPRINT: 0,
    WorkState.PEER_REVIEWED: 1,
    WorkState.CORRECTION: 2,
    WorkState.EXPRESSION_OF_CONCERN: 3,
    WorkState.RETRACTION: 4,
    WorkState.UNKNOWN: 5,
}


class VersionRecord(LiteratureModel):
    """One citable version of a work, as reported by one provider."""

    version_id: str
    provider: str
    provider_id: str
    kind: str
    """``preprint``, ``published``, ``correction``, ``expression_of_concern``,
    ``retraction`` or ``record``."""

    state: str
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    title: str | None = None
    journal: str | None = None
    year: int | None = None
    date: str | None = None
    url: str | None = None
    note: str | None = None
    cited_by: int | None = None
    is_open_access: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class VersionSet(LiteratureModel):
    """Every version of one work that the providers reported."""

    work_id: str
    versions: list[VersionRecord] = Field(default_factory=list)
    has_preprint: bool = False
    has_published: bool = False
    retracted: bool = False
    corrections: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    recommended_citation: str | None = None

    def preferred(self) -> VersionRecord | None:
        """The version to cite: published > preprint > any record."""
        published = [item for item in self.versions if item.kind == "published"]
        if published:
            return published[0]
        return self.versions[0] if self.versions else None

    def by_id(self, version_id: str) -> VersionRecord | None:
        for item in self.versions:
            if item.version_id == version_id:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        preferred = self.preferred()
        return {
            "work_id": self.work_id,
            "versions": [item.to_dict() for item in self.versions],
            "has_preprint": self.has_preprint,
            "has_published": self.has_published,
            "retracted": self.retracted,
            "corrections": list(self.corrections),
            "concerns": list(self.concerns),
            "conflicts": list(self.conflicts),
            "warnings": list(self.warnings),
            "recommended_citation": self.recommended_citation,
            "preferred_version_id": preferred.version_id if preferred else None,
            "requires_review": bool(self.retracted or self.conflicts or self.concerns),
        }


def _kind(state: WorkState) -> str:
    mapping = {
        WorkState.PREPRINT: "preprint",
        WorkState.PEER_REVIEWED: "published",
        WorkState.CORRECTION: "correction",
        WorkState.EXPRESSION_OF_CONCERN: "expression_of_concern",
        WorkState.RETRACTION: "retraction",
        WorkState.UNKNOWN: "record",
    }
    return mapping.get(state, "record")


def _primary_state(hit: ProviderHit) -> WorkState:
    states = hit.states_or_unknown()
    return max(states, key=lambda state: _VERSION_ORDER.get(state, 0))


def _date_for(hit: ProviderHit) -> str | None:
    for value in (
        hit.dates.published,
        hit.dates.online,
        hit.dates.version,
        hit.dates.updated,
        hit.dates.retracted,
    ):
        if value is not None:
            return value.isoformat() if hasattr(value, "isoformat") else str(value)
    return hit.dates.reported


def version_record(hit: ProviderHit, index: int) -> VersionRecord:
    state = _primary_state(hit)
    identifier = (
        hit.identifiers.doi or hit.identifiers.pmid or hit.identifiers.pmcid or hit.provider_id
    )
    return VersionRecord(
        version_id=f"{hit.provider}:{identifier}",
        provider=hit.provider,
        provider_id=hit.provider_id,
        kind=_kind(state),
        state=state.value,
        doi=hit.identifiers.doi,
        pmid=hit.identifiers.pmid,
        pmcid=hit.identifiers.pmcid,
        title=hit.title,
        journal=hit.journal,
        year=hit.year,
        date=_date_for(hit),
        url=hit.url,
        note=f"reported by {hit.provider}",
        cited_by=hit.citation_count,
        is_open_access=hit.is_open_access,
    )


def publication_versions(work: LiteratureWork) -> VersionSet:
    """Build the version set for a merged work."""
    versions: list[VersionRecord] = []
    seen: set[tuple[str, str]] = set()
    for hit in work.hits:
        record = version_record(hit, len(versions))
        # Providers describe the same published version with different ids; the
        # DOI is the version key when there is one, so they collapse into one row.
        key = (
            record.kind,
            record.doi or work.identifiers.doi or record.pmid or record.pmcid or record.provider_id,
        )
        if key in seen:
            continue
        seen.add(key)
        versions.append(record)

    warnings: list[str] = []
    conflicts: list[dict[str, Any]] = []

    preprint_versions = [item for item in versions if item.kind == "preprint"]
    published_versions = [item for item in versions if item.kind == "published"]
    if preprint_versions and published_versions:
        preprint_dois = {item.doi for item in preprint_versions if item.doi}
        published_dois = {item.doi for item in published_versions if item.doi}
        if preprint_dois and published_dois and preprint_dois.isdisjoint(published_dois):
            warnings.append(
                "preprint and published versions have different DOIs; cite the published "
                "version and treat the preprint as superseded"
            )
            conflicts.append(
                {
                    "kind": "preprint_and_published_versions",
                    "severity": "low",
                    "resolution": "cite the published version",
                    "preprint_dois": sorted(preprint_dois),
                    "published_dois": sorted(published_dois),
                }
            )

    retracted = any(item.kind == "retraction" for item in versions) or work.is_retracted
    if retracted:
        warnings.append(
            "this work is retracted or a retraction notice is linked; do not cite it as "
            "valid evidence"
        )
        conflicts.append(
            {
                "kind": "retracted",
                "severity": "high",
                "resolution": "blocked for trusted evidence; review required",
                "versions": [item.version_id for item in versions if item.kind == "retraction"],
            }
        )

    corrections = [item.version_id for item in versions if item.kind == "correction"]
    concerns = [item.version_id for item in versions if item.kind == "expression_of_concern"]
    if corrections:
        warnings.append("a correction/erratum exists; verify the corrected values")
    if concerns:
        warnings.append("an expression of concern exists; review before use")

    for conflict in work.conflicts:
        if conflict.field in {"title", "year", "first_author", "retraction"}:
            conflicts.append(
                {
                    "kind": f"metadata_conflict_{conflict.field}",
                    "severity": conflict.severity,
                    "resolution": conflict.resolution,
                    "values": dict(conflict.values),
                    "note": conflict.note,
                }
            )

    ordered = sorted(
        versions, key=lambda item: (_VERSION_ORDER.get(WorkState(item.state), 5), item.provider)
    )
    recommended = None
    preferred = next((item for item in ordered if item.kind == "published"), None)
    if preferred is not None:
        recommended = (
            f"{work.citation_label()} — cite {preferred.provider} version "
            f"({preferred.doi or preferred.pmid or preferred.pmcid})"
        )
    elif ordered:
        recommended = f"{work.citation_label()} — only a {ordered[0].kind} version is available"

    return VersionSet(
        work_id=work.work_id,
        versions=ordered,
        has_preprint=bool(preprint_versions),
        has_published=bool(published_versions),
        retracted=retracted,
        corrections=corrections,
        concerns=concerns,
        conflicts=conflicts,
        warnings=warnings,
        recommended_citation=recommended,
    )


_FIELDS = ("title", "abstract", "journal", "year", "doi", "pmid", "pmcid", "license")


def compare_versions(left: ProviderHit, right: ProviderHit) -> dict[str, Any]:
    """Field-level comparison of two versions of one work."""
    changes: list[dict[str, Any]] = []
    for field in _FIELDS:
        left_value = getattr(left, field, None)
        right_value = getattr(right, field, None)
        if field == "abstract":
            left_value = content_checksum(left_value or "")[:16]
            right_value = content_checksum(right_value or "")[:16]
        if left_value == right_value:
            continue
        changes.append(
            {
                "field": field,
                "left": left_value,
                "right": right_value,
                "material": field in {"title", "abstract", "doi"},
            }
        )

    left_states = {state.value for state in left.states_or_unknown()}
    right_states = {state.value for state in right.states_or_unknown()}
    state_changes = {
        "added": sorted(right_states - left_states),
        "removed": sorted(left_states - right_states),
    }
    material = [change for change in changes if change["material"]]
    flags: list[str] = []
    if material:
        flags.append("material_change")
    if "retraction" in right_states and "retraction" not in left_states:
        flags.append("retraction_added")
    if "preprint" in left_states and "peer_reviewed" in right_states:
        flags.append("preprint_became_peer_reviewed")
    if not changes and not (state_changes["added"] or state_changes["removed"]):
        flags.append("identical")

    return {
        "left": {
            "provider": left.provider,
            "provider_id": left.provider_id,
            "states": sorted(left_states),
        },
        "right": {
            "provider": right.provider,
            "provider_id": right.provider_id,
            "states": sorted(right_states),
        },
        "changes": changes,
        "state_changes": state_changes,
        "flags": flags,
        "requires_review": bool({"material_change", "retraction_added"} & set(flags)),
    }


def compare_work_versions(
    work: LiteratureWork, left_version_id: str, right_version_id: str
) -> dict[str, Any]:
    """Compare two versions of a work by id (``provider:identifier``)."""
    version_set = publication_versions(work)
    left_record = version_set.by_id(left_version_id)
    right_record = version_set.by_id(right_version_id)
    if left_record is None or right_record is None:
        raise VersionConflictError(
            f"unknown version id(s): {left_version_id!r}, {right_version_id!r}",
            details={"available": [item.version_id for item in version_set.versions]},
        )
    left_hit = _hit_for(work, left_record)
    right_hit = _hit_for(work, right_record)
    if left_hit is None or right_hit is None:
        raise VersionConflictError("a version has no matching provider record")
    payload = compare_versions(left_hit, right_hit)
    payload["work_id"] = work.work_id
    payload["versions"] = [item.to_dict() for item in version_set.versions]
    payload["retracted"] = version_set.retracted
    payload["warnings"] = list(version_set.warnings)
    return payload


def _hit_for(work: LiteratureWork, record: VersionRecord) -> ProviderHit | None:
    for hit in work.hits:
        if hit.provider == record.provider and hit.provider_id == record.provider_id:
            return hit
    return None


__all__ = [
    "VersionRecord",
    "VersionSet",
    "compare_versions",
    "compare_work_versions",
    "publication_versions",
    "version_record",
]
