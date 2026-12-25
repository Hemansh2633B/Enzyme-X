"""Helpers that turn stored records into reviewable evidence claims."""

from __future__ import annotations

from enzyme_x.core.enums import TransformationVersion
from enzyme_x.core.schemas import EvidenceClaimRecord, ProteinRecord, PublicationRecord
from enzyme_x.extraction.deterministic import DeterministicExtractor


def claims_from_protein(protein: ProteinRecord) -> list[EvidenceClaimRecord]:
    extractor = DeterministicExtractor()
    records: list[EvidenceClaimRecord] = []
    for claim in extractor.extract_from_protein(protein):
        record = claim.to_record()
        record.transformation_version = TransformationVersion.DETERMINISTIC_EVIDENCE.value
        records.append(record)
    return records


def claims_from_publication(
    publication: PublicationRecord, protein: ProteinRecord | None = None
) -> list[EvidenceClaimRecord]:
    extractor = DeterministicExtractor()
    records: list[EvidenceClaimRecord] = []
    for claim in extractor.extract_from_publication(publication, protein=protein):
        record = claim.to_record()
        record.transformation_version = TransformationVersion.DETERMINISTIC_EVIDENCE.value
        records.append(record)
    return records
