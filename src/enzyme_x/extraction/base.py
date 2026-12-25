"""Extractor base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from enzyme_x.core.schemas import ExperimentRecord, ProteinRecord, PublicationRecord
from enzyme_x.extraction.schemas import ExtractedClaim


class EvidenceExtractor(ABC):
    """Interface implemented by deterministic and LLM extractors."""

    method_name: str = "deterministic"

    @abstractmethod
    def extract_from_protein(self, protein: ProteinRecord) -> list[ExtractedClaim]:
        """Extract claims from a normalized protein record."""
        raise NotImplementedError

    def extract_from_publication(
        self,
        publication: PublicationRecord,
        *,
        protein: ProteinRecord | None = None,
    ) -> list[ExtractedClaim]:
        """Extract claims from publication text (abstract/full text)."""
        return []

    def extract_from_experiment(self, experiment: ExperimentRecord) -> list[ExtractedClaim]:
        """Extract claims from a structured experimental measurement."""
        return []

    def extract(
        self,
        *,
        protein: ProteinRecord | None = None,
        publication: PublicationRecord | None = None,
        experiment: ExperimentRecord | None = None,
    ) -> list[ExtractedClaim]:
        claims: list[ExtractedClaim] = []
        if protein is not None:
            claims.extend(self.extract_from_protein(protein))
        if publication is not None:
            claims.extend(self.extract_from_publication(publication, protein=protein))
        if experiment is not None:
            claims.extend(self.extract_from_experiment(experiment))
        return claims

    def extract_text(
        self, text: str, *, context: dict[str, Any] | None = None
    ) -> list[ExtractedClaim]:
        """Extract claims from free text. Default: none."""
        _ = (text, context)
        return []
