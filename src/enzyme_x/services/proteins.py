"""Protein query service (read paths used by CLI and API)."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.models import Protein
from enzyme_x.database.repositories import ProteinRepository


class ProteinService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.repo = ProteinRepository(session)

    def get(self, identifier: str) -> Protein:
        protein = self.repo.resolve(identifier)
        if protein is None:
            raise NotFoundError("Protein", identifier)
        return protein

    def get_by_id(self, protein_id: str) -> Protein:
        protein = self.repo.by_id(protein_id)
        if protein is None:
            raise NotFoundError("Protein", protein_id)
        return protein

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        substrate: str | None = None,
        organism: str | None = None,
        verified: bool | None = None,
        has_sequence: bool | None = None,
        query: str | None = None,
        uniprot_accession: str | None = None,
    ) -> Sequence[Protein]:
        return self.repo.list(
            limit=limit,
            offset=offset,
            substrate=substrate,
            organism=organism,
            verified=verified,
            has_sequence=has_sequence,
            query=query,
            uniprot_accession=uniprot_accession,
        )

    def count(self) -> int:
        return self.repo.count()
