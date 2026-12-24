"""Publication query service (read paths used by CLI and API)."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.models import Publication
from enzyme_x.database.repositories import PublicationRepository


class PublicationService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.repo = PublicationRepository(session)

    def get(self, identifier: str) -> Publication:
        publication = self.repo.resolve(identifier)
        if publication is None:
            raise NotFoundError("Publication", identifier)
        return publication

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        query: str | None = None,
        year: int | None = None,
        protein_id: str | None = None,
    ) -> Sequence[Publication]:
        return self.repo.list(
            limit=limit, offset=offset, query=query, year=year, protein_id=protein_id
        )

    def count(self) -> int:
        return self.repo.count()

    def for_protein(self, protein_id: str, limit: int = 100) -> Sequence[Publication]:
        return self.repo.list(protein_id=protein_id, limit=limit, offset=0)
