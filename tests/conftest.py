"""Shared test fixtures.

All tests run offline: external APIs are mocked with ``respx`` using
fixtures transcribed from the real PAZy / UniProt / Europe PMC response
schemas. No test depends on the network (``network`` marker is opt-in).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from enzyme_x.config import Settings
from enzyme_x.database.models import Base
from enzyme_x.database.session import create_engine_and_sessionmaker

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="test",
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        request_timeout=5.0,
        retry_count=2,
        rate_limit_backoff=0.01,
    )


@pytest.fixture()
def session_factory(settings: Settings):
    engine, factory = create_engine_and_sessionmaker(settings)
    Base.metadata.create_all(engine)
    yield factory
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture()
def db(session_factory) -> Iterator[Session]:
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def pazy_page() -> dict:
    return load_fixture("pazy_proteins_page.json")


@pytest.fixture()
def pazy_detail() -> dict:
    return load_fixture("pazy_protein_detail.json")


@pytest.fixture()
def uniprot_entry() -> dict:
    return load_fixture("uniprot_entry.json")


@pytest.fixture()
def europepmc_search() -> dict:
    return load_fixture("europepmc_search.json")


@pytest.fixture()
def pazy_assays() -> dict:
    return load_fixture("pazy_assays.json")
