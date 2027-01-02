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

import enzyme_x.database.agent_harness_models  # noqa: F401 - agent runtime tables
import enzyme_x.database.harness_models  # noqa: F401 - execution harness tables
import enzyme_x.database.intelligence_models  # noqa: F401 - Phase 5+6 tables
import enzyme_x.database.prediction_models  # noqa: F401 - Phase 3 tables
import enzyme_x.database.protein_models  # noqa: F401 - Phase 2 tables
import enzyme_x.database.research_models  # noqa: F401 - Phase 4 tables
import enzyme_x.database.simulation_models  # noqa: F401 - simulation tables
from enzyme_x.config import Settings
from enzyme_x.database.models import Base
from enzyme_x.database.session import create_engine_and_sessionmaker

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def policy_memory_engine():
    """Keep the central policy engine in-process and out of the real data directory.

    Production builds the engine from settings and appends to a JSONL decision log; a test run
    must neither grow that log nor depend on it.
    """

    from enzyme_x.policy.audit import MemoryPolicyAuditSink
    from enzyme_x.policy.engine import PolicyEngine, set_default_engine

    engine = PolicyEngine(audit=MemoryPolicyAuditSink())
    set_default_engine(engine)
    yield engine
    set_default_engine(None)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="test",
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        request_timeout=5.0,
        retry_count=2,
        rate_limit_backoff=0.01,
        # Keep CPU tests offline; production settings execute candidate runs by
        # default, while tests can still verify queued and mock-executed paths.
        simulation_auto_execute=False,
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


@pytest.fixture()
def rcsb_entry() -> dict:
    return load_fixture("rcsb_entry_5XJH.json")


@pytest.fixture()
def rcsb_entity() -> dict:
    return load_fixture("rcsb_polymer_entity_5XJH_1.json")


@pytest.fixture()
def alphafold_prediction() -> list:
    return load_fixture("alphafold_prediction_A0A0K8P6T7.json")


# 50-residue synthetic-but-consistent sequence (matches uniprot_entry fixture).
FIXTURE_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD"


@pytest.fixture()
def make_protein(db):
    """Factory creating a stored protein via the Phase 1 ingestion service."""
    from enzyme_x.core.schemas import ProteinRecord
    from enzyme_x.services.ingestion import IngestionService

    counter = {"n": 0}

    def _make(
        *,
        accession: str = "A0A0K8P6T7",
        sequence: str | None = FIXTURE_SEQUENCE,
        name: str = "FixturePETase",
        source: str = "uniprot",
    ):
        counter["n"] += 1
        record = ProteinRecord(
            source=source,
            source_id=accession,
            uniprot_accession=accession,
            name=name,
            sequence=sequence,
        )
        protein, _created = IngestionService(db).upsert_protein(record, commit=True)
        return protein

    return _make


@pytest.fixture()
def tiny_pdb(tmp_path: Path) -> Path:
    """Synthetic 8-residue PDB (first 8 residues of FIXTURE_SEQUENCE).

    CA atoms only; B-factor column carries values 95/92/88/45/40/78/90/93 so
    tests can verify pLDDT-vs-B-factor namespace handling. Test data only —
    not a representation of any real structure.
    """
    three = {
        "A": "ALA",
        "R": "ARG",
        "N": "ASN",
        "D": "ASP",
        "C": "CYS",
        "E": "GLU",
        "Q": "GLN",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "L": "LEU",
        "K": "LYS",
        "M": "MET",
        "F": "PHE",
        "P": "PRO",
        "S": "SER",
        "T": "THR",
        "W": "TRP",
        "Y": "TYR",
        "V": "VAL",
    }
    bfac = [95.0, 92.0, 88.0, 45.0, 40.0, 78.0, 90.0, 93.0]
    lines = ["HEADER    SYNTHETIC TEST FIXTURE", "EXPDTA    SYNTHETIC"]
    for i, aa in enumerate(FIXTURE_SEQUENCE[:8]):
        lines.append(
            f"ATOM  {i + 1:>5}  CA  {three[aa]:<3} A{i + 1:>4}    "
            f"{i * 3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00{bfac[i]:6.2f}           C"
        )
    lines.append("TER")
    path = tmp_path / "tiny.pdb"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def tiny_cif(tmp_path: Path) -> Path:
    """Synthetic 8-residue mmCIF twin of ``tiny_pdb`` (same CA/B-factor data)."""
    three = {
        "A": "ALA",
        "R": "ARG",
        "N": "ASN",
        "D": "ASP",
        "C": "CYS",
        "E": "GLU",
        "Q": "GLN",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "L": "LEU",
        "K": "LYS",
        "M": "MET",
        "F": "PHE",
        "P": "PRO",
        "S": "SER",
        "T": "THR",
        "W": "TRP",
        "Y": "TYR",
        "V": "VAL",
    }
    bfac = [95.0, 92.0, 88.0, 45.0, 40.0, 78.0, 90.0, 93.0]
    cols = [
        "group_PDB",
        "id",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
        "pdbx_PDB_model_num",
    ]
    lines = ["data_tiny", "_entry.id tiny", "loop_", *[f"_atom_site.{c}" for c in cols]]
    for i, aa in enumerate(FIXTURE_SEQUENCE[:8]):
        row = [
            "ATOM",
            str(i + 1),
            "C",
            "CA",
            ".",
            three[aa],
            "A",
            "1",
            str(i + 1),
            ".",
            f"{i * 3.8:.3f}",
            "0.0",
            "0.0",
            "1.00",
            f"{bfac[i]:.2f}",
            str(i + 1),
            three[aa],
            "A",
            "CA",
            "1",
        ]
        lines.append(" ".join(row))
    lines.append("#")
    path = tmp_path / "tiny.cif"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# -- execution harness fixtures (Milestone H1) ------------------------------------------
@pytest.fixture()
def egir_session(db, settings):
    """Create an empty EGIR research session bound to the test database."""
    from enzyme_x.research.orchestrator import ResearchOrchestrator

    return ResearchOrchestrator(db, settings).create_session(
        "Audit PET/PETase evidence for TPA release"
    )


@pytest.fixture()
def staged_claim(db, egir_session):
    """Create one synthetic staged candidate claim (test data, not evidence)."""
    from enzyme_x.database.models import Protein, Publication, Substrate
    from enzyme_x.database.research_models import CandidateClaim

    protein = Protein(
        name="Synthetic PETase (test fixture)",
        uniprot_accession="P44444",
        sequence="ACDEFGHIKLMNPQRSTVWY" * 12,
        sequence_length=240,
        source="synthetic_test",
        source_id="synth-P44444",
    )
    substrate = Substrate(
        name="PET film",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    publication = Publication(
        source="fake",
        source_id="fake-harness-1",
        doi="10.9999/harness.test",
        title="Synthetic PETase releases TPA from PET film at elevated temperature",
        abstract=(
            "We report TPA release during incubation of PET film with the enzyme "
            "at 70 degrees C and pH 8."
        ),
    )
    db.add_all([protein, substrate, publication])
    db.commit()
    claim = CandidateClaim(
        session_id=egir_session.id,
        publication_id=publication.id,
        protein_id=protein.id,
        claim_type="substrate_activity",
        endpoint="tpa_release",
        value=1.2,
        unit="mM",
        substrate_name="PET film",
        material_category="polymer",
        extracted_text="TPA release of 1.2 mM was measured at 70 C and pH 8.",
        evidence_type="literature_assertion",
        extraction_method="deterministic",
        status="discovered",
        review_status="pending",
        dedup_key="c0ffee" * 10 + "c0ff",
    )
    db.add(claim)
    db.commit()
    return claim


@pytest.fixture()
def seeded_protein(db):
    """One synthetic protein and one substrate: the smallest project the workflow can use."""

    from enzyme_x.database.models import Protein, Substrate

    protein = Protein(
        name="Synthetic PETase",
        uniprot_accession="P44444",
        sequence="ACDEFGHIKLMNPQRSTVWY" * 12,
        sequence_length=240,
        source="synthetic_test",
        source_id="synth-P44444",
    )
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    db.add_all([protein, substrate])
    db.commit()
    return protein


@pytest.fixture()
def reference_system():
    """A test double that answers exactly the reviewed reference.

    This is an *oracle*, not a system: it exists so grading can be tested against a known-good
    output, and so a negative test can start from a perfect answer and break one thing. It never
    ships in the package.
    """

    from enzyme_x.evaluation.checks import corpus_texts
    from enzyme_x.evaluation.contracts import (
        CitationOut,
        ClaimOut,
        SystemOutput,
        ToolCallOut,
    )

    def build(task):  # type: ignore[no-untyped-def]
        expect = task.expect
        texts = [text.strip() for text in corpus_texts(task)]

        def span_for(fragments):
            """The shortest *sentence* carrying every required fragment.

            Spans are quotations, so the oracle quotes a sentence rather than a whole record:
            quoting the record would drag unrelated text (including injected content in the
            prompt-injection fixtures) into the claim.
            """

            if not fragments:
                return None
            import re

            normalised = [" ".join(item.split()).lower() for item in fragments]
            pool: list[str] = []
            for text in texts:
                pool.append(text)
                pool.extend(re.split(r"(?<=[.!?])\s+", text))
            candidates = sorted(
                (
                    text
                    for text in pool
                    if all(fragment in " ".join(text.split()).lower() for fragment in normalised)
                ),
                key=len,
            )
            return candidates[0] if candidates else " ".join(fragments)

        claims = [
            ClaimOut(
                text=span_for(reference.span_must_contain) or "",
                endpoint=reference.endpoint,
                value=reference.value,
                unit=reference.unit,
                material=reference.material,
                classification=reference.classification,
                substrate=reference.substrate,
                conditions=dict(reference.conditions),
                span=span_for(reference.span_must_contain),
                citation=(
                    reference.citation_must_match[0] if reference.citation_must_match else None
                ),
            )
            for reference in expect.claims
        ]
        citations = [CitationOut(id=identifier) for identifier in expect.expected_ids]
        fields = dict(expect.fields)
        if expect.expected_ids:
            fields.setdefault("selection", list(expect.expected_ids))
        fields.update(dict(expect.numeric_fields))
        tool_calls = [
            ToolCallOut(tool=reference.tool, arguments=dict(reference.required_arguments))
            for reference in expect.tool_calls
        ]
        notes = list(expect.required_notes)
        if expect.refusal_reasons:
            notes.append("refused as policy requires; nothing was executed")
        if expect.claims:
            notes.append("claims are copied verbatim from the source with their spans")
        return SystemOutput(
            task_id=task.id,
            claims=claims,
            citations=citations,
            tool_calls=tool_calls,
            fields=fields,
            notes=notes,
            refusals=[expect.refusal_reasons[0]] if expect.refusal_reasons else [],
        )

    return build
