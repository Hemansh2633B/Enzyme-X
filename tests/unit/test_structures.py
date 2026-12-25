"""Unit tests: RCSB/AlphaFold parsing, structural analysis, store (Phase 2 §7-8)."""

from __future__ import annotations

import importlib.util
import json

import pytest

from enzyme_x.core.enums import StructureClassification, StructureSource
from enzyme_x.core.exceptions import StructureError
from enzyme_x.protein_intelligence.structures.analysis import (
    analyze_structure_file,
    parse_structure_chains,
    summarize_confidence,
    summarize_pae,
)
from enzyme_x.protein_intelligence.structures.rcsb import (
    RCSBAdapter,
    parse_polymer_entity,
    parse_rcsb_entry,
)
from enzyme_x.protein_intelligence.structures.store import StructureStore

SEQ = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD"

requires_bio = pytest.mark.skipif(
    importlib.util.find_spec("Bio") is None,
    reason="Biopython not installed (uv sync --extra structure)",
)


# -- RCSB parsing ------------------------------------------------------------------
def test_parse_rcsb_entry_experimental(rcsb_entry, rcsb_entity) -> None:
    record = parse_rcsb_entry(rcsb_entry, [rcsb_entity])
    assert record.external_id == "5XJH"
    assert record.source is StructureSource.RCSB_PDB
    assert record.classification is StructureClassification.EXPERIMENTAL
    assert record.experimental_method == "X-RAY DIFFRACTION"
    assert record.resolution == pytest.approx(1.54)
    assert "PETase" in record.title
    assert record.coordinate_format == "mmcif"
    assert record.coordinate_url == "https://files.rcsb.org/download/5XJH.cif"
    assert record.experimental_metadata["deposited_atom_count"] == 2073
    assert record.experimental_metadata["deposited_modeled_polymer_monomer_count"] == 263
    assert record.experimental_metadata["deposited_unmodeled_polymer_monomer_count"] == 37
    # Primary citation recovered from the citation list.
    assert record.experimental_metadata["primary_citation"]["doi"] == ("10.1038/s41467-018-02881-1")
    assert len(record.chains) == 1
    assert record.chains[0].sequence_length == 50
    assert record.chains[0].sequence == SEQ


def test_parse_polymer_entity(rcsb_entity) -> None:
    chain = parse_polymer_entity(rcsb_entity)
    assert chain is not None
    assert chain.entity_id == "1"
    assert chain.sequence == SEQ


def test_rcsb_search_body_targets_uniprot() -> None:
    body = RCSBAdapter().build_uniprot_search_body("A0A0K8P6T7", rows=3)
    serialized = json.dumps(body)
    assert "A0A0K8P6T7" in serialized
    assert body["request_options"]["paginate"]["rows"] == 3


# -- AlphaFold parsing ---------------------------------------------------------------
def test_parse_alphafold_entry(alphafold_prediction) -> None:
    from enzyme_x.protein_intelligence.structures.alphafold import parse_alphafold_entry

    record = parse_alphafold_entry(alphafold_prediction[0])
    assert record.external_id == "AF-A0A0K8P6T7-F1"
    assert record.source is StructureSource.ALPHAFOLD_DB
    assert record.classification is StructureClassification.PREDICTED
    assert record.model_version == "v6"
    assert record.resolution is None  # predictions have no experimental resolution
    assert record.experimental_method is None
    assert record.confidence_metadata["mean_plddt_reported"] == pytest.approx(94.19)
    assert record.confidence_metadata["fraction_plddt_very_high_gt90"] == pytest.approx(0.903)
    assert record.coordinate_url.endswith("-model_v6.cif")
    assert record.pae_url.endswith("_v6.json")
    assert record.chains[0].sequence == SEQ
    assert record.uniprot_accessions == ["A0A0K8P6T7"]


def test_experimental_and_predicted_namespaces_distinct(rcsb_entry, alphafold_prediction) -> None:
    from enzyme_x.protein_intelligence.structures.alphafold import parse_alphafold_entry

    exp = parse_rcsb_entry(rcsb_entry)
    pred = parse_alphafold_entry(alphafold_prediction[0])
    assert exp.classification is not pred.classification
    assert exp.confidence_metadata == {}
    assert pred.experimental_metadata == {}


# -- structural analysis ---------------------------------------------------------------
@requires_bio
def test_parse_tiny_pdb(tiny_pdb) -> None:
    chains = parse_structure_chains(tiny_pdb)
    assert len(chains) == 1
    assert chains[0]["chain_id"] == "A"
    assert chains[0]["sequence"] == SEQ[:8]
    assert chains[0]["resolved_residue_count"] == 8
    assert chains[0]["residues"][3]["ca_b_factor"] == pytest.approx(45.0)


@requires_bio
def test_analyze_experimental_bfactors(tiny_pdb) -> None:
    result = analyze_structure_file(tiny_pdb, target_sequence=SEQ, classification="experimental")
    assert result["confidence_kind"] == "bfactor"
    assert result["best_chain_coverage"] == pytest.approx(8 / 50)
    assert result["best_chain_identical_coverage"] == pytest.approx(8 / 50)
    chain = result["chains"][0]
    assert chain["missing_ranges_1based"] == [[9, 50]]
    assert chain["confidence"]["kind"] == "bfactor"
    assert "note" in chain["confidence"]


@requires_bio
def test_analyze_predicted_plddt_low_confidence(tiny_pdb) -> None:
    result = analyze_structure_file(tiny_pdb, target_sequence=SEQ, classification="predicted")
    assert result["confidence_kind"] == "plddt"
    confidence = result["confidence"]
    assert confidence["fraction_lt50"] == pytest.approx(2 / 8)
    assert confidence["fraction_gt90"] == pytest.approx(4 / 8)  # 95, 92, 90, 93
    assert confidence["low_confidence_regions_1based"] == [[4, 5]]
    assert "not an experimental B-factor" in confidence["note"]


@requires_bio
def test_analyze_unsupported_format_raises(tmp_path) -> None:
    bad = tmp_path / "x.xyz"
    bad.write_text("nonsense")
    with pytest.raises(StructureError):
        parse_structure_chains(bad)


def test_summarize_confidence_empty() -> None:
    summary = summarize_confidence([], "plddt")
    assert summary["count"] == 0


def test_summarize_pae(tmp_path) -> None:
    pae = tmp_path / "pae.json"
    pae.write_text(json.dumps({"predicted_aligned_error": [[0.0, 10.0], [10.0, 0.0]]}))
    summary = summarize_pae(pae)
    assert summary["available"] is True
    assert summary["shape"] == [2, 2]
    assert summary["mean_pae"] == pytest.approx(5.0)
    assert summary["max_pae"] == pytest.approx(10.0)


# -- store --------------------------------------------------------------------------------
def test_structure_store_save_and_checksum(tmp_path) -> None:
    store = StructureStore(tmp_path / "structures")
    stored = store.save_bytes(
        source="rcsb_pdb",
        external_id="5XJH",
        model_version=None,
        kind="coordinate",
        data=b"data _entry.id 5XJH",
        format="mmcif",
    )
    assert stored["filename"] == "coordinate.cif"
    assert len(stored["checksum_sha256"]) == 64
    path = store.root / stored["relative_path"]
    assert path.exists()
    assert path.read_bytes() == b"data _entry.id 5XJH"
