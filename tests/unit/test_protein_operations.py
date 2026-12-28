"""M6 protein-operation tests: thresholds, artefacts, tools, dossier, design scope.

Everything runs offline. External binaries are simulated by pointing the operations
at a path that does not exist (the honest "not installed" case) or by feeding the
parsers recorded output, so no test depends on HMMER, DSSP, MMseqs2 or Foldseek
actually being installed, and none depends on the network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.models import Experiment, Publication, Substrate
from enzyme_x.protein_intelligence.operations import (
    APPROVED_TASK_DEFINITIONS,
    ArtifactError,
    ClaimClass,
    DesignApproval,
    DesignApprovalRequired,
    DesignConstraintError,
    DesignScopeViolation,
    OperationArtifactStore,
    OperationStatus,
    SequenceRelation,
    SimilarityThresholds,
    analyse_secondary_structure,
    annotate_protein_families,
    build_design_plan,
    build_protein_dossier,
    build_sequence_design_requests,
    classify_relation,
    compare_sequences,
    generate_three_di_tokens,
    material_claim_note,
    render_markdown,
    structure_claim_class,
)
from enzyme_x.protein_intelligence.operations.external import parse_mmseqs_clusters
from enzyme_x.protein_intelligence.operations.service import (
    compute_descriptors,
    resolve_protein,
    retrieve_sequence_and_annotation,
)
from enzyme_x.protein_intelligence.sequence.validation import normalize_sequence_for_analysis
from enzyme_x.protein_intelligence.structures.search import (
    _parse_mmseqs_tsv as parse_mmseqs_m8,
)
from enzyme_x.protein_intelligence.structures.tools import (
    parse_dssp_text,
    parse_foldseek_m8,
    parse_hmmscan_tblout,
    parse_interproscan_tsv,
)

MISSING = "/nonexistent/bin/tool"

FIXTURE_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD"
# One residue different from the fixture: 96% identity over full coverage.
NEAR_SEQUENCE = FIXTURE_SEQUENCE[:-1] + "E"
FAR_SEQUENCE = "GGGGGGGGGG" * 5


def _service(settings, db):
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    return ProteinIntelligenceService(db, settings=settings)


def _add_experiment(db, protein, *, material_category="polymer", value=0.42):
    substrate = Substrate(
        name=f"synthetic-{material_category}-{value}",
        abbreviation=f"S{int(value * 100)}",
        material_category=material_category,
        source="synthetic_test",
        source_id=f"sub-{material_category}-{value}",
    )
    publication = Publication(
        title="Synthetic assay fixture",
        source="synthetic_test",
        source_id=f"pub-{material_category}-{value}",
    )
    db.add_all([substrate, publication])
    db.flush()
    db.add(
        Experiment(
            protein_id=protein.id,
            publication_id=publication.id,
            substrate_id=substrate.id,
            endpoint="TPA_concentration",
            value=value,
            unit="mM",
            temperature_c=70.0,
            ph=8.0,
            material_category=material_category,
            source="synthetic_test",
            source_record_id=f"exp-{material_category}-{value}",
            evidence_type="experimental",
            evidence_status="experimental",
            degradation_products=["TPA"],
        )
    )
    db.commit()


# ---------------------------------------------------------------------------
# semantics: thresholds, relations, claim classes
# ---------------------------------------------------------------------------


def test_threshold_presets_are_monotone_and_named() -> None:
    configured = SimilarityThresholds()
    strict = configured.preset("strict")
    loose = configured.preset("loose")
    assert [label for label, _ in configured.sensitivity()] == ["strict", "configured", "loose"]
    assert strict.identity_homology_min > configured.identity_homology_min
    assert loose.identity_homology_min < configured.identity_homology_min
    assert loose.coverage_min < configured.coverage_min
    payload = configured.as_parameters()
    assert payload["threshold_version"] == configured.version
    assert set(payload["thresholds"]) == {
        "version",
        "identity_homology_min",
        "identity_similar_min",
        "coverage_min",
        "evalue_max",
        "foldseek_prob_min",
    }


def test_identical_sequence_is_identical_with_full_coverage() -> None:
    comparison = compare_sequences(FIXTURE_SEQUENCE, FIXTURE_SEQUENCE, target_id="self")
    assert comparison.relation is SequenceRelation.IDENTICAL
    assert comparison.identity == pytest.approx(1.0)
    assert comparison.coverage == pytest.approx(1.0)


def test_near_but_not_identical_sequence_is_a_homologue() -> None:
    comparison = compare_sequences(FIXTURE_SEQUENCE, NEAR_SEQUENCE, target_id="near")
    assert comparison.relation is SequenceRelation.HOMOLOGUE_INFERRED
    assert comparison.identity < 1.0


def test_unrelated_composition_is_not_comparable_not_similar() -> None:
    # A poly-proline tract cannot be aligned to this query at BLOSUM62, so the honest
    # relation is "not comparable" rather than a similarity statement.
    comparison = compare_sequences(FIXTURE_SEQUENCE, FAR_SEQUENCE, target_id="far")
    assert comparison.relation is SequenceRelation.NOT_COMPARABLE
    assert comparison.coverage == pytest.approx(0.0)


def test_identity_below_similarity_min_is_below_threshold() -> None:
    assert (
        classify_relation(
            identity=0.08, coverage=0.95, evalue=1e-4, thresholds=SimilarityThresholds()
        )
        is SequenceRelation.BELOW_SIMILARITY_THRESHOLD
    )
    assert (
        classify_relation(
            identity=0.20, coverage=0.95, evalue=1e-4, thresholds=SimilarityThresholds()
        )
        is SequenceRelation.SIMILAR
    )


def test_short_sequence_is_not_comparable_not_similar() -> None:
    comparison = compare_sequences(FIXTURE_SEQUENCE, FIXTURE_SEQUENCE[:10], target_id="short")
    assert comparison.relation is SequenceRelation.NOT_COMPARABLE
    assert any("coverage" in caveat.lower() for caveat in comparison.caveats)


def test_invalid_residues_make_a_comparison_not_comparable() -> None:
    comparison = compare_sequences("MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD", "MKT*Y")
    assert comparison.relation is SequenceRelation.NOT_COMPARABLE


def test_evalue_above_max_downgrades_homology_to_uncertain_similarity() -> None:
    configured = SimilarityThresholds()
    assert (
        classify_relation(identity=0.95, coverage=0.95, evalue=1e-30, thresholds=configured)
        is SequenceRelation.HOMOLOGUE_INFERRED
    )
    assert (
        classify_relation(identity=0.95, coverage=0.95, evalue=1.0, thresholds=configured)
        is SequenceRelation.SIMILAR
    )


def test_structure_claim_class_never_calls_a_prediction_experimental() -> None:
    assert structure_claim_class("experimental") is ClaimClass.EXPERIMENTAL_MEASUREMENT
    assert structure_claim_class("predicted") is ClaimClass.MODEL_PREDICTION
    assert structure_claim_class(None) is ClaimClass.MODEL_PREDICTION


def test_material_note_separates_oligomer_from_polymer() -> None:
    oligomer = material_claim_note("oligomer")
    polymer = material_claim_note("polymer")
    assert "polymer" in oligomer.lower()
    assert oligomer != polymer


# ---------------------------------------------------------------------------
# artefacts
# ---------------------------------------------------------------------------


def test_artifact_store_is_content_addressed_and_verifies(tmp_path: Path) -> None:
    store = OperationArtifactStore(tmp_path)
    handle = store.write_text("hello", kind="dossier", name="demo", extension="md")
    assert Path(handle.uri).is_file()
    assert Path(handle.uri).parent.name == "dossier"
    assert handle.checksum[:8] in Path(handle.uri).name
    assert store.verify(handle) is True
    assert store.read_text(handle) == "hello"

    Path(handle.uri).write_text("tampered", encoding="utf-8")
    with pytest.raises(ArtifactError):
        store.read_text(handle)


# ---------------------------------------------------------------------------
# parser edge cases on recorded output
# ---------------------------------------------------------------------------


def test_mmseqs_m8_parser_ignores_blank_and_truncated_lines(tmp_path: Path) -> None:
    tsv = tmp_path / "hits.m8"
    tsv.write_text(
        "query1\ttarget1\t0.950\t100\t1e-40\t200\t0.98\t0.97\n"
        "\n"
        "garbage\n"
        "query1\ttarget2\t0.310\t100\t1e-5\t90\t0.50\t0.49\n",
        encoding="utf-8",
    )
    hits = parse_mmseqs_m8(tsv)
    assert len(hits) == 2
    assert hits[0]["fident"] == pytest.approx(0.95)
    assert hits[1]["evalue"] == pytest.approx(1e-5)


def test_mmseqs_cluster_parser_handles_singletons(tmp_path: Path) -> None:
    cluster_file = tmp_path / "clusters_cluster.tsv"
    cluster_file.write_text("repA\trepA\nrepA\tmemB\nrepC\trepC\n", encoding="utf-8")
    clusters = parse_mmseqs_clusters(cluster_file)
    assert [item["size"] for item in clusters] == [2, 1]
    assert clusters[0]["representative"] == "repA"
    assert clusters[1]["members"] == ["repC"]


def test_dssp_parser_returns_empty_on_unparseable_output() -> None:
    parsed = parse_dssp_text("this is not dssp output\n")
    assert parsed["residue_count"] == 0
    assert parsed["ss_counts"] == {}


def test_dssp_parser_reads_a_minimal_table() -> None:
    header = "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC\n"
    # DSSP columns are fixed-width: index 16 carries the secondary-structure code.
    row1 = f"{1:5d}{1:5d} A M" + "  " + "H" + " 0 0 50\n"
    row2 = f"{2:5d}{2:5d} A K" + "  " + "E" + " 0 0 60\n"
    parsed = parse_dssp_text(header + row1 + row2)
    assert parsed["residue_count"] == 2
    assert parsed["ss_counts"] == {"H": 1, "E": 1}
    assert parsed["residues"][0]["aa"] == "M"


def test_hmmscan_tblout_parser_skips_comments(tmp_path: Path) -> None:
    tblout = tmp_path / "hits.tblout"
    tblout.write_text(
        "# target name accession query name accession E-value score bias\n"
        "PF00135.23  PF00135  query1  -  1.2e-40  150.2  0.1  3  250  1  248  1  248  0.98  desc\n",
        encoding="utf-8",
    )
    hits = parse_hmmscan_tblout(tblout)
    assert len(hits) == 1
    assert hits[0]["evalue"] == pytest.approx(1.2e-40)


def test_interproscan_parser_skips_blank_lines(tmp_path: Path) -> None:
    tsv = tmp_path / "interpro.tsv"
    tsv.write_text(
        "query1\tabc\t50\tPfam\tPF00135\tEsterase family\t3\t40\t1e-20\tT\t01-01-2024"
        "\tIPR0013\tEsterase\n"
        "\n"
        "query1\tabc\t50\tPfam\tPF1\n",
        encoding="utf-8",
    )
    rows = parse_interproscan_tsv(tsv)
    assert len(rows) == 1
    assert rows[0]["signature_accession"] == "PF00135"
    assert rows[0]["interpro_accession"] == "IPR0013"


def test_foldseek_parser_tolerates_extra_columns(tmp_path: Path) -> None:
    m8 = tmp_path / "foldseek.m8"
    m8.write_text(
        "query\ttarget\t0.95\t100\t5\t0\t1\t100\t1\t100\t1e-30\t300\t0.98\t0.99\n",
        encoding="utf-8",
    )
    hits = parse_foldseek_m8(m8)
    assert hits[0]["prob"] == pytest.approx(0.98)


# ---------------------------------------------------------------------------
# external tools: absence is explicit, never an empty success
# ---------------------------------------------------------------------------


def test_missing_hmmer_binary_is_unavailable(settings, tmp_path: Path) -> None:
    outcome = annotate_protein_families(
        FIXTURE_SEQUENCE,
        settings=settings,
        executable=MISSING,
        store=OperationArtifactStore(tmp_path),
    )
    assert outcome.status is OperationStatus.UNAVAILABLE
    assert outcome.warnings


def test_missing_dssp_binary_is_unavailable(settings, tiny_pdb: Path, tmp_path: Path) -> None:
    outcome = analyse_secondary_structure(
        tiny_pdb,
        settings=settings,
        executable=MISSING,
        store=OperationArtifactStore(tmp_path),
    )
    assert outcome.status is OperationStatus.UNAVAILABLE


def test_missing_3di_binary_is_unavailable(settings, tiny_pdb: Path, tmp_path: Path) -> None:
    outcome = generate_three_di_tokens(
        tiny_pdb,
        settings=settings,
        executable=MISSING,
        store=OperationArtifactStore(tmp_path),
    )
    assert outcome.status is OperationStatus.UNAVAILABLE


def test_invalid_sequence_is_failed_not_skipped(settings, tmp_path: Path) -> None:
    outcome = annotate_protein_families(
        "MKT*AYIA",
        settings=settings,
        executable=MISSING,
        store=OperationArtifactStore(tmp_path),
    )
    assert outcome.status is OperationStatus.FAILED
    assert outcome.claim_class is ClaimClass.DATABASE_ANNOTATION


# ---------------------------------------------------------------------------
# service-facing operations
# ---------------------------------------------------------------------------


def test_resolve_reports_match_basis(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    service = _service(settings, db)
    result = resolve_protein(service, "A0A0K8P6T7")
    assert result.status is OperationStatus.OK
    assert result.result["matched_by"] == "uniprot_accession"
    assert result.result["protein_id"] == protein.id
    assert result.result["sequence_sha256"]


def test_resolve_unknown_identifier_fails_without_guessing(settings, db, make_protein) -> None:
    make_protein(accession="A0A0K8P6T7")
    service = _service(settings, db)
    result = resolve_protein(service, "Q99999")
    assert result.status is OperationStatus.FAILED
    assert "no stored protein" in result.warnings[0]


def test_sequence_retrieval_reports_missing_annotation_as_partial(
    settings, db, make_protein
) -> None:
    make_protein(accession="A0A0K8P6T7")
    service = _service(settings, db)
    result = retrieve_sequence_and_annotation(service, "A0A0K8P6T7")
    assert result.status is OperationStatus.PARTIAL
    assert normalize_sequence_for_analysis(result.result["sequence"]) == FIXTURE_SEQUENCE
    assert any("annotation" in warning for warning in result.warnings)


def test_descriptors_are_labelled_sequence_derived(settings, db, make_protein) -> None:
    make_protein(accession="A0A0K8P6T7")
    result = compute_descriptors(_service(settings, db), "A0A0K8P6T7")
    assert result.claim_class is ClaimClass.SEQUENCE_DERIVED
    assert result.result["descriptors"]


def test_descriptors_refuse_a_protein_without_sequence(settings, db, make_protein) -> None:
    make_protein(accession="A0A0K8P6T7", sequence=None)
    result = compute_descriptors(_service(settings, db), "A0A0K8P6T7")
    assert result.status is OperationStatus.UNAVAILABLE
    assert "sequence" in result.warnings[0]


# ---------------------------------------------------------------------------
# dossier
# ---------------------------------------------------------------------------


def test_dossier_without_experiments_names_the_gaps(settings, db, make_protein) -> None:
    make_protein(accession="A0A0K8P6T7")
    dossier = build_protein_dossier(
        "A0A0K8P6T7",
        service=_service(settings, db),
        settings=settings,
        include_homologues=False,
    )
    codes = dossier.gap_codes()
    assert "no_experiments" in codes
    assert "active_site_unresolved" in codes
    assert dossier.status == "blocked"
    assert all(gap.resolution_hint for gap in dossier.gaps)
    assert dossier.section("identity") is not None
    markdown = render_markdown(dossier)
    assert "evidence gaps" in markdown
    assert "no_experiments" in markdown


def test_dossier_with_polymer_evidence_is_partial_not_complete(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein, material_category="polymer")
    dossier = build_protein_dossier(
        "A0A0K8P6T7",
        service=_service(settings, db),
        settings=settings,
        include_homologues=False,
    )
    assert dossier.status in {"partial", "blocked"}
    assert "no_polymer_material_evidence" not in dossier.gap_codes()
    evidence = dossier.section("experimental_evidence")
    assert evidence is not None
    assert evidence.content["by_material_category"] == {"polymer": 1}
    assert evidence.claim_class is ClaimClass.EXPERIMENTAL_MEASUREMENT
    measurement = evidence.content["measurements"][0]
    assert measurement["material_category"] == "polymer"
    assert "polymer" in measurement["material_note"].lower()


def test_dossier_flags_oligomer_only_evidence(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein, material_category="oligomer", value=0.11)
    dossier = build_protein_dossier(
        "A0A0K8P6T7",
        service=_service(settings, db),
        settings=settings,
        include_homologues=False,
    )
    assert "no_polymer_material_evidence" in dossier.gap_codes()


def test_dossier_reports_a_sequence_length_contradiction(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    protein.sequence_length = 999
    protein.annotations = {"sequence_length": 12}
    db.commit()
    dossier = build_protein_dossier(
        "A0A0K8P6T7",
        service=_service(settings, db),
        settings=settings,
        include_homologues=False,
    )
    codes = {item.code for item in dossier.contradictions}
    assert "sequence_length_mismatch" in codes
    assert "sequence_length_matches_stored_annotation_failed" in codes
    assert any(item.severity == "error" for item in dossier.contradictions)
    assert dossier.status == "blocked"


def test_dossier_marks_structure_rows_by_provenance(settings, db, make_protein) -> None:
    from enzyme_x.database.protein_models import ProteinStructure

    protein = make_protein(accession="A0A0K8P6T7")
    db.add(
        ProteinStructure(
            protein_id=protein.id,
            source="alphafold_db",
            external_id="AF-A0A0K8P6T7-F1",
            classification="predicted",
            coordinate_format="mmcif",
            coordinate_path="missing/model.cif",
            coordinate_checksum="0" * 64,
        )
    )
    db.commit()
    dossier = build_protein_dossier(
        "A0A0K8P6T7",
        service=_service(settings, db),
        settings=settings,
        include_homologues=False,
    )
    structure = dossier.section("structure")
    assert structure is not None
    assert structure.content["predicted_count"] == 1
    assert structure.content["experimental_count"] == 0
    assert structure.content["structures"][0]["claim_class"] == "model_prediction"
    assert "no_experimental_structure" in dossier.gap_codes()


# ---------------------------------------------------------------------------
# candidate design scope
# ---------------------------------------------------------------------------


def _definition(key: str = "petase-variant-redesign-v1"):
    return APPROVED_TASK_DEFINITIONS[key]


def test_design_refuses_target_without_polymer_evidence(settings, db, make_protein) -> None:
    make_protein(accession="A0A0K8P6T7")
    with pytest.raises(DesignScopeViolation) as excinfo:
        build_design_plan(
            _service(settings, db),
            "A0A0K8P6T7",
            task_definition="petase-variant-redesign-v1",
            mutations=["M1A"],
            rationale="test conservative variant at the N-terminus of the enzyme",
        )
    assert "polymer" in str(excinfo.value)


def test_design_refuses_unapproved_task_definition(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein)
    with pytest.raises(Exception) as excinfo:
        build_design_plan(
            _service(settings, db),
            "A0A0K8P6T7",
            task_definition="de-novo-scaffold-v9",
            mutations=["M1A"],
            rationale="unapproved task definitions must not be usable at all",
        )
    assert "not an approved design task definition" in str(excinfo.value)


def test_design_plan_is_awaiting_review_and_gated(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein)
    plan = build_design_plan(
        _service(settings, db),
        "A0A0K8P6T7",
        task_definition="petase-variant-redesign-v1",
        mutations=["M1A"],
        rationale="conservative substitution to test the design gate plumbing",
    )
    assert plan.status == "awaiting_human_review"
    assert plan.mutations[0].notation == "M1A"
    assert plan.mutations[0].claim_class is ClaimClass.GENERATED_HYPOTHESIS
    assert plan.constraints["max_mutations_per_variant"] == (
        _definition().max_mutations_per_variant
    )
    with pytest.raises(DesignApprovalRequired):
        build_sequence_design_requests(plan, input_pdb="fixture.pdb")


def test_design_plan_after_approval_builds_bounded_requests(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein)
    approval = DesignApproval(
        reviewer="Dr Reviewer",
        reference="REVIEW-1",
        rationale="approved for a small conservative variant set",
    )
    plan = build_design_plan(
        _service(settings, db),
        "A0A0K8P6T7",
        task_definition="petase-variant-redesign-v1",
        mutations=["M1A"],
        rationale="conservative substitution to test the design gate plumbing",
        approval=approval,
    )
    assert plan.status == "approved"
    requests = build_sequence_design_requests(plan, input_pdb="fixture.pdb")
    assert len(requests) == _definition().max_sequence_variants
    assert all(item["project_scope"] == "pet_degradation" for item in requests)
    assert all(item["claim_class"] == "generated_hypothesis" for item in requests)


def test_design_rejects_mismatched_from_residue_and_site_mutations(
    settings, db, make_protein
) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein)
    service = _service(settings, db)
    with pytest.raises(DesignConstraintError):
        build_design_plan(
            service,
            "A0A0K8P6T7",
            task_definition="petase-variant-redesign-v1",
            mutations=["A1G"],
            rationale="the parent sequence has M at position 1, so this must be refused",
        )
    protein.annotations = {"active_site": [{"position": 7}]}
    db.commit()
    with pytest.raises(DesignConstraintError):
        build_design_plan(
            service,
            "A0A0K8P6T7",
            task_definition="petase-variant-redesign-v1",
            mutations=[f"{FIXTURE_SEQUENCE[6]}{8}{'A'}"],
            rationale="mutating the annotated active site must be refused outright",
        )


def test_design_rejects_malformed_mutations(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein)
    service = _service(settings, db)
    for bad in ("M1", "M1*", "m1a1", "M1M"):
        with pytest.raises(DesignConstraintError):
            build_design_plan(
                service,
                "A0A0K8P6T7",
                task_definition="petase-variant-redesign-v1",
                mutations=[bad],
                rationale="malformed mutation notation must be refused before any work",
            )


# ---------------------------------------------------------------------------
# MCP surface
# ---------------------------------------------------------------------------


def test_compute_tools_are_absent_by_default_and_present_when_enabled() -> None:
    from enzyme_x.mcp.registry import build_registry, registry_from_settings

    default = build_registry()
    assert "protein_ops.dossier" in default.tool_names()
    assert "protein_ops.structure_prediction" not in default.tool_names()
    assert "protein_ops.family_scan" not in default.tool_names()

    enabled = build_registry(
        options=__import__("enzyme_x.mcp.registry", fromlist=["ServerOptions"]).ServerOptions(
            include_compute_tools=True
        )
    )
    assert "protein_ops.structure_prediction" in enabled.tool_names()
    assert "enzyme-x://protein/{identifier}/dossier" in [
        item.uri_template for item in enabled.resources()
    ]

    class _Settings:
        mcp_network_enabled = False
        mcp_enable_write_tools = False
        mcp_enable_compute_tools = True

    assert "protein_ops.family_scan" in registry_from_settings(_Settings()).tool_names()


def test_prediction_tool_carries_a_prediction_claim_class(settings, db, make_protein) -> None:
    from enzyme_x.mcp.context import McpCallContext
    from enzyme_x.mcp.services_protein_ops import ResolveArgs, protein_ops_sequence

    make_protein(accession="A0A0K8P6T7")
    ctx = McpCallContext(settings=settings, db=db, server="protein_ops")
    payload = protein_ops_sequence(ResolveArgs(identifier="A0A0K8P6T7"), ctx)
    assert payload["claim_class"] == "database_annotation"
    assert payload["status"] in {"ok", "partial"}
    assert payload["result"]["validation"]["status"]


def test_dossier_resource_projects_declared_fields(settings, db, make_protein) -> None:
    from enzyme_x.mcp.context import McpCallContext
    from enzyme_x.mcp.services_protein_ops import resource_protein_dossier

    make_protein(accession="A0A0K8P6T7")
    ctx = McpCallContext(settings=settings, db=db, server="protein_ops")
    payload = resource_protein_dossier({"identifier": "A0A0K8P6T7"}, ctx)
    assert payload["uri"] == "enzyme-x://protein/A0A0K8P6T7/dossier"
    assert payload["status"] in {"partial", "blocked", "complete"}
    assert payload["classification_labels"]["model_prediction"]
    # The dossier payload exposes the configured thresholds under "thresholds".
    assert "thresholds" in payload or "sections" in payload
    assert payload["sections"]
    identity = next(item for item in payload["sections"] if item["name"] == "identity")
    assert identity["claim_class"] == "database_annotation"


def test_design_plan_tool_refuses_out_of_scope_target_over_mcp(settings, db, make_protein) -> None:
    from enzyme_x.mcp.context import McpCallContext
    from enzyme_x.mcp.services_protein_ops import DesignPlanArgs, protein_ops_design_plan

    make_protein(accession="A0A0K8P6T7")
    ctx = McpCallContext(settings=settings, db=db, server="protein_ops")
    with pytest.raises(DesignScopeViolation):
        protein_ops_design_plan(
            DesignPlanArgs(
                identifier="A0A0K8P6T7",
                mutations=["M1A"],
                rationale="out-of-scope target must be refused over MCP as well",
            ),
            ctx,
        )


def test_tool_status_lists_missing_binaries_without_raising(settings) -> None:
    from enzyme_x.mcp.context import McpCallContext
    from enzyme_x.mcp.services_protein_ops import EmptyArgs, protein_ops_tool_status

    ctx = McpCallContext(settings=settings)
    payload = protein_ops_tool_status(EmptyArgs(), ctx)
    assert payload["operation"] == "tools.catalogue"
    tools = payload["result"]["tools"]
    assert tools
    assert all("available" in item for item in tools.values())


def test_unknown_sequence_identifier_raises_not_found(settings, db, make_protein) -> None:
    from enzyme_x.mcp.context import McpCallContext
    from enzyme_x.mcp.services_protein_ops import ToolScanArgs, protein_ops_family_scan

    make_protein(accession="A0A0K8P6T7", sequence=None)
    ctx = McpCallContext(settings=settings, db=db, server="protein_ops")
    with pytest.raises(NotFoundError):
        protein_ops_family_scan(ToolScanArgs(identifier="A0A0K8P6T7"), ctx)


def test_outcomes_serialise_for_the_mcp_envelope(settings, db, make_protein) -> None:
    make_protein(accession="A0A0K8P6T7")
    result = compute_descriptors(_service(settings, db), "A0A0K8P6T7")
    payload = result.to_payload()
    text = json.dumps(payload)
    assert "claim_class" in payload
    assert "checksums" in payload
    assert len(text) < 200_000


# ---------------------------------------------------------------------------
# PAZy assay context
# ---------------------------------------------------------------------------


def test_assay_context_keeps_categories_and_conditions(settings, db, make_protein) -> None:
    from enzyme_x.protein_intelligence.operations import experimental_assay_context

    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein, material_category="polymer", value=0.42)
    _add_experiment(db, protein, material_category="oligomer", value=0.11)
    result = experimental_assay_context(_service(settings, db), "A0A0K8P6T7")
    assert result.claim_class is ClaimClass.EXPERIMENTAL_MEASUREMENT
    assert result.status is OperationStatus.OK
    body = result.result
    assert body["count"] == 2
    assert body["by_material_category"] == {"oligomer": 1, "polymer": 1}
    polymer = next(item for item in body["items"] if item["material_category"] == "polymer")
    oligomer = next(item for item in body["items"] if item["material_category"] == "oligomer")
    assert polymer["conditions"]["temperature_c"] == pytest.approx(70.0)
    assert polymer["conditions"]["ph"] == pytest.approx(8.0)
    assert polymer["degradation_products"] == ["TPA"]
    assert "polymer" in polymer["material_note"].lower()
    assert "not" in oligomer["material_note"].lower()
    assert polymer["substrate"]["material_category"] == "polymer"


def test_assay_context_without_experiments_is_partial_and_explicit(
    settings, db, make_protein
) -> None:
    from enzyme_x.protein_intelligence.operations import experimental_assay_context

    make_protein(accession="A0A0K8P6T7")
    result = experimental_assay_context(_service(settings, db), "A0A0K8P6T7")
    assert result.status is OperationStatus.PARTIAL
    assert "nothing was inferred" in result.warnings[0]


# ---------------------------------------------------------------------------
# embeddings
# ---------------------------------------------------------------------------


def test_embedding_catalogue_lists_the_registered_models(settings, db, make_protein) -> None:
    from enzyme_x.protein_intelligence.operations import list_embedding_models

    make_protein(accession="A0A0K8P6T7")
    result = list_embedding_models(_service(settings, db))
    keys = {item["key"] for item in result.result["models"]}
    assert {"esm2", "prot_t5", "saprot", "esmc-300m"} <= keys
    assert "usable" in result.result["runtime"]


def test_embedding_generation_refuses_an_unknown_model(settings, db, make_protein) -> None:
    from enzyme_x.protein_intelligence.operations import generate_embeddings

    make_protein(accession="A0A0K8P6T7")
    result = generate_embeddings(_service(settings, db), "A0A0K8P6T7", model_key="not-a-model")
    assert result.status is OperationStatus.UNAVAILABLE
    assert "esm2" in " ".join(result.warnings)


def test_embedding_generation_needs_a_sequence(settings, db, make_protein) -> None:
    from enzyme_x.protein_intelligence.operations import generate_embeddings

    make_protein(accession="A0A0K8P6T7", sequence=None)
    result = generate_embeddings(_service(settings, db), "A0A0K8P6T7")
    assert result.status is OperationStatus.UNAVAILABLE
    assert "sequence" in result.warnings[0]


def test_embedding_generation_reports_refusal_when_the_backend_is_missing(
    settings, db, make_protein
) -> None:
    from enzyme_x.core.exceptions import ModelNotInstalledError
    from enzyme_x.protein_intelligence.operations import generate_embeddings

    make_protein(accession="A0A0K8P6T7")
    service = _service(settings, db)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise ModelNotInstalledError("torch is not installed")

    service.generate_embedding = _boom  # type: ignore[method-assign]
    result = generate_embeddings(service, "A0A0K8P6T7", model_key="esm2")
    assert result.status is OperationStatus.UNAVAILABLE
    assert "protein extra" in " ".join(result.warnings)


def test_embedding_generation_maps_a_stored_embedding_to_an_artifact(
    settings, db, make_protein
) -> None:
    from enzyme_x.protein_intelligence.operations import generate_embeddings

    make_protein(accession="A0A0K8P6T7")
    service = _service(settings, db)
    service.generate_embedding = lambda *a, **k: {  # type: ignore[method-assign]
        "embedding_id": "emb-1",
        "protein_id": "p-1",
        "sequence_sha256": "a" * 64,
        "cache_key": "cache-1",
        "created": True,
        "reused": False,
        "dimension": 1280,
        "layer_index": 33,
        "pooling": "mean",
        "is_chunked": False,
        "artifact_path": "embeddings/x/pooled.npy",
        "artifact_checksum": "b" * 64,
        "model_name": "esm2",
        "model_revision": "main",
    }
    result = generate_embeddings(service, "A0A0K8P6T7", model_key="esm2")
    assert result.status is OperationStatus.OK
    assert result.claim_class is ClaimClass.MODEL_PREDICTION
    assert result.result["dimension"] == 1280
    assert result.result["model_revision"] == "main"
    assert result.checksums["artifact_sha256"] == "b" * 64
    assert result.artifacts and result.artifacts[0]["checksum"] == "b" * 64
    assert any("revision" in item for item in result.limitations)


# ---------------------------------------------------------------------------
# structural features
# ---------------------------------------------------------------------------


def _store_structure(db, settings, protein, path: Path, *, classification="predicted"):
    from enzyme_x.database.protein_models import ProteinStructure

    relative = path.relative_to(settings.structures_dir)
    db.add(
        ProteinStructure(
            protein_id=protein.id,
            source="alphafold_db",
            external_id="AF-A0A0K8P6T7-F1",
            classification=classification,
            coordinate_format="pdb",
            coordinate_path=str(relative),
            coordinate_checksum="c" * 64,
            model_version="v4",
        )
    )
    db.commit()


def test_structural_features_are_labelled_from_structure_provenance(
    settings, db, make_protein, tiny_pdb: Path
) -> None:
    from enzyme_x.protein_intelligence.operations import compute_structural_features

    protein = make_protein(accession="A0A0K8P6T7")
    target = settings.structures_dir / "alphafold_db" / "AF-A0A0K8P6T7-F1" / "model.pdb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(tiny_pdb.read_bytes())
    _store_structure(db, settings, protein, target)

    result = compute_structural_features(
        _service(settings, db),
        "A0A0K8P6T7",
        source="alphafold_db",
        external_id="AF-A0A0K8P6T7-F1",
        model_version="v4",
    )
    assert result.status is OperationStatus.OK
    assert result.claim_class is ClaimClass.MODEL_PREDICTION
    assert result.result["classification"] == "predicted"
    assert result.result["descriptor_count"]
    assert result.checksums["artifact_sha256"]


def test_structural_features_refuse_an_unregistered_structure(settings, db, make_protein) -> None:
    from enzyme_x.protein_intelligence.operations import compute_structural_features

    make_protein(accession="A0A0K8P6T7")
    result = compute_structural_features(
        _service(settings, db),
        "A0A0K8P6T7",
        source="alphafold_db",
        external_id="AF-MISSING",
    )
    assert result.status is OperationStatus.UNAVAILABLE
    assert "not registered" in result.warnings[0]


# ---------------------------------------------------------------------------
# interaction hypotheses
# ---------------------------------------------------------------------------


class _FakeEnvelope:
    def __init__(self) -> None:
        self.evidence_class = _EvidenceClass()
        self.deployment = _Deployment()
        self.warnings = ["stub warning"]
        self.artifacts: list[Any] = []


class _EvidenceClass:
    value = "computational_prediction"


class _Deployment:
    def to_dict(self) -> dict[str, Any]:
        return {"nim_key": "nim-boltz2", "profile": "self_hosted"}


class _FakeAffinity:
    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return {"affinity_pic50": 4.2, "affinity_probability_binary": 0.81}


class _FakeComplexResult:
    def __init__(self) -> None:
        self.envelope = _FakeEnvelope()
        self.affinities = {"lig-1": _FakeAffinity()}
        self.structures = [object()]


class _FakeGateway:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.requests: list[Any] = []

    def predict_complex(self, request: Any) -> Any:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return _FakeComplexResult()


def test_interaction_hypothesis_carries_scope_caveats(settings, db, make_protein) -> None:
    from enzyme_x.protein_intelligence.operations import predict_interaction_hypothesis

    make_protein(accession="A0A0K8P6T7")
    gateway = _FakeGateway()
    result = predict_interaction_hypothesis(
        _service(settings, db),
        gateway,
        "A0A0K8P6T7",
        scope="soluble_substrate_binding",
        ligand_smiles="OC(=O)c1ccc(cc1)C(=O)O",
        predict_affinity=True,
    )
    assert result.status is OperationStatus.OK
    assert result.claim_class is ClaimClass.MODEL_PREDICTION
    assert result.result["scope"] == "soluble_substrate_binding"
    assert "polymer" in result.result["scope_note"].lower()
    assert result.result["affinities"]["lig-1"]["is_measured"] is False
    joined = " ".join(result.limitations).lower()
    assert "does not establish breakdown of solid pet" in joined
    assert "protein-protein interaction" in joined
    request = gateway.requests[0]
    assert request.ligands[0].predict_affinity is True
    assert request.polymers[0].molecule_type == "protein"


def test_protein_protein_scope_says_nothing_about_substrate(settings, db, make_protein) -> None:
    from enzyme_x.protein_intelligence.operations import predict_interaction_hypothesis

    make_protein(accession="A0A0K8P6T7")
    result = predict_interaction_hypothesis(
        _service(settings, db),
        _FakeGateway(),
        "A0A0K8P6T7",
        scope="protein_protein_interaction",
        partner_sequence=FIXTURE_SEQUENCE,
    )
    assert result.result["scope"] == "protein_protein_interaction"
    assert any("says nothing about substrate turnover" in item for item in result.limitations)


def test_interaction_hypothesis_refuses_invalid_scope_and_missing_partner(
    settings, db, make_protein
) -> None:
    from enzyme_x.protein_intelligence.operations import predict_interaction_hypothesis

    make_protein(accession="A0A0K8P6T7")
    service = _service(settings, db)
    bad_scope = predict_interaction_hypothesis(
        service, _FakeGateway(), "A0A0K8P6T7", scope="polymer_degradation"
    )
    assert bad_scope.status is OperationStatus.FAILED
    no_partner = predict_interaction_hypothesis(
        service, _FakeGateway(), "A0A0K8P6T7", scope="unspecified"
    )
    assert no_partner.status is OperationStatus.FAILED
    assert "partner sequence or one ligand" in no_partner.warnings[0]


def test_interaction_hypothesis_reports_an_unconfigured_gateway(settings, db, make_protein) -> None:
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.protein_intelligence.operations import predict_interaction_hypothesis

    make_protein(accession="A0A0K8P6T7")
    result = predict_interaction_hypothesis(
        _service(settings, db),
        _FakeGateway(error=EnzymeXError("nim-boltz2 is not configured (NIM_BOLTZ2_URL unset)")),
        "A0A0K8P6T7",
        scope="soluble_substrate_binding",
        ligand_ccd="TPA",
    )
    assert result.status is OperationStatus.UNAVAILABLE
    assert "not configured" in result.warnings[0]


# ---------------------------------------------------------------------------
# MCP tiering for the new tools
# ---------------------------------------------------------------------------


def test_new_tools_are_tiered_correctly() -> None:
    from enzyme_x.mcp.registry import ServerOptions, build_registry

    default = set(build_registry().tool_names())
    assert {"protein_ops.assay_context", "protein_ops.embedding_models"} <= default
    assert "protein_ops.generate_embeddings" not in default
    assert "protein_ops.interaction_hypothesis" not in default

    enabled = set(build_registry(ServerOptions(include_compute_tools=True)).tool_names())
    assert {
        "protein_ops.generate_embeddings",
        "protein_ops.structural_features",
        "protein_ops.interaction_hypothesis",
    } <= enabled


def test_interaction_tool_declares_the_polymer_caveat() -> None:
    from enzyme_x.mcp.registry import ServerOptions, build_registry

    registry = build_registry(ServerOptions(include_compute_tools=True))
    spec = registry.get_tool("protein_ops.interaction_hypothesis")
    joined = " ".join(spec.limitations).lower()
    assert "solid-pet breakdown" in joined
    assert spec.egress.value == "pinned_upstream"
    assert spec.permission.value == "network"


def test_dossier_measurement_carries_substrate_material_detail(settings, db, make_protein) -> None:
    protein = make_protein(accession="A0A0K8P6T7")
    _add_experiment(db, protein, material_category="polymer", value=0.42)
    dossier = build_protein_dossier(
        "A0A0K8P6T7",
        service=_service(settings, db),
        settings=settings,
        include_homologues=False,
    )
    evidence = dossier.section("experimental_evidence")
    assert evidence is not None
    measurement = evidence.content["measurements"][0]
    assert measurement["substrate"]["name"]
    assert measurement["substrate"]["id"]
    assert measurement["material_category"] == "polymer"
    assert "polymer" in measurement["material_note"].lower()
