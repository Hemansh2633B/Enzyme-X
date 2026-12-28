"""Shared offline fixtures for the workflow integration tests.

The literature searcher is :class:`FakeSearcher`, the specialist tools are a canned
:class:`DictToolGateway`, and the workforce workers are the deterministic ones: nothing
here reaches a network, a GPU or a cluster.
"""

from __future__ import annotations

from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.database.models import Protein, Substrate
from enzyme_x.research.retrieval import FakeSearcher
from enzyme_x.workflow.service import ResearchWorkflowService
from enzyme_x.workforce.execution import DictToolGateway
from enzyme_x.workforce.service import WorkforceConfig, WorkforceService

AA = "ACDEFGHIKLMNPQRSTVWY"
CHECKSUM = "b" * 64


def seed_project(db):
    protein = Protein(
        name="Synthetic PETase",
        uniprot_accession="P44444",
        sequence=AA * 12,
        sequence_length=len(AA) * 12,
        source="synthetic_test",
        source_id="synth-P44444",
    )
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    db.add_all([protein, substrate])
    db.commit()
    return protein


def _publication(accession: str) -> PublicationRecord:
    return PublicationRecord(
        source="fake",
        source_id="fake-workflow-1",
        doi="10.9999/fake.workflow",
        title="PETase TPA release from PET film at elevated temperature",
        abstract=(
            "We report TPA release during incubation of PET film with the enzyme at 70 degrees C "
            "and pH 8. Product formation was quantified over time."
        ),
        citation_metadata={
            "structured_evidence": [
                {
                    "protein_uniprot_accession": accession,
                    "substrate": "PET",
                    "material_category": "polymer",
                    "endpoint": "TPA_concentration",
                    "value": 0.5,
                    "unit": "mM",
                    "conditions": {"temperature_c": 70.0, "ph": 8.0},
                    "extracted_text": (
                        "TPA concentration reached 0.5 mM after incubation of PET film at 70 C."
                    ),
                }
            ]
        },
    )


def empty_gateway() -> DictToolGateway:
    """A gateway whose literature tools genuinely return nothing (no evidence exists)."""

    responses = tool_responses()
    responses["literature.search"] = _canned({"results": [], "_evidence_ids": []})
    responses["literature.get_claim_evidence_spans"] = _canned({"spans": [], "_evidence_ids": []})
    return DictToolGateway(responses)


def searcher_with_evidence(accession: str = "P44444") -> FakeSearcher:
    return FakeSearcher({"pet": [_publication(accession)]})


def empty_searcher() -> FakeSearcher:
    return FakeSearcher({})


def _canned(payload: dict[str, object]):
    """A gateway handler that returns a fresh copy (the gateway consumes ``_evidence_ids``)."""

    def handler(arguments: dict[str, object]) -> dict[str, object]:
        _ = arguments
        return dict(payload)

    return handler


def tool_responses(*, training_approved_metrics: bool = True) -> dict[str, object]:
    """Canned tool output in the shape the real MCP tools return (with evidence ids)."""

    responses: dict[str, object] = {
        "literature.search": _canned(
            {
                "results": [
                    {
                        "doi": "10.9999/fake.workflow",
                        "title": "PETase TPA release from PET film",
                        "snippet": "TPA concentration reached 0.5 mM at 70 C and pH 8.",
                    }
                ],
                "_evidence_ids": ["pub-fake-workflow-1"],
            }
        ),
        "literature.get_claim_evidence_spans": _canned(
            {
                "spans": [
                    {
                        "fact_key": "P44444:tpa_release:pet",
                        "statement": "TPA concentration reached 0.5 mM for PET film at 70 C.",
                        "value": 0.5,
                        "unit": "mM",
                        "conditions": {"temperature_c": 70.0, "ph": 8.0},
                        "evidence_ids": ["pub-fake-workflow-1"],
                        "verified": True,
                    }
                ],
                "_evidence_ids": ["pub-fake-workflow-1"],
            }
        ),
        "protein_ops.dossier": _canned(
            {
                "protein_id": "protein-1",
                "accession": "P44444",
                "sequence_length": 240,
                "descriptors": {"hydrophobic_fraction": 0.31},
                "clusters": [{"cluster_id": "c1", "members": 4}],
                "notes": ["homology, not function"],
                "_evidence_ids": ["protein-1"],
            }
        ),
        "protein_ops.structures": _canned(
            {"count": 2, "_evidence_ids": ["structure-1", "structure-2"]}
        ),
        "protein.experiments": _canned(
            {"experiments": [{"id": "exp-1"}], "_evidence_ids": ["exp-1"]}
        ),
        "ml.dataset_eligibility": _canned(
            {
                "target_key": "tpa_release",
                "row_count": 42,
                "endpoint_mapping": {"mapped": 42, "unmapped": 0},
                "coverage": {"proteins": 3},
                "exclusions": [],
                "verdict": "eligible",
                "_evidence_ids": ["ds-1"],
            }
        ),
        "ml.leakage_audit": _canned({"findings": [], "_evidence_ids": ["ds-1:leakage"]}),
        "ml.training_catalogue": _canned(
            {
                "configs": [{"name": "ridge-baseline", "seed_policy": "three_seeds"}],
                "seeds": [7, 11, 13],
                "baseline_run_id": "run-baseline",
                "_evidence_ids": ["run-baseline"],
            }
        ),
        "ml.uncertainty": _canned({"half_width": 0.08, "_evidence_ids": ["run-1"]}),
        "hpc.estimate_resources": _canned(
            {
                "estimated_serial_seconds": 600,
                "walltime_minutes": 10,
                "ram_mb": 512,
                "storage_mb": 5,
                "_evidence_ids": ["estimate-1"],
            }
        ),
        "hpc.plan_workflow": _canned(
            {
                "jobs": [{"workload": "embeddings", "parameters": {"model": "esm2_t12"}}],
                "_evidence_ids": ["plan-1"],
            }
        ),
        "hpc.submit_job": _canned(
            {"job_id": "job-9", "status": "submitted", "_evidence_ids": ["job-9"]}
        ),
        "hpc.list_job_artifacts": _canned(
            {
                "artifacts": [
                    {
                        "kind": "output",
                        "name": "embeddings.npy",
                        "path": "/tmp/fake/embeddings.npy",
                        "sha256": CHECKSUM,
                        "bytes": 1234,
                    }
                ],
                "_evidence_ids": ["job-9:artifacts"],
            }
        ),
        "hpc.verify_artifact_checksum": _canned({"match": True, "_evidence_ids": ["job-9"]}),
        "evidence.run_bundle": _canned(
            {
                "bundle_id": "bundle-1",
                "checksums": {"run-1": CHECKSUM},
                "_evidence_ids": ["bundle-1"],
            }
        ),
    }
    if training_approved_metrics:
        responses["ml.training_execute"] = _canned(
            {"metrics": {"rmse": 0.31}, "run_ids": ["run-1"], "_evidence_ids": ["run-1"]}
        )
    return responses


def workforce(settings, gw) -> WorkforceService:
    return WorkforceService(
        WorkforceConfig.from_settings(settings),
        gateway=gw,
    )


def gateway(**kwargs) -> DictToolGateway:
    return DictToolGateway(tool_responses(**kwargs))


def service(settings, db, *, searcher=None, gw=None) -> ResearchWorkflowService:
    gateway_obj = gw or gateway()
    return ResearchWorkflowService(
        db,
        settings=settings,
        searcher=searcher or searcher_with_evidence(),
        workforce=workforce(settings, gateway_obj),
        gateway=gateway_obj,
    )


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------
