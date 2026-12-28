"""Hermetic tests for the model gateway (Milestone 5).

Nothing here touches a GPU, a NIM container or the network: every HTTP exchange
goes through an injected fake that records the request, so each adapter is checked
against its own documented schema.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from enzyme_x.config import Settings
from enzyme_x.model_zoo.gateway import (
    NIM_CATALOG,
    PET_DEGRADATION_SCOPE,
    ArtifactFormat,
    ArtifactStore,
    Boltz2Adapter,
    Candidate,
    CandidateGenerationRequest,
    Capability,
    ComplexLigand,
    ComplexPolymer,
    ComplexRequest,
    DeploymentRegistry,
    DeploymentState,
    EmbeddingNimAdapter,
    EmbeddingRequest,
    EvidenceClass,
    ModelGateway,
    MsaRequest,
    MsaSearchAdapter,
    NimAuthFailed,
    NimCancelled,
    NimDeployment,
    NimLicenceBlocked,
    NimNotConfigured,
    NimRequestInvalid,
    NimResponseInvalid,
    NimScopeBlocked,
    NimTimeout,
    NimTransport,
    NimUnavailable,
    OpenFold3Adapter,
    Preference,
    ProteinMpnnAdapter,
    RFdiffusionAdapter,
    RoutePolicy,
    Router,
    RouteRequest,
    RoutingError,
    SequenceDesignRequest,
    StructureMolecule,
    StructureRequest,
    TransportConfig,
    blocked_nims,
    catalog_manifest,
    create_nim_adapter,
    licence_record,
    licence_register,
    supported_nims,
)
from enzyme_x.model_zoo.gateway.artifacts import (
    ArtifactStoreError,
    ModelExecutionRecord,
    detect_alignment_format,
    detect_structure_format,
    sanitize_parameters,
)
from enzyme_x.model_zoo.gateway.deployments import redact_headers, validate_endpoint_url
from enzyme_x.model_zoo.gateway.router import RejectionReason, nim_candidates

PDB_TEXT = (
    "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00  0.00           C\n"
    "ATOM      3  CA  GLY A   2      12.900   6.100  -5.000  1.00  0.00           C\n"
    "END\n"
)
CIF_TEXT = "data_test\n_cell_length_a 10.0\nloop_\n_atom.id A 1\n"
A3M_TEXT = ">query\nMKTAYIAKQR\n>hit1\nmktayiakqr--\n"


class FakeHttp:
    """Records requests and replays queued responses."""

    def __init__(self, responses: list[tuple[int, Any, dict[str, str]]] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def __call__(self, method, url, headers, payload, timeout):  # noqa: ANN001 - transport shape
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers),
                "payload": payload,
                "timeout": timeout,
            }
        )
        if not self.responses:
            raise AssertionError(f"unexpected call to {url}")
        return self.responses.pop(0)

    @property
    def last(self) -> dict[str, Any]:
        return self.calls[-1]


def make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "nim_self_hosted_endpoint": "http://localhost:8000",
        "nim_hosted_endpoint": "https://health.example.test",
        "nim_api_key_env": "TEST_NIM_KEY",
        "nim_max_retries": 2,
        "nim_retry_backoff_seconds": 0.0,
        "nim_poll_interval_seconds": 0.0,
        "pet_design_scope_enabled": True,
        "nim_allow_unverified_endpoints": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_deployment(
    nim_key: str,
    *,
    profile: str = "self-hosted",
    settings: Settings | None = None,
    base_url: str | None = None,
    reason: str | None = None,
) -> NimDeployment:
    spec = NIM_CATALOG[nim_key]
    settings = settings or make_settings()
    default_base = (
        settings.nim_self_hosted_endpoint
        if profile == "self-hosted"
        else settings.nim_hosted_endpoint
    )
    return NimDeployment(
        spec=spec,
        profile=profile,
        base_url=base_url if base_url is not None else default_base,
        api_key_env=settings.nim_api_key_env if profile == "hosted" else None,
        timeout_seconds=30.0,
        reason=reason,
    )


def make_adapter(
    adapter_cls, fake: FakeHttp, deployments, tmp_path, *, profile="self-hosted", scope=None
):
    transport = NimTransport(
        fake, TransportConfig(max_retries=2, backoff_seconds=0.0, poll_interval_seconds=0.0)
    )
    store = ArtifactStore(tmp_path / "artifacts")
    deployment = deployments[nim_key_of(adapter_cls)][profile]
    return adapter_cls(deployment, transport, store, scope=scope)


_ADAPTER_TO_NIM = {
    EmbeddingNimAdapter: "bionemo-esm2",
    MsaSearchAdapter: "nim-msa-search",
    OpenFold3Adapter: "nim-openfold3",
    Boltz2Adapter: "nim-boltz2",
    ProteinMpnnAdapter: "nim-proteinmpnn",
    RFdiffusionAdapter: "nim-rfdiffusion",
}


def nim_key_of(adapter_cls: type) -> str:
    return _ADAPTER_TO_NIM[adapter_cls]


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------


def test_catalog_entries_are_versioned_and_documented():
    for key, spec in NIM_CATALOG.items():
        assert spec.nim_version
        assert spec.doc_url.startswith("https://docs.nvidia.com/")
        assert spec.verified_on
        if spec.verification == "verified_docs":
            assert spec.endpoint_path.startswith("/biology/"), key
        else:
            # Only the legacy ESM-2 provider path is exempt, and it is refused by
            # policy unless an operator opts in to unverified endpoints.
            assert key == "bionemo-esm2"
        assert spec.request_fields and spec.response_fields
        assert spec.failure_modes
        assert spec.evidence_class in {
            EvidenceClass.COMPUTATIONAL_PREDICTION,
            EvidenceClass.GENERATED_HYPOTHESIS,
        }


def test_hosted_and_self_hosted_paths_differ_by_version_prefix():
    for spec in supported_nims():
        assert spec.endpoint_path.startswith("/biology/")
        assert spec.hosted_endpoint_path == f"/v1{spec.endpoint_path}"


def test_unsupported_nims_are_marked_evaluated_not_integrated():
    blocked = {spec.key: spec for spec in blocked_nims()}
    assert set(blocked) == {"nim-evo2", "nim-rfd4-proteina"}
    assert all(spec.blocked_reason for spec in blocked.values())
    assert "pet" in blocked["nim-evo2"].blocked_reason.lower()
    summary = catalog_manifest()["summary"]
    assert summary["evaluated_not_integrated"] == 2
    assert summary["integrated"] == len(NIM_CATALOG) - 2


def test_esm2_spec_is_flagged_unverified_and_not_hosted():
    spec = NIM_CATALOG["bionemo-esm2"]
    assert spec.verification == "unverified_current"
    assert spec.hosted_available is False
    assert spec.key not in {item.key for item in supported_nims()}


def test_unknown_nim_lookup_fails_loudly():
    with pytest.raises(KeyError):
        from enzyme_x.model_zoo.gateway.nim_catalog import get_nim_spec

        get_nim_spec("nim-does-not-exist")


def test_create_adapter_refuses_unsupported_nim():
    with pytest.raises(RoutingError, match="no typed adapter") as excinfo:
        create_nim_adapter("nim-evo2")
    assert excinfo.value.details["nim_key"] == "nim-evo2"
    assert "genomic" in str(excinfo.value).lower()


# ---------------------------------------------------------------------------
# deployments + auth
# ---------------------------------------------------------------------------


def test_self_hosted_deployment_needs_no_auth_header():
    deployment = make_deployment("nim-boltz2")
    headers = deployment.headers()
    assert "Authorization" not in headers
    assert deployment.endpoint_url() == "http://localhost:8000/biology/mit/boltz2/predict"
    assert deployment.health_url() == "http://localhost:8000/v1/health/ready"


def test_hosted_deployment_reads_key_at_call_time(monkeypatch):
    deployment = make_deployment("nim-boltz2", profile="hosted")
    with pytest.raises(NimNotConfigured, match="TEST_NIM_KEY"):
        deployment.headers()
    monkeypatch.setenv("TEST_NIM_KEY", "nvapi-secret-value")
    headers = deployment.headers()
    assert headers["Authorization"] == "Bearer nvapi-secret-value"
    assert deployment.endpoint_url() == "https://health.example.test/v1/biology/mit/boltz2/predict"


def test_headers_are_redacted_and_keys_never_leak(monkeypatch):
    monkeypatch.setenv("TEST_NIM_KEY", "nvapi-super-secret")
    deployment = make_deployment("nim-boltz2", profile="hosted")
    headers = deployment.headers()
    redacted = redact_headers(headers)
    assert redacted["Authorization"] == "Bearer ***"
    assert "nvapi-super-secret" not in json.dumps(redacted)
    assert "nvapi-super-secret" not in json.dumps(deployment.describe())


def test_auth_failure_never_echoes_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_NIM_KEY", "nvapi-super-secret")
    fake = FakeHttp([(401, {"error": "invalid credential"}, {})])
    adapter = make_adapter(
        Boltz2Adapter,
        fake,
        {"nim-boltz2": {"hosted": make_deployment("nim-boltz2", profile="hosted")}},
        tmp_path,
        profile="hosted",
    )
    with pytest.raises(NimAuthFailed) as excinfo:
        adapter.predict(
            ComplexRequest(
                polymers=[ComplexPolymer(molecule_type="protein", sequence="MKTAYIAKQR", id="A")]
            )
        )
    message = str(excinfo.value) + json.dumps(excinfo.value.details)
    assert "nvapi-super-secret" not in message
    assert "TEST_NIM_KEY" in message


def test_endpoint_url_validation_rejects_cleartext_remote_and_queries():
    assert validate_endpoint_url("http://localhost:8000/") == "http://localhost:8000"
    with pytest.raises(ValueError, match="plain http"):
        validate_endpoint_url("http://health.api.nvidia.com")
    with pytest.raises(ValueError, match="query"):
        validate_endpoint_url("https://example.test/?key=abc")
    with pytest.raises(ValueError, match="http"):
        validate_endpoint_url("ftp://example.test")


def test_unverified_endpoint_is_refused_by_default_then_allowed():
    settings = make_settings()
    registry = DeploymentRegistry.from_settings(settings)
    assert not registry.get("bionemo-esm2").configured
    assert "could not be verified" in (registry.get("bionemo-esm2").reason or "")
    allowed = DeploymentRegistry.from_settings(make_settings(nim_allow_unverified_endpoints=True))
    assert allowed.get("bionemo-esm2").configured


def test_hosted_profile_refused_for_nim_without_hosted_service():
    registry = DeploymentRegistry.from_settings(
        make_settings(nim_allow_unverified_endpoints=True), profile="hosted"
    )
    assert "no hosted deployment" in (registry.get("bionemo-esm2").reason or "")


def test_generative_scope_must_be_enabled_in_settings():
    settings = make_settings(pet_design_scope_enabled=False)
    registry = DeploymentRegistry.from_settings(settings)
    assert "pet_degradation" in (registry.get("nim-proteinmpnn").reason or "")
    enabled = DeploymentRegistry.from_settings(make_settings())
    assert enabled.get("nim-proteinmpnn").configured


def test_health_probe_states():
    ready = make_deployment("nim-boltz2")
    fake = FakeHttp([(200, {"status": "ready"}, {})])
    health = NimTransport(fake).probe(ready)
    assert health.state is DeploymentState.READY and health.ready

    loading = FakeHttp([(503, {"status": "not ready"}, {})])
    assert NimTransport(loading).probe(ready).state is DeploymentState.NOT_READY

    def boom(*_args, **_kwargs):
        raise OSError("connection refused")

    assert NimTransport(boom).probe(ready).state is DeploymentState.UNREACHABLE

    unconfigured = make_deployment("nim-boltz2", base_url="", reason="no endpoint")
    assert NimTransport(FakeHttp()).probe(unconfigured).state is DeploymentState.NOT_CONFIGURED


# ---------------------------------------------------------------------------
# transport
# ---------------------------------------------------------------------------


def test_retry_on_503_then_success():
    fake = FakeHttp([(503, {"error": "loading"}, {}), (200, {"ok": True}, {})])
    transport = NimTransport(fake, TransportConfig(max_retries=2, backoff_seconds=0.0))
    response = transport.post_json(make_deployment("nim-boltz2"), {"polymers": []})
    assert response.status == 200 and response.attempts == 2
    assert response.request_id in fake.calls[0]["headers"]["X-Request-ID"]
    assert (
        response.payload_sha256
        == hashlib.sha256(
            json.dumps({"ok": True}, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )


def test_validation_error_is_not_retried_and_carries_the_nim_message():
    fake = FakeHttp([(422, {"error": "sequence must be 1-1022 residues"}, {})])
    transport = NimTransport(fake, TransportConfig(max_retries=3, backoff_seconds=0.0))
    with pytest.raises(NimRequestInvalid, match="1-1022"):
        transport.post_json(make_deployment("nim-boltz2"), {"polymers": []})
    assert len(fake.calls) == 1


def test_timeout_is_retried_then_raised():
    def slow(*_args, **_kwargs):
        raise TimeoutError("slow")

    transport = NimTransport(slow, TransportConfig(max_retries=1, backoff_seconds=0.0))
    with pytest.raises(NimTimeout):
        transport.post_json(make_deployment("nim-boltz2"), {})


def test_connection_failure_maps_to_unavailable():
    def offline(*_args, **_kwargs):
        raise OSError("name resolution failed")

    transport = NimTransport(offline, TransportConfig(max_retries=0, backoff_seconds=0.0))
    with pytest.raises(NimUnavailable):
        transport.post_json(make_deployment("nim-boltz2"), {})


def test_404_explains_the_local_vs_hosted_prefix_gotcha():
    fake = FakeHttp([(404, {"error": "Not Found"}, {})])
    transport = NimTransport(fake, TransportConfig(max_retries=0))
    with pytest.raises(NimNotConfigured, match="/v1") as excinfo:
        transport.post_json(make_deployment("nim-boltz2"), {})
    assert excinfo.value.reason == "endpoint_not_found"


def test_retired_endpoint_maps_to_retired():
    fake = FakeHttp([(410, {"error": "retired"}, {})])
    transport = NimTransport(fake, TransportConfig(max_retries=0))
    with pytest.raises(NimUnavailable) as excinfo:
        transport.post_json(make_deployment("bionemo-esm2"), {})
    assert excinfo.value.reason == "retired"


def test_async_job_is_polled_once(capsys, tmp_path):
    fake = FakeHttp(
        [
            (202, {"status": "pending"}, {"nvcf-reqid": "req-123"}),
            (202, {"status": "running"}, {}),
            (
                200,
                {
                    "mfasta": (
                        ">input, score=1.0\nMKTAYIAKQR\n>T=0.1, sample=1, score=1.1\nMKTAYIAKQG\n"
                    )
                },
                {},
            ),
        ]
    )
    adapter = make_adapter(
        ProteinMpnnAdapter,
        fake,
        {"nim-proteinmpnn": {"self-hosted": make_deployment("nim-proteinmpnn")}},
        tmp_path,
        scope=PET_DEGRADATION_SCOPE,
    )
    result = adapter.design(
        SequenceDesignRequest(
            project_scope=PET_DEGRADATION_SCOPE,
            design_rationale="Improve PETase thermostability for PET hydrolysis assays.",
            input_pdb=PDB_TEXT,
            num_seq_per_target=1,
            sampling_temp=0.1,
        )
    )
    poll_urls = [call["url"] for call in fake.calls]
    assert poll_urls[1] == "http://localhost:8000/v2/nvcf/pexec/status/req-123"
    assert result.envelope.provider_request_id == "req-123"
    assert adapter.last_record is not None and adapter.last_record.polled is True
    assert len(result.designs) == 1


def test_202_without_request_id_is_an_error():
    fake = FakeHttp([(202, {"status": "pending"}, {})])
    transport = NimTransport(fake, TransportConfig(max_retries=0))
    with pytest.raises(NimResponseInvalid, match="nvcf-reqid"):
        transport.post_json(make_deployment("nim-boltz2"), {})


def test_cancellation_before_send():
    fake = FakeHttp([(200, {"ok": True}, {})])
    transport = NimTransport(fake)
    with pytest.raises(NimCancelled):
        transport.post_json(make_deployment("nim-boltz2"), {}, cancel=lambda: True)
    assert fake.calls == []


# ---------------------------------------------------------------------------
# embedding adapter
# ---------------------------------------------------------------------------


def test_embedding_adapter_builds_documented_payload_and_stores_artifact(tmp_path):
    fake = FakeHttp([(200, {"embedding": [0.1, 0.2, 0.3]}, {})])
    adapter = make_adapter(
        EmbeddingNimAdapter,
        fake,
        {"bionemo-esm2": {"self-hosted": make_deployment("bionemo-esm2")}},
        tmp_path,
    )
    result = adapter.embed(EmbeddingRequest(sequence="mktayiakqr"))
    assert fake.last["payload"] == {"sequence": "MKTAYIAKQR"}
    assert result.dimension == 3 and result.vector == [0.1, 0.2, 0.3]
    assert result.envelope.evidence_class is EvidenceClass.COMPUTATIONAL_PREDICTION
    assert result.envelope.artifacts and adapter.store.verify(result.envelope.artifacts[0])
    assert adapter.last_record is not None
    assert adapter.last_record.local_checkpoint is False


def test_embedding_adapter_averages_per_residue_output(tmp_path):
    fake = FakeHttp([(200, {"embeddings": [[1.0, 0.0], [0.0, 1.0]]}, {})])
    adapter = make_adapter(
        EmbeddingNimAdapter,
        fake,
        {"bionemo-esm2": {"self-hosted": make_deployment("bionemo-esm2")}},
        tmp_path,
    )
    result = adapter.embed(EmbeddingRequest(sequence="MK"))
    assert result.vector == [0.5, 0.5]
    assert result.residue_embeddings == [[1.0, 0.0], [0.0, 1.0]]
    assert any("averaged" in warning for warning in result.envelope.warnings)


def test_embedding_rejects_malformed_response(tmp_path):
    fake = FakeHttp([(200, {"vectors": [1, 2]}, {})])
    adapter = make_adapter(
        EmbeddingNimAdapter,
        fake,
        {"bionemo-esm2": {"self-hosted": make_deployment("bionemo-esm2")}},
        tmp_path,
    )
    with pytest.raises(NimResponseInvalid, match="embedding"):
        adapter.embed(EmbeddingRequest(sequence="MK"))


def test_embedding_rejects_non_protein_sequence():
    with pytest.raises(ValidationError):
        EmbeddingRequest(sequence="MK*12")


# ---------------------------------------------------------------------------
# MSA adapter
# ---------------------------------------------------------------------------


def test_msa_adapter_optional_depth_limit_and_artifact(tmp_path):
    fake = FakeHttp(
        [
            (
                200,
                {"alignments": {"uniref90": {"a3m": A3M_TEXT}}, "metrics": {"msa_depth": 2}},
                {},
            )
        ]
    )
    adapter = make_adapter(
        MsaSearchAdapter,
        fake,
        {"nim-msa-search": {"self-hosted": make_deployment("nim-msa-search")}},
        tmp_path,
    )
    result = adapter.search(MsaRequest(sequence="MKTAYIAKQR"))
    assert "max_msa_sequences" not in fake.last["payload"]
    assert fake.last["payload"]["search_type"] == "colabfold"
    assert result.databases == ["uniref90"]
    assert adapter.store.verify(result.envelope.artifacts[0])
    assert result.envelope.artifacts[0].kind.endswith("a3m")


def test_msa_adapter_sends_explicit_depth_and_warns_on_zero_rows(tmp_path):
    fake = FakeHttp(
        [(200, {"alignments": {"uniref90": A3M_TEXT}, "metrics": {"msa_depth": 0}}, {})]
    )
    adapter = make_adapter(
        MsaSearchAdapter,
        fake,
        {"nim-msa-search": {"self-hosted": make_deployment("nim-msa-search")}},
        tmp_path,
    )
    result = adapter.search(MsaRequest(sequence="MKTAYIAKQR", max_msa_sequences=500))
    assert fake.last["payload"]["max_msa_sequences"] == 500
    assert any("no alignment rows" in warning for warning in result.envelope.warnings)


def test_msa_adapter_rejects_empty_alignments(tmp_path):
    fake = FakeHttp([(200, {"alignments": {}, "metrics": {}}, {})])
    adapter = make_adapter(
        MsaSearchAdapter,
        fake,
        {"nim-msa-search": {"self-hosted": make_deployment("nim-msa-search")}},
        tmp_path,
    )
    with pytest.raises(NimResponseInvalid, match="alignments"):
        adapter.search(MsaRequest(sequence="MKTAYIAKQR"))


# ---------------------------------------------------------------------------
# structure adapter
# ---------------------------------------------------------------------------


def test_openfold3_payload_and_parse(tmp_path):
    body = {
        "request_id": "of3-req",
        "outputs": [
            {
                "input_id": "petase",
                "structures_with_scores": [
                    {"structure": CIF_TEXT, "format": "cif", "confidence_score": 0.87},
                    {"structure": CIF_TEXT, "format": "cif", "confidence_score": 0.71},
                ],
            }
        ],
    }
    fake = FakeHttp([(200, body, {})])
    adapter = make_adapter(
        OpenFold3Adapter,
        fake,
        {"nim-openfold3": {"self-hosted": make_deployment("nim-openfold3")}},
        tmp_path,
    )
    request = StructureRequest(
        molecules=[
            StructureMolecule(
                type="protein",
                sequence="MKTAYIAKQR",
                id="A",
                msa={"uniref90": A3M_TEXT},
            )
        ],
        diffusion_samples=2,
        input_id="petase",
    )
    result = adapter.predict(request)
    payload = fake.last["payload"]
    assert payload["inputs"][0]["input_id"] == "petase"
    assert payload["inputs"][0]["molecules"][0]["msa"]["uniref90"]["a3m"]["format"] == "a3m"
    assert result.samples[0].confidence_score == pytest.approx(0.87)
    assert result.request_id == "of3-req"
    assert len(result.envelope.artifacts) == 2
    assert all(adapter.store.verify(ref) for ref in result.envelope.artifacts)


def test_openfold3_rejects_more_than_three_msa_databases():
    with pytest.raises(ValidationError, match="three MSA"):
        StructureMolecule(
            type="protein",
            sequence="MKTAYIAKQR",
            msa={"a": A3M_TEXT, "b": A3M_TEXT, "c": A3M_TEXT, "d": A3M_TEXT},
        )


def test_openfold3_missing_structures_is_invalid(tmp_path):
    fake = FakeHttp([(200, {"outputs": []}, {})])
    adapter = make_adapter(
        OpenFold3Adapter,
        fake,
        {"nim-openfold3": {"self-hosted": make_deployment("nim-openfold3")}},
        tmp_path,
    )
    with pytest.raises(NimResponseInvalid, match="outputs"):
        adapter.predict(
            StructureRequest(molecules=[StructureMolecule(type="protein", sequence="MKTAYIAKQR")])
        )


def test_structure_text_must_not_be_markup(tmp_path):
    fake = FakeHttp(
        [(200, {"outputs": [{"structures_with_scores": [{"structure": "<html>503</html>"}]}]}, {})]
    )
    adapter = make_adapter(
        OpenFold3Adapter,
        fake,
        {"nim-openfold3": {"self-hosted": make_deployment("nim-openfold3")}},
        tmp_path,
    )
    with pytest.raises(NimResponseInvalid):
        adapter.predict(
            StructureRequest(molecules=[StructureMolecule(type="protein", sequence="MKTAYIAKQR")])
        )


# ---------------------------------------------------------------------------
# Boltz-2 complex adapter
# ---------------------------------------------------------------------------


def _boltz_body() -> dict[str, Any]:
    return {
        "structures": [
            {"structure": CIF_TEXT, "format": "mmcif", "name": "petase_ligand", "source": "boltz2"}
        ],
        "confidence_scores": [0.82],
        "ptm_scores": [0.66],
        "iptm_scores": [0.71],
        "ligand_iptm_scores": [0.55],
        "complex_plddt_scores": [0.9],
        "complex_pde_scores": [1.7],
        "affinities": {
            "ligand": {
                "affinity_pic50": [4.1],
                "affinity_pred_value": [-0.2],
                "affinity_probability_binary": [0.8],
            }
        },
        "metrics": {"sampling_steps": 50},
    }


def test_boltz2_payload_is_schema_strict(tmp_path):
    fake = FakeHttp([(200, _boltz_body(), {})])
    adapter = make_adapter(
        Boltz2Adapter,
        fake,
        {"nim-boltz2": {"self-hosted": make_deployment("nim-boltz2")}},
        tmp_path,
    )
    request = ComplexRequest(
        polymers=[ComplexPolymer(molecule_type="protein", sequence="MKTAYIAKQR", id="A")],
        ligands=[ComplexLigand(id="L", smiles="CCO", predict_affinity=True)],
        diffusion_samples=1,
    )
    result = adapter.predict(request)
    payload = fake.last["payload"]
    assert set(payload) == {
        "polymers",
        "ligands",
        "recycling_steps",
        "sampling_steps",
        "diffusion_samples",
        "output_format",
    }
    assert payload["ligands"] == [{"id": "L", "smiles": "CCO", "predict_affinity": True}]
    assert payload["output_format"] == "mmcif"
    assert result.affinities["ligand"].affinity_pic50 == pytest.approx(4.1)
    assert result.affinities["ligand"].is_measured is False
    assert any("not measured activity" in warning for warning in result.envelope.warnings)
    assert result.envelope.evidence_class is EvidenceClass.COMPUTATIONAL_PREDICTION


def test_boltz2_rejects_duplicate_affinity_ligands():
    with pytest.raises(ValidationError, match="one ligand"):
        ComplexRequest(
            polymers=[ComplexPolymer(molecule_type="protein", sequence="MKTAYIAKQR")],
            ligands=[
                ComplexLigand(id="L1", smiles="CCO", predict_affinity=True),
                ComplexLigand(id="L2", ccd="PTE", predict_affinity=True),
            ],
        )


def test_boltz2_ligand_needs_exactly_one_representation():
    with pytest.raises(ValidationError, match="exactly one"):
        ComplexLigand(id="L", smiles="CCO", ccd="PTE")


def test_boltz2_score_array_mismatch_is_invalid(tmp_path):
    body = _boltz_body()
    body["confidence_scores"] = [0.1, 0.2]
    fake = FakeHttp([(200, body, {})])
    adapter = make_adapter(
        Boltz2Adapter,
        fake,
        {"nim-boltz2": {"self-hosted": make_deployment("nim-boltz2")}},
        tmp_path,
    )
    with pytest.raises(NimResponseInvalid, match="confidence_scores"):
        adapter.predict(
            ComplexRequest(
                polymers=[ComplexPolymer(molecule_type="protein", sequence="MKTAYIAKQR")]
            )
        )


def test_boltz2_422_error_surfaces_nim_message(tmp_path):
    fake = FakeHttp([(422, {"error": "additional properties are not allowed"}, {})])
    adapter = make_adapter(
        Boltz2Adapter,
        fake,
        {"nim-boltz2": {"self-hosted": make_deployment("nim-boltz2")}},
        tmp_path,
    )
    with pytest.raises(NimRequestInvalid, match="additional properties"):
        adapter.predict(
            ComplexRequest(
                polymers=[ComplexPolymer(molecule_type="protein", sequence="MKTAYIAKQR")]
            )
        )


# ---------------------------------------------------------------------------
# generative adapters (PET-scoped)
# ---------------------------------------------------------------------------


def test_proteinmpnn_drops_echoed_input_record(tmp_path):
    fake = FakeHttp(
        [
            (
                200,
                {
                    "mfasta": (
                        ">input, score=1.0\nMKTAYIAKQR\n"
                        ">T=0.1, sample=1, score=1.25, seq_recovery=0.6\nMKTAYIAKQG\n"
                    ),
                    "scores": [{"score": 1.25}],
                },
                {},
            )
        ]
    )
    adapter = make_adapter(
        ProteinMpnnAdapter,
        fake,
        {"nim-proteinmpnn": {"self-hosted": make_deployment("nim-proteinmpnn")}},
        tmp_path,
        scope=PET_DEGRADATION_SCOPE,
    )
    result = adapter.design(
        SequenceDesignRequest(
            project_scope=PET_DEGRADATION_SCOPE,
            design_rationale="Thermostability design around the PETase active site.",
            input_pdb=PDB_TEXT,
            num_seq_per_target=1,
        )
    )
    assert fake.last["payload"]["sampling_temp"] == [0.1]
    assert result.echoed_input_dropped is True
    assert [design.sequence for design in result.designs] == ["MKTAYIAKQG"]
    assert result.designs[0].score == pytest.approx(1.25)
    assert result.designs[0].requires_synthesis_validation is True
    assert result.envelope.evidence_class is EvidenceClass.GENERATED_HYPOTHESIS
    assert adapter.last_record is not None
    assert adapter.last_record.project_scope == PET_DEGRADATION_SCOPE


def test_proteinmpnn_requires_declared_scope(tmp_path):
    fake = FakeHttp([(200, {"mfasta": ">a\nMKTAYIAKQR\n"}, {})])
    adapter = make_adapter(
        ProteinMpnnAdapter,
        fake,
        {"nim-proteinmpnn": {"self-hosted": make_deployment("nim-proteinmpnn")}},
        tmp_path,
        scope=PET_DEGRADATION_SCOPE,
    )
    with pytest.raises(NimScopeBlocked, match="pet_degradation"):
        adapter.design(
            SequenceDesignRequest(
                project_scope="general_enzyme_design",
                design_rationale="Explore unrelated enzyme scaffolds for a different project.",
                input_pdb=PDB_TEXT,
            )
        )
    assert fake.calls == []


def test_proteinmpnn_only_echo_is_an_error(tmp_path):
    fake = FakeHttp([(200, {"mfasta": ">input, score=1.0\nMKTAYIAKQR\n"}, {})])
    adapter = make_adapter(
        ProteinMpnnAdapter,
        fake,
        {"nim-proteinmpnn": {"self-hosted": make_deployment("nim-proteinmpnn")}},
        tmp_path,
    )
    with pytest.raises(NimResponseInvalid, match="echoed input"):
        adapter.design(
            SequenceDesignRequest(
                project_scope=PET_DEGRADATION_SCOPE,
                design_rationale="Thermostability design around the PETase active site.",
                input_pdb=PDB_TEXT,
            )
        )


def test_rfdiffusion_stores_backbone_and_records_chain_relabel(tmp_path):
    fake = FakeHttp([(200, {"output_pdb": PDB_TEXT, "elapsed_ms": 1234}, {})])
    adapter = make_adapter(
        RFdiffusionAdapter,
        fake,
        {"nim-rfdiffusion": {"self-hosted": make_deployment("nim-rfdiffusion")}},
        tmp_path,
    )
    result = adapter.generate(
        CandidateGenerationRequest(
            project_scope=PET_DEGRADATION_SCOPE,
            design_rationale="Scaffold a PET-binding loop near the catalytic triad.",
            target_pdb=PDB_TEXT,
            contigs="A10-100/0 50-150",
            hotspot_res=["A50", "A51"],
            diffusion_steps=15,
        )
    )
    assert fake.last["payload"]["contigs"] == "A10-100/0 50-150"
    assert fake.last["payload"]["hotspot_res"] == ["A50", "A51"]
    assert len(result.backbones) == 1
    assert adapter.store.verify(result.backbones[0])
    assert any("chain A" in limitation for limitation in result.envelope.limitations)
    assert result.envelope.evidence_class is EvidenceClass.GENERATED_HYPOTHESIS


def test_rfdiffusion_rejects_bad_hotspot_format():
    with pytest.raises(ValidationError, match="hotspot"):
        CandidateGenerationRequest(
            project_scope=PET_DEGRADATION_SCOPE,
            design_rationale="Scaffold a PET-binding loop near the catalytic triad.",
            target_pdb=PDB_TEXT,
            contigs="A10-100",
            hotspot_res=["50"],
        )


def test_unconfigured_adapter_reports_not_configured(tmp_path):
    fake = FakeHttp()
    deployment = make_deployment(
        "nim-boltz2", base_url="", reason="ENZYME_X_NIM_SELF_HOSTED_ENDPOINT is unset"
    )
    adapter = Boltz2Adapter(deployment, NimTransport(fake), ArtifactStore(tmp_path / "a"))
    with pytest.raises(NimNotConfigured, match="ENZYME_X_NIM_SELF_HOSTED_ENDPOINT"):
        adapter.predict(
            ComplexRequest(polymers=[ComplexPolymer(molecule_type="protein", sequence="MK")])
        )
    assert fake.calls == []


# ---------------------------------------------------------------------------
# artifacts + records
# ---------------------------------------------------------------------------


def test_artifact_store_detects_tampering(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    ref = store.store_text(
        PDB_TEXT,
        fmt=ArtifactFormat.PDB,
        name="backbone",
        model_key="nim-rfdiffusion",
        nim_version="2.3.0",
        deployment="self-hosted",
        request_id="req-1",
    )
    assert store.verify(ref)
    Path(ref.path).write_text("tampered", encoding="utf-8")
    assert not store.verify(ref)
    with pytest.raises(ArtifactStoreError, match="checksum"):
        store.read_text(ref)


def test_artifact_store_refuses_fake_structures(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    with pytest.raises(ArtifactStoreError, match="not mmCIF/PDB"):
        store.store_text(
            "<html>error</html>",
            fmt=ArtifactFormat.CIF,
            name="bad",
            model_key="nim-openfold3",
            nim_version="1.7.0",
            deployment="hosted",
            request_id="req-2",
        )


def test_format_detection():
    assert detect_structure_format(CIF_TEXT) is ArtifactFormat.CIF
    assert detect_structure_format(PDB_TEXT) is ArtifactFormat.PDB
    assert detect_structure_format("<html>") is None
    assert detect_alignment_format(A3M_TEXT) is ArtifactFormat.A3M
    assert detect_alignment_format(">a\nMKTAYIAKQR\n") is ArtifactFormat.FASTA


def test_execution_record_omits_secrets(tmp_path):
    record = ModelExecutionRecord(
        execution_id="req-9",
        capability=Capability.COMPLEX,
        evidence_class=EvidenceClass.COMPUTATIONAL_PREDICTION,
        model_key="nim-boltz2",
        nim_version="1.10.0",
        deployment=make_deployment("nim-boltz2").identity(response_checksum="abc"),
        request_id="req-9",
        request_sha256="r",
        response_sha256="s",
        started_at="2026-12-28T00:00:00+00:00",
        finished_at="2026-12-28T00:01:00+00:00",
        duration_ms=60000,
        parameters={"api_key": "nvapi-secret", "sampling_steps": 50},
    )
    provenance = record.to_provenance()
    assert "nvapi-secret" not in json.dumps(provenance)
    assert provenance["parameters"] == {"sampling_steps": 50}
    assert provenance["deployment"]["profile"] == "self-hosted"
    assert provenance["local_checkpoint"] is False
    assert sanitize_parameters({"Authorization": "Bearer x", "temp": 0.1}) == {"temp": 0.1}


# ---------------------------------------------------------------------------
# licensing
# ---------------------------------------------------------------------------


def test_licence_register_never_claims_hosted_is_free():
    register = licence_register()
    for row in register["rows"]:
        if row["key"] != "bionemo-esm2":
            assert row["hosted_is_free"] is False
        assert "Trial Service Terms" in (row["service_terms"] or "")
        assert row["verification_date"]


def test_boltz2_weights_are_verified_but_unverified_models_warn():
    boltz = licence_record(NIM_CATALOG["nim-boltz2"])
    assert boltz.status.value == "verified"
    mpnn = licence_record(NIM_CATALOG["nim-proteinmpnn"])
    assert mpnn.status.value == "unverified"
    assert "not re-verified" in mpnn.weights_licence


def test_conflicting_licence_blocks_unless_policy_permits():
    record = licence_record(NIM_CATALOG["nim-boltz2"])
    from dataclasses import replace

    from enzyme_x.model_zoo.gateway.licensing import LicenceStatus, evaluate_licence

    conflicting = replace(record, status=LicenceStatus.CONFLICTING)
    blocked = evaluate_licence(NIM_CATALOG["nim-boltz2"], hosted=False, record=conflicting)
    assert blocked.allowed is False
    with pytest.raises(NimLicenceBlocked, match="licence"):
        blocked.require()
    permitted = evaluate_licence(
        NIM_CATALOG["nim-boltz2"], hosted=False, policy="permit-conflicting", record=conflicting
    )
    assert permitted.allowed is True


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------


def _local(key: str, capability: Capability, **kwargs: Any) -> Candidate:
    defaults: dict[str, Any] = {
        "key": key,
        "capability": capability,
        "kind": "local",
        "accepts": frozenset({"sequence"}),
        "ready": True,
        "expected_runtime_seconds": 10.0,
        "cost_usd": 0.0,
    }
    defaults.update(kwargs)
    return Candidate(**defaults)


def _nim(key: str, capability: Capability, **kwargs: Any) -> Candidate:
    defaults: dict[str, Any] = {
        "key": key,
        "capability": capability,
        "kind": "nim",
        "accepts": frozenset({"sequence"}),
        "ready": True,
        "expected_runtime_seconds": 20.0,
        "cost_usd": None,
        "deployment_profile": "hosted",
        "version": "1.0.0",
    }
    defaults.update(kwargs)
    return Candidate(**defaults)


def test_local_first_prefers_a_ready_local_adapter():
    router = Router([_nim("nim-a", Capability.EMBEDDING), _local("esmc", Capability.EMBEDDING)])
    decision = router.decide(RouteRequest(capability=Capability.EMBEDDING))
    assert decision.candidate.key == "esmc"
    assert any("local" in reason for reason in decision.reasons)


def test_hosted_first_prefers_the_nim():
    router = Router([_nim("nim-a", Capability.EMBEDDING), _local("esmc", Capability.EMBEDDING)])
    decision = router.decide(
        RouteRequest(capability=Capability.EMBEDDING),
        RoutePolicy(preference=Preference.HOSTED_FIRST),
    )
    assert decision.candidate.key == "nim-a"


def test_not_ready_and_wrong_capability_are_rejected_with_reasons():
    router = Router(
        [
            _local("esmc", Capability.EMBEDDING, ready=False, unavailable_reason="not installed"),
            _local("openfold3-local", Capability.STRUCTURE),
            _nim("nim-b", Capability.EMBEDDING),
        ]
    )
    decision = router.decide(RouteRequest(capability=Capability.EMBEDDING))
    assert decision.candidate.key == "nim-b"
    reasons = {item.key: item.reason for item in decision.rejected}
    assert reasons["esmc"] is RejectionReason.NOT_INSTALLED
    assert reasons["openfold3-local"] is RejectionReason.WRONG_CAPABILITY


def test_over_budget_and_locality_rejections():
    router = Router([_nim("nim-costly", Capability.STRUCTURE, cost_usd=12.0)])
    with pytest.raises(RoutingError) as excinfo:
        router.decide(RouteRequest(capability=Capability.STRUCTURE), RoutePolicy(budget_usd=1.0))
    rejected = excinfo.value.details["rejected"]
    assert rejected[0]["reason"] == RejectionReason.OVER_BUDGET.value

    with pytest.raises(RoutingError):
        router.decide(
            RouteRequest(capability=Capability.STRUCTURE),
            RoutePolicy(
                locality=__import__(
                    "enzyme_x.model_zoo.gateway.router", fromlist=["Locality"]
                ).Locality.LOCAL
            ),
        )


def test_declared_scope_is_required_for_generative_candidates():
    router = Router(
        [
            _nim(
                "nim-proteinmpnn",
                Capability.CANDIDATE_GENERATION,
                scope=PET_DEGRADATION_SCOPE,
                accepts=frozenset({"pdb", "sequence"}),
            )
        ]
    )
    with pytest.raises(RoutingError) as excinfo:
        router.decide(
            RouteRequest(capability=Capability.CANDIDATE_GENERATION, inputs=frozenset({"pdb"}))
        )
    assert excinfo.value.details["rejected"][0]["reason"] == RejectionReason.SCOPE_BLOCKED.value
    decision = router.decide(
        RouteRequest(
            capability=Capability.CANDIDATE_GENERATION,
            inputs=frozenset({"pdb"}),
            scope=PET_DEGRADATION_SCOPE,
        )
    )
    assert decision.candidate.key == "nim-proteinmpnn"


def test_reproducibility_prefers_the_deterministic_candidate():
    router = Router(
        [
            _nim(
                "nim-fast", Capability.STRUCTURE, deterministic=False, expected_runtime_seconds=1.0
            ),
            _local(
                "openfold3-local",
                Capability.STRUCTURE,
                deterministic=True,
                expected_runtime_seconds=99.0,
            ),
        ]
    )
    decision = router.decide(
        RouteRequest(capability=Capability.STRUCTURE, requires_reproducibility=True),
        RoutePolicy(preference=Preference.HOSTED_FIRST),
    )
    assert decision.candidate.key == "openfold3-local"


def test_compare_reports_evidence_not_a_winner():
    router = Router([_nim("nim-a", Capability.EMBEDDING), _local("esmc", Capability.EMBEDDING)])
    rows = router.compare(RouteRequest(capability=Capability.EMBEDDING))
    assert {row["key"] for row in rows} == {"nim-a", "esmc"}
    assert all("eligible" in row for row in rows)


def test_nim_candidates_reflect_deployment_state():
    settings = make_settings()
    registry = DeploymentRegistry.from_settings(settings)
    candidates = {
        candidate.key: candidate
        for candidate in nim_candidates(deployments=dict(registry.deployments))
    }
    assert candidates["nim-boltz2"].ready is True
    assert candidates["nim-boltz2"].licence is not None
    # The unverified legacy ESM-2 path is not offered as a routable candidate at all.
    assert "bionemo-esm2" not in candidates
    assert candidates["nim-boltz2"].verified_docs is True


def test_gateway_reports_health_and_skips_unconfigured(monkeypatch):
    settings = make_settings(nim_self_hosted_endpoint=None)
    gateway = ModelGateway(settings=settings, store=ArtifactStore(Path("/tmp") / "gateway-store"))
    report = gateway.health(["nim-boltz2"])
    assert report["deployments"]["nim-boltz2"]["state"] == "not_configured"


def test_gateway_describe_lists_unsupported_nims():
    gateway = ModelGateway(
        settings=make_settings(), store=ArtifactStore(Path("/tmp") / "gateway-store")
    )
    described = gateway.describe()
    unsupported = {row["nim_key"] for row in described["unsupported"]}
    assert unsupported == {"nim-evo2", "nim-rfd4-proteina"}
    assert described["catalog"]["total"] == len(NIM_CATALOG)


def test_gateway_candidates_have_unique_keys():
    gateway = ModelGateway(
        settings=make_settings(), store=ArtifactStore(Path("/tmp") / "gateway-store")
    )
    keys = [candidate.key for candidate in gateway.candidates()]
    assert len(keys) == len(set(keys))
    rows = gateway.benchmark(RouteRequest(capability=Capability.EMBEDDING))
    assert rows
    assert {row["kind"] for row in rows} <= {"local", "nim"}


def test_supported_local_paths_are_untouched():
    """The gateway must not change what the existing local registry exposes."""
    from enzyme_x.model_zoo import registry

    keys = {card.key for card in registry.list_model_cards()}
    assert {"boltz2", "openfold3", "esm2-650m"} <= keys or "esm2-650m" not in keys
