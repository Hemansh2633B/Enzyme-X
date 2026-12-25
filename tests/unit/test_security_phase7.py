"""Phase 7 security tests: SSRF guard, path confinement, checksum-verified
artifact loading, upload limits, API auth/roles, rate limits, health splits."""

from __future__ import annotations

import hashlib
import json
import pickle

import pytest
from fastapi.testclient import TestClient

from enzyme_x.api.main import create_app
from enzyme_x.config import Settings
from enzyme_x.core.exceptions import DataValidationError, EnzymeXError
from enzyme_x.core.security import (
    confined_path,
    redact_secrets,
    validate_external_url,
    verify_sha256,
)
from enzyme_x.database.models import Protein
from enzyme_x.database.prediction_models import (
    PredictionDataset,
    PredictionTarget,
    RegisteredModel,
    TrainingRun,
)
from enzyme_x.evidence_integration.service import create_import
from enzyme_x.prediction.service import PredictionService
from enzyme_x.sources.base import HttpSourceClient

AA = "ACDEFGHIKLMNPQRSTVWY"


# -- SSRF guard ---------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://api.pazy.eu/api",
        "http://193.0.14.129/path",
        "https://rest.uniprot.org/uniprotkb/search?query=x",
    ],
)
def test_external_url_allows_public(url: str) -> None:
    assert validate_external_url(url, resolve=False) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/admin",
        "http://[::1]/x",
        "http://10.1.2.3/x",
        "http://172.16.0.9/x",
        "http://192.168.1.1/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8000/x",
        "file:///etc/passwd",
        "ftp://example.com/x",
        "https://user:pass@example.com/x",
        "http:///no-host",
    ],
)
def test_external_url_blocks_private_and_schemes(url: str) -> None:
    with pytest.raises(DataValidationError):
        validate_external_url(url, resolve=False)


def test_external_url_allow_private_override() -> None:
    assert validate_external_url("http://127.0.0.1:9000/x", allow_private=True) == (
        "http://127.0.0.1:9000/x"
    )


def test_external_url_dns_rebinding_blocked(monkeypatch) -> None:
    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(2, 1, 6, "", ("10.0.0.7", 443))]

    monkeypatch.setattr("enzyme_x.core.security.socket.getaddrinfo", fake_getaddrinfo)
    with pytest.raises(DataValidationError):
        validate_external_url("https://rebind.example.com/x", resolve=True)


def test_http_source_client_rejects_loopback_base(settings) -> None:
    with pytest.raises(DataValidationError):
        HttpSourceClient("http://127.0.0.1:9999", settings=settings, use_cache=False)


# -- path confinement + checksums ------------------------------------------------


def test_confined_path_blocks_traversal(tmp_path) -> None:
    base = tmp_path / "data"
    base.mkdir()
    assert confined_path(base, "models/m.pkl").parent.name == "models"
    with pytest.raises(DataValidationError):
        confined_path(base, "../escape.pkl")
    with pytest.raises(DataValidationError):
        confined_path(base, "/etc/passwd")


def test_verify_sha256(tmp_path) -> None:
    target = tmp_path / "a.bin"
    target.write_bytes(b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()
    verify_sha256(target, digest)
    with pytest.raises(EnzymeXError):
        verify_sha256(target, "0" * 64)
    with pytest.raises(EnzymeXError):
        verify_sha256(target, None)


def test_redact_secrets() -> None:
    cleaned = redact_secrets("api_key=abc123 Authorization: Bearer tok123 password=hunter2")
    assert "abc123" not in cleaned
    assert "tok123" not in cleaned
    assert "hunter2" not in cleaned


# -- upload size limit ----------------------------------------------------------


def test_evidence_import_size_limit(db, settings, tmp_path) -> None:
    strict = Settings(
        environment="test",
        data_dir=tmp_path / "small",
        database_url=settings.database_url,
        max_import_bytes=16,
    )
    with pytest.raises(DataValidationError, match="limit"):
        create_import(
            db,
            settings=strict,
            filename="big.csv",
            raw=b"a,b,c,d,e,f,g,h,inte,j,k,l,m,n,o,p",
            source_name="test",
        )


# -- pickle artifact verification -------------------------------------------------


def _seed_model_chain(db, settings, *, artifact_rel: str, checksum: str | None):
    db.add(
        PredictionTarget(
            target_key="tpa_release",
            name="TPA release",
            dimension="tpa_concentration",
            canonical_unit="mM",
        )
    )
    db.flush()
    dataset = PredictionDataset(target_key="tpa_release", version=1, status="ready")
    db.add(dataset)
    db.flush()
    run = TrainingRun(
        run_key=f"run-{artifact_rel[:8]}".replace("/", "-"),
        target_key="tpa_release",
        dataset_id=dataset.id,
        model_key="rf-sec",
        feature_config_id="feat-1",
        split_strategy="group_kfold",
        status="completed",
        artifact_checksum=checksum,
    )
    db.add(run)
    db.flush()
    model = RegisteredModel(
        model_key="rf-sec-v1",
        run_id=run.id,
        target_key="tpa_release",
        version=1,
        status="candidate",
        artifact_path=artifact_rel,
        artifact_checksum=checksum,
    )
    db.add(model)
    db.flush()
    return model


@pytest.fixture()
def sec_protein(db):
    protein = Protein(
        name="Sec PETase",
        uniprot_accession="P70001",
        sequence=AA * 10,
        sequence_length=len(AA) * 10,
        source="synthetic_test",
        source_id="sec-P70001",
    )
    db.add(protein)
    db.commit()
    return protein


def test_predict_rejects_tampered_artifact(db, sec_protein, settings) -> None:
    artifact = settings.data_dir / "evil.pkl"
    artifact.write_bytes(pickle.dumps({"not": "a model"}))
    model = _seed_model_chain(db, settings, artifact_rel="evil.pkl", checksum="0" * 64)
    service = PredictionService(db, settings=settings)
    with pytest.raises(EnzymeXError, match="checksum"):
        service.predict(protein_id=sec_protein.id, model_id=model.id)


def test_predict_rejects_traversal_artifact_path(db, sec_protein, settings) -> None:
    model = _seed_model_chain(db, settings, artifact_rel="../evil.pkl", checksum="ab" * 32)
    service = PredictionService(db, settings=settings)
    with pytest.raises(DataValidationError):
        service.predict(protein_id=sec_protein.id, model_id=model.id)


def test_predict_rejects_missing_checksum(db, sec_protein, settings) -> None:
    artifact = settings.data_dir / "nocheck.pkl"
    artifact.write_bytes(pickle.dumps({"a": 1}))
    model = _seed_model_chain(db, settings, artifact_rel="nocheck.pkl", checksum=None)
    service = PredictionService(db, settings=settings)
    with pytest.raises(EnzymeXError, match="checksum"):
        service.predict(protein_id=sec_protein.id, model_id=model.id)


# -- API auth matrix ---------------------------------------------------------------


def _auth_client(session_factory, settings) -> TestClient:
    keys = json.dumps(
        {"admin-k": "admin", "reader-k": "readonly", "rev-k": "reviewer", "sci-k": "researcher"}
    )
    authed_settings = Settings(
        environment="test",
        data_dir=settings.data_dir,
        database_url=settings.database_url,
        api_keys_json=keys,
    )
    return TestClient(create_app(settings=authed_settings, session_factory=session_factory))


def test_api_auth_matrix(session_factory, settings) -> None:
    client = _auth_client(session_factory, settings)
    assert client.get("/api/v1/proteins?limit=1").status_code == 401
    assert client.get("/api/v1/proteins?limit=1", headers={"X-API-Key": "wrong"}).status_code == 401
    assert (
        client.get("/api/v1/proteins?limit=1", headers={"X-API-Key": "reader-k"}).status_code == 200
    )
    # readonly cannot mutate
    assert (
        client.post(
            "/api/v1/active-learning/recommend",
            json={"target_key": "tpa_release", "batch_size": 1},
            headers={"X-API-Key": "reader-k"},
        ).status_code
        == 403
    )
    # researcher can start a recommendation (200 or 422/409 downstream, never 401/403)
    sci = client.post(
        "/api/v1/active-learning/recommend",
        json={"target_key": "tpa_release", "batch_size": 1},
        headers={"X-API-Key": "sci-k"},
    )
    assert sci.status_code not in {401, 403}
    # reviewer-only action: readonly/researcher blocked, reviewer passes auth (404 = handler)
    promote = client.post(
        "/api/v1/evidence/imports/does-not-exist/promote",
        json={},
        headers={"X-API-Key": "sci-k"},
    )
    assert promote.status_code == 403
    promote_rev = client.post(
        "/api/v1/evidence/imports/does-not-exist/promote",
        json={},
        headers={"X-API-Key": "rev-k"},
    )
    assert promote_rev.status_code == 404
    # bearer token form also works
    assert (
        client.get(
            "/api/v1/proteins?limit=1", headers={"Authorization": "Bearer reader-k"}
        ).status_code
        == 200
    )
    # health stays public
    assert client.get("/health/live").status_code == 200


def test_api_security_headers_and_request_id(session_factory, settings) -> None:
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    resp = client.get("/api/v1/proteins?limit=1", headers={"X-Request-ID": "req-123"})
    assert resp.status_code == 200
    assert resp.headers.get("x-request-id") == "req-123"
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("cache-control") == "no-store"


def test_api_rate_limit(session_factory, settings, tmp_path) -> None:
    limited = Settings(
        environment="test",
        data_dir=tmp_path / "rl",
        database_url=settings.database_url,
        rate_limit_per_minute=3,
        mutation_rate_limit_per_minute=0,
    )
    client = TestClient(create_app(settings=limited, session_factory=session_factory))
    codes = [client.get("/api/v1/proteins?limit=1").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200]
    assert 429 in codes


def test_api_body_size_limit(session_factory, settings, tmp_path) -> None:
    strict = Settings(
        environment="test",
        data_dir=tmp_path / "tiny",
        database_url=settings.database_url,
        max_request_bytes=10,
    )
    client = TestClient(create_app(settings=strict, session_factory=session_factory))
    resp = client.post(
        "/api/v1/active-learning/recommend",
        json={"target_key": "tpa_release", "batch_size": 1, "strategy": "combined"},
    )
    assert resp.status_code == 413


def test_health_splits_and_metrics(session_factory, settings) -> None:
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    assert client.get("/health/live").json()["status"] == "live"
    ready = client.get("/health/ready")
    assert ready.status_code == 200 and ready.json()["database"] == "ok"
    deps = client.get("/health/dependencies").json()
    assert deps["database"] == "ok" and "llm_configured" in deps
    meta = client.get("/api/v1/meta/version").json()
    import enzyme_x

    assert meta["version"] == enzyme_x.__version__
    metrics = client.get("/metrics").text
    assert "enzyme_x_http_requests_total" in metrics


def test_health_ready_503_when_db_down(settings) -> None:
    def broken_factory():
        raise RuntimeError("database is gone")

    client = TestClient(
        create_app(settings=settings, session_factory=broken_factory),  # type: ignore[arg-type]
        raise_server_exceptions=False,
    )
    assert client.get("/health/live").status_code == 200
    ready = client.get("/health/ready")
    assert ready.status_code == 503
    assert ready.json()["database"] == "unavailable"
