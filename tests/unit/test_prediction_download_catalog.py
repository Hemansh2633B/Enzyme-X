"""Unit tests: PAZy archive download (mocked) + model catalog + edge cases."""

from __future__ import annotations

import hashlib

import httpx
import pytest
import respx

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.prediction.data.pazy_download import (
    download_latest_archive,
    resolve_latest_archive,
)
from enzyme_x.prediction.data.units import convert
from enzyme_x.prediction.models.catalog import create_estimator, is_available
from enzyme_x.prediction.splits.clustering import (
    greedy_clustering,
    kmer_jaccard,
    kmer_set,
    mmseqs2_clustering,
)

MANIFEST_URL = "https://www.pazy.eu/downloads/pazy_polymer_assays_manifest.json"
ARCHIVE_URL = "https://www.pazy.eu/downloads/pazy_polymer_assays.json.gz"


def _manifest(sha: str) -> dict:
    return {
        "latest": {
            "filename": "pazy_polymer_assays.json.gz",
            "url": "/downloads/pazy_polymer_assays.json.gz",
            "sha256": sha,
        }
    }


@respx.mock
def test_resolve_latest_archive_from_manifest() -> None:
    respx.get(MANIFEST_URL).mock(return_value=httpx.Response(200, json=_manifest("abc123")))
    entry = resolve_latest_archive()
    assert entry["sha256"] == "abc123"


@respx.mock
def test_resolve_manifest_http_error() -> None:
    respx.get(MANIFEST_URL).mock(return_value=httpx.Response(500))
    with pytest.raises(EnzymeXError, match="could not fetch PAZy manifest"):
        resolve_latest_archive()


@respx.mock
def test_download_verifies_checksum(settings) -> None:
    payload = b"fake-archive-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    respx.get(MANIFEST_URL).mock(return_value=httpx.Response(200, json=_manifest(sha)))
    respx.get(ARCHIVE_URL).mock(return_value=httpx.Response(200, content=payload))
    result = download_latest_archive(settings)
    assert result["sha256"] == sha
    assert result["verified_against_manifest"] is True
    assert result["bytes"] == len(payload)


@respx.mock
def test_download_rejects_checksum_mismatch(settings) -> None:
    payload = b"tampered"
    wrong_sha = hashlib.sha256(b"expected").hexdigest()
    respx.get(MANIFEST_URL).mock(return_value=httpx.Response(200, json=_manifest(wrong_sha)))
    respx.get(ARCHIVE_URL).mock(return_value=httpx.Response(200, content=payload))
    with pytest.raises(EnzymeXError, match="checksum mismatch"):
        download_latest_archive(settings)


@respx.mock
def test_download_http_failure(settings) -> None:
    sha = hashlib.sha256(b"x").hexdigest()
    respx.get(MANIFEST_URL).mock(return_value=httpx.Response(200, json=_manifest(sha)))
    respx.get(ARCHIVE_URL).mock(side_effect=httpx.ConnectError("boom"))
    with pytest.raises(EnzymeXError, match="could not download"):
        download_latest_archive(settings)


@pytest.mark.parametrize(
    "model_key,class_name",
    [
        ("dummy_mean", "DummyRegressor"),
        ("dummy_median", "DummyRegressor"),
        ("elastic_net", "ElasticNet"),
        ("random_forest", "RandomForestRegressor"),
        ("extra_trees", "ExtraTreesRegressor"),
        ("svr", "SVR"),
        ("hist_gradient_boosting", "HistGradientBoostingRegressor"),
        ("gaussian_process", "GaussianProcessRegressor"),
    ],
)
def test_catalog_instantiates_core_models(model_key: str, class_name: str) -> None:
    pytest.importorskip("sklearn")
    estimator = create_estimator(model_key, seed=3)
    assert estimator.__class__.__name__ == class_name


@pytest.mark.parametrize(
    "model_key,module",
    [("catboost", "catboost"), ("xgboost", "xgboost")],
)
def test_optional_models_instantiate_when_installed(model_key: str, module: str) -> None:
    pytest.importorskip(module)
    assert is_available(model_key)
    estimator = create_estimator(model_key, seed=3)
    assert estimator is not None


def test_kelvin_and_unit_edge_cases() -> None:
    result = convert(300, "K", expected_dimension="temperature")
    assert result.ok and result.normalized_value == pytest.approx(26.85)
    assert convert(25, "°C", expected_dimension="temperature").normalized_value == 25.0
    assert not convert(1.0, None).ok  # missing unit
    assert not convert(1.0, "").ok
    result = convert(
        2.0, "mM", expected_dimension="molar_concentration", expected_canonical_unit="uM"
    )
    assert not result.ok and result.reason == "unsupported_canonical_unit"
    assert not convert(300, "K", expected_dimension="time").ok


def test_clustering_edge_cases(monkeypatch) -> None:
    assert kmer_set("") == set()
    assert kmer_set("ABC", k=5) == {"ABC"}
    assert kmer_jaccard(set(), {"x"}) == 0.0
    assert greedy_clustering({}, threshold=0.9)["cluster_count"] == 0
    # MMseqs2 unavailable -> None (falls back in cluster_sequences).
    monkeypatch.setattr("shutil.which", lambda _: None)
    assert mmseqs2_clustering({"a": "ACDE"}) is None
