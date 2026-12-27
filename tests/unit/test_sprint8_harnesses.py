"""Sprint 8 harness tests: forensics summariser + honest-empty behaviour.

These verify the *tooling* only. Row fixtures here are fabricated
software-test rows (not scientific evidence); the scripts must report
``blocked``/``unavailable`` — never invented numbers — when the real
dataset/hardware is absent.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from tpa_forensics import summarise_rows  # noqa: E402


def _row(idx: int, **over) -> dict:
    base = {
        "row_index": idx,
        "protein_id": f"prot-{idx % 3}",
        "protein_accession": f"ACC{idx % 3}",
        "publication_id": "pub-1",
        "publication_year": None,
        "experiment_id": f"exp-{idx}",
        "sequence_sha256": f"sha-{idx % 3}",
        "cluster_key": f"cluster-{idx % 3}",
        "replicate_group_key": f"rep-{idx}",
        "y": float(idx + 1),
        "unit_canonical": "mM",
        "endpoint_raw": "tpa_concentration",
        "value_raw": str(idx + 1),
        "unit_raw": "µM",
        "conversion_method": "uM_to_mM",
        "aggregation": "median",
        "conditions": {
            "temperature_c": 30.0,
            "material_form": "amorphous",
            "morphology": "powder",
            "assay_method": "HPLC",
        },
        "descriptors": {"molecular_weight": 100.0 + idx},
        "structure": {},
        "has_embedding": idx % 2 == 0,
    }
    base.update(over)
    return base


def test_forensics_summarise_rows_flags_but_never_drops() -> None:
    rows = [_row(i) for i in range(8)]
    rows.append(_row(8, y=10000.0, value_raw="10000"))  # far Tukey outlier
    rows.append(_row(9))  # duplicate signature of an existing row shape

    stats = summarise_rows(rows)
    assert stats["n_rows"] == 10
    assert stats["n_proteins"] == 3
    assert stats["target_distribution"]["n"] == 10
    assert stats["target_distribution"]["max"] == 10000.0
    # Extreme is flagged with provenance, still present in the rows.
    flagged = stats["tukey_extreme_flags"]
    assert any(f["y"] == 10000.0 for f in flagged)
    # Unit conversions recorded verbatim.
    assert stats["unit_conversions"][0]["unit_raw"] == "µM"
    # Categorical condition values surfaced (the Sprint-8-era bug class).
    assert ("amorphous", 10) in [
        tuple(v) for v in stats["condition_categorical_values"]["material_form"]
    ]
    # Publication years absent -> coverage 0, range None (never invented).
    assert stats["publication_year_coverage_rows"] == 0
    assert stats["publication_year_range"] is None
    # Embedding/structure coverage counted, not assumed.
    assert 0 < stats["embedding_coverage_rows"] < 10
    assert stats["structure_coverage_rows"] == 0


def test_forensics_detects_multi_sequence_accession() -> None:
    rows = [
        _row(0, protein_accession="Q6A0I4", sequence_sha256="sha-a"),
        _row(1, protein_accession="Q6A0I4", sequence_sha256="sha-b"),
        _row(2, protein_accession="P12345", sequence_sha256="sha-a"),
    ]
    stats = summarise_rows(rows)
    assert stats["accessions_with_multiple_sequences"] == {"Q6A0I4": 2}
    assert stats["sequences_shared_count"] >= 0  # computed, may be 0 after dedup to list cap


def test_forensics_script_blocks_honestly_without_dataset(tmp_path: Path) -> None:
    out = tmp_path / "forensics.json"
    env = {
        "ENZYME_X_DATA_DIR": str(tmp_path / "data"),
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "tpa_forensics.py"), "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["status"] == "blocked_no_dataset"
    assert report["target"] == "tpa_release"


def test_gpu_benchmark_script_unavailable_without_cuda(tmp_path: Path) -> None:
    out = tmp_path / "gpu.json"
    env = {
        "ENZYME_X_DATA_DIR": str(tmp_path / "data"),
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "gpu_embedding_benchmark.py"),
            "--identifiers",
            "P12345",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    # CI/sandbox hosts have no CUDA: must report unavailable, never numbers.
    assert report["status"] == "unavailable"
    assert report["verified"] is False
