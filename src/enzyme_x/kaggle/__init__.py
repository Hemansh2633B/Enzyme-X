"""Kaggle 2×T4 evidence collection: preflight facts and result-bundle verification."""

from __future__ import annotations

from enzyme_x.kaggle.t4x2 import (
    REQUIRED_STAGES,
    SCHEMA,
    Verdict,
    build_manifest,
    collect_preflight,
    evaluate_manifest,
    sha256_file,
    verify_bundle,
)

__all__ = [
    "REQUIRED_STAGES",
    "SCHEMA",
    "Verdict",
    "build_manifest",
    "collect_preflight",
    "evaluate_manifest",
    "sha256_file",
    "verify_bundle",
]
