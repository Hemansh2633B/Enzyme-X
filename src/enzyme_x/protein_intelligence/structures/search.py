"""Scalable similarity search over stored structures/sequences (Phase 2G).

- Structural search: Foldseek ``easy-search`` over structure files on
  disk (query structure vs target structure(s)). Similarity is reported
  with Foldseek's own statistics (fident/alnlen/prob/evalue/bits) and is
  **not** functional equivalence — homologs can differ in activity, and
  similar folds can catalyse different reactions.
- Sequence search: MMseqs2 ``easy-search`` for a query sequence against a
  set of stored protein sequences. When the binary is unavailable the
  search fails honestly (the pure-Python k-mer fallback used for splits
  clustering is a clustering heuristic, not a search engine, and is not
  silently substituted here).

Searches run in temporary work dirs with fixed argv; no shell is used.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import ModelInferenceError
from enzyme_x.protein_intelligence.sequence.validation import normalize_sequence_for_analysis
from enzyme_x.protein_intelligence.structures.tools import (
    locate_tool,
    parse_foldseek_m8,
    run_foldseek_search,
)


def structural_search(
    *,
    query_path: str | Path,
    target_path: str | Path,
    settings: Any = None,
    executable: str | None = None,
    timeout_seconds: float = 600.0,
    limit: int = 25,
) -> dict[str, Any]:
    """Foldseek structural search of one query structure against targets."""
    if not Path(query_path).exists():
        raise ModelInferenceError(f"query structure not found: {query_path}")
    if not Path(target_path).exists():
        raise ModelInferenceError(f"target structure(s) not found: {target_path}")
    with tempfile.TemporaryDirectory(prefix="enzyme-x-foldseek-") as tmp:
        hits = run_foldseek_search(
            query_path=query_path,
            target_path=target_path,
            work_dir=Path(tmp),
            settings=settings,
            executable=executable,
            timeout_seconds=timeout_seconds,
        )
    hits_sorted = sorted(hits, key=lambda h: h.get("evalue", float("inf")))
    return {
        "method": "foldseek_easy_search",
        "hit_count": len(hits_sorted),
        "hits": hits_sorted[:limit],
        "note": (
            "structural similarity only (Foldseek 3Di+AA); similarity does not "
            "imply identical function or comparable catalytic efficiency"
        ),
    }


def sequence_search(
    *,
    query_sequence: str,
    targets: Mapping[str, str],
    settings: Any = None,
    executable: str | None = None,
    timeout_seconds: float = 600.0,
    limit: int = 25,
    min_seq_id: float = 0.0,
) -> dict[str, Any]:
    """MMseqs2 sequence search of a query against {id: sequence} targets."""
    from enzyme_x.config import get_settings

    cfg = settings or get_settings()
    exe = locate_tool(
        "mmseqs2",
        configured=executable or cfg.prediction_mmseqs2_path,
        names=("mmseqs",),
    )
    normalized_query = normalize_sequence_for_analysis(query_sequence) or ""
    if not normalized_query:
        raise ModelInferenceError("query sequence is empty after normalization")
    clean_targets: dict[str, str] = {}
    for key, seq in targets.items():
        cleaned = normalize_sequence_for_analysis(seq) or ""
        if cleaned:
            clean_targets[str(key)] = cleaned
    if not clean_targets:
        return {"method": "mmseqs2_easy_search", "hit_count": 0, "hits": []}
    with tempfile.TemporaryDirectory(prefix="enzyme-x-mmseqs-") as tmp:
        tmp_path = Path(tmp)
        query_fasta = tmp_path / "query.fasta"
        query_fasta.write_text(f">query\n{normalized_query}\n", encoding="utf-8")
        target_fasta = tmp_path / "targets.fasta"
        lines: list[str] = []
        for key in sorted(clean_targets):
            lines.append(f">{key}\n{clean_targets[key]}")
        target_fasta.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out_base = tmp_path / "hits"
        argv = [
            exe_str(exe),
            "easy-search",
            str(query_fasta),
            str(target_fasta),
            str(out_base),
            str(tmp_path / "mmseqs_tmp"),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            "0.8",
            "--format-output",
            "query,target,fident,alnlen,evalue,bits,qcov,tcov",
        ]
        try:
            subprocess.run(
                argv,
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ModelInferenceError(
                f"mmseqs2 search timed out after {timeout_seconds} seconds"
            ) from exc
        m8_candidates = [out_base, Path(str(out_base) + ".m8")]
        m8_path = next((c for c in m8_candidates if c.exists()), None)
        if m8_path is None:
            globs = sorted(tmp_path.rglob("hits*"))
            plain = [g for g in globs if g.is_file()]
            if not plain:
                raise ModelInferenceError(f"mmseqs2 produced no hits file under {tmp_path}")
            m8_path = plain[0]
        hits = _parse_mmseqs_tsv(m8_path)
    hits_sorted = sorted(hits, key=lambda h: h.get("evalue", float("inf")), reverse=False)
    return {
        "method": "mmseqs2_easy_search",
        "hit_count": len(hits_sorted),
        "hits": hits_sorted[:limit],
        "note": (
            "sequence similarity only; homology does not guarantee identical "
            "function, substrate scope or catalytic efficiency"
        ),
    }


def exe_str(path: Path) -> str:
    return str(path)


def _parse_mmseqs_tsv(path: Path) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 6:
            parts = line.split()
        if len(parts) < 6:
            continue
        try:
            hit = {
                "query": parts[0],
                "target": parts[1],
                "fident": float(parts[2]),
                "alnlen": int(float(parts[3])),
                "evalue": float(parts[4]),
                "bits": float(parts[5]),
                "qcov": float(parts[6]) if len(parts) > 6 else None,
                "tcov": float(parts[7]) if len(parts) > 7 else None,
            }
        except (TypeError, ValueError):
            continue
        hits.append(hit)
    return hits


__all__ = ["parse_foldseek_m8", "sequence_search", "structural_search"]
