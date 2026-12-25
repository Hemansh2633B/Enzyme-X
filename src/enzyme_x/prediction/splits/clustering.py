"""Sequence clustering for leakage-safe grouping (Phase 3 §7.1).

Goal: closely related variants must never straddle train/test boundaries in
evaluations advertised as novel-cluster generalization.

Methods (in priority order):
1. **MMseqs2** (`mmseqs easy-cluster`) when a binary is configured/found.
2. **Greedy representative clustering** (fallback, deterministic): sort
   protein ids, compare each sequence to existing representatives using
   (a) exact-match fast path, (b) k-mer Jaccard prefilter, (c) global
   alignment identity via Biopython when available. Similarity measure
   used is recorded per cluster assignment (`method` field).

Threshold semantics: two sequences are in the same cluster when their
similarity >= threshold (default 0.9 — near-duplicate grouping).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
)


def kmer_set(sequence: str, k: int = 5) -> set[str]:
    text = normalize_sequence_for_analysis(sequence) or ""
    if len(text) < k:
        return {text} if text else set()
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def kmer_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def alignment_identity(seq_a: str, seq_b: str) -> float | None:
    """Global-alignment identity (matches / alignment columns), or None."""
    try:
        from Bio.Align import PairwiseAligner
    except Exception:  # noqa: BLE001
        return None
    a = normalize_sequence_for_analysis(seq_a) or ""
    b = normalize_sequence_for_analysis(seq_b) or ""
    if not a or not b:
        return 0.0
    aligner = PairwiseAligner(mode="global", match_score=2.0, mismatch_score=-1.0)
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -1.0
    alignment = aligner.align(a, b)[0]
    coords = alignment.coordinates
    matches = 0
    columns = 0
    for seg in range(len(coords[0]) - 1):
        a_len = int(coords[0][seg + 1] - coords[0][seg])
        b_len = int(coords[1][seg + 1] - coords[1][seg])
        columns += max(a_len, b_len)
        if a_len == b_len and a_len > 0:
            start_a = int(coords[0][seg])
            start_b = int(coords[1][seg])
            matches += sum(1 for i in range(a_len) if a[start_a + i] == b[start_b + i])
    return (matches / columns) if columns else 0.0


def _similarity(
    seq_a: str,
    set_a: set[str],
    seq_b: str,
    set_b: set[str],
    *,
    jaccard_prefilter: float = 0.5,
) -> tuple[float, str]:
    if seq_a == seq_b:
        return 1.0, "exact"
    jac = kmer_jaccard(set_a, set_b)
    if jac < jaccard_prefilter:
        return jac, "kmer_jaccard_below_prefilter"
    ident = alignment_identity(seq_a, seq_b)
    if ident is None:
        return jac, "kmer_jaccard_no_aligner"
    return ident, "alignment_identity"


def greedy_clustering(
    sequences: dict[str, str],
    *,
    threshold: float = 0.9,
) -> dict[str, Any]:
    """Deterministic greedy representative clustering.

    Returns {cluster_assignments: {protein_id: cluster_key},
             method, threshold, cluster_count, details}.
    Cluster keys are representative protein ids (stable, human-auditable).
    """
    representatives: list[tuple[str, str, set[str]]] = []  # (rep_id, seq, kmers)
    assignments: dict[str, str] = {}
    details: dict[str, dict[str, Any]] = {}
    for protein_id in sorted(sequences):
        seq = normalize_sequence_for_analysis(sequences[protein_id]) or ""
        kmers = kmer_set(seq)
        placed = False
        for rep_id, rep_seq, rep_kmers in representatives:
            similarity, method = _similarity(seq, kmers, rep_seq, rep_kmers)
            if similarity >= threshold:
                assignments[protein_id] = rep_id
                details[protein_id] = {
                    "representative": rep_id,
                    "similarity": similarity,
                    "similarity_method": method,
                }
                placed = True
                break
        if not placed:
            representatives.append((protein_id, seq, kmers))
            assignments[protein_id] = protein_id
            details[protein_id] = {
                "representative": protein_id,
                "similarity": 1.0,
                "similarity_method": "self",
            }
    return {
        "assignments": assignments,
        "method": "greedy_kmer_alignment",
        "threshold": threshold,
        "cluster_count": len(representatives),
        "details": details,
    }


def mmseqs2_clustering(
    sequences: dict[str, str],
    *,
    threshold: float = 0.9,
    mmseqs_path: str | None = None,
) -> dict[str, Any] | None:
    """Cluster with MMseqs2 when available; None when unavailable/failing."""
    binary = mmseqs_path or shutil.which("mmseqs")
    if not binary:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        fasta = tmp_path / "seqs.fasta"
        lines = []
        for pid in sorted(sequences):
            seq = normalize_sequence_for_analysis(sequences[pid]) or ""
            lines.append(f">{pid}\n{seq}")
        fasta.write_text("\n".join(lines) + "\n", encoding="utf-8")
        prefix = tmp_path / "clusters"
        cmd = [
            binary,
            "easy-cluster",
            str(fasta),
            str(prefix),
            str(tmp_path / "mmseqs_tmp"),
            "--min-seq-id",
            str(threshold),
            "-c",
            "0.8",
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            return None
        tsv = Path(str(prefix) + "_cluster.tsv")
        if not tsv.exists():
            return None
        assignments: dict[str, str] = {}
        representatives: set[str] = set()
        for line in tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                assignments[parts[1]] = parts[0]
                representatives.add(parts[0])
        if not assignments:
            return None
        return {
            "assignments": assignments,
            "method": "mmseqs2_easy_cluster",
            "threshold": threshold,
            "cluster_count": len(representatives),
            "details": {},
        }


def cluster_sequences(
    sequences: dict[str, str],
    *,
    threshold: float = 0.9,
    mmseqs_path: str | None = None,
) -> dict[str, Any]:
    """Cluster with MMseqs2 if available, else the greedy fallback."""
    result = mmseqs2_clustering(sequences, threshold=threshold, mmseqs_path=mmseqs_path)
    if result is not None:
        return result
    return greedy_clustering(sequences, threshold=threshold)


class UnionFind:
    """Minimal disjoint-set for combined (strict) grouping."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        parent = self._parent.setdefault(item, item)
        if parent != item:
            self._parent[item] = self.find(parent)
        return self._parent[item]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic root choice.
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb

    def groups(self) -> dict[str, str]:
        return {item: self.find(item) for item in self._parent}
