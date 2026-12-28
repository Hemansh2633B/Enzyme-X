"""Tool-catalogue operations over existing external binaries.

These wrap the tools Enzyme-X already drives (MMseqs2, Foldseek, HMMER, InterProScan,
DSSP, FreeSASA) and add the two that were missing: **MMseqs2 clustering** and
**Foldseek 3Di token generation**. The science stays in
``structures/tools.py``/``search.py``; this module adds the operation envelope —
artefacts, software identity, checksums, claim class and honest ``unavailable``
outcomes when a binary or database is missing.

Nothing here invents a result. If a required tool is absent, the outcome is
``unavailable`` with the install hint and no value. If a tool emits something that
cannot be parsed, the outcome is ``failed`` rather than an empty list that could be
mistaken for "no hits".
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError, ModelNotInstalledError
from enzyme_x.protein_intelligence.operations.artifacts import (
    OperationArtifactStore,
    default_operation_store,
)
from enzyme_x.protein_intelligence.operations.results import (
    OperationOutcome,
    OperationStatus,
    ToolRunner,
    detect_software_version,
    failed,
    outcome,
    unavailable,
)
from enzyme_x.protein_intelligence.operations.semantics import (
    ClaimClass,
    SimilarityThresholds,
    classify_relation,
)
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
    validate_sequence,
)
from enzyme_x.protein_intelligence.structures.search import (
    sequence_search,
    structural_search,
)
from enzyme_x.protein_intelligence.structures.tools import (
    _run_argv,
    locate_tool,
    parse_dssp_text,
    parse_freesasa_json,
    parse_hmmscan_tblout,
    parse_interproscan_tsv,
    tool_availability,
)

_FAMILY_LIMITATIONS = (
    "Family/domain assignment comes from a profile database; it is an annotation, not "
    "a measurement.",
    "Membership in a PETase-like family does not alone establish PET-degrading activity.",
)
_STRUCTURE_LIMITATIONS = (
    "Values are computed from the coordinates supplied; a predicted structure gives "
    "predicted geometry, not observed geometry.",
)
_SEARCH_LIMITATIONS = (
    "Search results are similarity statistics. Similarity is not homology, homology is "
    "not function, and neither is PET degradation.",
)


def structure_checksum(path: str | Path) -> str | None:
    file = Path(path)
    if not file.is_file():
        return None
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _validated_sequence(sequence: str) -> tuple[str | None, list[str]]:
    report = validate_sequence(sequence)
    normalized = normalize_sequence_for_analysis(sequence)
    if not report.is_valid:
        return None, list(report.errors) or ["sequence failed validation"]
    return normalized, list(report.warnings)


def tool_catalogue_status(settings: Any = None) -> dict[str, Any]:
    """Boolean availability of every catalogue binary (no execution, no secrets)."""
    availability = tool_availability(settings)
    return {
        "tools": availability,
        "available": sorted(key for key, item in availability.items() if item["available"]),
        "missing": sorted(key for key, item in availability.items() if not item["available"]),
        "note": (
            "Availability is probed, not guaranteed: a binary on PATH can still lack "
            "databases or fail at run time, in which case the operation reports failed."
        ),
    }


# ---------------------------------------------------------------------------
# annotation: Pfam/HMMER and InterProScan
# ---------------------------------------------------------------------------


def annotate_protein_families(
    sequence: str,
    *,
    profile_hmm: str | Path | None = None,
    settings: Any = None,
    evalue: float = 1e-3,
    work_dir: str | Path | None = None,
    executable: str | None = None,
    runner: ToolRunner | None = None,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 600.0,
) -> OperationOutcome:
    """Scan one sequence against a profile-HMM database (Pfam-A.hmm by default)."""
    operation = "annotation.pfam_hmmscan"
    normalized, warnings = _validated_sequence(sequence)
    checksums = {"sequence_sha256": sequence_sha256(sequence) or ""}
    if normalized is None:
        return failed(
            operation,
            "sequence is invalid: " + "; ".join(warnings),
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            parameters={"evalue": evalue},
            checksums=checksums,
        )
    database = profile_hmm or getattr(settings, "pfam_hmm_path", None)
    if not database:
        return unavailable(
            operation,
            "no profile HMM database configured (set ENZYME_X_PFAM_HMM_PATH to Pfam-A.hmm)",
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            parameters={"evalue": evalue},
            hints=["download Pfam-A.hmm from InterPro and point ENZYME_X_PFAM_HMM_PATH at it"],
            checksums=checksums,
        )
    if not Path(database).exists():
        return unavailable(
            operation,
            f"profile HMM database not found on disk: {database}",
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            parameters={"evalue": evalue},
            checksums=checksums,
        )
    try:
        exe = locate_tool("hmmer", configured=executable, names=("hmmscan",))
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            parameters={"evalue": evalue},
            checksums=checksums,
        )

    work = Path(work_dir) if work_dir else Path(_scratch_dir("hmmscan"))
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "query.fasta"
    fasta.write_text(f">query\n{normalized}\n", encoding="utf-8")
    tbl = work / "hmmscan.tbl"
    argv = [
        str(exe),
        "--tblout",
        str(tbl),
        "-E",
        str(evalue),
        str(database),
        str(fasta),
    ]
    run = runner or _default_runner
    try:
        run(argv, work, timeout_seconds, "hmmscan")
        if not tbl.exists():
            return failed(
                operation,
                "hmmscan exited successfully but wrote no tblout",
                claim_class=ClaimClass.DATABASE_ANNOTATION,
                parameters={"evalue": evalue},
                checksums=checksums,
            )
        hits = parse_hmmscan_tblout(tbl)
    except EnzymeXError as exc:
        return failed(
            operation,
            str(exc),
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            parameters={"evalue": evalue},
            checksums=checksums,
        )

    store = store or default_operation_store(settings)
    artifact = store.write_json(
        {"evalue": evalue, "database": str(database), "hits": hits},
        kind="pfam",
        name="hmmscan",
        description="hmmscan --tblout hits (parsed) for one sequence",
    )
    hits_sorted = sorted(hits, key=lambda hit: float(hit.get("evalue", 1.0)))
    return outcome(
        operation,
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        result={
            "hit_count": len(hits_sorted),
            "hits": hits_sorted,
            "database": str(database),
            "evalue": evalue,
            "best_hit": hits_sorted[0] if hits_sorted else None,
        },
        artifacts=[artifact],
        checksums=checksums,
        parameters={"evalue": evalue, "database": str(database)},
        software={
            "hmmscan": detect_software_version(exe, runner=runner),
            "database": Path(database).name,
        },
        warnings=warnings,
        limitations=list(_FAMILY_LIMITATIONS),
        source_ids=["hmmer", "pfam"],
        provenance={"tool": "hmmscan", "database_path": str(database)},
    )


def annotate_protein_interpro(
    sequence: str,
    *,
    settings: Any = None,
    work_dir: str | Path | None = None,
    executable: str | None = None,
    runner: ToolRunner | None = None,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 1800.0,
) -> OperationOutcome:
    """InterProScan (TSV) annotation for one sequence."""
    operation = "annotation.interproscan"
    normalized, warnings = _validated_sequence(sequence)
    checksums = {"sequence_sha256": sequence_sha256(sequence) or ""}
    if normalized is None:
        return failed(
            operation,
            "sequence is invalid: " + "; ".join(warnings),
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            checksums=checksums,
        )
    try:
        exe = locate_tool(
            "interproscan",
            configured=executable,
            names=("interproscan.sh", "interproscan"),
        )
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            checksums=checksums,
        )

    work = Path(work_dir) if work_dir else Path(_scratch_dir("interproscan"))
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "query.fasta"
    fasta.write_text(f">query\n{normalized}\n", encoding="utf-8")
    out = work / "interproscan.tsv"
    argv = [str(exe), "-i", str(fasta), "-f", "TSV", "-o", str(out), "-b"]
    run = runner or _default_runner
    try:
        run(argv, work, timeout_seconds, "interproscan")
        if not out.exists():
            return failed(
                operation,
                "InterProScan exited successfully but wrote no TSV",
                claim_class=ClaimClass.DATABASE_ANNOTATION,
                checksums=checksums,
            )
        hits = parse_interproscan_tsv(out)
    except EnzymeXError as exc:
        return failed(
            operation,
            str(exc),
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            checksums=checksums,
        )

    store = store or default_operation_store(settings)
    artifact = store.write_json(
        {"hits": hits},
        kind="interproscan",
        name="matches",
        description="InterProScan TSV matches (parsed) for one sequence",
    )
    return outcome(
        operation,
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        result={"match_count": len(hits), "matches": hits},
        artifacts=[artifact],
        checksums=checksums,
        software={"interproscan": detect_software_version(exe, runner=runner)},
        warnings=warnings,
        limitations=list(_FAMILY_LIMITATIONS),
        source_ids=["interproscan", "interpro"],
        provenance={"tool": "interproscan", "output_format": "TSV"},
    )


# ---------------------------------------------------------------------------
# structure-derived: DSSP and FreeSASA
# ---------------------------------------------------------------------------


def analyse_secondary_structure(
    structure_path: str | Path,
    *,
    settings: Any = None,
    executable: str | None = None,
    runner: ToolRunner | None = None,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 300.0,
) -> OperationOutcome:
    """DSSP secondary-structure assignment for one coordinate file."""
    operation = "structure.dssp"
    path = Path(structure_path)
    checksum = structure_checksum(path)
    if checksum is None:
        return failed(
            operation,
            f"structure file not found: {path}",
            claim_class=ClaimClass.STRUCTURE_DERIVED,
        )
    try:
        exe = locate_tool("dssp", configured=executable, names=("mkdssp", "dssp"))
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            checksums={"structure_sha256": checksum},
        )
    argv = [str(exe), "-i", str(path), "-o", "-"]
    run = runner or _default_runner
    try:
        completed = run(argv, path.parent, timeout_seconds, "dssp")
        summary = parse_dssp_text(completed.stdout or "")
    except EnzymeXError as exc:
        return failed(
            operation,
            str(exc),
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            checksums={"structure_sha256": checksum},
        )
    store = store or default_operation_store(settings)
    artifact = store.write_json(
        summary,
        kind="dssp",
        name="secondary_structure",
        description="DSSP summary for one coordinate file",
    )
    return outcome(
        operation,
        claim_class=ClaimClass.STRUCTURE_DERIVED,
        result=summary,
        artifacts=[artifact],
        checksums={"structure_sha256": checksum},
        software={"dssp": detect_software_version(exe, runner=runner)},
        limitations=list(_STRUCTURE_LIMITATIONS),
        source_ids=["dssp"],
        provenance={"tool": "dssp", "structure_path": str(path)},
    )


def analyse_solvent_accessibility(
    structure_path: str | Path,
    *,
    settings: Any = None,
    executable: str | None = None,
    runner: ToolRunner | None = None,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 300.0,
) -> OperationOutcome:
    """FreeSASA solvent-accessible surface area for one coordinate file."""
    operation = "structure.freesasa"
    path = Path(structure_path)
    checksum = structure_checksum(path)
    if checksum is None:
        return failed(
            operation,
            f"structure file not found: {path}",
            claim_class=ClaimClass.STRUCTURE_DERIVED,
        )
    try:
        exe = locate_tool("freesasa", configured=executable, names=("freesasa",))
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            checksums={"structure_sha256": checksum},
        )
    argv = [str(exe), "--format=json", str(path)]
    run = runner or _default_runner
    try:
        completed = run(argv, path.parent, timeout_seconds, "freesasa")
        import json  # noqa: PLC0415

        summary = parse_freesasa_json(json.loads(completed.stdout or "{}"))
    except (EnzymeXError, ValueError) as exc:
        return failed(
            operation,
            f"freesasa output could not be used: {exc}",
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            checksums={"structure_sha256": checksum},
        )
    store = store or default_operation_store(settings)
    artifact = store.write_json(
        summary,
        kind="freesasa",
        name="sasa",
        description="FreeSASA summary for one coordinate file",
    )
    return outcome(
        operation,
        claim_class=ClaimClass.STRUCTURE_DERIVED,
        result=summary,
        artifacts=[artifact],
        checksums={"structure_sha256": checksum},
        software={"freesasa": detect_software_version(exe, runner=runner)},
        limitations=list(_STRUCTURE_LIMITATIONS),
        source_ids=["freesasa"],
        provenance={"tool": "freesasa", "structure_path": str(path)},
    )


# ---------------------------------------------------------------------------
# sequence search + clustering (MMseqs2)
# ---------------------------------------------------------------------------


def search_sequence_homologues(
    query_sequence: str,
    *,
    targets: Mapping[str, str],
    settings: Any = None,
    executable: str | None = None,
    thresholds: SimilarityThresholds | None = None,
    limit: int = 25,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 600.0,
) -> OperationOutcome:
    """MMseqs2 easy-search of one query against named target sequences."""
    operation = "sequence.mmseqs_search"
    normalized, warnings = _validated_sequence(query_sequence)
    checksums = {"query_sequence_sha256": sequence_sha256(query_sequence) or ""}
    if normalized is None:
        return failed(
            operation,
            "query sequence is invalid: " + "; ".join(warnings),
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            checksums=checksums,
        )
    thresholds = thresholds or _thresholds_from(settings)
    try:
        payload = sequence_search(
            query_sequence=normalized,
            targets=targets,
            settings=settings,
            executable=executable,
            timeout_seconds=timeout_seconds,
            limit=limit,
            min_seq_id=0.0,
        )
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            parameters={**thresholds.as_parameters(), "target_count": len(targets)},
            checksums=checksums,
        )
    except EnzymeXError as exc:
        return failed(
            operation,
            str(exc),
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            parameters=thresholds.as_parameters(),
            checksums=checksums,
        )

    hits = []
    for hit in payload.get("hits", [])[:limit]:
        identity = _as_float(hit.get("fident"))
        evalue = _as_float(hit.get("evalue"))
        coverage = _as_float(hit.get("qcov")) or _as_float(hit.get("alnlen"))
        relation = None
        if identity is not None:
            relation = classify_relation(
                identity=identity,
                coverage=coverage if coverage is not None else 1.0,
                evalue=evalue,
                thresholds=thresholds,
            ).value
        hits.append({**hit, "identity": identity, "relation": relation})

    store = store or default_operation_store(settings)
    artifact = store.write_json(
        {"query_sha256": checksums["query_sequence_sha256"], "hits": hits},
        kind="mmseqs",
        name="search",
        description="MMseqs2 easy-search hits (parsed) for one query",
    )
    return outcome(
        operation,
        claim_class=ClaimClass.SEQUENCE_DERIVED,
        result={
            "hit_count": len(hits),
            "hits": hits,
            "method": payload.get("method", "mmseqs2_easy_search"),
            "target_count": len(targets),
        },
        artifacts=[artifact],
        checksums=checksums,
        parameters={**thresholds.as_parameters(), "target_count": len(targets)},
        software={"mmseqs2": _tool_version("mmseqs2", settings)},
        warnings=warnings,
        limitations=list(_SEARCH_LIMITATIONS),
        source_ids=["mmseqs2"],
        provenance={"tool": "mmseqs2", "mode": "easy-search"},
    )


def cluster_sequences(
    sequences: Mapping[str, str],
    *,
    settings: Any = None,
    executable: str | None = None,
    min_seq_id: float = 0.30,
    coverage: float = 0.80,
    work_dir: str | Path | None = None,
    runner: ToolRunner | None = None,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 900.0,
) -> OperationOutcome:
    """MMseqs2 ``easy-cluster`` over named sequences.

    Clustering is a *sequent* grouping at the stated identity/coverage, not a
    phylogenetic statement and not a functional assignment.
    """
    operation = "sequence.mmseqs_cluster"
    clean = {str(key): normalize_sequence_for_analysis(seq) or "" for key, seq in sequences.items()}
    clean = {key: seq for key, seq in clean.items() if seq}
    parameters = {"min_seq_id": min_seq_id, "coverage": coverage, "input_count": len(clean)}
    if len(clean) < 2:
        return outcome(
            operation,
            status=OperationStatus.SKIPPED,
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            result={"cluster_count": 0, "clusters": [], "input_count": len(clean)},
            parameters=parameters,
            warnings=["clustering needs at least two non-empty sequences"],
        )
    try:
        exe = locate_tool(
            "mmseqs2",
            configured=executable or _settings_path(settings, "prediction_mmseqs2_path"),
            names=("mmseqs",),
        )
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            parameters=parameters,
        )

    work = Path(work_dir) if work_dir else Path(_scratch_dir("mmseqs-cluster"))
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "input.fasta"
    fasta.write_text(
        "\n".join(f">{key}\n{seq}" for key, seq in clean.items()) + "\n", encoding="utf-8"
    )
    prefix = work / "clusters"
    argv = [
        str(exe),
        "easy-cluster",
        str(fasta),
        str(prefix),
        str(work / "tmp"),
        "--min-seq-id",
        f"{min_seq_id:.2f}",
        "-c",
        f"{coverage:.2f}",
        "--cov-mode",
        "0",
    ]
    run = runner or _default_runner
    try:
        run(argv, work, timeout_seconds, "mmseqs easy-cluster")
        tsv = Path(f"{prefix}_cluster.tsv")
        if not tsv.exists():
            return failed(
                operation,
                "mmseqs easy-cluster exited successfully but wrote no cluster TSV",
                claim_class=ClaimClass.SEQUENCE_DERIVED,
                parameters=parameters,
            )
        clusters = parse_mmseqs_clusters(tsv)
    except EnzymeXError as exc:
        return failed(
            operation,
            str(exc),
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            parameters=parameters,
        )

    store = store or default_operation_store(settings)
    artifacts = [
        store.write_json(
            {"parameters": parameters, "clusters": clusters},
            kind="mmseqs",
            name="clusters",
            description="MMseqs2 clusters (representative → members)",
        )
    ]
    rep_fasta = Path(f"{prefix}_rep_seq.fasta")
    if rep_fasta.exists():
        artifacts.append(
            store.write_text(
                rep_fasta.read_text(encoding="utf-8"),
                kind="mmseqs",
                name="representatives",
                extension="fasta",
                description="MMseqs2 cluster representatives",
            )
        )
    return outcome(
        operation,
        claim_class=ClaimClass.SEQUENCE_DERIVED,
        result={
            "cluster_count": len(clusters),
            "clusters": clusters,
            "input_count": len(clean),
            "min_seq_id": min_seq_id,
            "coverage": coverage,
        },
        artifacts=artifacts,
        parameters=parameters,
        software={"mmseqs2": detect_software_version(exe, runner=runner)},
        limitations=[
            "Clusters are identity/coverage-connected components, not phylogeny.",
            "Shared cluster membership does not establish shared function or PET activity.",
        ],
        source_ids=["mmseqs2"],
        provenance={"tool": "mmseqs2", "mode": "easy-cluster"},
    )


def parse_mmseqs_clusters(path: str | Path) -> list[dict[str, Any]]:
    """Parse MMseqs2 ``*_cluster.tsv`` (``representative<TAB>member``)."""
    members: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        representative, member = parts[0].strip(), parts[1].strip()
        if not representative or not member:
            continue
        members.setdefault(representative, []).append(member)
    return [
        {"representative": rep, "members": sorted(set(items)), "size": len(set(items))}
        for rep, items in sorted(members.items())
    ]


# ---------------------------------------------------------------------------
# structural search (Foldseek) and 3Di tokens
# ---------------------------------------------------------------------------


def search_structural_homologues(
    *,
    query_path: str | Path,
    target_path: str | Path,
    settings: Any = None,
    executable: str | None = None,
    thresholds: SimilarityThresholds | None = None,
    limit: int = 25,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 600.0,
) -> OperationOutcome:
    """Foldseek structural search of one query structure against targets."""
    operation = "structure.foldseek_search"
    thresholds = thresholds or _thresholds_from(settings)
    checksums = {
        "query_structure_sha256": structure_checksum(query_path) or "",
        "target_structure_sha256": structure_checksum(target_path) or "",
    }
    try:
        payload = structural_search(
            query_path=query_path,
            target_path=target_path,
            settings=settings,
            executable=executable,
            timeout_seconds=timeout_seconds,
            limit=limit,
        )
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            parameters=thresholds.as_parameters(),
            checksums=checksums,
        )
    except EnzymeXError as exc:
        return failed(
            operation,
            str(exc),
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            parameters=thresholds.as_parameters(),
            checksums=checksums,
        )

    kept = []
    for hit in payload.get("hits", []):
        probability = _as_float(hit.get("prob"))
        if probability is not None and probability < thresholds.foldseek_prob_min:
            continue
        kept.append({**hit, "above_probability_threshold": True})
    store = store or default_operation_store(settings)
    artifact = store.write_json(
        {"query_sha256": checksums["query_structure_sha256"], "hits": kept},
        kind="foldseek",
        name="search",
        description="Foldseek easy-search hits (parsed) for one query",
    )
    return outcome(
        operation,
        claim_class=ClaimClass.STRUCTURE_DERIVED,
        result={
            "hit_count": len(kept),
            "hits": kept,
            "method": payload.get("method", "foldseek_easy_search"),
            "probability_threshold": thresholds.foldseek_prob_min,
        },
        artifacts=[artifact],
        checksums=checksums,
        parameters=thresholds.as_parameters(),
        software={"foldseek": _tool_version("foldseek", settings)},
        limitations=[
            "Structural similarity (Foldseek 3Di+AA) is not functional equivalence.",
            "A similar fold can catalyse a different reaction; PET activity needs an assay.",
        ],
        source_ids=["foldseek"],
        provenance={"tool": "foldseek", "mode": "easy-search"},
    )


def generate_three_di_tokens(
    structure_path: str | Path,
    *,
    settings: Any = None,
    executable: str | None = None,
    runner: ToolRunner | None = None,
    store: OperationArtifactStore | None = None,
    timeout_seconds: float = 300.0,
) -> OperationOutcome:
    """Foldseek ``structureto3di`` 3Di alphabet sequence for one structure.

    The 3Di file format follows the installed Foldseek version; the raw tokens are
    stored verbatim as an artefact so a downstream comparison can cite them.
    """
    operation = "structure.foldseek_3di"
    path = Path(structure_path)
    checksum = structure_checksum(path)
    if checksum is None:
        return failed(
            operation,
            f"structure file not found: {path}",
            claim_class=ClaimClass.STRUCTURE_DERIVED,
        )
    try:
        exe = locate_tool(
            "foldseek",
            configured=executable or _settings_path(settings, "foldseek_path"),
            names=("foldseek",),
        )
    except ModelNotInstalledError as exc:
        return unavailable(
            operation,
            str(exc),
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            checksums={"structure_sha256": checksum},
        )

    work = Path(_scratch_dir("foldseek-3di"))
    work.mkdir(parents=True, exist_ok=True)
    out = work / "tokens.3di"
    argv = [str(exe), "structureto3di", str(path), str(out)]
    run = runner or _default_runner
    try:
        run(argv, work, timeout_seconds, "foldseek structureto3di")
        if not out.exists():
            return failed(
                operation,
                "foldseek structureto3di produced no output file",
                claim_class=ClaimClass.STRUCTURE_DERIVED,
                checksums={"structure_sha256": checksum},
            )
        text = out.read_text(encoding="utf-8")
    except (EnzymeXError, OSError) as exc:
        return failed(
            operation,
            str(exc),
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            checksums={"structure_sha256": checksum},
        )

    tokens = "".join(line.strip() for line in text.splitlines() if not line.startswith(">"))
    allowed = set("ACDEFGHIKLMNPQRSTVWY")
    unexpected = sorted({char for char in tokens if char not in allowed and not char.isspace()})
    status = OperationStatus.OK if tokens and not unexpected else OperationStatus.PARTIAL
    store = store or default_operation_store(settings)
    artifact = store.write_text(
        text,
        kind="foldseek",
        name="3di_tokens",
        extension="3di",
        description="Foldseek 3Di token sequence for one structure",
    )
    return outcome(
        operation,
        status=status,
        claim_class=ClaimClass.STRUCTURE_DERIVED,
        result={
            "token_count": len(tokens),
            "tokens": tokens[:4000],
            "truncated": len(tokens) > 4000,
            "unexpected_characters": unexpected,
            "alphabet": "3Di (Foldseek)",
        },
        artifacts=[artifact],
        checksums={"structure_sha256": checksum},
        software={"foldseek": detect_software_version(exe, runner=runner)},
        warnings=(
            [f"3Di output contains unexpected characters: {unexpected}"] if unexpected else None
        ),
        limitations=[
            "3Di tokens are a structural alphabet encoding, not a sequence annotation.",
            "Token strings are comparable only against the same Foldseek version.",
        ],
        source_ids=["foldseek"],
        provenance={"tool": "foldseek", "mode": "structureto3di"},
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _default_runner(
    argv: list[str], cwd: Path, timeout: float, label: str
) -> subprocess.CompletedProcess[str]:
    """Adapt the positional :data:`ToolRunner` contract to the keyword-only helper."""
    return _run_argv(argv, cwd=cwd, timeout=timeout, label=label)


def _thresholds_from(settings: Any) -> SimilarityThresholds:
    if settings is None:
        from enzyme_x.config import get_settings  # noqa: PLC0415

        settings = get_settings()
    return SimilarityThresholds.from_settings(settings)


def _settings_path(settings: Any, attribute: str) -> str | None:
    value = getattr(settings, attribute, None) if settings is not None else None
    return str(value) if value else None


def _tool_version(tool_key: str, settings: Any) -> str | None:
    availability = tool_availability(settings)
    entry = availability.get(tool_key) or {}
    executable = entry.get("executable")
    return detect_software_version(executable) if executable else None


def _scratch_dir(label: str) -> str:
    import tempfile  # noqa: PLC0415

    return tempfile.mkdtemp(prefix=f"enzyme-x-{label}-")


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "analyse_secondary_structure",
    "analyse_solvent_accessibility",
    "annotate_protein_families",
    "annotate_protein_interpro",
    "cluster_sequences",
    "generate_three_di_tokens",
    "parse_mmseqs_clusters",
    "search_sequence_homologues",
    "search_structural_homologues",
    "structure_checksum",
    "tool_catalogue_status",
]
