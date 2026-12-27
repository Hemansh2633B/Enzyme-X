"""External structural-bioinformatics tool runners (Sprint 2/3 Phase G).

Every runner here is a *pure* subprocess wrapper: fixed argv (no shell),
explicit timeout, typed parsers, and an honest ``ModelNotInstalledError``
when the binary is absent. Tools are intentionally **not** bundled and
never installed into the core environment; operators provision them per
docs/models/MODEL_INSTALLATION.md. Live tools:

- Foldseek (GPL-3.0) — structural similarity search (3Di+AA).
- DSSP/mkdssp (GPL-3.0) — secondary-structure assignment.
- FreeSASA (MIT) — solvent-accessible surface area.
- HMMER hmmscan — profile-HMM (Pfam) annotation of sequences.
- InterProScan — integrated signature annotation (heavy Java install).
- MMseqs2 (MIT) — sequence search/clustering (see also
  prediction/splits/clustering.py, which this module does not replace).

Licences are recorded in the model registry (family="tool") and in
docs/models/MODEL_LICENSING_REGISTER.md. Because several tools are
copyleft, Enzyme-X only *invokes* them as subprocesses and stores their
factual outputs — no tool code is linked or redistributed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import ModelInferenceError, ModelNotInstalledError
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

_INSTALL_HINTS: dict[str, str] = {
    "foldseek": (
        "install Foldseek (https://github.com/steineggerlab/foldseek) or set ENZYME_X_FOLDSEEK_PATH"
    ),
    "dssp": ("install DSSP (mkdssp/dssp on PATH) or set ENZYME_X_DSSP_PATH"),
    "freesasa": ("install FreeSASA (https://freesasa.github.io) or set ENZYME_X_FREESASA_PATH"),
    "hmmer": "install HMMER (hmmscan on PATH) or set ENZYME_X_HMMSEARCH_PATH",
    "interproscan": (
        "install InterProScan (interproscan.sh on PATH) or set ENZYME_X_INTERPROSCAN_PATH"
    ),
    "mmseqs2": (
        "install MMseqs2 (mmseqs on PATH) or set "
        "ENZYME_X_PREDICTION_MMSEQ_PATH (prediction_mmseqs2_path)"
    ),
}


def locate_tool(
    tool_key: str,
    *,
    configured: str | Path | None = None,
    names: tuple[str, ...],
) -> Path:
    """Resolve a tool executable or raise actionable ModelNotInstalledError."""
    for candidate in (configured, *names):
        if not candidate:
            continue
        resolved = shutil.which(str(candidate)) or (
            str(candidate) if Path(candidate).exists() else None
        )
        if resolved:
            return Path(resolved)
    hint = _INSTALL_HINTS.get(tool_key, "")
    raise ModelNotInstalledError(
        f"{tool_key} executable not found (looked for {', '.join(names)}). {hint}".strip()
    )


def tool_availability(settings: Any = None) -> dict[str, dict[str, Any]]:
    """Boolean availability probe for all tools (no execution, no secrets)."""
    from enzyme_x.config import get_settings

    cfg = settings or get_settings()
    specs: dict[str, tuple[str | None, tuple[str, ...]]] = {
        "mmseqs2": (cfg.prediction_mmseqs2_path, ("mmseqs",)),
        "foldseek": (cfg.foldseek_path, ("foldseek",)),
        "dssp": (cfg.dssp_path, ("mkdssp", "dssp")),
        "freesasa": (cfg.freesasa_path, ("freesasa",)),
        "hmmer": (cfg.hmmsearch_path, ("hmmscan", "hmmsearch")),
        "interproscan": (cfg.interproscan_path, ("interproscan.sh", "interproscan")),
    }
    availability: dict[str, dict[str, Any]] = {}
    for key, (configured, names) in specs.items():
        found = next(
            (
                shutil.which(str(c)) or (str(c) if c and Path(c).exists() else None)
                for c in (configured, *names)
                if c
            ),
            None,
        )
        availability[key] = {
            "available": found is not None,
            "executable": found,
            "configured_path": str(configured) if configured else None,
        }
    return availability


def _run_argv(
    argv: list[str], *, cwd: Path, timeout: float, label: str
) -> subprocess.CompletedProcess[str]:
    logger.info("%s: %s", label, " ".join(argv))
    try:
        completed = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise ModelInferenceError(f"{label} timed out after {timeout} seconds") from exc
    except OSError as exc:
        raise ModelInferenceError(f"{label}: failed to launch ({exc})") from exc
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "")[-2000:]
        raise ModelInferenceError(f"{label} failed (exit {completed.returncode}): {tail[-500:]}")
    return completed


# -- Foldseek --------------------------------------------------------------------


def parse_foldseek_m8(path: str | Path) -> list[dict[str, Any]]:
    """Parse Foldseek tabular output (``--format-mode 3`` columns)."""
    hits: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 13:
            parts = line.split()
        if len(parts) < 13:
            continue
        try:
            hit = {
                "query": parts[0],
                "target": parts[1],
                "fident": float(parts[2]),
                "alnlen": int(float(parts[3])),
                "mismatch": int(float(parts[4])),
                "gapopen": int(float(parts[5])),
                "qstart": int(float(parts[6])),
                "qend": int(float(parts[7])),
                "tstart": int(float(parts[8])),
                "tend": int(float(parts[9])),
                "evalue": float(parts[10]),
                "bits": float(parts[11]),
                "prob": float(parts[12]),
            }
        except (TypeError, ValueError):
            continue
        if len(parts) > 16:
            hit["cigar"] = parts[17] if len(parts) > 17 else None
        hits.append(hit)
    return hits


def run_foldseek_search(
    *,
    query_path: str | Path,
    target_path: str | Path,
    work_dir: str | Path,
    settings: Any = None,
    executable: str | None = None,
    timeout_seconds: float = 600.0,
) -> list[dict[str, Any]]:
    """Run ``foldseek easy-search`` and return parsed hits (best first)."""
    from enzyme_x.config import get_settings

    cfg = settings or get_settings()
    exe = locate_tool("foldseek", configured=executable or cfg.foldseek_path, names=("foldseek",))
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out_base = work / "hits"
    m8_path = Path(str(out_base) + ".m8")
    argv = [
        str(exe),
        "easy-search",
        str(query_path),
        str(target_path),
        str(out_base),
        str(work / "tmp"),
        "--format-mode",
        "3",
        "-e",
        "1e-3",
    ]
    _run_argv(argv, cwd=work, timeout=timeout_seconds, label="foldseek easy-search")
    if not m8_path.exists():
        # Some versions name the output "<base>.m8" exactly; fall back to glob.
        candidates = sorted(work.rglob("*.m8"))
        if not candidates:
            raise ModelInferenceError(f"foldseek produced no .m8 output under {work}")
        m8_path = candidates[0]
    return parse_foldseek_m8(m8_path)


# -- DSSP ------------------------------------------------------------------------


def parse_dssp_text(text: str) -> dict[str, Any]:
    """Parse ``mkdssp`` output into per-residue SS + summary fractions."""
    residues: list[dict[str, Any]] = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("  #"):
            in_table = True
            continue
        if not in_table or len(line) < 17:
            continue
        resnum = line[0:5].strip()
        pdbnum = line[5:10].strip()
        if not pdbnum.lstrip("-").isdigit():
            continue
        chain = line[10].strip()
        aa = line[13].strip()
        ss = line[16].strip() or "C"
        residues.append(
            {
                "sequence_index": int(resnum) if resnum.lstrip("-").isdigit() else None,
                "auth_seq_id": pdbnum,
                "chain_id": chain or None,
                "aa": aa,
                "secondary_structure": ss,
            }
        )
    counts: dict[str, int] = {}
    for residue in residues:
        counts[residue["secondary_structure"]] = counts.get(residue["secondary_structure"], 0) + 1
    total = len(residues) or 1
    fractions = {k: v / total for k, v in sorted(counts.items())}
    return {
        "residue_count": len(residues),
        "residues": residues,
        "ss_counts": counts,
        "ss_fractions": fractions,
        "helix_fraction": (counts.get("H", 0) + counts.get("G", 0) + counts.get("I", 0)) / total,
        "sheet_fraction": counts.get("E", 0) / total,
        "coil_fraction": (
            total
            - counts.get("H", 0)
            - counts.get("G", 0)
            - counts.get("I", 0)
            - counts.get("E", 0)
        )
        / total,
    }


def run_dssp(
    structure_path: str | Path,
    *,
    settings: Any = None,
    executable: str | None = None,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """Assign secondary structure with mkdssp/dssp; return parsed summary."""
    from enzyme_x.config import get_settings

    cfg = settings or get_settings()
    exe = locate_tool("dssp", configured=executable or cfg.dssp_path, names=("mkdssp", "dssp"))
    structure = Path(structure_path)
    completed = _run_argv(
        [str(exe), "-i", str(structure), "-o", "-"],
        cwd=structure.parent,
        timeout=timeout_seconds,
        label="dssp",
    )
    return parse_dssp_text(completed.stdout)


# -- FreeSASA ----------------------------------------------------------------------


def parse_freesasa_json(payload: Any) -> dict[str, Any]:
    """Parse FreeSASA JSON output (defensive across versions)."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    chains_raw = payload.get("chains") if isinstance(payload, dict) else None
    per_residue: list[dict[str, Any]] = []
    total_area: float | None = None
    rel_values: list[float] = []
    if isinstance(chains_raw, dict):
        for chain_id, chain in chains_raw.items():
            if not isinstance(chain, dict):
                continue
            for residue in chain.get("residues", []) or []:
                if not isinstance(residue, dict):
                    continue
                rel = residue.get("rel_area")
                entry = {
                    "chain_id": chain_id,
                    "residue_number": residue.get("residue_number") or residue.get("residueNumber"),
                    "residue_name": residue.get("residue_name") or residue.get("residueName"),
                    "area": residue.get("area"),
                    "rel_area": rel,
                }
                per_residue.append(entry)
                if isinstance(rel, (int, float)):
                    rel_values.append(float(rel))
        if isinstance(payload.get("total_area"), (int, float)):
            total_area = float(payload["total_area"])
    if total_area is None and per_residue:
        areas = [float(r["area"]) for r in per_residue if isinstance(r.get("area"), (int, float))]
        total_area = sum(areas) if areas else None
    return {
        "total_area": total_area,
        "per_residue": per_residue,
        "mean_rel_area": (sum(rel_values) / len(rel_values)) if rel_values else None,
        "residue_count": len(per_residue),
        "unit": "angstrom^2 (SASA)",
    }


def run_freesasa(
    structure_path: str | Path,
    *,
    settings: Any = None,
    executable: str | None = None,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """Compute SASA with FreeSASA (JSON to stdout); return parsed summary."""
    from enzyme_x.config import get_settings

    cfg = settings or get_settings()
    exe = locate_tool("freesasa", configured=executable or cfg.freesasa_path, names=("freesasa",))
    structure = Path(structure_path)
    completed = _run_argv(
        [str(exe), "--format=json", str(structure)],
        cwd=structure.parent,
        timeout=timeout_seconds,
        label="freesasa",
    )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ModelInferenceError(f"freesasa did not emit JSON: {exc}") from exc
    return parse_freesasa_json(payload)


# -- HMMER hmmscan -----------------------------------------------------------------


def parse_hmmscan_tblout(path: str | Path) -> list[dict[str, Any]]:
    """Parse ``hmmscan --tblout`` hits (whitespace columns, '#'-comments)."""
    hits: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(None, 18)
        if len(parts) < 15:
            continue
        try:
            hit = {
                "target_name": parts[0],
                "target_accession": parts[1] or None,
                "query_name": parts[2],
                "query_accession": parts[3] or None,
                "evalue": float(parts[4]),
                "score": float(parts[5]),
                "bias": float(parts[6]),
                "hmm_from": int(parts[7]),
                "hmm_to": int(parts[8]),
                "ali_from": int(parts[9]),
                "ali_to": int(parts[10]),
                "env_from": int(parts[11]),
                "env_to": int(parts[12]),
                "acc": float(parts[13]),
                "description": parts[18] if len(parts) > 18 else (parts[-1] if parts else ""),
            }
        except (TypeError, ValueError):
            continue
        hits.append(hit)
    hits.sort(key=lambda h: h["evalue"])
    return hits


def run_hmmscan(
    *,
    sequence: str,
    profile_hmm: str | Path,
    work_dir: str | Path,
    settings: Any = None,
    executable: str | None = None,
    evalue: float = 1e-3,
    timeout_seconds: float = 600.0,
) -> list[dict[str, Any]]:
    """Annotate one sequence against a profile-HMM database (e.g. Pfam)."""
    from enzyme_x.config import get_settings

    cfg = settings or get_settings()
    exe = locate_tool("hmmer", configured=executable or cfg.hmmsearch_path, names=("hmmscan",))
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    fasta_path = work / "query.fasta"
    fasta_path.write_text(f">query\n{sequence}\n", encoding="utf-8")
    tbl_path = work / "hmmscan.tbl"
    argv = [
        str(exe),
        "--tblout",
        str(tbl_path),
        "-E",
        str(evalue),
        str(profile_hmm),
        str(fasta_path),
    ]
    _run_argv(argv, cwd=work, timeout=timeout_seconds, label="hmmscan")
    if not tbl_path.exists():
        raise ModelInferenceError(f"hmmscan produced no tblout under {work}")
    return parse_hmmscan_tblout(tbl_path)


# -- InterProScan ------------------------------------------------------------------


def parse_interproscan_tsv(path: str | Path) -> list[dict[str, Any]]:
    """Parse InterProScan TSV (one signature match per line)."""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 11:
            continue
        rows.append(
            {
                "protein_accession": parts[0],
                "md5": parts[1],
                "sequence_length": int(parts[2]) if parts[2].isdigit() else None,
                "analysis": parts[3],
                "signature_accession": parts[4],
                "signature_description": parts[5],
                "start": int(parts[6]) if parts[6].isdigit() else None,
                "stop": int(parts[7]) if parts[7].isdigit() else None,
                "score": parts[8],
                "status": parts[9],
                "date": parts[10] if len(parts) > 10 else None,
                "interpro_accession": parts[11] if len(parts) > 11 and parts[11] != "-" else None,
                "interpro_description": parts[12] if len(parts) > 12 else None,
                "go_terms": parts[13] if len(parts) > 13 else None,
                "pathways": parts[14] if len(parts) > 14 else None,
            }
        )
    return rows


def run_interproscan(
    *,
    sequence: str,
    work_dir: str | Path,
    settings: Any = None,
    executable: str | None = None,
    timeout_seconds: float = 1800.0,
) -> list[dict[str, Any]]:
    """Run InterProScan (TSV out) for one sequence."""
    from enzyme_x.config import get_settings

    cfg = settings or get_settings()
    exe = locate_tool(
        "interproscan",
        configured=executable or cfg.interproscan_path,
        names=("interproscan.sh", "interproscan"),
    )
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    fasta_path = work / "query.fasta"
    fasta_path.write_text(f">query\n{sequence}\n", encoding="utf-8")
    out_path = work / "interproscan.tsv"
    argv = [str(exe), "-i", str(fasta_path), "-f", "TSV", "-o", str(out_path), "-b"]
    _run_argv(argv, cwd=work, timeout=timeout_seconds, label="interproscan")
    if not out_path.exists():
        raise ModelInferenceError(f"interproscan produced no TSV under {work}")
    return parse_interproscan_tsv(out_path)


__all__ = [
    "locate_tool",
    "parse_dssp_text",
    "parse_freesasa_json",
    "parse_foldseek_m8",
    "parse_hmmscan_tblout",
    "parse_interproscan_tsv",
    "run_dssp",
    "run_foldseek_search",
    "run_freesasa",
    "run_hmmscan",
    "run_interproscan",
    "tool_availability",
]
