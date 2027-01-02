"""Structure/complex handoff for RCSB, AlphaFold, OpenFold3 and Boltz-2.

The adapter resolves coordinates and checksums; it does not turn a predicted
complex into experimental evidence.  Remote prediction is optional and uses
the repository's existing provenance-aware interaction services when a DB and
protein identifier are supplied.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from enzyme_x.config import Settings
from enzyme_x.simulation.errors import SimulationValidationError
from enzyme_x.simulation.schemas import sha256_file


class StructureInput(BaseModel):
    """A structure reference accepted by the simulation layer."""

    model_config = {"extra": "forbid"}

    source: str = "local"
    identifier: str | None = None
    path: str | None = None
    sequence: str | None = None
    chain_ids: list[str] = Field(default_factory=list)
    ligand_smiles: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResolvedStructure(BaseModel):
    """A local coordinate file plus its provenance and content hash."""

    source: str
    identifier: str
    path: str
    format: str
    sha256: str
    chain_ids: list[str] = Field(default_factory=list)
    classification: str = "computational_prediction"
    record_type: Literal[
        "computational_prediction",
        "primary_publication_experimental",
        "curated_database",
        "unknown",
    ] = "unknown"
    metadata: dict[str, Any] = Field(default_factory=dict)


def _format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif", ".pdbx"}:
        return "mmcif"
    if suffix in {".pdb", ".ent"}:
        return "pdb"
    if suffix == ".pdbqt":
        return "pdbqt"
    if suffix == ".gro":
        return "gro"
    return suffix.lstrip(".") or "unknown"


def _chains(path: Path) -> list[str]:
    """Read chain ids without requiring an optional simulation engine."""

    chains: set[str] = set()
    try:
        if _format(path) == "mmcif":
            from Bio.PDB.MMCIF2Dict import MMCIF2Dict

            data = MMCIF2Dict(str(path))
            for key in ("_atom_site.label_asym_id", "_atom_site.auth_asym_id"):
                chains.update(str(chain) for chain in data.get(key, []) if str(chain).strip())
        else:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 22:
                    chains.add(line[21:22].strip() or "_")
    except (OSError, ValueError, KeyError):
        return []
    return sorted(chains)


class ComplexAdapter:
    """Resolve a structure reference to a checksummed local coordinate file."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings

    def resolve(self, reference: StructureInput | str | Path, **kwargs: Any) -> ResolvedStructure:
        if isinstance(reference, (str, Path)):
            reference = StructureInput(path=str(reference))
        source = reference.source.strip().lower()
        if source in {"local", "pdb", "mmcif", "file"}:
            return self._local(reference)
        if source in {"rcsb", "rcsb_pdb", "rcsb-pdb"}:
            return self._rcsb(reference)
        if source in {"alphafold", "alphafold_db", "alphafold-db"}:
            return self._alphafold(reference)
        if source in {"boltz2", "boltz-2", "openfold3", "openfold-3"}:
            return self._predicted(reference, **kwargs)
        raise SimulationValidationError(f"unsupported structure source {reference.source!r}")

    def _local(self, reference: StructureInput) -> ResolvedStructure:
        if not reference.path:
            raise SimulationValidationError("a local structure requires path")
        path = Path(reference.path).expanduser()
        if not path.is_file():
            raise SimulationValidationError(f"structure file does not exist: {path}")
        return ResolvedStructure(
            source="local",
            identifier=reference.identifier or path.stem,
            path=str(path.resolve()),
            format=_format(path),
            sha256=sha256_file(path),
            chain_ids=reference.chain_ids or _chains(path),
            classification="local_input",
            record_type=reference.metadata.get("record_type", "unknown"),
            metadata=reference.metadata,
        )

    def _run_async(self, awaitable: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(awaitable)
        raise SimulationValidationError(
            "remote structure resolution is asynchronous; call resolve_async from an async caller"
        )

    async def resolve_async(self, reference: StructureInput) -> ResolvedStructure:
        source = reference.source.strip().lower()
        if source in {"rcsb", "rcsb_pdb", "rcsb-pdb"}:
            return await self._rcsb_async(reference)
        if source in {"alphafold", "alphafold_db", "alphafold-db"}:
            return await self._alphafold_async(reference)
        return self.resolve(reference)

    def _rcsb(self, reference: StructureInput) -> ResolvedStructure:
        return self._run_async(self._rcsb_async(reference))

    async def _rcsb_async(self, reference: StructureInput) -> ResolvedStructure:
        if not reference.identifier:
            raise SimulationValidationError("RCSB input requires a PDB identifier")
        from enzyme_x.protein_intelligence.structures.rcsb import RCSBAdapter

        adapter = RCSBAdapter()
        try:
            data = await adapter.download_cif(reference.identifier)
        finally:
            await adapter.close()
        return self._save_remote(reference, data, ".cif", "rcsb", "experimental")

    def _alphafold(self, reference: StructureInput) -> ResolvedStructure:
        return self._run_async(self._alphafold_async(reference))

    async def _alphafold_async(self, reference: StructureInput) -> ResolvedStructure:
        if not reference.identifier:
            raise SimulationValidationError("AlphaFold input requires a UniProt accession")
        from enzyme_x.protein_intelligence.structures.alphafold import AlphaFoldAdapter

        adapter = AlphaFoldAdapter()
        try:
            record = await adapter.get_prediction(reference.identifier)
            if record is None or not record.coordinate_url:
                raise SimulationValidationError("AlphaFold returned no coordinate URL")
            data = await adapter.download_url(record.coordinate_url)
        finally:
            await adapter.close()
        return self._save_remote(reference, data, ".cif", "alphafold", "computational_prediction")

    def _save_remote(
        self, reference: StructureInput, data: bytes, suffix: str, source: str, classification: str
    ) -> ResolvedStructure:
        if self.settings is None:
            from enzyme_x.config import get_settings

            self.settings = get_settings()
        directory = self.settings.structures_dir / "simulation" / source
        directory.mkdir(parents=True, exist_ok=True)
        identifier = (reference.identifier or "structure").replace("/", "_")
        path = directory / f"{identifier}{suffix}"
        path.write_bytes(data)
        return ResolvedStructure(
            source=source,
            identifier=reference.identifier or path.stem,
            path=str(path),
            format=_format(path),
            sha256=sha256_file(path),
            chain_ids=reference.chain_ids or _chains(path),
            classification=classification,
            record_type=(
                "primary_publication_experimental"
                if classification == "experimental"
                else "computational_prediction"
            ),
            metadata=reference.metadata,
        )

    def _predicted(self, reference: StructureInput, **kwargs: Any) -> ResolvedStructure:
        # A previously generated prediction can always be handed off directly.
        if reference.path:
            resolved = self._local(reference)
            resolved.source = reference.source
            resolved.classification = "computational_prediction"
            resolved.record_type = "computational_prediction"
            return resolved
        db = kwargs.get("db")
        protein_identifier = kwargs.get("protein_identifier") or reference.identifier
        if db is None or not protein_identifier:
            raise SimulationValidationError(
                f"{reference.source} prediction needs db and protein_identifier, "
                "or an existing path"
            )
        settings = self.settings or kwargs.get("settings")
        if settings is None:
            from enzyme_x.config import get_settings

            settings = get_settings()
        if reference.source.lower().startswith("openfold"):
            from enzyme_x.protein_intelligence.structure_prediction import (
                predict_structure_openfold3,
            )

            result = predict_structure_openfold3(
                db,
                settings,
                protein_identifier,
                executable=kwargs.get("executable"),
                timeout_seconds=kwargs.get("timeout_seconds"),
                seeds=kwargs.get("seeds", (1,)),
            )
        else:
            from enzyme_x.protein_intelligence.interactions import predict_interaction

            result = predict_interaction(
                db,
                settings,
                protein_identifier,
                ligand_smiles=reference.ligand_smiles,
                partner_identifier=kwargs.get("partner_identifier"),
                executable=kwargs.get("executable"),
                use_msa_server=kwargs.get("use_msa_server"),
                timeout_seconds=kwargs.get("timeout_seconds"),
                engine="boltz2",
            )
        structure_id = result.get("structure_id")
        if not structure_id:
            raise SimulationValidationError("structure prediction returned no structure id")
        from enzyme_x.database.protein_models import ProteinStructure

        row = db.get(ProteinStructure, structure_id)
        if row is None or not row.coordinate_path:
            raise SimulationValidationError("predicted structure has no local coordinates")
        path = Path(row.coordinate_path)
        if not path.is_absolute():
            path = settings.structures_dir / path
        return ResolvedStructure(
            source=reference.source,
            identifier=row.external_id,
            path=str(path),
            format=_format(path),
            sha256=row.coordinate_checksum or sha256_file(path),
            chain_ids=reference.chain_ids or _chains(path),
            classification="computational_prediction",
            record_type="computational_prediction",
            metadata={"execution_id": result.get("execution_id")},
        )


class ComplexPoseAdapter(ComplexAdapter):
    """Compatibility wrapper for prepared-PDBQT Vina pose generation.

    Deprecated for new Phase-4 callers: use the persistent ``sim dock`` service
    path.  This class remains only to avoid breaking older imports; it is not a
    second scientific execution path.
    """

    def dock(self, config: Any) -> Any:
        from enzyme_x.simulation.backends import get_backend

        backend = get_backend(config.engine)
        if backend.name != "vina":
            raise SimulationValidationError("pose docking requires the Vina backend")
        return backend.run(config)


__all__ = ["ComplexAdapter", "ComplexPoseAdapter", "ResolvedStructure", "StructureInput"]
