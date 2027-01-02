"""Enzyme-X command-line interface (Typer).

Every command validates its input, logs meaningfully, and uses predictable
exit codes (0 success, 1 handled failure, 2 usage error from Typer/Click).
Secrets and full raw payloads are never printed.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from enzyme_x import __version__
from enzyme_x.cli.sim import app as simulation_app
from enzyme_x.config import Settings, get_settings, reset_settings_cache
from enzyme_x.core.enums import ReviewStatus
from enzyme_x.core.exceptions import EnzymeXError, NotFoundError
from enzyme_x.database.repositories import (
    DatasetRepository,
    EvidenceRepository,
    IngestionRunRepository,
    SourceRepository,
)
from enzyme_x.database.session import (
    create_engine_and_sessionmaker,
    init_database,
)
from enzyme_x.datasets.exporters import export_dataset
from enzyme_x.datasets.importers.pazy_assays import (
    PAZyAssayImporter,
)
from enzyme_x.logging import configure_logging, get_logger
from enzyme_x.research.query import ResearchQuery
from enzyme_x.services.ingestion import IngestionService
from enzyme_x.services.proteins import ProteinService

logger = get_logger(__name__)
console = Console()

app = typer.Typer(
    name="enzyme-x",
    help="Enzyme-X: evidence-driven research engine for plastic-degrading enzymes.",
    add_completion=False,
    no_args_is_help=True,
)

sources_app = typer.Typer(help="External data source status.")
app.add_typer(sources_app, name="sources")

sync_app = typer.Typer(help="Synchronize data from external sources.")
app.add_typer(sync_app, name="sync")

literature_app = typer.Typer(help="Scientific literature search and import.")
app.add_typer(literature_app, name="literature")

proteins_app = typer.Typer(help="Inspect stored protein records.")
app.add_typer(proteins_app, name="proteins")

evidence_app = typer.Typer(help="Review extracted evidence claims.")
app.add_typer(evidence_app, name="evidence")

datasets_app = typer.Typer(help="Import and export research datasets.")
app.add_typer(datasets_app, name="datasets")

database_app = typer.Typer(help="Database inspection and maintenance.")
app.add_typer(database_app, name="database")

features_app = typer.Typer(help="Physicochemical feature extraction (Phase 2).")
app.add_typer(features_app, name="features")

app.add_typer(simulation_app, name="sim")

embeddings_app = typer.Typer(help="Protein embeddings (Phase 2).")
app.add_typer(embeddings_app, name="embeddings")

structures_app = typer.Typer(help="Experimental structures & AlphaFold predictions (Phase 2).")
app.add_typer(structures_app, name="structures")

intelligence_app = typer.Typer(help="Consolidated protein intelligence profiles (Phase 2).")
app.add_typer(intelligence_app, name="intelligence")

research_app = typer.Typer(help="Evidence-driven research workflows (Phases 1 + 4).")
app.add_typer(research_app, name="research")
research_workflow_app = typer.Typer(
    help="Autonomous research workflows: create, run, approve, resume, report (Milestone 10)."
)
research_app.add_typer(research_workflow_app, name="workflow")

agents_app = typer.Typer(help="Autonomous research agents & providers (Phase 4).")
app.add_typer(agents_app, name="agents")

harness_app = typer.Typer(
    help="Execution harness: typed tools, policy, checkpoints (Milestone H1)."
)
app.add_typer(harness_app, name="harness")

interactions_app = typer.Typer(help="Protein interaction hypotheses via Boltz-2 (Phase 7+).")
app.add_typer(interactions_app, name="interactions")

mcp_app = typer.Typer(help="MCP integration layer: servers, transports, permissions (Milestone 2).")
app.add_typer(mcp_app, name="mcp")


def _root_version_callback(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the Enzyme-X version and exit.",
        callback=_root_version_callback,
        is_eager=True,
    ),
    log_level: str | None = typer.Option(
        None, "--log-level", help="Logging level (DEBUG/INFO/WARNING/ERROR)."
    ),
) -> None:
    _ = version  # handled by _root_version_callback during parsing
    configure_logging(log_level)


def _debug_enabled() -> bool:
    """True when the operator asked for tracebacks (``ENZYME_X_DEBUG`` or DEBUG logging)."""

    import os

    value = os.environ.get("ENZYME_X_DEBUG", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _fail(message: str, *, hint: str | None = None, code: int = 1) -> None:
    """Report a failure a human can act on: what went wrong, then what to do about it."""

    typer.echo(f"Error: {message}", err=True)
    if hint:
        typer.echo(f"Hint:  {hint}", err=True)
    raise typer.Exit(code=code)


def _settings() -> Settings:
    reset_settings_cache()
    return get_settings()


def _session_factory(settings: Settings | None = None):
    return create_engine_and_sessionmaker(settings or _settings())


def jsonable(payload: Any) -> Any:
    """Convert pydantic models and datetimes into JSON-safe structures."""
    from enzyme_x.harness.serialization import to_jsonable

    return to_jsonable(payload)


def _version_callback(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.command()
def version(
    _v: bool = typer.Option(
        False, "--version", "-V", callback=_version_callback, is_eager=True, help="Show version."
    ),
) -> None:
    """Show the Enzyme-X version."""
    _ = _v
    console.print(__version__)


@app.command()
def smoke(
    out: str = typer.Option(None, "--out", help="Write the report text to this path."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable report."),
    keep: str = typer.Option(
        None, "--keep", help="Run in this directory instead of a throw-away one."
    ),
) -> None:
    """Prove this installation works and print a report you can quote.

    Runs in a temporary data directory: schema, an EGIR research session, a governed harness run,
    its report, the terminal board, the API, the policy chain, the tool registry and the CLI. A
    check that cannot run here is printed as `skip` with the reason; nothing is assumed.
    """
    from enzyme_x.smoke import run_smoke

    report = run_smoke(keep=Path(keep) if keep else None)
    text = json.dumps(report.as_dict(), indent=2) if as_json else report.render()
    if out:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
        console.print(f"report written to {target} ({len(text.splitlines())} lines)")
    else:
        typer.echo(text)
    raise typer.Exit(code=0 if report.ok else 1)


@app.command()
def init(
    database_url: str | None = typer.Option(
        None, "--database-url", help="Override the database URL for this command."
    ),
) -> None:
    """Initialize Enzyme-X (data directories + database schema)."""
    settings = _settings()
    if database_url:
        settings = Settings(database_url=database_url, data_dir=settings.data_dir)
    console.print(f"Data directory: {settings.data_dir}")
    console.print(f"Database URL: {settings.resolved_database_url}")
    try:
        upgraded = _run_alembic_upgrade(settings)
    except Exception as exc:  # noqa: BLE001 - fall back to create_all
        logger.warning("Alembic upgrade failed (%s); creating schema directly", exc)
        upgraded = False
    if not upgraded:
        init_database(settings)
        console.print("Database schema created (direct DDL fallback).")
    else:
        console.print("Database migrations applied (alembic upgrade head).")
    console.print("[green]Enzyme-X initialized.[/green] Run: enzyme-x doctor")


def _run_alembic_upgrade(settings: Settings) -> bool:
    """Run ``alembic upgrade head`` against the configured database URL."""
    try:
        import alembic.command as command
        from alembic.config import Config

        ini = Path.cwd() / "alembic.ini"
        if ini.exists():
            cfg = Config(str(ini))
        else:
            # Installed-package path: bundled migrations directory.
            migrations_dir = Path(__file__).resolve().parents[1] / "database" / "migrations"
            if not (migrations_dir / "env.py").exists():
                return False
            cfg = Config()
            cfg.set_main_option("script_location", str(migrations_dir))
        cfg.set_main_option("sqlalchemy.url", settings.resolved_database_url)
        command.upgrade(cfg, "head")
        return True
    except Exception:
        return False


@app.command()
def doctor(
    check_protein_models: bool = typer.Option(
        False,
        "--check-protein-models",
        help="Also check optional protein-model dependencies (no downloads).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON report."),
) -> None:
    """Check installation, configuration, and database readiness."""
    settings = _settings()
    configure_logging(settings.log_level)
    checks: list[tuple[str, bool, str]] = []

    py_ok = sys.version_info >= (3, 11)
    checks.append(("Python >= 3.11", py_ok, sys.version.split()[0]))

    dirs_ok = all((settings.data_dir / sub).is_dir() for sub in ("cache", "raw", "datasets"))
    checks.append(("Data directories", dirs_ok, str(settings.data_dir)))

    db_ok = False
    db_detail = settings.resolved_database_url
    try:
        engine, factory = create_engine_and_sessionmaker(settings)
        with factory() as session:
            from sqlalchemy import select

            session.execute(select(1))
        db_ok = True
        _ = engine
    except Exception as exc:  # noqa: BLE001
        db_detail = f"{settings.resolved_database_url} ({exc})"
    checks.append(("Database reachable", db_ok, db_detail))

    llm_detail = "enabled" if settings.llm_enabled else "disabled (optional)"
    checks.append(("Optional LLM", True, llm_detail))

    # Report optional simulation availability without turning a diagnostics
    # probe into a core doctor failure.
    try:
        from enzyme_x.simulation.service import simulation_catalog

        simulation = simulation_catalog()
        for backend in simulation["backends"]:
            if backend["name"] == "mock":
                continue
            checks.append(
                (
                    f"Simulation backend {backend['name']}",
                    True,
                    (
                        "available"
                        if backend["available"]
                        else f"missing on this host ({backend['extra']})"
                    ),
                )
            )
        for name, item in simulation["executables"].items():
            checks.append(
                (
                    f"Simulation {name}",
                    True,
                    "available" if item["available"] else "missing on this host",
                )
            )
        checks.append(
            (
                "OpenMM platforms",
                True,
                ", ".join(simulation["openmm_platforms"].get("names", []))
                or simulation["openmm_platforms"].get("reason", "not probed"),
            )
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics must not break core doctor
        checks.append(("Simulation diagnostics", True, f"probe failed: {type(exc).__name__}"))

    if check_protein_models:
        import importlib.util

        for package, extra in (
            ("torch", "--extra protein"),
            ("transformers", "--extra protein"),
            ("Bio", "--extra structure"),
            ("numpy", "--extra protein"),
        ):
            present = importlib.util.find_spec(package) is not None
            checks.append(
                (
                    f"Python package {package}",
                    True,  # optional: absence is informational, not a failure
                    "installed" if present else f"not installed (install with uv sync {extra})",
                )
            )
        checks.append(
            (
                "Protein model configured",
                True,
                f"{settings.protein_model_id} (revision: "
                f"{settings.protein_model_revision or 'unpinned'})",
            )
        )
        derived_ok = settings.embeddings_dir.is_dir() and settings.structures_dir.is_dir()
        checks.append(("Derived artifact directories", derived_ok, str(settings.derived_dir)))

    report = {
        "ok": all(ok for _, ok, _ in checks),
        "checks": [
            {"name": name, "status": "ok" if ok else "fail", "detail": detail}
            for name, ok, detail in checks
        ],
    }
    if as_json:
        console.print_json(data=report)
    else:
        table = Table(title="Enzyme-X doctor")
        table.add_column("Check")
        table.add_column("Status")
        table.add_column("Detail")
        for name, ok, detail in checks:
            table.add_row(name, "[green]OK[/green]" if ok else "[red]FAIL[/red]", detail)
        console.print(table)
    if not report["ok"]:
        raise typer.Exit(code=1)


# -- sources -------------------------------------------------------------------
@sources_app.command("list")
def sources_list() -> None:
    """List configured/known data sources."""
    _, factory = _session_factory()
    with factory() as session:
        rows = SourceRepository(session).list()
        table = Table(title="Data sources")
        for col in ("Name", "Base URL", "Status", "Last success", "Last failure"):
            table.add_column(col)
        if not rows:
            defaults = (
                ("pazy", "https://api.pazy.eu/api"),
                ("uniprot", "https://rest.uniprot.org/uniprotkb"),
                ("europepmc", "https://www.ebi.ac.uk/europepmc/webservices/rest/"),
            )
            for name, url in defaults:
                table.add_row(name, url, "unknown (not yet contacted)", "", "")
        for row in rows:
            table.add_row(
                row.name,
                row.base_url or "",
                row.status,
                row.last_successful_retrieval.isoformat() if row.last_successful_retrieval else "",
                row.last_failed_retrieval.isoformat() if row.last_failed_retrieval else "",
            )
    console.print(table)


@sources_app.command("status")
def sources_status() -> None:
    """Show the status of each data source (last recorded retrieval)."""
    sources_list()


@sources_app.command("uniprot-diagnose")
def sources_uniprot_diagnose(
    accession: str = typer.Argument(..., help="UniProt accession to probe, e.g. Q6A0I4."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON report."),
) -> None:
    """Probe UniProt and classify a failure: upstream 5xx, throttling, or blocked network."""
    import asyncio

    from enzyme_x.sources.uniprot.diagnose import diagnose, render

    report = asyncio.run(diagnose(accession))
    if as_json:
        console.print_json(data=report)
    else:
        typer.echo(render(report))
    if report["conclusion"] == "blocked_network":
        raise typer.Exit(code=3)


# -- sync ------------------------------------------------------------------------
@sync_app.command("pazy")
def sync_pazy(
    substrate: list[str] = typer.Option(
        ["PET"], "--substrate", help="Substrate abbreviation; repeat for several."
    ),
    limit: int = typer.Option(0, "--limit", min=0, help="Max records (0 = all)."),
    verified_only: bool = typer.Option(False, "--verified/--no-verified", help="Verified only."),
    has_sequence: bool | None = typer.Option(
        None, "--has-sequence/--no-has-sequence", help="Filter by sequence availability."
    ),
    exclude_oligomer_only: bool = typer.Option(
        False, "--exclude-oligomer-only", help="Exclude oligomer-only associations."
    ),
    download_assays: bool = typer.Option(
        False, "--download-assays", help="Also download and import the PAZy assay dataset."
    ),
) -> None:
    """Synchronize protein records from PAZy (primary discovery)."""
    settings = _settings()
    _, factory = _session_factory(settings)
    session = factory()
    try:
        ingestion = IngestionService(session)
        run = ingestion.start_run(
            "pazy",
            "sync",
            {
                "substrates": substrate,
                "limit": limit,
                "verified": verified_only or None,
                "has_sequence": has_sequence,
                "exclude_oligomer_only": exclude_oligomer_only,
            },
        )

        async def _run() -> dict:
            from enzyme_x.sources.pazy.client import PAZyAdapter

            adapter = PAZyAdapter()
            adapter.client.settings = settings
            records = []
            try:
                async for record in adapter.iter_proteins(
                    page_size=100,
                    max_records=limit,
                    substrates=substrate or None,
                    verified=True if verified_only else None,
                    has_sequence=has_sequence,
                    exclude_oligomer_only=True if exclude_oligomer_only else None,
                ):
                    records.append(record)
            finally:
                await adapter.close()
            return {"records": records}

        try:
            records = asyncio.run(_run())["records"]
        except EnzymeXError as exc:
            ingestion.record_source_status(
                "pazy", base_url="https://api.pazy.eu/api", success=False
            )
            ingestion.finish_run(run, status="failed", errors=[str(exc)])
            _fail(f"PAZy sync failed: {exc}. Check network/settings (ENZYME_X_REQUEST_TIMEOUT).")
            return
        ingestion.record_source_status("pazy", base_url="https://api.pazy.eu/api", success=True)
        summary = ingestion.ingest_proteins(records, commit=True)
        ingestion.finish_run(run, summary)
        console.print(
            f"PAZy sync complete: retrieved={summary.records_retrieved} "
            f"created={summary.records_created} updated={summary.records_updated} "
            f"skipped={summary.records_skipped}"
        )
        for error in summary.errors[:10]:
            console.print(f"[yellow]Warning:[/yellow] {error}")
        if download_assays:
            _download_and_import_assays(settings, session)
    finally:
        session.close()


def _download_and_import_assays(settings: Settings, session) -> None:  # type: ignore[no-untyped-def]
    async def _download() -> Path:
        from enzyme_x.sources.pazy.client import PAZyAdapter

        adapter = PAZyAdapter()
        adapter.client.settings = settings
        try:
            return await adapter.download_assay_dataset(
                settings.raw_dir / "pazy_polymer_assays.json.gz"
            )
        finally:
            await adapter.close()

    try:
        path = asyncio.run(_download())
    except EnzymeXError as exc:
        _fail(f"PAZy assay download failed: {exc}")
        return
    ingestion = IngestionService(session)
    result = PAZyAssayImporter(ingestion).import_file(path)
    console.print(f"PAZy assay dataset imported from {path}: {result.get('status')}")
    if result.get("status") != "completed":
        console.print(f"[yellow]Validation:[/yellow] {result.get('validation')}")


@sync_app.command("uniprot")
def sync_uniprot(
    accession: list[str] = typer.Argument(
        None, help="UniProt accession(s). If omitted, enriches stored proteins."
    ),
    limit: int = typer.Option(100, "--limit", min=1, help="Max stored proteins to enrich."),
) -> None:
    """Enrich proteins via UniProt (by accession; never by name similarity)."""
    settings = _settings()
    _, factory = _session_factory(settings)
    session = factory()
    try:
        targets: list[str] = []
        if accession:
            targets = [a.upper() for a in accession]
        else:
            proteins = ProteinService(session).list(limit=limit, offset=0)
            targets = [p.uniprot_accession for p in proteins if p.uniprot_accession]
        if not targets:
            console.print("No UniProt accessions to enrich (none supplied or stored).")
            return
        ingestion = IngestionService(session)
        run = ingestion.start_run("uniprot", "enrich", {"accessions": targets})

        async def _fetch() -> list:
            from enzyme_x.sources.uniprot.client import UniProtAdapter

            adapter = UniProtAdapter()
            adapter.client.settings = settings
            out = []
            try:
                for acc in targets:
                    try:
                        out.append(await adapter.get_by_accession(acc))
                    except EnzymeXError as exc:
                        console.print(f"[yellow]Warning:[/yellow] skipping {acc}: {exc}")
            finally:
                await adapter.close()
            return out

        records = asyncio.run(_fetch())
        ingestion.record_source_status(
            "uniprot", base_url="https://rest.uniprot.org/uniprotkb", success=bool(records)
        )
        summary = ingestion.ingest_proteins(records, commit=True)
        ingestion.finish_run(run, summary)
        console.print(
            f"UniProt enrichment complete: retrieved={summary.records_retrieved} "
            f"created={summary.records_created} updated={summary.records_updated}"
        )
    finally:
        session.close()


# -- literature --------------------------------------------------------------------
@literature_app.command("search")
def literature_search(
    query: str = typer.Argument(..., help="Europe PMC search query, e.g. PETase."),
    limit: int = typer.Option(10, "--limit", min=1, help="Max publications to retrieve."),
    store: bool = typer.Option(False, "--store", help="Store retrieved publications."),
) -> None:
    """Search Europe PMC for relevant publications."""
    settings = _settings()

    async def _search() -> list:
        from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter

        adapter = EuropePMCAdapter()
        adapter.client.settings = settings
        try:
            return await adapter.search(query, page_size=25, max_records=limit)
        finally:
            await adapter.close()

    try:
        publications = asyncio.run(_search())
    except EnzymeXError as exc:
        _fail(f"Europe PMC search failed: {exc}. Stored data remains available offline.")
        return
    table = Table(title=f"Europe PMC results for {query!r}")
    for col in ("Year", "Title", "DOI", "PMID/PMCID"):
        table.add_column(col)
    for pub in publications:
        table.add_row(
            str(pub.publication_year or ""),
            (pub.title or "")[:100],
            pub.doi or "",
            pub.pmid or pub.pmcid or "",
        )
    console.print(table)
    if store and publications:
        _, factory = _session_factory(settings)
        with factory() as session:
            ingestion = IngestionService(session)
            ingestion.record_source_status(
                "europepmc",
                base_url="https://www.ebi.ac.uk/europepmc/webservices/rest/",
                success=True,
            )
            summary = ingestion.ingest_publications(publications, commit=True)
            console.print(
                f"Stored publications: created={summary.records_created} "
                f"updated={summary.records_updated} skipped={summary.records_skipped}"
            )


@literature_app.command("import")
def literature_import(
    doi: str | None = typer.Option(None, "--doi", help="Import a publication by DOI."),
    pmid: str | None = typer.Option(None, "--pmid", help="Import a publication by PMID."),
    pmcid: str | None = typer.Option(None, "--pmcid", help="Import a publication by PMCID."),
) -> None:
    """Import one publication from Europe PMC by DOI, PMID, or PMCID."""
    if not (doi or pmid or pmcid):
        _fail("Provide one of --doi, --pmid, or --pmcid.")
    settings = _settings()

    async def _fetch_one():
        from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter

        adapter = EuropePMCAdapter()
        adapter.client.settings = settings
        try:
            if doi:
                return await adapter.get_by_doi(doi)
            if pmid:
                return await adapter.get_by_pmid(pmid)
            return (await adapter.search(f"PMCID:{pmcid}", page_size=5))[0]
        finally:
            await adapter.close()

    try:
        publication = asyncio.run(_fetch_one())
    except EnzymeXError as exc:
        _fail(f"Europe PMC import failed: {exc}")
        return
    if publication is None:
        _fail("Publication not found in Europe PMC.")
    _, factory = _session_factory(settings)
    with factory() as session:
        ingestion = IngestionService(session)
        row, created = ingestion.upsert_publication(publication, commit=True)
        console.print(
            f"{'Created' if created else 'Updated'} publication {row.id} "
            f"(doi={row.doi}, pmid={row.pmid}, pmcid={row.pmcid}): {(row.title or '')[:120]}"
        )


# -- literature intelligence (Milestone 4) --------------------------------------------
def _literature_service():  # type: ignore[no-untyped-def]
    from enzyme_x.literature.service import LiteratureService

    return LiteratureService(_settings())


@literature_app.command("federated")
def literature_federated(
    query: str = typer.Argument(
        ..., help="Fielded query, e.g. 'title:\"PET hydrolase\" year:2020'."
    ),
    limit: int = typer.Option(10, "--limit", min=1, max=50),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Search every configured provider, deduplicated and ranked."""
    try:
        result = _literature_service().search(query, limit=limit)
    except EnzymeXError as exc:
        _fail(str(exc))
        return
    payload = jsonable(result.to_dict())
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        f"[bold]{payload['count']}[/bold] works from "
        + ", ".join(status["name"] for status in payload["provider_status"] if status["enabled"])
    )
    for index, work in enumerate(payload["works"], start=1):
        flags = []
        if work.get("retracted"):
            flags.append("RETRACTED")
        if work.get("is_preprint"):
            flags.append("preprint")
        console.print(
            f"{index}. [{work['score']:.3f}] {work['title']} — {work['journal']} "
            f"{work['year']} ({work['identifiers'].get('doi') or work['identifiers'].get('pmid')})"
            + (f"  {' '.join(flags)}" if flags else "")
        )
    for warning in payload["warnings"]:
        console.print(f"[yellow]warning:[/yellow] {warning}")


@literature_app.command("work")
def literature_work(
    identifier: str = typer.Argument(..., help="DOI, PMID, PMCID or OpenAlex id."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show one work as merged from every configured provider."""
    try:
        work = _literature_service().get_publication(identifier)
    except EnzymeXError as exc:
        _fail(str(exc))
        return
    payload = work.to_detail()
    console.print_json(data=jsonable(payload)) if as_json else console.print(
        f"[bold]{payload['title']}[/bold]\n{payload['journal']} {payload['year']} "
        f"providers={payload['providers']} states={payload['states']}\n"
        f"doi={payload['identifiers'].get('doi')} pmid={payload['identifiers'].get('pmid')} "
        f"pmcid={payload['identifiers'].get('pmcid')}"
    )
    for conflict in payload["conflicts"]:
        console.print(f"[yellow]conflict[/yellow] {conflict['field']}: {conflict['note']}")
    if payload["limitations"]:
        for limitation in payload["limitations"]:
            console.print(f"[yellow]limitation:[/yellow] {limitation}")


@literature_app.command("versions")
def literature_versions(
    identifier: str = typer.Argument(...),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Preprint/published/correction/retraction versions of one work."""
    try:
        versions = _literature_service().publication_versions(identifier)
    except EnzymeXError as exc:
        _fail(str(exc))
        return
    payload = versions.to_dict()
    if as_json:
        console.print_json(data=jsonable(payload))
        return
    for version in payload["versions"]:
        console.print(
            f"{version['kind']:<22} {version['provider']:<12} "
            f"{version['doi'] or version['pmid'] or version['provider_id']} ({version['date']})"
        )
    if payload["recommended_citation"]:
        console.print(f"[bold]cite:[/bold] {payload['recommended_citation']}")
    for warning in payload["warnings"]:
        console.print(f"[yellow]warning:[/yellow] {warning}")


@literature_app.command("compare")
def literature_compare(
    identifier: str = typer.Argument(...),
    left: str = typer.Option(..., "--left", help="Left version id (provider:identifier)."),
    right: str = typer.Option(..., "--right", help="Right version id."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Diff two versions of one work."""
    try:
        payload = _literature_service().compare_versions(identifier, left, right)
    except EnzymeXError as exc:
        _fail(str(exc))
        return
    if as_json:
        console.print_json(data=jsonable(payload))
        return
    console.print(f"flags: {', '.join(payload['flags']) or 'none'}")
    for change in payload["changes"]:
        console.print(f"- {change['field']}: {change['left']!r} -> {change['right']!r}")


@literature_app.command("fulltext")
def literature_fulltext(
    identifier: str = typer.Argument(...),
    max_chars: int = typer.Option(20_000, "--max-chars", min=1_000),
    section: str | None = typer.Option(None, "--section"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Open-access full text paragraphs with xpath locators."""
    try:
        payload = _literature_service().full_text(identifier, max_chars=max_chars, section=section)
    except EnzymeXError as exc:
        _fail(str(exc))
        return
    if as_json:
        console.print_json(data=jsonable(payload))
        return
    document = payload["document"]
    console.print(
        f"{document['title']} ({document['section_count']} sections, "
        f"{document['paragraph_count']} paragraphs, license={document['license']})"
    )
    for paragraph in payload["paragraphs"]:
        console.print(f"[dim]{paragraph['xpath']}[/dim] {paragraph['text'][:300]}")
    if payload["truncated"]:
        console.print("[yellow]truncated:[/yellow] re-run with a larger --max-chars")


@literature_app.command("claims")
def literature_claims(
    identifier: str = typer.Argument(...),
    session_id: str = typer.Option(..., "--session", help="EGIR session id that owns the claims."),
    max_claims: int = typer.Option(25, "--max-claims", min=1, max=100),
    section: str | None = typer.Option(None, "--section"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Extract claim candidates and stage them as unverified candidate claims."""
    from enzyme_x.literature.staging import stage_candidates

    settings = _settings()
    service = _literature_service()
    try:
        result, work, document, versions = service.extract_claim_candidates(
            identifier, max_claims=max_claims, section=section
        )
    except EnzymeXError as exc:
        _fail(str(exc))
        return
    _, factory = _session_factory(settings)
    with factory() as session:
        from enzyme_x.database.models import Publication

        publication = (
            session.query(Publication).filter(Publication.doi == work.identifiers.doi).first()
            if work.identifiers.doi
            else None
        )
        preferred = versions.preferred()
        staged = stage_candidates(
            session,
            session_id=session_id,
            candidates=result.claims,
            work=work,
            publication=publication,
            document=document,
            version=preferred.version_id if preferred else None,
            source_provider=preferred.provider if preferred else None,
        )
    payload = {
        "extraction": result.summary(),
        "staging": staged.summary(),
        "claims": [item.model_dump(mode="json") for item in staged.staged],
        "rejected": [item.model_dump(mode="json") for item in staged.rejected],
        "injection_flags": result.injection_flags,
    }
    if as_json:
        console.print_json(data=jsonable(payload))
        return
    console.print(
        f"staged {payload['staging']['staged_count']} claim(s) for review, "
        f"{payload['staging']['duplicates']} duplicate(s), "
        f"{payload['staging']['rejected_count']} rejected"
    )
    for claim in payload["claims"]:
        console.print(
            f"- {claim['claim_type']} [{claim['status']}] {claim['normalized_value']} "
            f"{claim['normalized_unit'] or ''} @ {claim['xpath']}"
        )
    for rejected in payload["rejected"]:
        console.print(
            f"[yellow]rejected:[/yellow] {rejected['reason']} — {rejected.get('quote', '')[:80]}"
        )
    if payload["injection_flags"]:
        console.print(
            "[yellow]note:[/yellow] instruction-like text was found in the source and "
            "treated as data"
        )


@literature_app.command("spans")
def literature_spans(
    claim_id: str = typer.Argument(..., help="Candidate claim id."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Evidence spans recorded for one staged claim."""
    from enzyme_x.literature.staging import claim_evidence_spans

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        spans = claim_evidence_spans(session, claim_id)
    if not spans:
        _fail(f"no evidence span recorded for claim {claim_id}")
        return
    if as_json:
        console.print_json(data=jsonable(spans))
        return
    for span in spans:
        console.print(
            f"{span['xpath']} ({span['section']}) [{span['span_status']}]\n"
            f"  quote: {span['quote'][:240]}\n"
            f"  reported={span['reported_value']} {span['reported_unit'] or ''} "
            f"normalised={span['normalized_value']} {span['normalized_unit'] or ''} "
            f"({span['unit_status']}) reviewer={span['reviewer_status']}"
        )


@literature_app.command("dossier")
def literature_dossier(
    query: str = typer.Argument(...),
    limit: int = typer.Option(5, "--limit", min=1, max=20),
    graph: bool = typer.Option(False, "--graph", help="Include a citation graph for the top hit."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Cited evidence dossier for a question."""
    try:
        payload = _literature_service().dossier(query, limit=limit, graph=graph)
    except EnzymeXError as exc:
        _fail(str(exc))
        return
    if as_json:
        console.print_json(data=jsonable(payload))
        return
    console.print(f"dossier for [bold]{query}[/bold]: {len(payload['entries'])} entries")
    for entry in payload["entries"]:
        work = entry["work"]
        console.print(f"- [{entry['score']:.3f}] {work['title']} — {work['citation_label']}")
        if entry["versions"]["retracted"]:
            console.print("  [red]retracted[/red]")
    for warning in payload["warnings"]:
        console.print(f"[yellow]note:[/yellow] {warning}")


# -- research -------------------------------------------------------------------------
@research_app.command("query")
def research_query(
    topic: str = typer.Argument(..., help="Research topic, e.g. 'PET-degrading enzymes'."),
    substrate: list[str] = typer.Option(["PET"], "--substrate", help="Substrate(s)."),
    limit: int = typer.Option(0, "--limit", min=0, help="Max PAZy proteins (0 = all)."),
    literature_limit: int = typer.Option(
        10, "--literature-limit", min=0, help="Max publications per search term."
    ),
    no_uniprot: bool = typer.Option(False, "--no-uniprot", help="Skip UniProt enrichment."),
    no_literature: bool = typer.Option(False, "--no-literature", help="Skip literature search."),
    full_text: bool = typer.Option(
        False, "--full-text", help="Retrieve legally accessible open-access full text."
    ),
) -> None:
    """Run the full research workflow for a topic."""
    settings = _settings()
    _, factory = _session_factory(settings)
    session = factory()
    try:
        query = ResearchQuery.from_topic(
            topic,
            substrates=substrate,
            max_proteins=limit,
            max_publications_per_term=literature_limit,
            enrich_uniprot=not no_uniprot,
            literature=not no_literature,
            include_full_text=full_text,
        )

        async def _run():
            from enzyme_x.research.coordinator import ResearchCoordinator

            coordinator = ResearchCoordinator(session)
            coordinator.pazy.client.settings = settings
            coordinator.uniprot.client.settings = settings
            coordinator.europe_pmc.client.settings = settings
            try:
                return await coordinator.run(query, max_proteins=limit)
            finally:
                await coordinator.close()

        summary = asyncio.run(_run())
        console.print(summary.as_text())
        if (
            summary.errors
            and summary.proteins_retrieved == 0
            and summary.publications_retrieved == 0
        ):
            raise typer.Exit(code=1)
    finally:
        session.close()


# -- proteins ----------------------------------------------------------------------------
@proteins_app.command("list")
def proteins_list(
    substrate: str | None = typer.Option(None, "--substrate", help="Filter by substrate."),
    limit: int = typer.Option(50, "--limit", min=1),
    offset: int = typer.Option(0, "--offset", min=0),
) -> None:
    """List stored proteins."""
    _, factory = _session_factory()
    with factory() as session:
        proteins = ProteinService(session).list(limit=limit, offset=offset, substrate=substrate)
        table = Table(title="Proteins")
        for col in ("Name", "UniProt", "PAZy ID", "Length", "Substrates", "Organism", "Verified"):
            table.add_column(col)
        for protein in proteins:
            subs = "; ".join(
                (a.substrate.abbreviation or a.substrate.name) if a.substrate else "?"
                for a in (protein.associations or [])
            )
            table.add_row(
                protein.name or "",
                protein.uniprot_accession or "",
                protein.source_id or "",
                str(protein.sequence_length or ""),
                subs,
                protein.organism.scientific_name if protein.organism else "",
                "" if protein.verified is None else str(protein.verified),
            )
    console.print(table)


@proteins_app.command("show")
def proteins_show(
    identifier: str = typer.Argument(
        ..., help="Internal id, UniProt accession, or PAZy source id."
    ),
    sequence: bool = typer.Option(False, "--sequence", help="Include the full sequence."),
) -> None:
    """Show one stored protein and its supporting literature."""
    _, factory = _session_factory()
    with factory() as session:
        service = ProteinService(session)
        try:
            protein = service.get(identifier)
        except NotFoundError:
            _fail(f"Protein not found: {identifier!r}")
            return
        console.print(f"[bold]{protein.name or protein.id}[/bold]")
        console.print(f"Internal ID: {protein.id}")
        console.print(f"UniProt accession: {protein.uniprot_accession or '-'}")
        console.print(f"Source: {protein.source}:{protein.source_id}")
        console.print(f"Sequence length: {protein.sequence_length or '-'}")
        console.print(f"Sequence MD5: {protein.sequence_md5 or '-'}")
        if protein.organism:
            console.print(f"Organism: {protein.organism.scientific_name}")
        if protein.associations:
            console.print("Substrates:")
            for assoc in protein.associations:
                sub = assoc.substrate
                label = (sub.abbreviation or sub.name) if sub else "?"
                note = " (oligomer-only)" if assoc.oligomer_only else ""
                console.print(f"  - {label}{note} [evidence={assoc.evidence_type}]")
        if protein.publications:
            console.print("Publications:")
            for pub in protein.publications:
                console.print(
                    f"  - {(pub.title or '')[:110]} (doi={pub.doi or '-'}, pmid={pub.pmid or '-'})"
                )
        if sequence:
            console.print(f"Sequence:\n{protein.sequence or ''}")


# -- evidence ------------------------------------------------------------------------------
@evidence_app.command("list")
def evidence_list(
    status: str | None = typer.Option(
        None, "--status", help="pending|accepted|rejected|requires_clarification"
    ),
    limit: int = typer.Option(50, "--limit", min=1),
    offset: int = typer.Option(0, "--offset", min=0),
) -> None:
    """List evidence claims."""
    _, factory = _session_factory()
    with factory() as session:
        claims = EvidenceRepository(session).list(limit=limit, offset=offset, review_status=status)
        table = Table(title="Evidence claims")
        for col in ("Claim ID", "Type", "Substrate", "Evidence", "Review", "Protein"):
            table.add_column(col)
        for claim in claims:
            table.add_row(
                claim.claim_id,
                claim.claim_type,
                claim.substrate_name or "",
                claim.evidence_type,
                claim.review_status,
                claim.protein_id or "",
            )
    console.print(table)


@evidence_app.command("review")
def evidence_review(
    claim_id: str = typer.Argument(..., help="Claim id (claim_...)."),
    status: str = typer.Option(..., "--status", help="accepted|rejected|requires_clarification"),
    note: str | None = typer.Option(None, "--note", help="Review note."),
) -> None:
    """Set the review status of an evidence claim."""
    try:
        new_status = ReviewStatus.from_label(status)
    except Exception:
        _fail(f"Invalid status {status!r}; use accepted, rejected, or requires_clarification.")
        return
    if new_status == ReviewStatus.PENDING:
        _fail("Review status must be accepted, rejected, or requires_clarification.")
    _, factory = _session_factory()
    with factory() as session:
        repo = EvidenceRepository(session)
        try:
            claim = repo.get_or_404(claim_id)
        except NotFoundError:
            _fail(f"Evidence claim not found: {claim_id!r}")
            return
        claim.review_status = new_status.value
        claim.review_note = note
        session.commit()
        console.print(f"Claim {claim.claim_id} -> {new_status.value}")


# -- datasets --------------------------------------------------------------------------------
@datasets_app.command("list")
def datasets_list() -> None:
    """List imported datasets and available exports."""
    _, factory = _session_factory()
    with factory() as session:
        rows = DatasetRepository(session).list()
        runs = IngestionRunRepository(session).list(limit=10, offset=0)
    table = Table(title="Imported datasets")
    for col in ("Name", "Source", "Version", "Records", "Assays", "Checksum"):
        table.add_column(col)
    for row in rows:
        table.add_row(
            row.name,
            row.source,
            row.version or "",
            str(row.record_count),
            str(row.assay_count),
            row.checksum[:16] + "…",
        )
    console.print(table)
    if runs:
        latest = runs[0]
        console.print(
            f"Recent ingestion runs: {len(runs)} "
            f"(latest source={latest.source}, status={latest.status})"
        )


@datasets_app.command("audit")
def datasets_audit() -> None:
    """Audit stored experimental data (counts + condition missingness)."""
    _, factory = _session_factory()
    with factory() as session:
        from enzyme_x.datasets.audit import audit_database

        summary = audit_database(session)
    console.print_json(data=summary)


@datasets_app.command("export")
def datasets_export(
    format: str = typer.Option("csv", "--format", help="csv or json."),
    table: str = typer.Option(
        "proteins",
        "--table",
        help="proteins|publications|experiments|evidence|organisms|substrates|all",
    ),
    output: Path | None = typer.Option(
        None, "--output", help="Output path (single-table exports)."
    ),
) -> None:
    """Export stored research data to CSV/JSON with a SHA-256 checksum."""
    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        try:
            result = export_dataset(
                session,
                table=table,
                format=format,
                output_path=output,
                settings_data_dir=settings.datasets_dir,
            )
        except EnzymeXError as exc:
            _fail(str(exc))
            return
    for file_info in result["files"]:
        console.print(
            f"Exported {file_info['table']} -> {file_info['path']} "
            f"({file_info['bytes']} bytes, sha256={file_info['checksum_sha256']})"
        )


@datasets_app.command("import-pazy-assays")
def datasets_import_pazy_assays(
    path: Path | None = typer.Argument(
        None, help="Local assay file (.json/.json.gz). Omit with --download."
    ),
    download: bool = typer.Option(
        False, "--download", help="Download the current PAZy assay dataset first."
    ),
) -> None:
    """Import the versioned PAZy assay dataset (experimental measurements)."""
    settings = _settings()
    _, factory = _session_factory(settings)
    session = factory()
    try:
        ingestion = IngestionService(session)
        if download:
            raw_path = settings.raw_dir / "pazy_polymer_assays.json.gz"

            async def _download() -> Path:
                from enzyme_x.sources.pazy.client import PAZyAdapter

                adapter = PAZyAdapter()
                adapter.client.settings = settings
                try:
                    return await adapter.download_assay_dataset(raw_path)
                finally:
                    await adapter.close()

            try:
                path = asyncio.run(_download())
            except EnzymeXError as exc:
                _fail(f"PAZy assay download failed: {exc}")
                return
        if path is None:
            _fail("Provide a file path or use --download.")
            return
        if not Path(path).exists():
            _fail(f"File not found: {path}")
            return
        result = PAZyAssayImporter(ingestion).import_file(Path(path))
        if result.get("status") != "completed":
            console.print("[yellow]Import failed (original file preserved):[/yellow]")
            console.print(str(result.get("validation")))
            raise typer.Exit(code=1)
        summary = result["ingestion"]
        console.print(
            f"PAZy assay import complete: retrieved={summary['records_retrieved']} "
            f"created={summary['records_created']} updated={summary['records_updated']} "
            f"skipped={summary['records_skipped']}"
        )
        console.print(f"Dataset checksum (sha256): {result['checksum']}")
    finally:
        session.close()


# -- database -----------------------------------------------------------------------------------
@database_app.command("status")
def database_status() -> None:
    """Show database URL, table counts, and migration status."""
    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        from sqlalchemy import func, select, text

        counts: dict[str, int] = {}
        from enzyme_x.database.models import (
            EvidenceClaim,
            Experiment,
            Protein,
            Publication,
        )

        for model, label in [
            (Protein, "proteins"),
            (Publication, "publications"),
            (Experiment, "experiments"),
            (EvidenceClaim, "evidence_claims"),
        ]:
            counts[label] = int(session.scalar(select(func.count()).select_from(model)) or 0)
        try:
            rows = session.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
            alembic_version = ", ".join(str(r) for r in rows) or "(none)"
        except Exception:  # noqa: BLE001
            alembic_version = "(not stamped - run enzyme-x init)"
            session.rollback()
    table = Table(title="Database status")
    table.add_column("Item")
    table.add_column("Value")
    table.add_row("Database URL", settings.resolved_database_url)
    table.add_row("Alembic version", alembic_version)
    for label, count in counts.items():
        table.add_row(label, str(count))
    console.print(table)


@database_app.command("integrity")
def database_integrity() -> None:
    """Run cross-table scientific data integrity checks (Phase 7)."""
    from enzyme_x.database.integrity import run_integrity_checks

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        report = run_integrity_checks(session, settings.data_dir)
    console.print_json(data=report)
    if report["status"] != "ok":
        _fail(f"{report['checks_failed']} integrity check(s) failed (see report).")


@database_app.command("backup")
def database_backup(
    dest: str = typer.Argument(..., help="Destination backup file path."),
) -> None:
    """Back up the database (SQLite online copy or pg_dump) + sidecar manifest."""
    from enzyme_x.database.backup import backup_database

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        manifest = backup_database(settings, Path(dest), session=session)
    console.print_json(data=manifest)


@database_app.command("restore")
def database_restore(
    src: str = typer.Argument(..., help="Backup file created by `database backup`."),
    yes: bool = typer.Option(False, "--yes", help="Required for PostgreSQL restores."),
) -> None:
    """Restore a database backup (SQLite keeps a safety copy; then smoke-checked)."""
    from enzyme_x.database.backup import restore_database

    settings = _settings()
    _, factory = _session_factory(settings)
    report = restore_database(settings, Path(src), confirm=yes, session_factory=factory)
    console.print_json(data=report)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Run the FastAPI server (uvicorn)."""
    import socket

    import uvicorn

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if probe.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", port)) == 0:  # noqa: S104
            _fail(
                f"port {port} on {host} is already in use",
                hint=(
                    "stop the other process, or pick another port: "
                    f"enzyme-x serve --port {port + 1}"
                ),
                code=3,
            )
    console.print(f"Enzyme-X API on http://{host}:{port}  (dashboard: make frontend)")
    try:
        uvicorn.run("enzyme_x.api.main:app", host=host, port=port, reload=False)
    except OSError as exc:
        _fail(
            f"the API server could not start: {exc}",
            hint="is the port taken, or is this host/port pair allowed by your network policy?",
            code=3,
        )


class _CliHarness:
    """The harness surface ``enzyme-x chat`` exposes, wired to the real services."""

    def __init__(self, settings: Settings) -> None:
        _, self._factory = create_engine_and_sessionmaker(settings)

    def approvals(self) -> dict[str, Any]:
        from enzyme_x.harness.production import approval_queue

        with self._factory() as session:
            return approval_queue(session)

    def approve(self, run_id: str, step_key: str, *, actor: str, rationale: str = "") -> Any:
        with self._factory() as session:
            return _harness_service(session).approve_step(
                run_id, step_key, actor=actor, rationale=rationale
            )

    def reject(self, run_id: str, step_key: str, *, actor: str, rationale: str = "") -> Any:
        with self._factory() as session:
            return _harness_service(session).reject_step(
                run_id, step_key, actor=actor, rationale=rationale
            )

    def runs(self, limit: int = 10) -> list[Any]:
        with self._factory() as session:
            return list(_harness_service(session).list_runs(limit=limit))


@app.command("chat")
def chat_command(
    objective: str | None = typer.Option(
        None,
        "--objective",
        help="One-shot: plan this objective and exit (works without a terminal).",
    ),
    approver: str | None = typer.Option(
        None, "--approver", help="Named human; with --objective, executes the plan."
    ),
    protein: str | None = typer.Option(None, "--protein", help="Protein identifier for context."),
    dataset: str | None = typer.Option(None, "--dataset", help="Dataset version id for context."),
    workload: str | None = typer.Option(None, "--workload", help="Registered HPC workload."),
    target: str | None = typer.Option(None, "--target", help="Endpoint or target key."),
    items: int = typer.Option(10, "--items", help="How many items a retrieval role may return."),
) -> None:
    """Interactive shell: say what you want, get a plan, approve it, watch it run.

    The same orchestrator as `enzyme-x workforce`, with the same rules: plain text only produces a
    plan, `/run` needs a named approver, and approvals of harness steps stay human decisions.
    """
    import shlex

    from enzyme_x.cli.shell import HELP_ROWS, Context, History, Shell, install_readline

    settings = _settings()
    shell = Shell(
        _workforce_service(),
        _CliHarness(settings),
        console,
        context=Context(
            protein=protein, dataset=dataset, workload=workload, target=target, items=items
        ),
        actor=approver,
    )

    if objective:
        for renderable in shell.dispatch(objective).renderables:
            console.print(renderable)
        if approver:
            for renderable in shell.dispatch(
                f"/run --approver {shlex.quote(approver)}"
            ).renderables:
                console.print(renderable)
        else:
            console.print("[dim]plan only — add --approver <your-name> to execute it[/dim]")
        return

    if not sys.stdin.isatty():
        _fail(
            "the chat shell needs an interactive terminal",
            hint=(
                'use one-shot mode instead: enzyme-x chat --objective "<what you want to know>" '
                "[--approver <you>]"
            ),
            code=3,
        )

    console.print(shell.banner())
    history = History(settings.data_dir / "chat_history.txt")
    install_readline(history, [row[0].split(" ")[0] for row in HELP_ROWS if row[0].startswith("/")])
    while True:
        try:
            line = input(shell.prompt_label())
        except EOFError:
            console.print("[dim]bye[/dim]")
            return
        except KeyboardInterrupt:
            console.print("[dim](Ctrl-D or /quit leaves)[/dim]")
            continue
        history.add(line)
        reply = shell.dispatch(line)
        for renderable in reply.renderables:
            console.print(renderable)
        if reply.needs_actor:
            # Plain input, no Rich styles: a styled prompt left the terminal in dim mode and every
            # later panel rendered faded. A slash command here is treated as a command, so typing
            # "/help" at the approval prompt does what the user meant.
            try:
                who = input("Approver (your name, recorded on the decision): ").strip()
                if who.startswith("/"):
                    for renderable in shell.dispatch(who).renderables:
                        console.print(renderable)
                    continue
            except EOFError:
                console.print("[dim]cancelled; nothing ran[/dim]")
                return
            except KeyboardInterrupt:
                console.print("[dim]cancelled; nothing ran[/dim]")
                continue
            if not who:
                console.print(
                    "[red]an approver name is required — nothing ran. "
                    "Decisions carry the name of an accountable human.[/red]"
                )
                continue
            quoted = shlex.quote(who)
            reply = shell.dispatch(f"{reply.needs_actor} --approver {quoted} --actor {quoted}")
            for renderable in reply.renderables:
                console.print(renderable)
        if reply.stop:
            console.print("[dim]bye[/dim]")
            return


def run_cli() -> None:
    """Entrypoint used by the ``enzyme-x`` console script.

    Failure policy, in order: an ``EnzymeXError`` prints its message and hint and exits with the
    class's code; ``Ctrl-C`` exits 130 without a traceback; anything else prints a short
    "unexpected error" line and *only* shows the traceback when ``ENZYME_X_DEBUG=1`` (or
    ``--log-level DEBUG``), so a crash never dumps internals at a new user by default.
    """

    import os

    debug = _debug_enabled() or os.environ.get("ENZYME_X_LOG_LEVEL", "").upper() == "DEBUG"
    try:
        app()
    except typer.Exit:
        raise
    except (typer.Abort, KeyboardInterrupt):
        typer.echo("Cancelled.", err=True)
        raise typer.Exit(code=130) from None
    except EnzymeXError as exc:
        payload = exc.error_payload()
        typer.echo(f"Error: {payload['message']}", err=True)
        if payload.get("hint"):
            typer.echo(f"Hint:  {payload['hint']}", err=True)
        if debug:
            typer.echo(f"Code:  {payload['code']}", err=True)
        raise typer.Exit(code=int(payload.get("exit_code") or 1)) from exc
    except Exception as exc:  # noqa: BLE001 - the last line of defence for a CLI
        if debug:
            raise
        typer.echo(
            f"Error: unexpected {type(exc).__name__}: {str(exc).strip().splitlines()[0][:300]}",
            err=True,
        )
        typer.echo(
            "Hint:  re-run with ENZYME_X_DEBUG=1 for the traceback, then report it with "
            "`enzyme-x doctor --json` attached.",
            err=True,
        )
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":  # pragma: no cover
    run_cli()


# -- protein intelligence (Phase 2) ---------------------------------------------------
def _guard_intelligence(func):  # type: ignore[no-untyped-def]
    """Convert service EnzymeXErrors into clean CLI failures (no tracebacks)."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
        from enzyme_x.core.exceptions import EnzymeXError

        try:
            return func(*args, **kwargs)
        except EnzymeXError as exc:
            _fail(str(exc))

    return wrapper


def _intelligence(session):  # type: ignore[no-untyped-def]
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    return ProteinIntelligenceService(session, settings=_settings())


@proteins_app.command("validate")
@_guard_intelligence
def proteins_validate(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    save: bool = typer.Option(True, "--save/--no-save"),
) -> None:
    """Validate a stored protein sequence (original is never modified)."""
    _, factory = _session_factory()
    with factory() as session:
        report = _intelligence(session).validate_protein(identifier, save=save)
    table = Table(title=f"Sequence validation: {identifier}")
    table.add_column("Field")
    table.add_column("Value")
    for key in ("status", "is_valid", "length", "sequence_sha256", "sequence_md5_phase1"):
        table.add_row(key, str(report.get(key)))
    table.add_row("errors", "; ".join(report.get("errors") or []) or "—")
    table.add_row("warnings", "; ".join(report.get("warnings") or []) or "—")
    console.print(table)


@proteins_app.command("analyze")
@_guard_intelligence
def proteins_analyze(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
) -> None:
    """Validate + extract physicochemical descriptors."""
    _, factory = _session_factory()
    with factory() as session:
        result = _intelligence(session).analyze_protein(identifier, save=True)
    typer.echo(
        f"features: {len(result['features'])} descriptors "
        f"(schema {result['feature_schema_version']}); "
        f"validation: {result['validation'].get('status')}"
    )


@proteins_app.command("profile")
@_guard_intelligence
def proteins_profile(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    output: str | None = typer.Option(None, "--output", help="Write JSON profile to this path."),
) -> None:
    """Show the consolidated protein-intelligence profile."""
    _, factory = _session_factory()
    with factory() as session:
        profile = _intelligence(session).get_profile(identifier)
    if output:
        from enzyme_x.protein_intelligence.consolidation.profile import export_profile_json

        info = export_profile_json(profile, output)
        typer.echo(f"wrote {info['path']} (sha256 {info['checksum_sha256']})")
    else:
        console.print_json(data=profile)


@features_app.command("extract")
@_guard_intelligence
def features_extract(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
) -> None:
    """Extract and persist physicochemical descriptors for a protein."""
    _, factory = _session_factory()
    with factory() as session:
        result = _intelligence(session).analyze_protein(identifier, save=True)
    table = Table(title=f"Descriptors: {identifier}")
    table.add_column("Feature")
    table.add_column("Category")
    table.add_column("Value")
    table.add_column("Unit")
    for feature in result["features"]:
        table.add_row(
            feature["name"],
            feature["category"],
            "null" if feature["value"] is None else str(feature["value"]),
            feature.get("unit") or "",
        )
    console.print(table)


@features_app.command("static")
@_guard_intelligence
def features_static(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    fixture: str = typer.Option(..., "--fixture", help="JSON file with explicit fixture inputs."),
    structure_id: str | None = typer.Option(None, "--structure-id"),
    save: bool = typer.Option(True, "--save/--no-save"),
    out: str | None = typer.Option(None, "--out", help="Write the result JSON here."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Extract static geometry/motifs from caller-supplied synthetic inputs.

    This command never downloads a structure or infers catalytic residues.  It
    is the offline fixture path for the WP2 builder/persistence wiring proof.
    """

    from enzyme_x.core.exceptions import DataValidationError

    try:
        payload = json.loads(Path(fixture).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataValidationError(f"could not read static fixture: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataValidationError("static fixture must be a JSON object")
    _, factory = _session_factory()
    with factory() as session:
        result = _intelligence(session).extract_static_geometry_features(
            identifier, payload, save=save, structure_id=structure_id
        )
    if out:
        Path(out).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    if as_json or not out:
        console.print_json(data=result)
    else:
        console.print(f"static feature result written to {out}")


@embeddings_app.command("models")
def embeddings_models() -> None:
    """List supported embedding models (registry only; nothing is downloaded)."""
    from enzyme_x.protein_intelligence.embeddings.registry import list_model_definitions

    table = Table(title="Embedding models")
    table.add_column("Name")
    table.add_column("Model id")
    table.add_column("Size")
    table.add_column("Licence")
    table.add_column("Implemented")
    for definition in list_model_definitions():
        table.add_row(
            definition["model_name"],
            definition["model_id"],
            definition.get("parameters", "—"),
            definition["licence"],
            "yes" if definition["implemented"] else "no",
        )
    console.print(table)


@embeddings_app.command("info")
def embeddings_info() -> None:
    """Show configured embedding model settings (no download, no load)."""
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

    settings = _settings()
    configured_name = EmbeddingModelConfig.from_settings(settings).model_name
    table = Table(title="Embedding configuration")
    table.add_column("Setting")
    table.add_column("Value")
    for key, value in (
        ("model_name", configured_name),
        ("model_id", settings.protein_model_id),
        ("revision", settings.protein_model_revision or "unpinned (resolved at first download)"),
        ("device", settings.protein_device),
        ("dtype", settings.protein_dtype),
        ("batch_size", settings.protein_batch_size),
        ("max_residues_per_window", settings.protein_max_residues_per_window),
        ("window_overlap", settings.protein_window_overlap),
        ("pooling", settings.protein_pooling),
        ("layer", settings.protein_layer or "final"),
        ("save_residue_embeddings", settings.protein_save_residue_embeddings),
        ("local_files_only", settings.protein_local_files_only),
        ("embeddings_dir", settings.embeddings_dir),
    ):
        table.add_row(key, str(value))
    console.print(table)


@embeddings_app.command("generate")
@_guard_intelligence
def embeddings_generate(
    identifiers: list[str] = typer.Argument([], help="Protein ids/accessions (repeatable)."),
    all_with_sequence: bool = typer.Option(
        False, "--all", help="Embed every protein with a sequence."
    ),
    model_name: str | None = typer.Option(None, "--model-name"),
    model_id: str | None = typer.Option(None, "--model-id"),
    revision: str | None = typer.Option(None, "--revision"),
    device: str | None = typer.Option(None, "--device"),
    dtype: str | None = typer.Option(None, "--dtype"),
    force: bool = typer.Option(False, "--force", help="Recompute even if cached."),
    saprot_tokens_file: str | None = typer.Option(
        None,
        "--saprot-tokens-file",
        help="TSV accession<TAB>3Di-tokens for SaProt models (overrides settings).",
    ),
) -> None:
    """Generate pooled embeddings (resumable, content-addressed cache)."""
    import asyncio

    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

    settings = _settings()
    config = EmbeddingModelConfig.from_settings(settings)
    updates: dict = {}
    if model_name:
        updates["model_name"] = model_name
    if model_id:
        updates["model_id"] = model_id
    if revision:
        updates["revision"] = revision
    if device:
        updates["device"] = device
    if dtype:
        updates["dtype"] = dtype
    if saprot_tokens_file:
        from enzyme_x.protein_intelligence.embeddings.saprot import load_tokens_file

        updates["structure_tokens_by_accession"] = load_tokens_file(Path(saprot_tokens_file))
    if updates:
        config = config.model_copy(update=updates)

    _, factory = _session_factory()
    with factory() as session:
        service = _intelligence(session)
        ids = list(identifiers)
        if all_with_sequence:
            ids = [p.id for p in service.proteins_with_sequences()]
        if not ids:
            raise typer.BadParameter("provide protein ids or --all")
        try:
            outcome = asyncio.run(_run_batch(service, ids, config, force))
        except EnzymeXError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(
            f"execution {outcome['execution_id']}: status={outcome['status']} "
            f"success={outcome['success_count']} "
            f"failed={outcome['failed_count']}/{outcome['input_count']}"
        )
        for error in outcome["errors"]:
            typer.echo(f"  failed: {error}", err=True)


async def _run_batch(service, ids, config, force):  # type: ignore[no-untyped-def]
    return service.generate_embeddings_batch(ids, config=config, force=force)


@embeddings_app.command("status")
@_guard_intelligence
def embeddings_status(
    protein_id: str | None = typer.Option(None, "--protein", help="Only this protein."),
) -> None:
    """Show embedding executions and (optionally) a protein's embeddings."""
    _, factory = _session_factory()
    with factory() as session:
        service = _intelligence(session)
        table = Table(title="Recent model executions")
        table.add_column("Execution")
        table.add_column("Model")
        table.add_column("Status")
        table.add_column("Success")
        table.add_column("Failed")
        table.add_column("Created")
        for row in service.list_executions(limit=20):
            table.add_row(
                row["id"][:8],
                row["model_name"],
                row["status"],
                str(row["success_count"]),
                str(row["failed_count"]),
                row["created_at"] or "",
            )
        console.print(table)
        if protein_id:
            service.get_protein(protein_id)
            rows = service.repo.embeddings_for(service.get_protein(protein_id).id)
            table2 = Table(title=f"Embeddings for {protein_id}")
            table2.add_column("Model")
            table2.add_column("Revision")
            table2.add_column("Dim")
            table2.add_column("Type")
            table2.add_column("Chunked")
            for row in rows:
                table2.add_row(
                    row.model_name,
                    row.model_revision or "—",
                    str(row.dimension),
                    row.model_type,
                    str(row.is_chunked),
                )
            console.print(table2)


@structures_app.command("search")
@_guard_intelligence
def structures_search(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    sources: str = typer.Option("rcsb,alphafold", "--sources"),
    sequence_search: bool = typer.Option(False, "--sequence-search"),
    limit: int = typer.Option(5, "--limit"),
) -> None:
    """Search RCSB PDB and/or AlphaFold DB (experimental vs predicted kept separate)."""
    import asyncio

    _, factory = _session_factory()
    with factory() as session:
        service = _intelligence(session)
        results = asyncio.run(
            service.search_structures(
                identifier,
                sources=tuple(s.strip() for s in sources.split(",") if s.strip()),
                include_sequence_search=sequence_search,
                limit=limit,
            )
        )
    table = Table(title=f"Structures for {identifier}")
    table.add_column("External id")
    table.add_column("Source")
    table.add_column("Class")
    table.add_column("Method")
    table.add_column("Resolution")
    table.add_column("Version")
    for row in results:
        table.add_row(
            row["external_id"],
            row["source"],
            row["classification"],
            row.get("experimental_method") or "—",
            "—" if row.get("resolution") is None else str(row["resolution"]),
            row.get("model_version") or "—",
        )
    console.print(table)


@structures_app.command("download")
@_guard_intelligence
def structures_download(
    identifier: str = typer.Argument(...),
    source: str = typer.Option(..., "--source", help="rcsb_pdb | alphafold_db"),
    external_id: str = typer.Option(..., "--external-id"),
    model_version: str | None = typer.Option(None, "--model-version"),
) -> None:
    """Download a structure coordinate file into the derived cache."""
    import asyncio

    _, factory = _session_factory()
    with factory() as session:
        result = asyncio.run(
            _intelligence(session).download_structure(
                identifier,
                source=source,
                external_id=external_id,
                model_version=model_version,
            )
        )
    typer.echo(
        f"downloaded {result['external_id']} ({result['classification']}) -> "
        f"{result['coordinate_path']} sha256={result['coordinate_checksum']}"
    )


@structures_app.command("analyze")
@_guard_intelligence
def structures_analyze(
    identifier: str = typer.Argument(...),
    source: str = typer.Option(..., "--source", help="rcsb_pdb | alphafold_db"),
    external_id: str = typer.Option(..., "--external-id"),
    model_version: str | None = typer.Option(None, "--model-version"),
) -> None:
    """Parse + align a downloaded structure; report coverage/confidence."""
    _, factory = _session_factory()
    with factory() as session:
        result = _intelligence(session).analyze_structure(
            identifier, source=source, external_id=external_id, model_version=model_version
        )
    table = Table(title=f"Structure analysis: {result['external_id']}")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("classification", result["classification"])
    table.add_row("best chain", result["best_chain"])
    table.add_row("coverage", f"{result['coverage']:.3f}")
    table.add_row("identical coverage", f"{result['identical_coverage']:.3f}")
    table.add_row("confidence kind", result["confidence_kind"])
    confidence = result["confidence"]
    if confidence.get("count"):
        table.add_row("confidence mean", f"{confidence['mean']:.2f}")
    table.add_row("note", confidence.get("note") or "—")
    console.print(table)


@structures_app.command("predict")
@_guard_intelligence
def structures_predict(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    engine: str = typer.Option(
        "openfold3",
        "--engine",
        help="Prediction engine: openfold3 | esmfold2 | esmfold2-fast | alphafold3",
    ),
    seeds: str | None = typer.Option(
        None, "--seeds", help="Comma-separated model seeds (e.g. 1,2); default 1"
    ),
    device: str | None = typer.Option(None, "--device", help="cuda | cpu (esmfold2)"),
    model_id: str | None = typer.Option(None, "--model-id", help="Checkpoint override (esmfold2)"),
    num_loops: int = typer.Option(20, "--num-loops", help="ESMFold2 trunk loops"),
    num_sampling_steps: int = typer.Option(100, "--num-sampling-steps"),
) -> None:
    """Predict a structure; registers it as predicted (never experimental).

    Engines are gated honestly: missing packages/weights/checkouts fail
    with install guidance instead of fabricated coordinates. Long jobs
    should run via HPC workers in production (see docs/hpc).
    """
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.protein_intelligence.structure_prediction import (
        predict_structure_alphafold3,
        predict_structure_esmfold2,
        predict_structure_openfold3,
    )

    parsed_seeds = _parse_seeds(seeds)
    settings = _settings()
    _, factory = _session_factory()
    with factory() as session:
        try:
            if engine == "openfold3":
                result = predict_structure_openfold3(
                    session, settings, identifier, seeds=parsed_seeds
                )
            elif engine in {"esmfold2", "esmfold2-fast"}:
                result = predict_structure_esmfold2(
                    session,
                    settings,
                    identifier,
                    variant=engine,
                    seeds=parsed_seeds,
                    num_loops=num_loops,
                    num_sampling_steps=num_sampling_steps,
                    device=device,
                    model_id=model_id,
                )
            elif engine == "alphafold3":
                result = predict_structure_alphafold3(
                    session, settings, identifier, seeds=parsed_seeds
                )
            else:
                raise typer.BadParameter(
                    f"unknown structure engine {engine!r}; available: "
                    "openfold3, esmfold2, esmfold2-fast, alphafold3"
                )
        except EnzymeXError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    typer.echo(
        f"predicted structure {result['external_id']} ({result['source']}, "
        f"{result['classification']}) -> {result['coordinate_path']} "
        f"sha256={result['coordinate_checksum']}"
    )
    if result.get("confidence"):
        typer.echo(f"confidence: {result['confidence']}")


def _parse_seeds(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return (1,)
    try:
        values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise typer.BadParameter(f"invalid --seeds value {raw!r}") from exc
    return values or (1,)


@interactions_app.command("predict")
@_guard_intelligence
def interactions_predict(
    identifier: str = typer.Argument(..., help="Target protein internal id or accession."),
    smiles: str | None = typer.Option(None, "--smiles", help="Ligand SMILES (protein-ligand run)."),
    partner_protein: str | None = typer.Option(
        None, "--partner-protein", help="Partner protein id/accession (protein-protein run)."
    ),
    use_msa_server: bool | None = typer.Option(
        None,
        "--use-msa-server/--no-msa-server",
        help="Build MSAs via the engine's server (network).",
    ),
    engine: str = typer.Option("boltz2", "--engine", help="Interaction engine: boltz2 | chai1"),
) -> None:
    """Predict an interaction hypothesis (computational, not measured binding)."""
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.protein_intelligence.interactions import predict_interaction

    if (smiles is None) == (partner_protein is None):
        raise typer.BadParameter("provide exactly one of --smiles or --partner-protein")
    settings = _settings()
    _, factory = _session_factory()
    with factory() as session:
        try:
            result = predict_interaction(
                session,
                settings,
                identifier,
                ligand_smiles=smiles,
                partner_identifier=partner_protein,
                use_msa_server=use_msa_server,
                engine=engine,
            )
        except EnzymeXError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    typer.echo(
        f"execution {result['execution_id']}: status={result['status']} "
        f"engine={result.get('engine', engine)}"
    )
    if result.get("structure_id"):
        typer.echo(f"predicted complex structure: {result['structure_id']}")
    affinity = result.get("affinity")
    if affinity:
        typer.echo(
            "affinity_pred_value (log10 IC50 uM): "
            f"{affinity.get('affinity_pred_value')} | "
            f"affinity_probability_binary: {affinity.get('affinity_probability_binary')}"
        )
    confidence = result.get("confidence") or {}
    if confidence:
        typer.echo(f"confidence: {confidence}")
    typer.echo("note: computational hypothesis, not experimental evidence")


# -- Sprint 2/3 model zoo ---------------------------------------------------------

models_app = typer.Typer(
    help="Foundation/structure/interaction model registry (honest availability probes)."
)
app.add_typer(models_app, name="models")


@models_app.command("list")
def models_list(
    family: str | None = typer.Option(None, "--family", help="Filter by family."),
    ready_only: bool = typer.Option(False, "--ready-only", help="Only locally usable models."),
) -> None:
    """List registered models with live (download-free) availability probes."""
    from enzyme_x.model_zoo.registry import list_model_cards, probe_model

    table = Table(title="Registered models (probes never download weights)")
    table.add_column("Key")
    table.add_column("Family")
    table.add_column("Status")
    table.add_column("Ready here")
    table.add_column("Weights licence")
    for card in list_model_cards(family=family):
        probe = probe_model(card.key)
        if ready_only and not probe["ready"]:
            continue
        table.add_row(
            card.key,
            card.family,
            card.status,
            "yes" if probe["ready"] else "no",
            (card.licence_weights or "—")[:48],
        )
    console.print(table)


@models_app.command("pins")
def models_pins(
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Show which embedding models have a pinned revision (WP1)."""
    from enzyme_x.protein_intelligence.embeddings.pinning import pin_status

    rows = pin_status()
    if as_json:
        console.print_json(data={"models": rows})
        return
    table = Table(title="Embedding model pins")
    table.add_column("Model")
    table.add_column("Pinned")
    table.add_column("Revision")
    table.add_column("Note", overflow="fold")
    for row in rows:
        table.add_row(
            row["model_id"],
            "[green]yes[/green]" if row["pinned"] else "[yellow]no[/yellow]",
            row["revision"] or "—",
            row["problem"] or row["note"] or "",
        )
    console.print(table)
    console.print(f"pin file: {rows[0]['pin_file'] if rows else 'configs/model_pins.json'}")


@models_app.command("pin")
def models_pin(
    model_id: str = typer.Argument(..., help="Hub model id, e.g. facebook/esm2_t30_150M_UR50D."),
    revision: str = typer.Option(
        ..., "--revision", help="Commit hash actually used (7–40 hex chars)."
    ),
    source: str = typer.Option(
        "manual", "--source", help="Where the hash came from (huggingface-cli, hub UI, run log)."
    ),
    note: str | None = typer.Option(None, "--note"),
) -> None:
    """Record a pinned revision in configs/model_pins.json."""
    from enzyme_x.protein_intelligence.embeddings.pinning import record_pin

    payload = record_pin(model_id, revision, source=source, note=note)
    console.print_json(data=payload["models"][model_id])


@models_app.command("show")
def models_show(
    key: str = typer.Argument(..., help="Model key (see `models list`)."),
) -> None:
    """Show the full card + probe for one model as JSON."""
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.model_zoo.registry import probe_model

    try:
        console.print_json(data=probe_model(key))
    except EnzymeXError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@models_app.command("probe")
def models_probe(
    key: str | None = typer.Argument(None, help="Model key; omit to probe all."),
) -> None:
    """Probe local availability (imports/executables/config) without downloads."""
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.model_zoo.registry import probe_all_models, probe_model

    try:
        if key:
            console.print_json(data=probe_model(key))
            return
        probes = probe_all_models()
    except EnzymeXError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    table = Table(title=f"Model probes ({len(probes)} registered)")
    table.add_column("Key")
    table.add_column("Deps")
    table.add_column("Configured")
    table.add_column("Ready")
    for probe in probes:
        table.add_row(
            probe["key"],
            "ok" if probe["deps_satisfied"] else "missing",
            "yes" if probe["configured"] else "no",
            "yes" if probe["ready"] else "no",
        )
    console.print(table)


@models_app.command("install-info")
def models_install_info(
    key: str = typer.Argument(..., help="Model key (see `models list`)."),
) -> None:
    """Print install/resource/licence guidance. Never downloads anything."""
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.model_zoo.registry import get_model_card

    card = get_model_card(key)
    if card is None:
        raise EnzymeXError(f"unknown model {key!r}")
    table = Table(title=f"Install info: {card.key} (no downloads performed)")
    table.add_column("Field")
    table.add_column("Value")
    for label, value in (
        ("name", card.name),
        ("family", card.family),
        ("status", card.status),
        ("checkpoint", card.checkpoint_id or "—"),
        ("code licence", card.licence_code or "—"),
        ("weights licence", card.licence_weights or "—"),
        ("licence status", card.licence_status),
        ("pip extra", card.pip_extra or "— (external tool/binary)"),
        ("install hint", card.install_hint or "—"),
        ("resource estimate", card.resource_estimate or "—"),
        ("access", card.access_mode or "—"),
        ("requires auth", f"{card.requires_auth} (env var: {card.auth_env_var or '—'})"),
        ("source", card.source_url or "—"),
        ("adapter", card.adapter_hint or "—"),
        ("notes", card.notes),
    ):
        table.add_row(label, str(value))
    console.print(table)


# -- BioNeMo NIM gateway (Milestone 5) --------------------------------------------


@models_app.command("nim-catalog")
def models_nim_catalog(
    integrated_only: bool = typer.Option(
        False, "--integrated-only", help="Only NIMs with a typed adapter."
    ),
) -> None:
    """Show the version-pinned NIM catalog (no network, no secrets)."""
    from enzyme_x.model_zoo.gateway.nim_catalog import list_nim_specs

    table = Table(title="BioNeMo NIM catalog (verified against official docs)")
    table.add_column("NIM key")
    table.add_column("Capability")
    table.add_column("Version")
    table.add_column("Endpoint")
    table.add_column("Status")
    table.add_column("Verified")
    for spec in list_nim_specs(integrated=True if integrated_only else None):
        status = (
            "api-only"
            if spec.integrated and spec.verification == "verified_docs"
            else ("evaluated-not-integrated" if not spec.integrated else spec.verification)
        )
        table.add_row(
            spec.key,
            spec.capability.value,
            spec.nim_version,
            spec.endpoint_path,
            status,
            spec.verified_on,
        )
    console.print(table)
    console.print("hosted deployments add the /v1 prefix; self-hosted ones do not")


@models_app.command("nim-health")
def models_nim_health(
    nim_key: str | None = typer.Argument(None, help="NIM key; omit to probe all configured."),
) -> None:
    """Probe NIM readiness endpoints and report configured/unavailable states."""
    from enzyme_x.model_zoo.gateway.service import ModelGateway

    gateway = ModelGateway()
    report = gateway.health([nim_key] if nim_key else None)
    table = Table(title=f"NIM readiness (profile {report['profile']})")
    table.add_column("NIM key")
    table.add_column("State")
    table.add_column("HTTP")
    table.add_column("Detail")
    for key, entry in sorted(report["deployments"].items()):
        table.add_row(
            key,
            entry.get("state", "unknown"),
            str(entry.get("http_status") or "—"),
            (entry.get("detail") or "")[:70],
        )
    console.print(table)


@models_app.command("nim-licences")
def models_nim_licences() -> None:
    """Show code/weight/service terms per NIM, including what is unverified."""
    from enzyme_x.model_zoo.gateway.licensing import licence_register

    register = licence_register()
    table = Table(title=f"NIM licence register (checked {register['register_date']})")
    table.add_column("NIM key")
    table.add_column("Status")
    table.add_column("Weights")
    table.add_column("Hosted free?")
    for row in register["rows"]:
        table.add_row(
            row["key"],
            row["status"],
            row["weights_licence"][:60],
            {True: "yes", False: "no", None: "n/a"}[row["hosted_is_free"]],
        )
    console.print(table)
    console.print(
        "hosted inference is metered under the NVIDIA API Trial Service Terms; "
        "unverified weight licences must be checked against the current model card"
    )


@models_app.command("nim-route")
def models_nim_route(
    capability: str = typer.Argument(
        ..., help="embedding | msa | structure | complex | candidate_generation"
    ),
    preference: str = typer.Option("local-first", "--preference"),
    scope: str | None = typer.Option(None, "--scope", help="Declared research scope, if any."),
) -> None:
    """Compare local vs NIM candidates for a capability and show the decision."""
    from dataclasses import replace

    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.model_zoo.gateway.capabilities import Capability
    from enzyme_x.model_zoo.gateway.router import Preference, RoutePolicy, RouteRequest
    from enzyme_x.model_zoo.gateway.service import ModelGateway

    try:
        wanted = Capability(capability)
    except ValueError as exc:
        raise EnzymeXError(f"unknown capability {capability!r}") from exc
    gateway = ModelGateway()
    try:
        chosen_preference = Preference(preference)
    except ValueError as exc:
        raise EnzymeXError(f"unknown preference {preference!r}") from exc
    policy = replace(RoutePolicy.from_settings(gateway.settings), preference=chosen_preference)
    request = RouteRequest(capability=wanted, scope=scope, inputs=frozenset({"sequence"}))
    rows = gateway.benchmark(request, policy)
    table = Table(title=f"Candidates for {wanted.value}")
    table.add_column("Candidate")
    table.add_column("Kind")
    table.add_column("Eligible")
    table.add_column("Reason")
    for row in rows:
        table.add_row(
            row["key"],
            f"{row['kind']}/{row.get('deployment_profile') or '—'}",
            "yes" if row["eligible"] else "no",
            (row.get("rejection") or {}).get("detail", "")[:60],
        )
    console.print(table)
    try:
        decision = gateway.decide(request, policy)
    except EnzymeXError as exc:
        typer.echo(f"no route: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    console.print(f"chosen: {decision.candidate.key} ({decision.candidate.kind})")
    for reason in decision.reasons:
        console.print(f"  - {reason}")


@structures_app.command("features")
@_guard_intelligence
def structures_features(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    source: str = typer.Option(
        ..., "--source", help="Structure source (e.g. rcsb_pdb, esmfold2_fast)"
    ),
    external_id: str = typer.Option(..., "--external-id"),
    model_version: str | None = typer.Option(None, "--model-version"),
    with_dssp: bool = typer.Option(False, "--dssp", help="Also run DSSP if available"),
    with_freesasa: bool = typer.Option(False, "--freesasa", help="Also run FreeSASA if available"),
) -> None:
    """Extract versioned structural features for one stored structure."""
    from enzyme_x.core.exceptions import EnzymeXError

    _, factory = _session_factory()
    with factory() as session:
        try:
            result = _intelligence(session).extract_structural_features(
                identifier,
                source=source,
                external_id=external_id,
                model_version=model_version,
                run_dssp=with_dssp,
                run_freesasa=with_freesasa,
            )
        except EnzymeXError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    table = Table(
        title=(
            f"Structural features ({result['source']}:{result['external_id']}, "
            f"{result['classification']}, confidence={result['confidence_kind']})"
        )
    )
    table.add_column("Descriptor")
    table.add_column("Value")
    for name, value in sorted((result["descriptor_values"] or {}).items()):
        if value is None:
            rendered = "—"
        elif isinstance(value, float):
            rendered = f"{value:.4g}"
        else:
            rendered = str(value)
        table.add_row(name, rendered)
    console.print(table)
    typer.echo(
        f"feature set {result['feature_set_id']} schema={result['feature_schema_version']} "
        f"descriptors={result['descriptor_count']} artifact={result['artifact_path']}"
    )
    for warning in result.get("warnings") or []:
        typer.echo(f"warning: {warning}", err=True)


@structures_app.command("foldseek")
@_guard_intelligence
def structures_foldseek(
    identifier: str = typer.Argument(..., help="Query protein internal id or accession."),
    source: str = typer.Option(..., "--source", help="Query structure source"),
    external_id: str = typer.Option(..., "--external-id", help="Query structure external id"),
    model_version: str | None = typer.Option(None, "--model-version"),
    target: str = typer.Option(..., "--target", help="Target PDB file or directory of PDBs"),
    limit: int = typer.Option(25, "--limit"),
) -> None:
    """Structural similarity search (Foldseek) of a stored structure."""
    from enzyme_x.core.exceptions import EnzymeXError
    from enzyme_x.protein_intelligence.structures.search import structural_search

    settings = _settings()
    _, factory = _session_factory()
    with factory() as session:
        try:
            resolved = _intelligence(session).resolve_structure_file(
                identifier,
                source=source,
                external_id=external_id,
                model_version=model_version,
            )
            search = structural_search(
                query_path=resolved["path"],
                target_path=target,
                settings=settings,
                limit=limit,
            )
        except EnzymeXError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    table = Table(title=f"Foldseek hits for {external_id} (structural similarity only)")
    table.add_column("Target")
    table.add_column("fident")
    table.add_column("alnlen")
    table.add_column("prob")
    table.add_column("evalue")
    table.add_column("bits")
    for hit in search["hits"]:
        table.add_row(
            str(hit["target"]),
            f"{hit['fident']:.2f}",
            str(hit["alnlen"]),
            f"{hit['prob']:.2f}",
            f"{hit['evalue']:.2g}",
            f"{hit['bits']:.1f}",
        )
    console.print(table)
    typer.echo(search["note"])


@intelligence_app.command("multimodal")
@_guard_intelligence
def intelligence_multimodal(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    output: str | None = typer.Option(None, "--output"),
) -> None:
    """Print (or write) the grouped multimodal profile as JSON."""
    _, factory = _session_factory()
    with factory() as session:
        profile = _intelligence(session).get_multimodal_profile(identifier)
    if output:
        from enzyme_x.protein_intelligence.consolidation.profile import export_profile_json

        info = export_profile_json(profile, output)
        typer.echo(f"wrote {info['path']} (sha256 {info['checksum_sha256']})")
    else:
        console.print_json(data=profile)


@structures_app.command("status")
@_guard_intelligence
def structures_status(
    protein_id: str | None = typer.Option(None, "--protein"),
) -> None:
    """Show stored structures (experimental and predicted listed separately)."""
    _, factory = _session_factory()
    with factory() as session:
        service = _intelligence(session)
        if protein_id:
            protein = service.get_protein(protein_id)
            rows = service.repo.structures_for(protein.id)
            title = f"Structures for {protein_id}"
        else:
            rows = []
            title = "Structures (use --protein to list)"
    table = Table(title=title)
    table.add_column("External id")
    table.add_column("Source")
    table.add_column("Class")
    table.add_column("Mapping")
    table.add_column("Coverage")
    for row in rows:
        table.add_row(
            row.external_id,
            row.source,
            row.classification,
            row.sequence_mapping_status,
            "—" if row.coverage is None else f"{row.coverage:.3f}",
        )
    console.print(table)


@intelligence_app.command("report")
@_guard_intelligence
def intelligence_report(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    output: str | None = typer.Option(None, "--output"),
) -> None:
    """Print (or write) the consolidated intelligence report as JSON."""
    _, factory = _session_factory()
    with factory() as session:
        profile = _intelligence(session).get_profile(identifier)
    if output:
        from enzyme_x.protein_intelligence.consolidation.profile import export_profile_json

        info = export_profile_json(profile, output)
        typer.echo(f"wrote {info['path']} (sha256 {info['checksum_sha256']})")
    else:
        console.print_json(data=profile)


@intelligence_app.command("export")
@_guard_intelligence
def intelligence_export(
    identifier: str = typer.Argument(..., help="Protein internal id or UniProt accession."),
    fmt: str = typer.Option("json", "--format", help="json | csv | npy"),
    output: str = typer.Option(..., "--output", help="Output file or directory."),
) -> None:
    """Export labelled profile artifacts (JSON/CSV descriptors or NPY embedding)."""
    from pathlib import Path

    _, factory = _session_factory()
    with factory() as session:
        service = _intelligence(session)
        settings = _settings()
        if fmt == "json":
            from enzyme_x.protein_intelligence.consolidation.profile import export_profile_json

            info = export_profile_json(service.get_profile(identifier), output)
            typer.echo(f"wrote {info['path']} sha256={info['checksum_sha256']}")
        elif fmt == "csv":
            from enzyme_x.protein_intelligence.consolidation.profile import export_descriptors_csv

            features = service.get_features(identifier)
            if not features:
                features_result = service.analyze_protein(identifier, save=True)
                from enzyme_x.protein_intelligence.features.physicochemical import FeatureValue

                features = [FeatureValue.model_validate(f) for f in features_result["features"]]
            info = export_descriptors_csv(features, output)
            typer.echo(
                f"wrote {info['path']} sha256={info['checksum_sha256']} "
                f"({info['descriptor_count']} descriptors)"
            )
        elif fmt == "npy":
            from enzyme_x.protein_intelligence.consolidation.profile import export_embedding_bundle

            protein = service.get_protein(identifier)
            rows = service.repo.embeddings_for(protein.id)
            if not rows:
                typer.echo(
                    "no embeddings stored for this protein (run embeddings generate first)",
                    err=True,
                )
                raise typer.Exit(code=1)
            record = {
                "id": rows[0].id,
                "protein_id": rows[0].protein_id,
                "sequence_sha256": rows[0].sequence_sha256,
                "model_name": rows[0].model_name,
                "model_id": rows[0].model_id,
                "model_revision": rows[0].model_revision,
                "tokenizer_revision": rows[0].tokenizer_revision,
                "dimension": rows[0].dimension,
                "pooling": rows[0].pooling,
                "layer_index": rows[0].layer_index,
                "dtype": rows[0].dtype,
                "model_type": rows[0].model_type,
                "artifact_path": rows[0].artifact_path,
                "artifact_checksum": rows[0].artifact_checksum,
            }
            info = export_embedding_bundle(record, settings.embeddings_dir, Path(output))
            typer.echo(f"wrote {info['pooled']} (+metadata.json)")
        else:
            raise typer.BadParameter(f"unsupported format {fmt!r}; use json, csv or npy")


# -- prediction / regression (Phase 3) -------------------------------------------------
prediction_app = typer.Typer(help="Regression modelling & prediction (Phase 3).")
app.add_typer(prediction_app, name="prediction")

hpc_app = typer.Typer(
    help="HPC engine: hardware, resources, jobs, workflows, benchmarks (Sprint 4)."
)
app.add_typer(hpc_app, name="hpc")
hpc_jobs_app = typer.Typer(help="Inspect/remove recorded HPC jobs.")
hpc_app.add_typer(hpc_jobs_app, name="jobs")
hpc_workflow_app = typer.Typer(help="Workflow (DAG) execution and status.")
hpc_app.add_typer(hpc_workflow_app, name="workflow")
hpc_agent_app = typer.Typer(
    help=(
        "Agent operations: registered workloads, estimates and approval-gated submission "
        "through the existing scheduler."
    )
)
hpc_app.add_typer(hpc_agent_app, name="agent")


# -- HPC engine (Sprint 4) ---------------------------------------------------


def _hpc_base_dirs() -> tuple[Path, Path, Path]:
    settings = _settings()
    base = settings.data_dir / "hpc"
    return base / "jobs", base / "tasks", base / "runs"


@hpc_app.command("hardware")
def hpc_hardware(json_output: bool = typer.Option(False, "--json", help="Emit JSON.")) -> None:
    """Report detected CPU/memory/GPU/scheduler/container resources."""
    from enzyme_x.hpc.hardware import discover_hardware

    report = discover_hardware()
    if json_output:
        typer.echo(json.dumps(report, indent=2, sort_keys=True, default=str))
        return
    console.print("[bold]Enzyme-X HPC hardware discovery[/bold]")
    cpu = report.get("cpu") or {}
    console.print(
        f"CPU: {cpu.get('model') or 'unknown'} | logical={cpu.get('logical_cores')} "
        f"physical={cpu.get('physical_cores')} (source: {cpu.get('physical_cores_source')}) "
        f"affinity={cpu.get('affinity_count')}"
    )
    memory = report.get("memory") or {}
    console.print(
        f"RAM total={memory.get('total_bytes')} available={memory.get('available_bytes')}"
    )
    gpus = report.get("gpus") or []
    console.print(f"GPUs visible: {len(gpus)}")
    for gpu in gpus:
        console.print(f"  - {gpu.get('name')} ({gpu.get('memory_mib')} MiB)")
    slurm = report.get("slurm") or {}
    console.print(
        f"Slurm: version={slurm.get('slurm_version') or 'not found'} "
        f"in_job={slurm.get('in_slurm_job')}"
    )
    console.print(f"Recommended profile: {report.get('recommended_profile')}")
    for unsupported in report.get("unsupported_requirements") or []:
        console.print(f"[yellow]Unsupported: {unsupported}[/yellow]")


@hpc_app.command("doctor")
def hpc_doctor() -> None:
    """Environment readiness checks with explicit remediation hints."""
    from enzyme_x.hpc.hardware import discover_hardware

    report = discover_hardware()
    table = Table(title="Enzyme-X HPC doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")

    def row(name: str, ok: bool, detail: str) -> None:
        table.add_row(name, "OK" if ok else "MISSING", detail)

    schedulers = report.get("schedulers") or {}
    row(
        "Slurm (sbatch)",
        bool(schedulers.get("sbatch")),
        str(schedulers.get("sbatch") or "not on PATH"),
    )
    row(
        "GPU (nvidia-smi)",
        bool(report.get("gpus")),
        f"{len(report.get('gpus') or [])} device(s) visible",
    )
    containers = report.get("containers") or {}
    row(
        "Container runtime",
        any(containers.values()),
        ", ".join(k for k, v in containers.items() if v) or "none (Apptainer recommended on HPC)",
    )
    tools = report.get("tools") or {}
    present = ", ".join(k for k, v in tools.items() if v) or "none"
    row("Bioinformatics tools", any(tools.values()), present)
    try:
        import optuna  # noqa: F401

        row("Optuna", True, optuna.__version__)
    except Exception:  # noqa: BLE001
        row("Optuna", False, "install the 'optuna' extra for hyperparameter optimisation")
    try:
        import sklearn  # noqa: F401

        row("scikit-learn", True, sklearn.__version__)
    except Exception:  # noqa: BLE001
        row("scikit-learn", False, "install the 'prediction' extra")
    console.print(table)
    console.print(f"Recommended profile: {report.get('recommended_profile')}")


@hpc_app.command("resources")
def hpc_resources(
    workload: str = typer.Option("embedding", "--workload", help="Workload type."),
    n_items: int = typer.Option(0, "--items", help="Number of items (proteins/tasks)."),
) -> None:
    """Resource-aware execution plan for a workload on this host."""
    from enzyme_x.hpc.resource_planner import WORKLOAD_TYPES, plan_workload

    if workload not in WORKLOAD_TYPES:
        _fail(f"unknown workload {workload!r}; choose from {list(WORKLOAD_TYPES)}")
    plan = plan_workload(workload, n_items=n_items)
    typer.echo(json.dumps(plan, indent=2, sort_keys=True, default=str))


@hpc_jobs_app.command("list")
def hpc_jobs_list(limit: int = typer.Option(20, "--limit")) -> None:
    """List recorded HPC jobs (newest first)."""
    from enzyme_x.hpc.jobs import JobStore

    jobs_dir, _, _ = _hpc_base_dirs()
    jobs = JobStore(jobs_dir).list(limit=limit)
    if not jobs:
        typer.echo("No HPC jobs recorded yet. Submit one via `enzyme-x hpc workflow run demo`.")
        return
    table = Table(title="HPC jobs")
    table.add_column("Job")
    table.add_column("Type")
    table.add_column("Status")
    table.add_column("Scheduler")
    for job in jobs:
        table.add_row(job.job_id, job.task_type, job.status, job.scheduler)
    console.print(table)


@hpc_jobs_app.command("inspect")
def hpc_jobs_inspect(job_id: str) -> None:
    """Show one job record and its task summary."""
    from enzyme_x.hpc.jobs import JobStore

    jobs_dir, _, _ = _hpc_base_dirs()
    record = JobStore(jobs_dir).load(job_id)
    if record is None:
        _fail(f"unknown job {job_id!r}")
    typer.echo(
        json.dumps(record.to_dict() if record else {}, indent=2, sort_keys=True, default=str)
    )


@hpc_jobs_app.command("cancel")
def hpc_jobs_cancel(job_id: str) -> None:
    """Cancel a queued local job or a Slurm job."""
    from enzyme_x.hpc.jobs import JobStore
    from enzyme_x.hpc.scheduler import LocalScheduler

    jobs_dir, tasks_dir, _ = _hpc_base_dirs()
    store = JobStore(jobs_dir)
    record = store.load(job_id)
    if record is None:
        _fail(f"unknown job {job_id!r}")
    scheduler = LocalScheduler(jobs_dir, tasks_dir)
    scheduler.store = store
    try:
        updated = scheduler.cancel(job_id)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
        return
    typer.echo(f"Job {updated.job_id} status={updated.status}")


@hpc_app.command("benchmark")
def hpc_benchmark(
    quick: bool = typer.Option(False, "--quick", help="Reduced workload sizes."),
    out: str | None = typer.Option(None, "--out", help="Report path (default hpc/reports/)."),
) -> None:
    """Run the measured local benchmark suite and persist the report."""
    from enzyme_x.hpc.benchmarks import run_benchmark_suite

    suite = run_benchmark_suite(quick=quick)
    settings = _settings()
    out_path = Path(out) if out else settings.data_dir / "hpc" / "reports" / "benchmark_suite.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(suite, indent=2, sort_keys=True, default=str), encoding="utf-8")
    for name, bench in (suite.get("benchmarks") or {}).items():
        typer.echo(f"{name}: {bench.get('status') or bench.get('workload')}")
    typer.echo(f"Report written to {out_path}")


@hpc_workflow_app.command("run")
def hpc_workflow_run(
    spec: str = typer.Argument("demo", help="'demo' or a path to a workflow JSON spec."),
) -> None:
    """Execute a workflow DAG locally (resumable; cached stages reused)."""
    from enzyme_x.hpc.scheduler import LocalScheduler
    from enzyme_x.hpc.workflow import WorkflowRunner, build_demo_workflow, build_research_workflow

    jobs_dir, tasks_dir, runs_dir = _hpc_base_dirs()
    if spec == "demo":
        workflow = build_demo_workflow()
    elif spec == "research":
        workflow = build_research_workflow()
    elif Path(spec).is_file():
        from enzyme_x.hpc.workflow import WorkflowSpec

        workflow = WorkflowSpec.from_dict(json.loads(Path(spec).read_text(encoding="utf-8")))
    else:
        _fail(f"unknown workflow spec {spec!r}; use 'demo', 'research', or a JSON path")
        return
    runner = WorkflowRunner(LocalScheduler(jobs_dir, tasks_dir), run_dir=runs_dir)
    manifest = runner.run(workflow)
    for name, stage in sorted((manifest.get("stages") or {}).items()):
        typer.echo(f"{name}: {stage.get('status')} (reused={stage.get('reused')})")
    typer.echo(f"Workflow {manifest.get('workflow_id')}: {manifest.get('status')}")
    if manifest.get("status") != "completed":
        raise typer.Exit(code=1)


@hpc_workflow_app.command("status")
def hpc_workflow_status(workflow_id: str) -> None:
    """Show the manifest of a previous workflow run."""
    from enzyme_x.hpc.scheduler import LocalScheduler
    from enzyme_x.hpc.workflow import WorkflowRunner

    jobs_dir, tasks_dir, runs_dir = _hpc_base_dirs()
    runner = WorkflowRunner(LocalScheduler(jobs_dir, tasks_dir), run_dir=runs_dir)
    manifest = runner.status(workflow_id)
    if manifest is None:
        _fail(f"no recorded run for workflow {workflow_id!r}")
    typer.echo(json.dumps(manifest, indent=2, sort_keys=True, default=str))


def _hpc_operations():  # type: ignore[no-untyped-def]
    from enzyme_x.hpc.operations import HpcOperationsService

    return HpcOperationsService(_settings())


def _emit_payload(payload: dict) -> None:  # type: ignore[type-arg]
    typer.echo(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _refused(exc: Exception) -> None:
    reason = getattr(exc, "reason", type(exc).__name__)
    _fail(f"{reason}: {exc}")
    raise typer.Exit(code=1)


# -- Specialist research workforce (Milestone 9) ------------------------------
workforce_app = typer.Typer(
    help=(
        "Plan, delegate, critique and synthesise a research objective across the eight "
        "specialist roles. Planning and reading are free; executing needs a named approver."
    )
)
app.add_typer(workforce_app, name="workforce")


def _workforce_service():  # type: ignore[no-untyped-def]
    """Service wired to the live MCP executor, so worker calls are audited and gated."""

    from enzyme_x.mcp.services_workforce import McpToolGateway
    from enzyme_x.workforce.service import WorkforceConfig, WorkforceService

    settings = _settings()
    registry = _mcp_registry()
    executor, access = _mcp_executor(registry, actor="cli-workforce", role="reviewer")
    return WorkforceService(
        WorkforceConfig.from_settings(settings),
        gateway=McpToolGateway(executor, access),
        registry=registry,
    )


def _workforce_fail(exc: Exception) -> None:
    reason = getattr(exc, "reason", type(exc).__name__)
    _fail(f"{reason}: {exc}")
    raise typer.Exit(code=1)


@workforce_app.command("roles")
def workforce_roles(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Show the eight roles, their bounded tools, schemas and evaluation tests."""
    roster = _workforce_service().roster()
    if json_output:
        _emit_payload(roster)
        return
    table = Table(title="Enzyme-X specialist roles")
    for column in ("Role", "Responsibility", "Tools", "Schema", "May approve"):
        table.add_column(column, overflow="fold")
    for role in roster["roles"]:
        table.add_row(
            role["role"],
            role["responsibility"],
            str(len(role["tools"])),
            role["output_schema"],
            "no",
        )
    console.print(table)
    console.print(
        "[dim]Every role is bounded and none may approve. Runs execute sequentially in DAG "
        "order; parallel groups describe safety, not speed.[/dim]"
    )


@workforce_app.command("plan")
def workforce_plan_command(
    objective: str = typer.Argument(..., help="The research objective."),
    target: str | None = typer.Option(None, "--target", help="Endpoint or target key."),
    protein: str | None = typer.Option(None, "--protein", help="Protein identifier."),
    dataset: str | None = typer.Option(None, "--dataset", help="Dataset version id."),
    workload: str | None = typer.Option(None, "--workload", help="Registered HPC workload."),
    items: int = typer.Option(10, "--items"),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Decompose the objective into delegations without executing anything."""
    from enzyme_x.workforce.delegation import plan_parallel_groups, plan_summary

    service = _workforce_service()
    try:
        plan = service.plan(
            objective,
            target_key=target,
            protein=protein,
            dataset_id=dataset,
            workload=workload,
            items=items,
        )
    except Exception as exc:  # noqa: BLE001 - a refusal is reported, not hidden
        _workforce_fail(exc)
        return
    summary = plan_summary(plan, plan_parallel_groups(plan.delegations))
    if json_output:
        _emit_payload(summary)
        return
    console.print(f"[bold]Run {summary['run_id']}[/bold]: {summary['objective']}")
    for delegation in plan.delegations:
        console.print(
            f"  {delegation.task_id} [{delegation.role.value}] -> {delegation.output_schema}"
        )
    console.print(f"Parallel groups: {summary['groups']} (max {summary['max_parallel']})")
    for item in summary["serialised"]:
        console.print(f"  serialised: {item}")
    for item in summary["skipped_roles"]:
        console.print(f"  [dim]skipped: {item}[/dim]")


@workforce_app.command("run")
def workforce_run_command(
    objective: str = typer.Argument(..., help="The research objective."),
    approval: str = typer.Option(..., "--approver", help="Named human approving the run."),
    target: str | None = typer.Option(None, "--target"),
    protein: str | None = typer.Option(None, "--protein"),
    dataset: str | None = typer.Option(None, "--dataset"),
    workload: str | None = typer.Option(None, "--workload"),
    items: int = typer.Option(10, "--items"),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Execute a run: delegate, execute, critique and synthesise."""
    service = _workforce_service()
    try:
        record = service.run(
            objective,
            approval=approval,
            target_key=target,
            protein=protein,
            dataset_id=dataset,
            workload=workload,
            items=items,
        )
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    if json_output:
        _emit_payload(
            {
                "run": json.loads(record.model_dump_json()),
                "synthesis": json.loads(record.synthesis.model_dump_json())
                if record.synthesis
                else None,
            }
        )
        return
    _print_workforce_run(record)


@workforce_app.command("status")
def workforce_status_command(
    run_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Show one run's state, tasks, approvals and critique verdict."""
    try:
        record = _workforce_service().view(run_id)
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    if json_output:
        _emit_payload(json.loads(record.model_dump_json()))
        return
    _print_workforce_run(record)


@workforce_app.command("resume")
def workforce_resume_command(run_id: str = typer.Argument(...)) -> None:
    """Continue a paused run without repeating completed tasks."""
    try:
        record = _workforce_service().resume(run_id)
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    _print_workforce_run(record)


@workforce_app.command("cancel")
def workforce_cancel_command(
    run_id: str = typer.Argument(...),
    reason: str = typer.Option("", "--reason"),
    actor: str = typer.Option("operator", "--actor"),
) -> None:
    """Stop starting new tasks; completed work stays on the record."""
    try:
        record = _workforce_service().cancel(run_id, reason=reason, actor=actor)
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    _print_workforce_run(record)


@workforce_app.command("reports")
def workforce_reports_command(
    run_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Print every worker report: answer, evidence, limitations and confidence."""
    try:
        reports = _workforce_service().reports(run_id)
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    if json_output:
        _emit_payload({"reports": [json.loads(report.model_dump_json()) for report in reports]})
        return
    for report in reports:
        console.print(f"[bold]{report.task_id}[/bold] ({report.role.value}) {report.status.value}")
        console.print(f"  {report.answer}")
        console.print(
            f"  confidence {report.confidence:.2f} ({report.confidence_source}); "
            f"evidence {', '.join(report.evidence_ids) or 'none'}; "
            f"executions {', '.join(report.tool_execution_ids) or 'none'}"
        )
        for limitation in report.limitations:
            console.print(f"  [yellow]limitation:[/yellow] {limitation}")
        if report.recommended_next_action:
            console.print(f"  next: {report.recommended_next_action}")


@workforce_app.command("synthesis")
def workforce_synthesis_command(
    run_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Print the synthesis with its evidence, contradictions and open questions."""
    try:
        synthesis = _workforce_service().synthesis(run_id)
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    if synthesis is None:
        _fail("this run has no synthesis yet")
        raise typer.Exit(code=1)
    if json_output:
        _emit_payload(json.loads(synthesis.model_dump_json()))
        return
    for claim in synthesis.claims:
        console.print(f"- [{claim.claim_class}] {claim.statement}")
        console.print(
            f"  evidence {', '.join(claim.evidence_ids) or 'none'} | "
            f"support {', '.join(claim.support)} | confidence {claim.confidence:.2f}"
        )
    console.print(
        f"contradictions: {', '.join(synthesis.contradictions) or 'none'} | "
        f"open questions: {', '.join(synthesis.open_questions) or 'none'}"
    )
    for item in synthesis.not_done:
        console.print(f"[yellow]not done:[/yellow] {item}")
    console.print(f"confidence {synthesis.confidence:.2f} ({synthesis.confidence_basis})")


@workforce_app.command("critique")
def workforce_critique_command(
    run_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Print the independent audit of a run."""
    try:
        critique = _workforce_service().view(run_id).critique
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    if critique is None:
        _fail("this run has no critique yet")
        raise typer.Exit(code=1)
    if json_output:
        _emit_payload(json.loads(critique.model_dump_json()))
        return
    console.print(f"verdict: [bold]{critique.verdict}[/bold]")
    for finding in critique.findings:
        console.print(
            f"- [{finding.severity}] {finding.code}: {finding.subject} — {finding.message}"
        )
    for item in critique.blocking:
        console.print(f"[red]blocking:[/red] {item}")


@workforce_app.command("memory")
def workforce_memory_command(
    search: str | None = typer.Option(None, "--search", help="Substring of the statement."),
    protein: str | None = typer.Option(None, "--protein"),
    target: str | None = typer.Option(None, "--target"),
    fact_key: str | None = typer.Option(None, "--fact-key"),
    contradictions: bool = typer.Option(False, "--contradictions", help="List contradictions."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Search project research memory, or list the contradictions it holds."""
    service = _workforce_service()
    if contradictions:
        groups = service.contradictions()
        if json_output:
            _emit_payload(groups)
            return
        if not groups:
            console.print("no contradictions on record")
            return
        for group in groups:
            console.print(f"[bold]{group['fact_key']}[/bold]")
            for position in group["positions"]:
                console.print(
                    f"  - {position['statement']} "
                    f"({position.get('value')} {position.get('unit') or ''}) "
                    f"[dim]{position['status']}[/dim] {position['evidence_ids']}"
                )
        return
    keys = {
        name: value
        for name, value in {"protein": protein, "target": target, "fact_key": fact_key}.items()
        if value
    }
    records = service.memory_search(keys=keys, text=search)
    if json_output:
        _emit_payload({"records": [json.loads(record.model_dump_json()) for record in records]})
        return
    if not records:
        console.print("no memory records matched")
        return
    for record in records:
        console.print(
            f"- [{record.status.value}] {record.record_id}: {record.statement} "
            f"[dim]evidence {record.evidence_ids or 'none'} run {record.run_id or 'none'}[/dim]"
        )


@workforce_app.command("approve-memory")
def workforce_approve_memory_command(
    record_id: str = typer.Argument(...),
    approver: str = typer.Option(..., "--approver", help="Named human approving the record."),
    note: str = typer.Option("", "--note"),
) -> None:
    """Promote a proposed fact to reviewed memory (never by its producer)."""
    try:
        view = _workforce_service().approve_memory(record_id, approver=approver, note=note)
    except Exception as exc:  # noqa: BLE001
        _workforce_fail(exc)
        return
    _emit_payload(json.loads(view.model_dump_json()))


def _print_workforce_run(record) -> None:  # type: ignore[no-untyped-def]
    console.print(f"[bold]{record.run_id}[/bold] {record.state.value}: {record.objective}")
    for node in record.nodes:
        console.print(f"  {node.task_id} [{node.role.value}] {node.state.value}")
    if record.critique:
        console.print(
            f"critique: [bold]{record.critique.verdict}[/bold] "
            f"({len(record.critique.findings)} findings)"
        )
        for item in record.critique.blocking[:5]:
            console.print(f"  [red]blocking:[/red] {item}")
    if record.synthesis:
        console.print(
            f"synthesis: {len(record.synthesis.claims)} claims, "
            f"confidence {record.synthesis.confidence:.2f}"
        )
    for item in record.limitations:
        console.print(f"  [yellow]limitation:[/yellow] {item}")


@hpc_agent_app.command("workloads")
def hpc_agent_workloads() -> None:
    """List the registered workload catalogue (keys, parameters, bounds, software)."""
    from enzyme_x.hpc.operations.workloads import catalogue

    _emit_payload(catalogue())


@hpc_agent_app.command("readiness")
def hpc_agent_readiness() -> None:
    """Which registered workloads this deployment can run right now, and why not."""
    from enzyme_x.hpc.operations import HpcOperationError

    try:
        _emit_payload(_hpc_operations().inspect_readiness().to_payload())
    except HpcOperationError as exc:
        _refused(exc)


@hpc_agent_app.command("estimate")
def hpc_agent_estimate(
    workload: str = typer.Argument(..., help="Registered workload key."),
    items: int = typer.Option(1, "--items", help="Number of items to process."),
    sequence_length: int | None = typer.Option(None, "--sequence-length", help="Residues."),
    precision: str = typer.Option("fp32", "--precision", help="fp32|fp16|bf16|int8."),
    batch_size: int | None = typer.Option(None, "--batch-size"),
) -> None:
    """Estimate CPU/RAM/GPU/VRAM/time for a registered workload (labelled as an estimate)."""
    from enzyme_x.hpc.operations import HpcOperationError

    try:
        outcome = _hpc_operations().estimate_resources(
            workload,
            items=items,
            sequence_length=sequence_length,
            precision=precision,
            batch_size=batch_size,
        )
    except HpcOperationError as exc:
        _refused(exc)
        return
    _emit_payload(outcome.to_payload())


@hpc_agent_app.command("plan")
def hpc_agent_plan(
    workloads: list[str] = typer.Argument(..., help="Ordered workload keys."),
    items: int = typer.Option(1, "--items"),
    sequence_length: int | None = typer.Option(None, "--sequence-length"),
) -> None:
    """Plan an ordered pipeline without submitting anything."""
    from enzyme_x.hpc.operations import HpcOperationError

    try:
        outcome = _hpc_operations().plan_workflow(
            list(workloads), items=items, sequence_length=sequence_length
        )
    except HpcOperationError as exc:
        _refused(exc)
        return
    _emit_payload(outcome.to_payload())


@hpc_agent_app.command("submit")
def hpc_agent_submit(
    workload: str = typer.Argument(..., help="Registered workload key."),
    params: str = typer.Option("{}", "--params", help="JSON object of declared parameters."),
    items: int = typer.Option(1, "--items"),
    sequence_length: int | None = typer.Option(None, "--sequence-length"),
    precision: str = typer.Option("fp32", "--precision"),
    input_file: list[str] = typer.Option(
        [], "--input", help="Declared input as name=path (repeatable)."
    ),
    approver: str | None = typer.Option(None, "--approver", help="Named human approving it."),
    reference: str | None = typer.Option(None, "--reference", help="Where it is recorded."),
    rationale: str | None = typer.Option(None, "--rationale"),
    session_id: str | None = typer.Option(None, "--session"),
    scheduler: str | None = typer.Option(None, "--scheduler", help="auto|local|slurm|remote."),
    no_wait: bool = typer.Option(False, "--no-wait", help="Queue and return immediately."),
) -> None:
    """Submit a registered workload after approval and budget checks."""
    from enzyme_x.hpc.operations import HpcOperationError
    from enzyme_x.hpc.operations.policy import ApprovalInput

    try:
        values = json.loads(params)
    except json.JSONDecodeError:
        _fail("--params must be a JSON object")
        raise typer.Exit(code=2) from None
    if not isinstance(values, dict):
        _fail("--params must be a JSON object")
        raise typer.Exit(code=2)
    inputs: dict[str, str] = {}
    for item in input_file:
        name, _, path = item.partition("=")
        if not name or not path:
            _fail(f"--input expects name=path, got {item!r}")
            raise typer.Exit(code=2)
        inputs[name] = path
    approval = (
        ApprovalInput(approved=True, approver=approver, reference=reference, rationale=rationale)
        if approver
        else None
    )
    try:
        outcome = _hpc_operations().submit_job(
            workload,
            params=values,
            items=items,
            sequence_length=sequence_length,
            precision=precision,
            inputs=inputs,
            approval=approval,
            session_id=session_id,
            scheduler=scheduler,
            wait=False if no_wait else None,
        )
    except HpcOperationError as exc:
        _refused(exc)
        return
    _emit_payload(outcome.to_payload())


@hpc_agent_app.command("status")
def hpc_agent_status(job_id: str = typer.Argument(...)) -> None:
    """Show one job record, refreshed from its scheduler where possible."""
    from enzyme_x.hpc.operations import HpcOperationError

    try:
        _emit_payload(_hpc_operations().get_job_status(job_id).to_payload())
    except HpcOperationError as exc:
        _refused(exc)


@hpc_agent_app.command("cancel")
def hpc_agent_cancel(job_id: str = typer.Argument(...)) -> None:
    """Cancel a queued or running job."""
    from enzyme_x.hpc.operations import HpcOperationError

    try:
        _emit_payload(_hpc_operations().cancel_job(job_id).to_payload())
    except HpcOperationError as exc:
        _refused(exc)


@hpc_agent_app.command("resume")
def hpc_agent_resume(
    job_id: str = typer.Argument(...),
    approver: str = typer.Option(..., "--approver", help="Named human approving the resume."),
    reference: str | None = typer.Option(None, "--reference"),
) -> None:
    """Resume a failed or cancelled job of a checkpointing workload."""
    from enzyme_x.hpc.operations import HpcOperationError
    from enzyme_x.hpc.operations.policy import ApprovalInput

    try:
        outcome = _hpc_operations().resume_job(
            job_id, approval=ApprovalInput(approved=True, approver=approver, reference=reference)
        )
    except HpcOperationError as exc:
        _refused(exc)
        return
    _emit_payload(outcome.to_payload())


@hpc_agent_app.command("manifest")
def hpc_agent_manifest(job_id: str = typer.Argument(...)) -> None:
    """Export the reproducibility manifest of a finished job."""
    from enzyme_x.hpc.operations import HpcOperationError

    try:
        _emit_payload(_hpc_operations().export_reproducibility_manifest(job_id).to_payload())
    except HpcOperationError as exc:
        _refused(exc)


prediction_data_app = typer.Typer(help="Experimental dataset engine (Phase 3).")
prediction_app.add_typer(prediction_data_app, name="data")

prediction_models_app = typer.Typer(help="Model registry & champion models (Phase 3).")
prediction_app.add_typer(prediction_models_app, name="models")

experiments_app = typer.Typer(help="Experiment registry: manifests, comparison, replay (Sprint 5).")
app.add_typer(experiments_app, name="experiments")


def _guard_prediction(func):  # type: ignore[no-untyped-def]
    """Convert service EnzymeXErrors into clean CLI failures (no tracebacks)."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
        from enzyme_x.core.exceptions import EnzymeXError

        try:
            return func(*args, **kwargs)
        except EnzymeXError as exc:
            _fail(str(exc))

    return wrapper


def _prediction(session):  # type: ignore[no-untyped-def]
    from enzyme_x.prediction.service import PredictionService

    return PredictionService(session, settings=_settings())


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [part.strip() for part in value.split(",") if part.strip()]
    return items or None


@prediction_app.command("targets")
@_guard_prediction
def prediction_targets() -> None:
    """List registered prediction targets (code registry synced to DB)."""
    _, factory = _session_factory()
    with factory() as session:
        targets = _prediction(session).register_targets()
    table = Table(title="Prediction targets")
    table.add_column("Target key")
    table.add_column("Name")
    table.add_column("Dimension")
    table.add_column("Canonical unit")
    table.add_column("Enabled")
    for target in targets:
        table.add_row(
            target["target_key"],
            target["name"],
            target["dimension"],
            target["canonical_unit"],
            "yes" if target["enabled"] else "no",
        )
    console.print(table)


@prediction_app.command("audit")
@_guard_prediction
def prediction_audit() -> None:
    """Audit stored experimental data for modelling readiness (read-only)."""
    _, factory = _session_factory()
    with factory() as session:
        report = _prediction(session).audit()
    console.print_json(data=report)


@prediction_data_app.command("import-pazy")
@_guard_prediction
def prediction_data_import_pazy() -> None:
    """Download the latest PAZy assay archive (checksum-verified) and import it."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).import_pazy()
    console.print_json(data=result)


@prediction_data_app.command("build")
@_guard_prediction
def prediction_data_build(
    target: str = typer.Option(..., "--target", help="Target key, e.g. pet_mass_loss."),
    aggregation: str = typer.Option("median", "--aggregation", help="median | mean | first."),
    embedding_model: str | None = typer.Option(
        None, "--embedding-model", help="Cached Phase 2 embedding model_name to attach."
    ),
) -> None:
    """Build a versioned modelling dataset for one target from stored experiments."""
    _, factory = _session_factory()
    with factory() as session:
        summary = _prediction(session).build_dataset(
            target, aggregation=aggregation, embedding_model_name=embedding_model
        )
    console.print_json(data=summary)


@prediction_app.command("controls")
def prediction_controls(
    out: str | None = typer.Option(None, "--out", help="Write the report JSON here."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
    seed: int = typer.Option(42, "--seed"),
    n_sims: int = typer.Option(10, "--n-sims", help="Simulations per point of the power curve."),
    proteins: int = typer.Option(41, "--proteins", help="Proteins in the simulated design."),
    publications: int = typer.Option(31, "--publications"),
    blocks_per_protein: int = typer.Option(5, "--blocks-per-protein"),
) -> None:
    """Positive/negative controls, recovery curve and power analysis (WP5, synthetic)."""
    from enzyme_x.prediction.evaluation.controls import GroupedDesign, run_control_suite

    design = GroupedDesign(
        n_proteins=proteins,
        n_publications=publications,
        blocks_per_protein=blocks_per_protein,
    )
    report = run_control_suite(design=design, seed=seed, n_sims=n_sims)
    if out:
        Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"report written to {out}")
    if as_json:
        console.print_json(data=report)
        return
    positive = report["positive_control"]
    negative = report["negative_control"]
    console.print("[bold]WP5 controls[/bold] (synthetic data — pipeline sensitivity, not enzymes)")
    console.print(
        f"design  {design.n_proteins} proteins · {design.n_publications} publications · "
        f"{design.blocks_per_protein} blocks/protein -> {report['design']['n_observations']} obs"
    )
    console.print(
        f"positive control  {'[green]pass[/green]' if positive['passed'] else '[red]FAIL[/red]'} "
        f"rho={positive['recovered_within_block_spearman']:.3f} "
        f"p={positive['permutation'].get('p_value')} (planted {positive['planted_signal']})"
    )
    console.print(
        f"negative control  {'[green]pass[/green]' if negative['passed'] else '[red]FAIL[/red]'} "
        f"rho={negative['metrics']['within_block_spearman']['value']:.3f} "
        f"R2={negative['metrics']['r2']:.3f}"
    )
    table = Table(title="Sensitivity vs feature width (planted signal)")
    table.add_column("embedding dim")
    table.add_column("proteins/dim")
    table.add_column("within-block rho")
    table.add_column("recovered")
    for row in report["recovery_by_embedding_dim"]:
        table.add_row(
            str(row["embedding_dim"]),
            str(row["proteins_per_dim"]),
            f"{row['within_block_spearman']:.3f}",
            f"{row['recovered_fraction']:.2f}",
        )
    console.print(table)
    power = report["power_analysis"]
    console.print(
        "power to detect rho="
        f"{power['effect']} at {power['target_power']:.0%}: "
        + ", ".join(f"n={row['n_proteins']}:{row['power']:.2f}" for row in power["curve"])
    )
    console.print(f"verdict: {report['verdict']}")
    if not (positive["passed"] and negative["passed"]):
        raise typer.Exit(code=1)


@prediction_data_app.command("variant-audit")
@_guard_prediction
def prediction_data_variant_audit(
    out: str | None = typer.Option(None, "--out", help="Write the report JSON here."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Decide whether T2 (within-family variant ranking) is feasible (WP3 gate)."""
    from enzyme_x.database.models import Experiment, Protein
    from enzyme_x.prediction.data.feasibility import variant_audit

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        proteins = session.query(Protein).all()
        sequences = {
            protein.id: str(protein.sequence or "") for protein in proteins if protein.sequence
        }
        publications: dict[str, set[str]] = {}
        for protein_id, publication_id in (
            session.query(Experiment.protein_id, Experiment.publication_id)
            .filter(Experiment.publication_id.isnot(None))
            .distinct()
            .all()
        ):
            publications.setdefault(str(protein_id), set()).add(str(publication_id))
        report = variant_audit(sequences, publications_by_protein=publications)
    if out:
        Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"report written to {out}")
    if as_json:
        console.print_json(data=report)
        return
    console.print(f"T2 feasibility: [bold]{report['decision']}[/bold]")
    console.print(
        f"proteins {report['proteins']} · families {report['families_total']} · "
        f"qualifying parents {report['qualifying_parents']} · "
        f"variant pairs {report['variant_pairs_available']} · "
        f"publications {report['publications_covered']}"
    )
    for reason in report.get("reasons", []):
        console.print(f"  [yellow]not met[/yellow]: {reason}")
    for family in report["families"][:10]:
        console.print(
            f"  {family['parent'][:16]:<16} members {family['members']:>3} · "
            f"variants {family['variants']:>3} · publications {family['variant_publications']:>2}"
        )


@prediction_data_app.command("endpoint-audit")
@_guard_prediction
def prediction_data_endpoint_audit(
    out: str | None = typer.Option(None, "--out", help="Write the report JSON here."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
    limit: int = typer.Option(40, "--limit", help="Rows shown in the text table."),
) -> None:
    """Audit stored experiments by endpoint string, dimension and target (WP2)."""
    from enzyme_x.prediction.data.endpoint_audit import audit_endpoints, render

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        report = audit_endpoints(session)
    if out:
        Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"report written to {out}")
    if as_json:
        console.print_json(data=report)
        return
    typer.echo(render(report, limit=limit))
    if out:
        console.print(f"[dim]full table: {out}[/dim]")


@prediction_data_app.command("export-artifacts")
@_guard_prediction
def prediction_data_export_artifacts(
    dataset_id: str = typer.Argument(..., help="PredictionDataset id."),
    out: str = typer.Option(..., "--out", help="Directory for the bundle."),
    table_format: str = typer.Option("parquet", "--table-format", help="parquet | csv."),
    include_embeddings: bool = typer.Option(
        True, "--include-embeddings/--no-embeddings", help="Export the embedding block."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the manifest as JSON."),
) -> None:
    """Export a dataset as versioned, checksummed files (WP1 protocol)."""
    from enzyme_x.reproducibility.artifacts import export_dataset_artifacts

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        manifest = export_dataset_artifacts(
            session,
            settings,
            dataset_id,
            Path(out),
            table_format=table_format,
            include_embeddings=include_embeddings,
        )
    if as_json:
        console.print_json(data=manifest)
        return
    console.print(
        f"[green]exported[/green] {manifest['dataset']['target_key']} "
        f"v{manifest['dataset']['version']} -> {out} "
        f"({manifest['counts']['observations']} observations, {manifest['table_format']})"
    )
    for entry in manifest["files"]:
        console.print(
            f"  {entry['name']:<24} {entry['bytes']:>9} B  sha256 {entry['sha256'][:16]}…"
        )
    console.print(
        f"  manifest.json            checksums of the above; git {manifest['git_commit'][:12]}"
    )


@prediction_data_app.command("verify-artifacts")
def prediction_data_verify_artifacts(
    path: str = typer.Argument(..., help="Bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Re-check every checksum in an artifact bundle. Never repairs."""
    from enzyme_x.reproducibility.artifacts import verify_artifacts

    report = verify_artifacts(Path(path))
    if as_json:
        console.print_json(data=report)
    else:
        for entry in report["files"]:
            mark = "[green]ok[/green]" if entry["sha256_matches"] else "[red]MISMATCH[/red]"
            console.print(f"{mark:<18} {entry['name']:<24} {entry['bytes']:>9} B")
        for issue in report["issues"]:
            console.print(f"[red]{issue}[/red]")
        console.print(
            "[green]bundle verified[/green]" if report["ok"] else "[red]bundle failed[/red]"
        )
    if not report["ok"]:
        raise typer.Exit(code=1)


@prediction_data_app.command("list")
@_guard_prediction
def prediction_data_list(
    target: str | None = typer.Option(None, "--target"),
) -> None:
    """List built prediction datasets."""
    _, factory = _session_factory()
    with factory() as session:
        datasets = _prediction(session).list_datasets(target)
    table = Table(title="Prediction datasets")
    table.add_column("Id")
    table.add_column("Target")
    table.add_column("Version")
    table.add_column("Status")
    table.add_column("Obs")
    table.add_column("Proteins")
    table.add_column("Publications")
    for row in datasets:
        table.add_row(
            row["id"],
            row["target_key"],
            str(row["version"]),
            row["status"],
            str(row["observation_count"]),
            str(row["protein_count"]),
            str(row["publication_count"]),
        )
    console.print(table)


@prediction_data_app.command("show")
@_guard_prediction
def prediction_data_show(dataset_id: str) -> None:
    """Show one dataset's eligibility, exclusions and provenance summary."""
    _, factory = _session_factory()
    with factory() as session:
        summary = _prediction(session).get_dataset(dataset_id)
    console.print_json(data=summary)


@prediction_app.command("train")
@_guard_prediction
def prediction_train(
    target: str = typer.Option(..., "--target"),
    dataset_id: str | None = typer.Option(None, "--dataset-id"),
    dataset_version: int | None = typer.Option(None, "--dataset-version"),
    models: str | None = typer.Option(None, "--models", help="Comma-separated model keys."),
    configs: str | None = typer.Option(None, "--configs", help="Comma-separated config ids A-H."),
    strategy: str = typer.Option("sequence_cluster", "--strategy"),
    transform: str = typer.Option(
        "auto",
        "--target-transform",
        "--transform",
        help="auto | identity | log1p; auto uses the target registry default.",
    ),
    seed: int | None = typer.Option(None, "--seed"),
    locked_test_fraction: float = typer.Option(0.0, "--locked-test-fraction"),
    evaluate_locked_test: bool = typer.Option(False, "--evaluate-locked-test"),
) -> None:
    """Train/evaluate regressors with leakage-safe CV; every run is retained."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).train_runs(
            target_key=target,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            model_keys=_split_csv(models),
            feature_config_ids=_split_csv(configs),
            split_strategy=strategy,
            target_transform=transform,
            seed=seed,
            locked_test_fraction=locked_test_fraction,
            evaluate_locked_test=evaluate_locked_test,
        )
    if result.get("status") == "not_eligible":
        typer.echo(f"NOT ELIGIBLE: {result.get('reasons')}")
        raise typer.Exit(code=1)
    table = Table(title=f"Training runs ({target})")
    table.add_column("Model")
    table.add_column("Config")
    table.add_column("Strategy")
    table.add_column("Status")
    table.add_column("RMSE (OOF)")
    table.add_column("MAE (OOF)")
    table.add_column("R² (OOF)")
    for run in result.get("runs", []):
        oof = run.get("oof_metrics") or {}
        table.add_row(
            run["model_key"],
            run["feature_config_id"],
            run["split_strategy"],
            run["status"],
            "—" if oof.get("rmse") is None else f"{oof['rmse']:.4g}",
            "—" if oof.get("mae") is None else f"{oof['mae']:.4g}",
            "—" if oof.get("r2") is None else f"{oof['r2']:.3f}",
        )
    console.print(table)
    for warning in result.get("warnings", []):
        typer.echo(f"warning: {warning}", err=True)


@prediction_app.command("bundle")
@_guard_intelligence
def prediction_bundle_cmd(
    run_id: str = typer.Argument(..., help="Training run id."),
    out: str | None = typer.Option(None, "--out", help="Write bundle JSON to this file."),
) -> None:
    """Export a reproducibility bundle for a training run (Phase 7)."""
    from enzyme_x.reproducibility.bundle import build_run_bundle

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        bundle = build_run_bundle(session, settings, run_id)
        if out:
            Path(out).write_text(json.dumps(bundle, indent=2), encoding="utf-8")
            console.print(f"Bundle written to {out}")
    if not out:
        console.print_json(data=bundle)


@prediction_app.command("replay-check")
@_guard_intelligence
def prediction_replay_check_cmd(
    run_id: str = typer.Argument(..., help="Training run id."),
) -> None:
    """Verify a run's dataset/artifact references still resolve (replay check)."""
    from enzyme_x.reproducibility.bundle import build_run_bundle, verify_run_bundle

    settings = _settings()
    _, factory = _session_factory(settings)
    with factory() as session:
        bundle = build_run_bundle(session, settings, run_id)
        report = verify_run_bundle(session, settings, bundle)
    console.print_json(data=report)
    if not report["replayable"]:
        _fail("replay check issues: " + "; ".join(report["issues"]))


@prediction_app.command("runs")
@_guard_prediction
def prediction_runs(
    target: str | None = typer.Option(None, "--target"),
    limit: int = typer.Option(50, "--limit"),
) -> None:
    """List retained training runs (including failures)."""
    _, factory = _session_factory()
    with factory() as session:
        runs = _prediction(session).list_runs(target, limit=limit)
    table = Table(title="Training runs")
    table.add_column("Run id")
    table.add_column("Target")
    table.add_column("Model")
    table.add_column("Config")
    table.add_column("Strategy")
    table.add_column("Status")
    for run in runs:
        table.add_row(
            run["id"][:13],
            run["target_key"],
            run["model_key"],
            run["feature_config_id"],
            run["split_strategy"],
            run["status"] + (f" ({run['error']})" if run.get("error") else ""),
        )
    console.print(table)


@prediction_app.command("optimize")
@_guard_prediction
def prediction_optimize(
    target: str = typer.Option("tpa_release", "--target"),
    model: str = typer.Option("ridge", "--model"),
    n_trials: int = typer.Option(12, "--trials"),
    seed: int | None = typer.Option(None, "--seed"),
    strategy: str = typer.Option("sequence_cluster", "--strategy"),
    locked_test_fraction: float = typer.Option(0.2, "--locked-fraction"),
) -> None:
    """Optuna hyperparameter search on training rows only (locked test excluded)."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).optimize(
            target,
            model,
            n_trials=n_trials,
            seed=seed,
            strategy=strategy,
            locked_test_fraction=locked_test_fraction,
        )
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@prediction_app.command("compare")
@_guard_prediction
def prediction_compare(run_a: str, run_b: str) -> None:
    """Equivalence-checked comparison of two training runs."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).compare_runs(run_a, run_b)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@prediction_app.command("leakage-audit")
@_guard_prediction
def prediction_leakage_audit(
    target: str = typer.Option("tpa_release", "--target"),
    strategy: str = typer.Option("sequence_cluster", "--strategy"),
) -> None:
    """Automated leakage audit for a built target dataset."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).leakage_audit(target, strategy=strategy)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@prediction_app.command("uncertainty-audit")
@_guard_prediction
def prediction_uncertainty_audit(run_id: str) -> None:
    """Coverage/method audit from a run's stored OOF predictions."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).uncertainty_audit(run_id)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@prediction_app.command("benchmark")
@_guard_prediction
def prediction_benchmark(
    target: str = typer.Option("tpa_release", "--target"),
    strategy: str = typer.Option("sequence_cluster", "--strategy"),
    n_splits: int = typer.Option(3, "--splits"),
) -> None:
    """Same-protocol model comparison table for a target dataset."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).benchmark_models(target, strategy=strategy, n_splits=n_splits)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@prediction_app.command("ablation")
@_guard_prediction
def prediction_ablation(
    target: str = typer.Option("tpa_release", "--target"),
) -> None:
    """Feature-block ablation summary (delegates to the Sprint 2/3 harness)."""
    import importlib.util

    settings = _settings()
    script = Path(__file__).resolve().parents[3] / "scripts" / "multimodal_ablation.py"
    if not script.is_file():
        _fail(f"ablation harness not found at {script}")
    spec = importlib.util.spec_from_file_location("multimodal_ablation_cli", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, factory = _session_factory(settings)
    with factory() as session:
        result = module.evaluate_target(session, settings, target)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@experiments_app.command("list")
@_guard_prediction
def experiments_list(
    target: str | None = typer.Option(None, "--target"),
    limit: int = typer.Option(50, "--limit"),
) -> None:
    """List training-run experiments with identities."""
    _, factory = _session_factory()
    with factory() as session:
        runs = _prediction(session).list_runs(target, limit=limit)
    typer.echo(json.dumps(runs, indent=2, sort_keys=True, default=str))


@experiments_app.command("compare")
@_guard_prediction
def experiments_compare(run_a: str, run_b: str) -> None:
    """Equivalence-checked comparison (champion promotion is protocol-bound)."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).compare_runs(run_a, run_b)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@experiments_app.command("show")
@_guard_prediction
def experiments_show(run_id: str) -> None:
    """Sealed unified experiment manifest for one run."""
    _, factory = _session_factory()
    with factory() as session:
        manifest = _prediction(session).experiment_manifest(run_id)
    typer.echo(json.dumps(manifest, indent=2, sort_keys=True, default=str))


@experiments_app.command("replay")
@_guard_prediction
def experiments_replay(run_id: str) -> None:
    """Re-execute a recorded run's exact configuration on its dataset version.

    Replay refuses when the dataset version/checksum has moved: silent
    retraining on different data would forge reproducibility evidence.
    """
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).replay_run(run_id)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@prediction_models_app.command("list")
@_guard_prediction
def prediction_models_list(
    target: str | None = typer.Option(None, "--target"),
    status: str | None = typer.Option(None, "--status"),
) -> None:
    """List registered models."""
    _, factory = _session_factory()
    with factory() as session:
        models = _prediction(session).list_models(target, status=status)
    table = Table(title="Registered models")
    table.add_column("Model key")
    table.add_column("Target")
    table.add_column("Version")
    table.add_column("Status")
    table.add_column("Source model")
    table.add_column("Config")
    for model in models:
        table.add_row(
            model["model_key"],
            model["target_key"],
            str(model["version"]),
            model["status"],
            model.get("source_model_key") or "—",
            model.get("feature_config_id") or "—",
        )
    console.print(table)


@prediction_models_app.command("show")
@_guard_prediction
def prediction_models_show(model_id: str) -> None:
    """Show one registered model's manifest (without the full domain reference)."""
    _, factory = _session_factory()
    with factory() as session:
        summary = _prediction(session).get_model(model_id)
    console.print_json(data=summary)


@prediction_models_app.command("champion")
@_guard_prediction
def prediction_models_champion(
    target: str = typer.Option(..., "--target"),
    metric: str = typer.Option(
        "rmse", "--metric", help="rmse | mae | median_absolute_error | r2 | spearman."
    ),
) -> None:
    """Register + promote the best leakage-safe run as champion for a target."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).select_champion(target, metric=metric)
    console.print_json(data=result)


@prediction_models_app.command("promote")
@_guard_prediction
def prediction_models_promote(model_id: str) -> None:
    """Promote an existing registered model to champion (previous archived)."""
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).promote_model(model_id)
    console.print_json(data=result)


@prediction_models_app.command("predict")
@_guard_prediction
def prediction_models_predict(
    model_id: str = typer.Argument(..., help="Registered model id or model_key."),
    protein: str = typer.Option(..., "--protein", help="Protein id or UniProt accession."),
    temperature_c: float | None = typer.Option(None, "--temperature-c"),
    ph: float | None = typer.Option(None, "--ph"),
    duration_hours: float | None = typer.Option(None, "--duration-hours"),
    duration_value: float | None = typer.Option(None, "--duration-value"),
    duration_unit: str | None = typer.Option(None, "--duration-unit"),
    enzyme_value: float | None = typer.Option(None, "--enzyme-value"),
    enzyme_unit: str | None = typer.Option(None, "--enzyme-unit"),
    assay_method: str | None = typer.Option(None, "--assay-method"),
    material_category: str | None = typer.Option(None, "--material-category"),
) -> None:
    """Predict with a registered model; prints interval + applicability domain."""
    conditions: dict = {}
    for key, value in {
        "temperature_c": temperature_c,
        "ph": ph,
        "duration_hours": duration_hours,
        "duration_value": duration_value,
        "duration_unit": duration_unit,
        "enzyme_loading_value": enzyme_value,
        "enzyme_loading_unit": enzyme_unit,
        "assay_method": assay_method,
        "material_category": material_category,
    }.items():
        if value is not None:
            conditions[key] = value
    _, factory = _session_factory()
    with factory() as session:
        result = _prediction(session).predict(
            protein_id=protein, model_id=model_id, conditions=conditions
        )
    console.print_json(data=result)


# -- autonomous research (Phase 4) -----------------------------------------------------
def _research_orchestrator(session):  # type: ignore[no-untyped-def]
    from enzyme_x.research.orchestrator import ResearchOrchestrator

    return ResearchOrchestrator(session, settings=_settings())


def _guard_research(func):  # type: ignore[no-untyped-def]
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
        from enzyme_x.core.exceptions import EnzymeXError

        try:
            return func(*args, **kwargs)
        except EnzymeXError as exc:
            _fail(str(exc))

    return wrapper


@research_app.command("start")
@_guard_research
def research_start(
    objective: str = typer.Argument(..., help="Research objective statement."),
    iterations: int | None = typer.Option(
        None, "--iterations", min=1, help="Max EGIR iterations (default from settings)."
    ),
    llm: bool = typer.Option(
        False, "--llm", help="Enable configured LLM providers (default: deterministic)."
    ),
) -> None:
    """Start and run a new autonomous-research session."""
    _, factory = _session_factory()
    with factory() as session:
        orchestrator = _research_orchestrator(session)
        created = orchestrator.create_session(objective, config={"enabled": llm})
        console.print(f"Session {created.id} created (llm_enabled={created.llm_enabled}).")
        finished = orchestrator.run(created.id, max_iterations=iterations)
        console.print_json(data=orchestrator.session_summary(finished.id))


@research_app.command("run")
@_guard_research
def research_run(
    session_id: str = typer.Argument(...),
    iterations: int | None = typer.Option(None, "--iterations", min=1),
) -> None:
    """Resume/run an existing research session (completed steps are skipped)."""
    _, factory = _session_factory()
    with factory() as session:
        orchestrator = _research_orchestrator(session)
        finished = orchestrator.run(session_id, max_iterations=iterations)
        console.print_json(data=orchestrator.session_summary(finished.id))


@research_app.command("status")
@_guard_research
def research_status(session_id: str = typer.Argument(...)) -> None:
    """Print a research-session summary as JSON."""
    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=_research_orchestrator(session).session_summary(session_id))


@research_app.command("sessions")
@_guard_research
def research_sessions(
    limit: int = typer.Option(20, "--limit", min=1),
    offset: int = typer.Option(0, "--offset", min=0),
) -> None:
    """List research sessions."""
    from enzyme_x.database.repositories import ResearchRepository

    _, factory = _session_factory()
    with factory() as session:
        rows = ResearchRepository(session).list_sessions(limit=limit, offset=offset)
    table = Table(title="Research sessions")
    for col in ("Session", "Status", "Iteration", "Objective"):
        table.add_column(col)
    for row in rows:
        table.add_row(row.id, row.status, str(row.current_iteration), (row.objective or "")[:80])
    console.print(table)


@research_app.command("gaps")
@_guard_research
def research_gaps(session_id: str = typer.Argument(...)) -> None:
    """List knowledge gaps for a session."""
    from enzyme_x.database.repositories import ResearchRepository

    _, factory = _session_factory()
    with factory() as session:
        rows = ResearchRepository(session).gaps_for(session_id, limit=100)
    table = Table(title="Knowledge gaps")
    for col in ("Priority", "Score", "Category", "Status", "Title"):
        table.add_column(col)
    for row in rows:
        table.add_row(
            row.priority, f"{row.priority_score:.2f}", row.category, row.status, row.title
        )
    console.print(table)


@research_app.command("questions")
@_guard_research
def research_questions(session_id: str = typer.Argument(...)) -> None:
    """List research questions for a session."""
    from enzyme_x.database.repositories import ResearchRepository

    _, factory = _session_factory()
    with factory() as session:
        rows = ResearchRepository(session).questions_for(session_id, limit=100)
    table = Table(title="Research questions")
    for col in ("Priority", "Status", "Question"):
        table.add_column(col)
    for row in rows:
        table.add_row(row.priority, row.status, (row.question or "")[:100])
    console.print(table)


@research_app.command("hypotheses")
@_guard_research
def research_hypotheses_cmd(session_id: str = typer.Argument(...)) -> None:
    """List hypotheses for a session."""
    from enzyme_x.database.repositories import ResearchRepository

    _, factory = _session_factory()
    with factory() as session:
        rows = ResearchRepository(session).hypotheses_for(session_id, limit=100)
    table = Table(title="Hypotheses (not discoveries)")
    for col in ("Status", "Confidence", "Statement"):
        table.add_column(col)
    for row in rows:
        table.add_row(row.status, row.confidence, (row.statement or "")[:100])
    console.print(table)


@research_app.command("claims")
@_guard_research
def research_claims(
    session_id: str | None = typer.Argument(None, help="Session id (omit for all sessions)."),
    status: str | None = typer.Option(None, "--status"),
    review_status: str | None = typer.Option(None, "--review-status"),
    limit: int = typer.Option(50, "--limit", min=1),
) -> None:
    """List candidate research claims (staged, unverified by default)."""
    from enzyme_x.database.repositories import ResearchRepository

    _, factory = _session_factory()
    with factory() as session:
        rows = ResearchRepository(session).claims_for(
            session_id, status=status, review_status=review_status, limit=limit
        )
    table = Table(title="Candidate claims")
    for col in ("Claim", "Status", "Review", "Endpoint", "Value", "Unit"):
        table.add_column(col)
    for row in rows:
        table.add_row(
            row.id,
            row.status,
            row.review_status,
            str(row.endpoint or ""),
            "" if row.value is None else str(row.value),
            str(row.unit or ""),
        )
    console.print(table)


@research_app.command("review")
@_guard_research
def research_review(
    claim_id: str = typer.Argument(...),
    action: str = typer.Option(
        ...,
        "--action",
        help="accepted|rejected|needs_clarification|contradictory|deferred",
    ),
    reviewer: str = typer.Option("local-reviewer", "--reviewer"),
    reason: str = typer.Option("", "--reason"),
) -> None:
    """Record a human review decision on a candidate claim."""
    from enzyme_x.research.governance import review_claim

    _, factory = _session_factory()
    with factory() as session:
        review = review_claim(session, claim_id, reviewer=reviewer, action=action, rationale=reason)
    console.print(f"Review recorded: claim {claim_id} -> {action} (review {review.id}).")


@research_app.command("apply")
@_guard_research
def research_apply(
    claim_id: str = typer.Argument(...),
    actor: str = typer.Option("local-reviewer", "--actor"),
) -> None:
    """Apply a verified+approved candidate claim as a trusted experiment."""
    from enzyme_x.research.governance import apply_claim

    _, factory = _session_factory()
    with factory() as session:
        experiment = apply_claim(session, claim_id, actor=actor)
    console.print(f"Experiment {experiment.id} created from claim {claim_id}.")


@research_app.command("rollback")
@_guard_research
def research_rollback(
    claim_id: str = typer.Argument(...),
    actor: str = typer.Option("local-reviewer", "--actor"),
    reason: str = typer.Option("", "--reason"),
) -> None:
    """Rollback an applied claim (archives the experiment, never deletes)."""
    from enzyme_x.research.governance import rollback_claim

    _, factory = _session_factory()
    with factory() as session:
        result = rollback_claim(session, claim_id, actor=actor, rationale=reason)
    console.print_json(data=result)


@research_app.command("promote")
@_guard_research
def research_promote(
    model_id: str = typer.Argument(..., help="Registered model id to promote to champion."),
    actor: str = typer.Option("local-reviewer", "--actor"),
) -> None:
    """Manually promote a registered model to champion (human decision)."""
    from enzyme_x.research.governance import promote_model_manual

    _, factory = _session_factory()
    with factory() as session:
        model = promote_model_manual(session, model_id, actor=actor)
    console.print(f"Model {model.model_key} ({model.id}) is now champion for {model.target_key}.")


@research_app.command("promote-auto")
@_guard_research
def research_promote_auto(
    session_id: str = typer.Argument(..., help="Session to attribute the decision to."),
) -> None:
    """Evaluate champion-promotion policy (human review unless configured)."""
    from enzyme_x.research.governance import maybe_promote_champion

    _, factory = _session_factory()
    with factory() as session:
        result = maybe_promote_champion(session, settings=_settings(), session_id=session_id)
    console.print_json(data=result)


@research_app.command("cancel")
@_guard_research
def research_cancel(
    session_id: str = typer.Argument(...),
    reason: str = typer.Option("", "--reason"),
) -> None:
    """Cancel a research session."""
    _, factory = _session_factory()
    with factory() as session:
        row = _research_orchestrator(session).cancel_session(session_id, reason=reason)
    console.print(f"Session {row.id} cancelled ({row.status}).")


@research_app.command("report")
@_guard_research
def research_report(session_id: str = typer.Argument(...)) -> None:
    """Print the full session report (indicators, iterations, synthesis)."""
    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=_research_orchestrator(session).session_summary(session_id))


# -- autonomous research workflows (Milestone 10) ------------------------------
def _workflow_service(session):  # type: ignore[no-untyped-def]
    """Workflow service wired to the live MCP gateway, so delegated calls are audited."""

    from enzyme_x.mcp.services_workforce import McpToolGateway
    from enzyme_x.workflow.service import ResearchWorkflowService
    from enzyme_x.workforce.service import WorkforceConfig, WorkforceService

    settings = _settings()
    registry = _mcp_registry()
    executor, access = _mcp_executor(registry, actor="cli-workflow", role="reviewer")
    gateway = McpToolGateway(executor, access)
    workforce = WorkforceService(
        WorkforceConfig.from_settings(settings), gateway=gateway, registry=registry
    )
    return ResearchWorkflowService(session, settings, workforce=workforce, gateway=gateway)


def _parse_pairs(values: list[str] | None, *, what: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in values or []:
        key, _, value = item.partition("=")
        if not key or not value:
            _fail(f"{what} must be given as key=value, got {item!r}")
        parsed[key] = value
    return parsed


@research_workflow_app.command("list")
def research_workflow_list(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """List the ten reusable workflows with their stages and approvals."""
    _, factory = _session_factory()
    with factory() as session:
        payload = _workflow_service(session).workflows()
    if json_output:
        _emit_payload(payload)
        return
    table = Table(title="Research workflows")
    for column in ("Key", "Stages", "Requires", "Approvals"):
        table.add_column(column, overflow="fold")
    for item in payload["items"]:
        table.add_row(
            item["key"],
            str(len(item["stages"])),
            ", ".join(item["requires"]) or "-",
            ", ".join(item["approvals"]) or "-",
        )
    console.print(table)
    console.print(f"[dim]default: {payload['default']}[/dim]")


@research_workflow_app.command("show")
def research_workflow_show(
    key: str = typer.Argument(..., help="Workflow key, e.g. single_protein_dossier."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Show one workflow definition."""
    from enzyme_x.workflow import catalog
    from enzyme_x.workflow.semantics import ProtectedConstraintError

    try:
        definition = catalog.definition(key)
    except (ValueError, ProtectedConstraintError) as exc:
        _fail(str(exc))
        return
    payload = {
        **definition.view().model_dump(mode="json"),
        "description": definition.description,
        "questions": [list(item) for item in definition.questions],
        "out_of_scope": list(definition.out_of_scope),
        "optional": list(definition.optional),
        "include_literature": definition.include_literature,
        "include_ml": definition.include_ml,
        "include_hpc": definition.include_hpc,
    }
    if json_output:
        _emit_payload(payload)
        return
    console.print_json(data=payload)


@research_workflow_app.command("start")
@_guard_research
def research_workflow_start(
    objective: str = typer.Argument(..., help="Research objective statement."),
    workflow: str | None = typer.Option(
        None, "--workflow", "-w", help="Workflow key (default from settings)."
    ),
    protein: str | None = typer.Option(None, "--protein", help="UniProt accession input."),
    dataset: str | None = typer.Option(None, "--dataset", help="Dataset input."),
    target: str | None = typer.Option(None, "--target", help="Target key input."),
    input_pair: list[str] = typer.Option(
        None, "--input", help="Extra workflow input as key=value (repeatable)."
    ),
    approver: str | None = typer.Option(None, "--approver", help="Named human approver."),
    approve: list[str] = typer.Option(
        None, "--approve", help="Pre-record an approval as kind=person (repeatable)."
    ),
    budget: list[str] = typer.Option(
        None, "--budget", help="Per-iteration budget override as key=value (repeatable)."
    ),
    iterations: int | None = typer.Option(None, "--iterations", min=1),
    llm: bool = typer.Option(False, "--llm", help="Enable configured LLM providers."),
    no_run: bool = typer.Option(False, "--no-run", help="Create the session without running it."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Create a workflow session and run it (the EGIR lifecycle is reused, not duplicated)."""
    inputs = {"protein": protein, "dataset": dataset, "target": target}
    inputs.update(_parse_pairs(input_pair, what="--input"))
    approvals = _parse_pairs(approve, what="--approve")
    _, factory = _session_factory()
    with factory() as session:
        service = _workflow_service(session)
        created = service.create_session(
            objective,
            workflow=workflow,
            approver=approver,
            approvals=approvals,
            inputs={key: value for key, value in inputs.items() if value},
            budget=_parse_pairs(budget, what="--budget") or None,
            llm_enabled=llm,
        )
        session.commit()
        if no_run:
            if json_output:
                _emit_payload(created)
                return
            console.print(
                f"Session {created['session_id']} created for {created['workflow']} "
                f"({len(created['stages'])} stages); not run yet."
            )
            return
        payload = service.run(created["session_id"], max_iterations=iterations)
    if json_output:
        _emit_payload(payload)
        return
    session_block = payload["session"]
    console.print(
        f"Session {session_block['id']} {session_block['status']} after "
        f"iteration {session_block.get('current_iteration')} "
        f"(stop reason: {payload['workflow'].get('stop_reason') or '-'})."
    )
    for stage, status in (payload["workflow"].get("stage_status") or {}).items():
        console.print(f"  {stage:24s} {status}")
    if session_block.get("termination_reason"):
        console.print(f"termination: {session_block['termination_reason']}")


@research_workflow_app.command("status")
@_guard_research
def research_workflow_status(
    session_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Show a session's status, stage ledger, budget and stop reason."""
    _, factory = _session_factory()
    with factory() as session:
        service = _workflow_service(session)
        payload = service.status(session_id)
        ledger = service.stage_ledger(session_id)
    if json_output:
        _emit_payload({**payload, "ledger": ledger})
        return
    session_block = payload["session"]
    console.print(
        f"Session {session_id}: {payload['status']} "
        f"iteration {session_block.get('current_iteration')} "
        f"workflow {payload['workflow']['type']}"
    )
    table = Table(title="Stage ledger")
    for column in ("Stage", "Status", "Summary", "Blocked"):
        table.add_column(column, overflow="fold")
    for item in ledger["stages"]:
        table.add_row(
            item["stage"],
            str(item["status"]),
            (item.get("summary") or "")[:100],
            (item.get("blocked_reason") or "")[:80],
        )
    console.print(table)
    console.print(f"stop reason: {payload['workflow'].get('stop_reason') or '-'}")
    console.print_json(data=payload["workflow"].get("decision"))


@research_workflow_app.command("run")
@_guard_research
def research_workflow_run(
    session_id: str = typer.Argument(...),
    iterations: int | None = typer.Option(None, "--iterations", min=1),
) -> None:
    """Run or continue a workflow session (completed stages are skipped)."""
    _, factory = _session_factory()
    with factory() as session:
        payload = _workflow_service(session).run(session_id, max_iterations=iterations)
    _emit_payload(payload)


@research_workflow_app.command("resume")
@_guard_research
def research_workflow_resume(
    session_id: str = typer.Argument(...),
    approve: list[str] = typer.Option(
        None, "--approve", help="Record an approval as kind=person (repeatable)."
    ),
    iterations: int | None = typer.Option(None, "--iterations", min=1),
    no_run: bool = typer.Option(False, "--no-run", help="Resume the record without running."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Resume a paused session, optionally recording the approvals it waited for."""
    _, factory = _session_factory()
    with factory() as session:
        service = _workflow_service(session)
        payload = service.resume(
            session_id,
            approvals=_parse_pairs(approve, what="--approve") or None,
            max_iterations=iterations,
            run=not no_run,
        )
    _emit_payload(payload)


@research_workflow_app.command("approve")
@_guard_research
def research_workflow_approve(
    session_id: str = typer.Argument(...),
    kind: str = typer.Argument(..., help="Approval kind, e.g. ml_training or hpc_job."),
    approver: str = typer.Argument(..., help="Name of the human approving (never inferred)."),
    no_resume: bool = typer.Option(
        False, "--no-resume", help="Record the approval without resuming the session."
    ),
    iterations: int | None = typer.Option(None, "--iterations", min=1),
) -> None:
    """Record a named human approval and resume the iteration that stopped for it."""
    _, factory = _session_factory()
    with factory() as session:
        service = _workflow_service(session)
        granted = service.grant_approval(session_id, kind=kind, approver=approver)
        payload: dict[str, Any] = {"approval": granted, "resumed": not no_resume}
        if not no_resume:
            payload["run"] = service.resume(session_id, max_iterations=iterations)
    _emit_payload(payload)


@research_workflow_app.command("pause")
@_guard_research
def research_workflow_pause(session_id: str = typer.Argument(...)) -> None:
    """Pause a session between iterations."""
    _, factory = _session_factory()
    with factory() as session:
        payload = _workflow_service(session).pause(session_id)
    _emit_payload(payload)


@research_workflow_app.command("cancel")
@_guard_research
def research_workflow_cancel(
    session_id: str = typer.Argument(...),
    reason: str = typer.Option("", "--reason", help="Why the operator cancelled."),
) -> None:
    """Cancel a session; the reason is recorded as a research decision."""
    _, factory = _session_factory()
    with factory() as session:
        payload = _workflow_service(session).cancel(session_id, reason=reason)
    _emit_payload(payload)


@research_workflow_app.command("dossier")
@_guard_research
def research_workflow_dossier(
    session_id: str = typer.Argument(...),
    iteration: int | None = typer.Option(None, "--iteration", min=1),
    out: str | None = typer.Option(None, "--out", help="Write the dossier JSON + Markdown here."),
    json_output: bool = typer.Option(False, "--json", help="Emit the dossier JSON."),
) -> None:
    """Load (and re-verify) the sealed research dossier of one iteration."""
    from pathlib import Path

    from enzyme_x.workflow.dossier import render_markdown

    _, factory = _session_factory()
    with factory() as session:
        dossier = _workflow_service(session).dossier(session_id, iteration=iteration)
    if not dossier.verify():  # pragma: no cover - a tampered file must never print as trusted
        _fail(f"dossier {dossier.dossier_id} does not match its checksum")
        return
    if out:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(dossier.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        markdown_path = target.with_suffix(".md")
        markdown_path.write_text(render_markdown(dossier), encoding="utf-8")
        if json_output:
            _emit_payload(
                {
                    "dossier_id": dossier.dossier_id,
                    "checksum": dossier.checksum,
                    "json_path": str(target),
                    "markdown_path": str(markdown_path),
                }
            )
            return
        console.print(f"Wrote {target} and {markdown_path} ({dossier.checksum}).")
        return
    if json_output:
        _emit_payload(dossier.model_dump(mode="json"))
        return
    console.print(
        f"Dossier {dossier.dossier_id} (iteration {dossier.iteration}, {dossier.status}) "
        f"checksum {dossier.checksum}"
    )
    console.print(
        f"findings={len(dossier.findings)} observations={len(dossier.observations)} "
        f"predictions={len(dossier.predictions)} "
        f"quantitative={len(dossier.quantitative_results)} "
        f"failed={len(dossier.failed_operations)}"
    )
    table = Table(title="Findings")
    for column in ("Class", "Statement", "Evidence"):
        table.add_column(column, overflow="fold")
    for finding in dossier.findings:
        table.add_row(finding.claim_class.value, finding.statement, str(len(finding.evidence_ids)))
    console.print(table)
    for limitation in dossier.limitations:
        console.print(f"[yellow]limitation:[/yellow] {limitation}")
    for note in dossier.operational_notes:
        console.print(f"[dim]operational note: {note}[/dim]")


@research_workflow_app.command("report")
@_guard_research
def research_workflow_report(
    session_id: str = typer.Argument(...),
    include_dossier: bool = typer.Option(
        True, "--dossier/--no-dossier", help="Include the sealed dossier in the report."
    ),
    out: str | None = typer.Option(None, "--out", help="Write the report JSON to this path."),
) -> None:
    """Print the EGIR report with the workflow block and the sealed dossier."""
    from pathlib import Path

    _, factory = _session_factory()
    with factory() as session:
        payload = _workflow_service(session).report(session_id, include_dossier=include_dossier)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        console.print(f"Wrote {path}.")
        return
    _emit_payload(payload)


@research_workflow_app.command("compare")
@_guard_research
def research_workflow_compare(
    session_a: str = typer.Argument(...),
    session_b: str = typer.Argument(...),
) -> None:
    """Compare two workflow sessions with the EGIR comparison engine."""
    _, factory = _session_factory()
    with factory() as session:
        payload = _workflow_service(session).compare(session_a, session_b)
    _emit_payload(payload)


@research_workflow_app.command("stages")
def research_workflow_stages(
    session_id: str = typer.Argument(...),
    iteration: int | None = typer.Option(None, "--iteration", min=1),
) -> None:
    """Show the stage ledger of one iteration (what ran, what was skipped, and why)."""
    _, factory = _session_factory()
    with factory() as session:
        payload = _workflow_service(session).stage_ledger(session_id, iteration=iteration)
    _emit_payload(payload)


@agents_app.command("providers")
@_guard_research
def agents_providers() -> None:
    """Describe provider configuration (never prints secrets)."""
    from enzyme_x.research_agents.providers import ProviderRegistry

    registry = ProviderRegistry(settings=_settings())
    console.print_json(data=registry.describe())
    console.print("DeterministicProvider is the default when LLM is disabled.")


@agents_app.command("prompts")
@_guard_research
def agents_prompts() -> None:
    """List versioned agent prompts."""
    from enzyme_x.research_agents.prompts import list_prompts

    table = Table(title="Agent prompts")
    for col in ("Role", "Prompt", "Version"):
        table.add_column(col)
    for item in list_prompts():
        table.add_row(item["role"], item["file"], item["version"])
    console.print(table)


@agents_app.command("explain")
@_guard_research
def agents_explain(role: str = typer.Argument(...)) -> None:
    """Print the prompt text for an agent role."""
    from enzyme_x.research_agents.prompts import load_prompt

    try:
        text, version = load_prompt(role)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
    console.print(f"[bold]{role}[/bold] (v{version})\n{text}")


# -- MCP integration layer (Milestone 2) ------------------------------------------------
def _mcp_registry():  # type: ignore[no-untyped-def]
    from enzyme_x.mcp.discovery import registry_for

    return registry_for(_settings())


def _mcp_executor(registry, *, actor: str = "cli", role: str = "worker", transport: str = "native"):  # type: ignore[no-untyped-def]
    from enzyme_x.mcp.executor import ToolExecutor
    from enzyme_x.mcp.policy import AccessContext

    settings = _settings()
    _, factory = _session_factory(settings)
    executor = ToolExecutor.from_settings(registry, settings, session_factory=factory)
    access = AccessContext(
        actor=actor,
        role=role,
        authenticated=transport == "streamable-http",
        scopes=frozenset({"mcp:write", "mcp:network"}) if transport != "stdio" else frozenset(),
        transport=transport,
    )
    return executor, access


@mcp_app.command("list")
@_guard_research
def mcp_list(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """List first-party MCP servers and what each one exposes."""
    from enzyme_x.mcp.discovery import list_servers

    servers = list_servers(_settings())
    if as_json:
        console.print_json(data=servers)
        return
    table = Table(title="Enzyme-X MCP servers")
    for column in ("Server", "Tools", "Resources", "Prompts", "Transports", "Notes"):
        table.add_column(column)
    for server in servers:
        notes = []
        if server["network"]:
            notes.append("network")
        if server["record_dependent"]:
            notes.append("database")
        table.add_row(
            server["name"],
            str(server["tools"]),
            str(server["resources"]),
            str(server["prompts"]),
            ", ".join(server["transports"]),
            ", ".join(notes) or "-",
        )
    console.print(table)


@mcp_app.command("doctor")
@_guard_research
def mcp_doctor(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """Check MCP readiness: SDK, bindings, auth, audit, external servers."""
    from enzyme_x.mcp.discovery import doctor

    report = doctor(_settings())
    if as_json:
        console.print_json(data=report)
    else:
        table = Table(title="MCP doctor")
        for column in ("Check", "Status", "Detail"):
            table.add_column(column)
        for check in report["checks"]:
            table.add_row(check["name"], check["status"], check["detail"])
        console.print(table)
        console.print("OK" if report["ok"] else "FAILED: resolve the 'fail' checks above")
    if not report["ok"]:
        raise typer.Exit(code=1)


@mcp_app.command("inspect")
@_guard_research
def mcp_inspect(
    server: str = typer.Argument(..., help="Server name (see 'enzyme-x mcp list')."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
    schemas: bool = typer.Option(True, "--schemas/--no-schemas", help="Include JSON schemas."),
) -> None:
    """Show one server's tools, resources, prompts and their metadata."""
    from enzyme_x.mcp.discovery import inspect_server

    manifest = inspect_server(server, _settings(), include_schemas=schemas)
    if as_json:
        console.print_json(data=manifest)
        return
    console.print(f"[bold]{manifest['server']['title']}[/bold] ({server})")
    console.print(manifest["server"]["description"])
    table = Table(title=f"{server} tools")
    for column in ("Tool", "Permission", "Egress", "Roles", "Intensity", "Service"):
        table.add_column(column)
    for tool in manifest["tools"]:
        table.add_row(
            tool["name"],
            tool["permission"],
            tool["egress"],
            ", ".join(tool["allowed_roles"]),
            tool["intensity"],
            tool["service"],
        )
    console.print(table)
    for resource in manifest["resources"]:
        console.print(
            f"resource: {resource['uri_template']} (visible: "
            f"{', '.join(resource['visible_fields']) or 'projection'})"
        )
    for prompt in manifest["prompts"]:
        args = ", ".join(arg["name"] for arg in prompt["arguments"])
        console.print(f"prompt: {prompt['name']} ({args or 'no arguments'})")


@mcp_app.command("describe")
@_guard_research
def mcp_describe(
    tool: str = typer.Argument(..., help="Tool name, e.g. literature.search."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Describe one tool: schema, service binding, permissions and limits."""
    from enzyme_x.mcp.discovery import describe_tool

    manifest = describe_tool(tool, _settings())
    if as_json:
        console.print_json(data=manifest)
        return
    console.print(f"[bold]{manifest['name']}[/bold] v{manifest['tool_version']}")
    console.print(manifest["description"])
    console.print(f"service: {manifest['service']}")
    console.print(f"permission: {manifest['permission']} | risk: {manifest['harness_risk']}")
    console.print(f"roles: {', '.join(manifest['allowed_roles'])}")
    console.print(
        f"timeout: {manifest['timeout_seconds']}s | approval: {manifest['approval_required']}"
    )
    console.print(f"egress: {manifest['egress']}")
    if manifest["pinned_hosts"]:
        console.print(f"pinned hosts: {', '.join(manifest['pinned_hosts'])}")
    if manifest["limitations"]:
        for limitation in manifest["limitations"]:
            console.print(f"limitation: {limitation}")


@mcp_app.command("call")
@_guard_research
def mcp_call(
    tool: str = typer.Argument(..., help="Tool name, e.g. protein.list."),
    arguments: str = typer.Option("{}", "--args", help="JSON object of arguments."),
    role: str = typer.Option("worker", "--role", help="Agent role for the call."),
    actor: str = typer.Option("cli", "--actor", help="Actor recorded in the audit log."),
) -> None:
    """Call a tool through the native execution path (same code as MCP)."""
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as exc:
        _fail(f"--args is not valid JSON: {exc}")
    if not isinstance(parsed, dict):
        _fail("--args must be a JSON object")
    registry = _mcp_registry()
    executor, access = _mcp_executor(registry, actor=actor, role=role)
    result = executor.execute_tool(tool, parsed, access)
    console.print_json(data=result.to_payload())
    if not result.ok:
        raise typer.Exit(code=1)


@mcp_app.command("serve")
@_guard_research
def mcp_serve(
    server: str = typer.Argument(..., help="Server name (see 'enzyme-x mcp list')."),
    transport: str = typer.Option(
        "stdio", "--transport", help="stdio (local) or streamable-http (authenticated)."
    ),
    host: str | None = typer.Option(None, "--host", help="HTTP bind host."),
    port: int | None = typer.Option(None, "--port", help="HTTP bind port."),
    role: str = typer.Option("worker", "--role", help="Role for a local stdio session."),
) -> None:
    """Serve one MCP server over stdio or authenticated Streamable HTTP."""
    from enzyme_x.mcp.auth import auth_settings_from_settings, verifier_from_settings
    from enzyme_x.mcp.schemas import McpTransport
    from enzyme_x.mcp.transport import HttpTransportConfig, serve

    settings = _settings()
    try:
        chosen = McpTransport(transport)
    except ValueError:
        _fail(f"unknown transport {transport!r}; use 'stdio' or 'streamable-http'")
    registry = _mcp_registry()
    executor, access = _mcp_executor(registry, role=role, transport=transport)
    config = HttpTransportConfig(
        host=host or settings.mcp_http_host,
        port=port or settings.mcp_http_port,
        path=settings.mcp_http_path,
        allowed_hosts=tuple(settings.mcp_http_allowed_host_list),
        allowed_origins=tuple(settings.mcp_http_allowed_origin_list),
    )
    if chosen is McpTransport.STDIO:
        console.print(f"Serving {server} over stdio (role={role}, read-only unless granted)")
        serve(server, registry=registry, executor=executor, transport=chosen, config=config)
        return
    verifier = verifier_from_settings(settings)
    if verifier is None:
        _fail(
            "remote MCP requires authentication: set ENZYME_X_MCP_HTTP_TOKENS, "
            "ENZYME_X_MCP_HTTP_ISSUER_URL and ENZYME_X_MCP_HTTP_RESOURCE_URL"
        )
    auth_settings = auth_settings_from_settings(settings)
    console.print(
        f"Serving {server} over streamable-http on "
        f"http://{config.host}:{config.port}{config.path} (bearer auth required)"
    )
    serve(
        server,
        registry=registry,
        executor=executor,
        transport=chosen,
        config=config,
        verifier=verifier,
        auth_settings=auth_settings,
    )


@mcp_app.command("audit")
@_guard_research
def mcp_audit(
    limit: int = typer.Option(20, "--limit", min=1, max=500, help="Records to show."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Show recent MCP audit records (redacted, newest last)."""
    from enzyme_x.mcp.audit import JsonlAuditLog

    path = _settings().resolved_mcp_audit_path
    records = JsonlAuditLog(path).tail(limit=limit)
    if as_json:
        console.print_json(data=records)
        return
    if not records:
        console.print(f"No MCP audit records at {path}")
        return
    table = Table(title=f"MCP audit ({len(records)} records)")
    for column in ("When", "Tool", "Actor", "Decision", "Status", "ms"):
        table.add_column(column)
    for record in records:
        table.add_row(
            str(record["timestamp"])[:19],
            str(record["tool"]),
            str(record["actor"]),
            str(record["decision"]),
            str(record["status"]),
            str(record["duration_ms"]),
        )
    console.print(table)


@mcp_app.command("external")
@_guard_research
def mcp_external(
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
    probe: str | None = typer.Option(
        None, "--probe", help="List tools of one configured server (it must be enabled)."
    ),
) -> None:
    """Show the external-server allowlist; nothing connects unless enabled."""
    from enzyme_x.mcp.client import (
        describe_remote,
        list_remote_tools,
        load_external_servers,
        run_sync,
    )

    servers = load_external_servers(_settings().mcp_external_servers)
    if probe:
        if probe not in servers:
            _fail(f"external server {probe!r} is not configured")
        infos = run_sync(list_remote_tools(servers[probe]))
        payload: Any = [info.manifest() for info in infos]
        console.print_json(data=payload if as_json else {"server": probe, "tools": payload})
        return
    described = [describe_remote(config) for config in servers.values()]
    if as_json:
        console.print_json(data=described)
        return
    if not described:
        console.print("No external MCP servers configured (the default).")
        return
    table = Table(title="External MCP servers (untrusted)")
    for column in ("Name", "Enabled", "Transport", "Granted tools", "Secret scope"):
        table.add_column(column)
    for entry in described:
        table.add_row(
            str(entry["name"]),
            "yes" if entry["enabled"] else "no",
            str(entry["transport"]),
            ", ".join(entry["granted_tools"]) or "none",
            ", ".join(entry["secret_scope"]) or "none",
        )
    console.print(table)


# -- execution harness (Milestone H1) ---------------------------------------------------
def _parse_step_specs(raw_steps: list[str]) -> list[dict[str, Any]]:
    """Parse ``key=tool:{json}`` / ``tool:{json}`` step specifications."""
    parsed: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_steps, start=1):
        key: str | None = None
        body = raw
        if "=" in raw.split(":", 1)[0]:
            key, _, body = raw.partition("=")
        tool, _, payload = body.partition(":")
        if not tool:
            _fail(f"step {raw!r} must name a tool")
        try:
            arguments = json.loads(payload) if payload.strip() else {}
        except json.JSONDecodeError as exc:
            _fail(f"step {raw!r} has invalid JSON arguments: {exc}")
        if not isinstance(arguments, dict):
            _fail(f"step {raw!r} arguments must be a JSON object")
        parsed.append(
            {
                "step_key": key or f"step_{index}_{tool.replace('.', '_')}",
                "tool": tool,
                "arguments": arguments,
            }
        )
    return parsed


def _harness_service(session):  # type: ignore[no-untyped-def]
    from enzyme_x.harness.service import HarnessService

    return HarnessService(session, settings=_settings())


@harness_app.command("capabilities")
@_guard_research
def harness_capabilities(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """Report engine/tool availability (never optimistic)."""
    _, factory = _session_factory()
    with factory() as session:
        caps = _harness_service(session).capabilities()
    if as_json:
        console.print_json(data=caps.model_dump(mode="json"))
        return
    table = Table(title="Harness engines")
    for col in ("Engine", "Available", "Detail"):
        table.add_column(col)
    for engine in caps.engines:
        table.add_row(
            engine.engine.value,
            "yes" if engine.available else "no",
            engine.detail,
        )
    console.print(table)
    console.print(
        f"Tools: {len(caps.tools)} | checkpoints: {caps.checkpoint_store} | "
        f"MCP available: {'yes' if caps.mcp_available else 'no'}"
    )


@harness_app.command("tools")
@_guard_research
def harness_tools(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """List registered harness tools, risk classes and canonical services."""
    _, factory = _session_factory()
    with factory() as session:
        caps = _harness_service(session).capabilities()
    if as_json:
        console.print_json(data=[tool.model_dump(mode="json") for tool in caps.tools])
        return
    table = Table(title="Harness tools")
    for col in ("Tool", "Risk", "Approval", "Service"):
        table.add_column(col)
    for tool in caps.tools:
        table.add_row(
            tool.name,
            tool.risk.value,
            "required" if tool.requires_approval_by_default else "-",
            tool.service,
        )
    console.print(table)


@harness_app.command("run")
@_guard_research
def harness_run(
    session_id: str = typer.Argument(..., help="Existing EGIR research session id."),
    objective: str = typer.Option(
        None, "--objective", help="Run objective (default: session objective)."
    ),
    engine: str = typer.Option(None, "--engine", help="deterministic | langgraph | deep_agent"),
    step: list[str] = typer.Option(
        None,
        "--step",
        help="Explicit step: 'tool:{\"json\":\"args\"}' or 'key=tool:{...}' (repeatable).",
    ),
    include_literature: bool = typer.Option(
        False, "--include-literature", help="Add bounded literature searches for planned queries."
    ),
    max_steps: int = typer.Option(None, "--max-steps", min=1, max=200),
    max_seconds: float = typer.Option(None, "--max-seconds", min=1.0),
    actor: str = typer.Option("cli", "--actor", help="Recorded actor for this run."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Create and execute a bounded harness run over an EGIR session."""
    from enzyme_x.database.repositories import ResearchRepository

    _, factory = _session_factory()
    with factory() as session:
        repo = ResearchRepository(session)
        session_row = repo.get_session(session_id)
        if session_row is None:
            _fail(f"research session not found: {session_id}")
            raise typer.Exit(code=1)
        service = _harness_service(session)
        policy_overrides: dict[str, Any] = {}
        if max_steps is not None:
            policy_overrides["max_steps"] = max_steps
        if max_seconds is not None:
            policy_overrides["max_seconds"] = max_seconds
        run = service.create_run(
            objective or session_row.objective,
            session_id=session_id,
            engine=engine or _settings().harness_default_engine,
            actor=actor,
            options={"include_literature": include_literature},
            policy_overrides=policy_overrides,
            steps=_parse_step_specs(list(step or [])),
        )
        run = service.execute(run.run_id)
    if as_json:
        console.print_json(data=run.model_dump(mode="json"))
        return
    _print_harness_run(run)


def _print_harness_run(run) -> None:  # type: ignore[no-untyped-def]
    console.print(
        f"[bold]run[/bold] {run.run_id} state={run.state.value} "
        f"engine={run.engine.value} steps={len(run.steps)}"
    )
    table = Table(title="Harness steps")
    for col in ("Step", "Tool", "Status", "Attempts"):
        table.add_column(col)
    for item in run.steps:
        table.add_row(item.step_key, item.tool, item.status.value, str(item.attempts))
    console.print(table)
    if run.pending_step:
        console.print(
            f"[yellow]awaiting approval[/yellow] for step {run.pending_step!r}: "
            f"enzyme-x harness approve {run.run_id} {run.pending_step} --actor <name>"
        )
    if run.summary:
        console.print(run.summary)
    for limitation in run.limitations:
        console.print(f"  - limitation: {limitation}")
    if run.error:
        console.print(f"[red]error:[/red] {run.error}")


@harness_app.command("status")
@_guard_research
def harness_status(
    run_id: str = typer.Argument(...),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Show a harness run and its tool provenance."""
    _, factory = _session_factory()
    with factory() as session:
        run = _harness_service(session).view(run_id)
    if as_json:
        console.print_json(data=run.model_dump(mode="json"))
        return
    _print_harness_run(run)
    console.print(f"invocations: {len(run.invocations)} | checkpoints: {run.checkpoint_sequence}")


@harness_app.command("resume")
@_guard_research
def harness_resume(
    run_id: str = typer.Argument(...),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Resume an interrupted run (completed steps are skipped)."""
    _, factory = _session_factory()
    with factory() as session:
        run = _harness_service(session).resume(run_id)
    if as_json:
        console.print_json(data=run.model_dump(mode="json"))
        return
    _print_harness_run(run)


@harness_app.command("runs")
@_guard_research
def harness_runs(
    session_id: str = typer.Option(None, "--session", help="Filter by EGIR session."),
    limit: int = typer.Option(20, "--limit", min=1, max=200),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """List recent harness runs."""
    _, factory = _session_factory()
    with factory() as session:
        runs = _harness_service(session).list_runs(session_id=session_id, limit=limit)
    if as_json:
        console.print_json(data=[run.model_dump(mode="json") for run in runs])
        return
    table = Table(title="Harness runs")
    for col in ("Run", "Session", "Engine", "State", "Objective"):
        table.add_column(col)
    for run in runs:
        table.add_row(
            run.run_id,
            run.session_id,
            run.engine.value,
            run.state.value,
            (run.objective or "")[:60],
        )
    console.print(table)


@harness_app.command("approve")
@_guard_research
def harness_approve(
    run_id: str = typer.Argument(...),
    step_key: str = typer.Argument(..., help="Step key shown as pending."),
    actor: str = typer.Option(..., "--actor", help="Accountable approver (required)."),
    rationale: str = typer.Option("", "--rationale"),
) -> None:
    """Record an EGIR decision authorising one approval-gated step."""
    _, factory = _session_factory()
    with factory() as session:
        run = _harness_service(session).approve_step(
            run_id, step_key, actor=actor, rationale=rationale
        )
    _print_harness_run(run)


@harness_app.command("cancel")
@_guard_research
def harness_cancel(
    run_id: str = typer.Argument(...),
    reason: str = typer.Option("", "--reason"),
) -> None:
    """Cancel a non-terminal harness run."""
    _, factory = _session_factory()
    with factory() as session:
        run = _harness_service(session).cancel(run_id, reason=reason)
    _print_harness_run(run)


@harness_app.command("doctor")
@_guard_research
def harness_doctor(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """Readiness of this deployment: engines, checkpoints, policy, MCP, providers."""
    from enzyme_x.harness import production

    _, factory = _session_factory()
    with factory() as session:
        service = _harness_service(session)
        health = production.harness_health(session, _settings(), service=service)
        health["requirements"] = production.requirements_for(_settings())
    if as_json:
        console.print_json(data=health)
        return
    style = {"ready": "green", "degraded": "yellow", "unavailable": "red"}.get(
        health["status"], "white"
    )
    console.print(f"[bold]harness[/bold] [{style}]{health['status']}[/{style}]")
    table = Table(title="Checks")
    for col in ("Check", "Status", "Detail", "Remediation"):
        table.add_column(col)
    for check in health["checks"]:
        table.add_row(check["name"], check["status"], check["detail"], check["remediation"] or "")
    console.print(table)
    missing = [
        engine["engine"] for engine in health["requirements"]["engines"] if not engine["available"]
    ]
    if missing:
        console.print(f"optional engines not installed: {', '.join(missing)}")


@harness_app.command("models")
@_guard_research
def harness_models(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """Configured providers and role routing (environment-variable names only)."""
    from enzyme_x.harness import production

    catalogue = production.model_catalogue(_settings())
    if as_json:
        console.print_json(data=catalogue)
        return
    if catalogue["offline"]:
        console.print(
            "[yellow]offline[/yellow]: no provider is configured; the deterministic engine "
            "needs none and makes no network call."
        )
    table = Table(title="Providers")
    for col in ("Provider", "Kind", "API key env", "Key present", "Base URL set", "Enabled"):
        table.add_column(col)
    for provider in catalogue["providers"]:
        table.add_row(
            provider.get("name", ""),
            provider.get("kind", ""),
            provider.get("api_key_env") or "—",
            "yes" if provider.get("api_key_present") else "no",
            "yes" if provider.get("base_url_configured") else "no",
            "yes" if provider.get("enabled") else "no",
        )
    console.print(table)
    if catalogue["routes"]:
        routes = Table(title="Role routes")
        for col in ("Role", "Provider", "Model", "Temperature"):
            routes.add_column(col)
        for route in catalogue["routes"]:
            routes.add_row(
                route["role"],
                route["provider"] or "—",
                route["model"] or "—",
                str(route["temperature"]) if route["temperature"] is not None else "—",
            )
        console.print(routes)
    for note in catalogue["notes"]:
        console.print(f"  - {note}")


@harness_app.command("events")
@_guard_research
def harness_events(
    run_id: str = typer.Argument(...),
    limit: int = typer.Option(200, "--limit", min=1, max=2000),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """The persisted event stream for a run, with steps and tool calls."""
    from enzyme_x.harness import production

    _, factory = _session_factory()
    with factory() as session:
        timeline = production.run_timeline(session, run_id, limit=limit)
    if as_json:
        console.print_json(data=timeline)
        return
    console.print(
        f"[bold]run[/bold] {timeline['run_id']} state={timeline['state']} "
        f"resumable={'yes' if timeline['resumable'] else 'no'} "
        f"checkpoints={timeline['checkpoint_sequence']}"
    )
    events = Table(title="Events")
    for col in ("When", "Event", "Transition"):
        events.add_column(col)
    for event in timeline["events"]:
        transition = (
            f"{event['state_from']} -> {event['state_to']}"
            if event["state_from"] or event["state_to"]
            else ""
        )
        events.add_row(event["at"] or "", event["event_type"], transition)
    console.print(events)
    calls = Table(title="Tool calls")
    for col in ("Tool", "Status", "Gate", "Evidence class", "Duration (ms)"):
        calls.add_column(col)
    for call in timeline["tool_calls"]:
        calls.add_row(
            call["tool"],
            call["status"],
            call["gate"] or "—",
            call["evidence_class"] or "unknown",
            str(call["duration_ms"] or 0),
        )
    console.print(calls)


@harness_app.command("pause")
@_guard_research
def harness_pause(
    run_id: str = typer.Argument(...),
    reason: str = typer.Option("", "--reason"),
    actor: str = typer.Option("cli", "--actor"),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Pause a live run so it can be resumed (or cancelled) later."""
    from enzyme_x.harness import production

    _, factory = _session_factory()
    with factory() as session:
        run = production.pause(_harness_service(session), run_id, reason=reason, actor=actor)
    if as_json:
        console.print_json(data=run.model_dump(mode="json"))
        return
    _print_harness_run(run)
    console.print(f"resume with: enzyme-x harness resume {run_id}")


@harness_app.command("reject")
@_guard_research
def harness_reject(
    run_id: str = typer.Argument(...),
    step_key: str = typer.Argument(..., help="Step key shown as pending."),
    actor: str = typer.Option(..., "--actor", help="Accountable reviewer (required)."),
    rationale: str = typer.Option("", "--rationale"),
) -> None:
    """Refuse a pending step: recorded as an EGIR decision, the step is marked blocked."""
    from enzyme_x.harness import production

    _, factory = _session_factory()
    with factory() as session:
        run = production.reject_step(
            _harness_service(session), run_id, step_key, actor=actor, rationale=rationale
        )
    _print_harness_run(run)


@harness_app.command("approvals")
@_guard_research
def harness_approvals(
    limit: int = typer.Option(50, "--limit", min=1, max=500),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """What is waiting for a named human, and the risk that stopped it."""
    from enzyme_x.harness import production

    _, factory = _session_factory()
    with factory() as session:
        queue = production.approval_queue(session, limit=limit)
    if as_json:
        console.print_json(data=queue)
        return
    if not queue["count"]:
        console.print("No step is awaiting approval.")
        return
    table = Table(title="Approval queue")
    for col in ("Run", "Step", "Tool", "Risk", "Requested"):
        table.add_column(col)
    for item in queue["items"]:
        table.add_row(
            item["run_id"][:8],
            item["step_key"] or "—",
            item["tool"] or "—",
            item["risk"] or "—",
            item["requested_at"] or "—",
        )
    console.print(table)
    console.print(
        "Approve with: enzyme-x harness approve <run> <step> --actor <name> "
        "| refuse with: enzyme-x harness reject <run> <step> --actor <name>"
    )


@harness_app.command("report")
@_guard_research
def harness_report(
    run_id: str = typer.Argument(...),
    out: str = typer.Option(None, "--out", help="Write the Markdown report to this path."),
) -> None:
    """A reproducible Markdown report for one run (provenance, checksums, limitations)."""
    from enzyme_x.harness import production

    _, factory = _session_factory()
    with factory() as session:
        text = production.render_run_report(session, _settings(), run_id)
    if out:
        from pathlib import Path as _Path

        target = _Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        console.print(f"report written to {target}")
        return
    typer.echo(text)


@harness_app.command("artifacts")
@_guard_research
def harness_artifacts(
    run_id: str = typer.Argument(...),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Artefact metadata produced by a run (stored under the data directory)."""
    from enzyme_x.harness import production

    _, factory = _session_factory()
    with factory() as session:
        index = production.artefact_index(session, _settings(), run_id)
    if as_json:
        console.print_json(data=index)
        return
    if not index["count"]:
        console.print("This run produced no artefact.")
        return
    table = Table(title="Artefacts")
    for col in ("Name", "Bytes", "SHA-256", "Stored"):
        table.add_column(col)
    for item in index["items"]:
        table.add_row(
            item["name"],
            str(item["bytes"]) if item["bytes"] is not None else "—",
            (item["sha256"] or "—")[:16],
            "yes" if item["downloadable"] else "metadata only",
        )
    console.print(table)


@harness_app.command("mcp")
@_guard_research
def harness_mcp(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """MCP servers reachable by the harness (names, transports, tool counts; no secrets)."""
    from enzyme_x.harness import production

    status = production.mcp_status(_settings())
    if as_json:
        console.print_json(data=status)
        return
    if not status["servers"]:
        console.print("No MCP server is registered.")
        return
    table = Table(title="MCP servers")
    for col in ("Server", "Transports", "Tools", "Limitations"):
        table.add_column(col)
    for server in status["servers"]:
        table.add_row(
            server["name"],
            ", ".join(server["transports"]),
            str(server["tools"]),
            "; ".join(server["limitations"])[:80] or "—",
        )
    console.print(table)
    console.print(f"`mcp` package installed: {'yes' if status['available'] else 'no'}")


@harness_app.command("tui")
@_guard_research
def harness_tui(
    run_id: str = typer.Option(None, "--run", help="Focus one run."),
    session_id: str = typer.Option(None, "--session", help="Limit the board to one EGIR session."),
    limit: int = typer.Option(10, "--limit", min=1, max=100, help="Runs to show."),
    interval: float = typer.Option(
        3.0, "--interval", min=0.5, max=60.0, help="Seconds between refreshes."
    ),
    once: bool = typer.Option(
        False, "--once", help="Render one frame and exit (no live loop, no cursor tricks)."
    ),
    layout: str = typer.Option(
        "auto",
        "--layout",
        help="Placement of runs/approvals: auto (wide terminals get two columns), wide or stack.",
    ),
) -> None:
    """Live terminal board: readiness, runs, approvals and provenance.

    Read-only on purpose: decisions stay in `harness approve/reject` because they must name an
    accountable person. Every empty panel says which command fills it.
    """
    import time

    from rich.live import Live

    from enzyme_x.harness.tui import HarnessTui, TuiState

    if layout not in {"auto", "wide", "stack"}:
        _fail(
            f"unknown layout {layout!r}",
            hint="use --layout auto, --layout wide or --layout stack",
            code=2,
        )
    settings = _settings()
    _, factory = _session_factory()
    board = HarnessTui(
        factory,
        settings,
        state=TuiState(
            run_id=run_id,
            session_id=session_id,
            limit=limit,
            interval=interval,
            layout=layout,
            watch=not once,
        ),
    )
    if once or not sys.stdout.isatty():
        console.print(board.render())
        return
    try:
        with Live(board.render(), console=console, refresh_per_second=4) as live:
            while True:
                time.sleep(interval)
                live.update(board.render(), refresh=True)
    except KeyboardInterrupt:
        console.print("[dim]harness board closed[/dim]")


@harness_app.command("demo")
@_guard_research
def harness_demo(
    objective: str = typer.Option(
        "Characterise a PETase candidate with offline tools",
        "--objective",
        help="Demo objective recorded on the EGIR session.",
    ),
    report: bool = typer.Option(True, "--report/--no-report", help="Print the run report."),
    out: str = typer.Option(None, "--out", help="Write the report to this path."),
) -> None:
    """Offline deterministic demo: an EGIR session, three read-only tools, a report.

    No network, no model, no GPU. This is the fastest way to prove an installation
    works end to end.
    """
    from enzyme_x.harness import production
    from enzyme_x.research.orchestrator import ResearchOrchestrator

    settings = _settings()
    _, factory = _session_factory()
    with factory() as session:
        egir = ResearchOrchestrator(session, settings).create_session(objective)
        service = _harness_service(session)
        run = service.create_run(
            objective,
            session_id=egir.id,
            actor="demo",
            steps=[
                {"step_key": "overview", "tool": "research.session_overview", "arguments": {}},
                {
                    "step_key": "indicators",
                    "tool": "research.knowledge_indicators",
                    "arguments": {},
                },
                {"step_key": "gaps", "tool": "research.list_open_gaps", "arguments": {"limit": 5}},
            ],
        )
        executed = service.execute(run.run_id)
        text = production.render_run_report(session, settings, executed.run_id)
    console.print(
        f"[bold]demo[/bold] session={egir.id} run={executed.run_id} state={executed.state.value}"
    )
    _print_harness_run(executed)
    if out:
        from pathlib import Path as _Path

        target = _Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        console.print(f"report written to {target}")
    elif report:
        typer.echo(text)


# -- knowledge graph / dashboard / active learning / evidence (Phase 5+6) --------------
graph_app = typer.Typer(help="Scientific knowledge graph (Phase 5).")
app.add_typer(graph_app, name="graph")

active_learning_app = typer.Typer(help="Active learning recommendations (Phase 6).")
app.add_typer(active_learning_app, name="active-learning")


@graph_app.command("build")
@_guard_intelligence
def graph_build() -> None:
    """Full graph build (diff-sync in full mode)."""
    from enzyme_x.knowledge_graph.builder import sync_graph

    _, factory = _session_factory()
    with factory() as session:
        result = sync_graph(session, mode="full")
    console.print_json(data=result)


@graph_app.command("sync")
@_guard_intelligence
def graph_sync() -> None:
    """Incremental graph synchronization."""
    from enzyme_x.knowledge_graph.builder import sync_graph

    _, factory = _session_factory()
    with factory() as session:
        result = sync_graph(session, mode="incremental")
    console.print_json(data=result)


@graph_app.command("validate")
@_guard_intelligence
def graph_validate() -> None:
    """Print the graph quality report."""
    from enzyme_x.knowledge_graph.builder import validate_graph

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=validate_graph(session))


@graph_app.command("stats")
@_guard_intelligence
def graph_stats() -> None:
    """Print graph statistics (NetworkX analytics)."""
    from enzyme_x.knowledge_graph.analytics import graph_statistics

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=graph_statistics(session))


@graph_app.command("inspect")
@_guard_intelligence
def graph_inspect(node_id: str = typer.Argument(...)) -> None:
    """Inspect one graph node with its incoming/outgoing edges."""
    from enzyme_x.knowledge_graph.query import get_node

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=get_node(session, node_id))


@graph_app.command("neighbors")
@_guard_intelligence
def graph_neighbors_cmd(
    node_id: str = typer.Argument(...),
    depth: int = typer.Option(1, "--depth", min=0, max=4),
) -> None:
    """Print a bounded neighbourhood subgraph around a node."""
    from enzyme_x.knowledge_graph.query import subgraph

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=subgraph(session, node_id, depth=depth))


@graph_app.command("export")
@_guard_intelligence
def graph_export(
    output: str = typer.Option("graph.json", "--output"),
) -> None:
    """Export the full graph projection as JSON."""
    import json
    from pathlib import Path

    from enzyme_x.knowledge_graph.query import list_edges, search_nodes

    _, factory = _session_factory()
    with factory() as session:
        nodes = search_nodes(session, limit=500)
        edges = list_edges(session, limit=500)
    payload = {"nodes": nodes["items"], "edges": edges["items"]}
    Path(output).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    console.print(
        f"Wrote {len(payload['nodes'])} nodes / {len(payload['edges'])} edges to {output}"
    )


dashboard_app = typer.Typer(help="Research intelligence dashboard backend checks (Phase 5).")
app.add_typer(dashboard_app, name="dashboard")


@dashboard_app.command("doctor")
@_guard_intelligence
def dashboard_doctor() -> None:
    """Verify dashboard data endpoints have live database backing."""
    from enzyme_x.knowledge_graph.dashboard import overview, research_statistics

    _, factory = _session_factory()
    with factory() as session:
        data = overview(session)
        research = research_statistics(session)
    console.print_json(data={"overview": data, "research": research})
    console.print("Dashboard backend OK. Start the frontend with: npm --prefix frontend run dev")


@active_learning_app.command("candidates")
@_guard_intelligence
def al_candidates(
    target: str | None = typer.Option(None, "--target"),
) -> None:
    """List the active-learning candidate pool."""
    from enzyme_x.active_learning.candidates import build_candidate_pool

    _, factory = _session_factory()
    with factory() as session:
        pool = build_candidate_pool(session, target_key=target)
    table = Table(title="Active-learning candidates")
    for col in ("Accession", "Family", "Experiments", "Reasons"):
        table.add_column(col)
    for candidate in pool[:100]:
        table.add_row(
            candidate["accession"] or candidate["protein_id"],
            candidate["family"] or "",
            str(candidate["experiment_count"]),
            ", ".join(candidate["reasons"]),
        )
    console.print(table)
    console.print(f"{len(pool)} candidates in pool.")


@active_learning_app.command("recommend")
@_guard_intelligence
def al_recommend_cmd(
    target: str | None = typer.Option(None, "--target"),
    batch_size: int = typer.Option(10, "--batch-size", min=1),
    strategy: str = typer.Option("combined", "--strategy"),
    no_predictions: bool = typer.Option(False, "--no-predictions"),
    execute_simulations: bool | None = typer.Option(
        None,
        "--execute-simulations/--no-execute-simulations",
        help="Execute candidate runs automatically (default: runtime setting)",
    ),
    simulation_engine: str | None = typer.Option(None, "--simulation-engine"),
    simulation_num_samples: int | None = typer.Option(None, "--simulation-samples", min=1),
    simulation_dry_run: bool = typer.Option(
        False,
        "--simulation-dry-run",
        help="Plan estimates and caps without submitting simulation runs.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Alias for --simulation-dry-run.",
    ),
    simulation_max_candidates: int | None = typer.Option(
        None, "--simulation-max-candidates", min=0
    ),
    simulation_max_estimated_seconds: float | None = typer.Option(
        None, "--simulation-max-seconds", min=0
    ),
    simulation_max_cost_units: float | None = typer.Option(
        None, "--simulation-max-cost-units", min=0
    ),
) -> None:
    """Run an acquisition strategy and persist ranked recommendations."""
    from enzyme_x.active_learning.service import recommend, run_summary

    _, factory = _session_factory()
    with factory() as session:
        run = recommend(
            session,
            _settings(),
            target_key=target,
            strategy=strategy,
            batch_size=batch_size,
            use_predictions=not no_predictions,
            execute_simulations=execute_simulations,
            simulation_engine=simulation_engine,
            simulation_num_samples=simulation_num_samples,
            simulation_dry_run=simulation_dry_run or dry_run,
            simulation_max_candidates=simulation_max_candidates,
            simulation_max_estimated_seconds=simulation_max_estimated_seconds,
            simulation_max_cost_units=simulation_max_cost_units,
        )
        console.print_json(data=run_summary(session, run.id))


@active_learning_app.command("simulate")
@_guard_intelligence
def al_simulate(
    target: str = typer.Option("tpa_release", "--target"),
    rounds: int = typer.Option(4, "--rounds", min=1),
    batch_size: int = typer.Option(3, "--batch-size", min=1),
) -> None:
    """Run the offline true-label-reveal simulation."""
    from enzyme_x.active_learning.simulation import run_simulation

    _, factory = _session_factory()
    with factory() as session:
        result = run_simulation(session, target_key=target, rounds=rounds, batch_size=batch_size)
    console.print_json(data=result)
    if result.get("status") == "inconclusive":
        console.print(f"Inconclusive: {result.get('reason')}")


@active_learning_app.command("history")
@_guard_intelligence
def al_history(limit: int = typer.Option(20, "--limit", min=1)) -> None:
    """List past acquisition runs."""
    from enzyme_x.database.repositories import IntelligenceRepository

    _, factory = _session_factory()
    with factory() as session:
        runs = IntelligenceRepository(session).list_runs(limit=limit)
    table = Table(title="Acquisition runs")
    for col in ("Run", "Target", "Strategy", "Candidates", "Selected"):
        table.add_column(col)
    for run in runs:
        table.add_row(
            run.id, run.target_key, run.strategy, str(run.candidate_count), str(run.selected_count)
        )
    console.print(table)


@evidence_app.command("import")
@_guard_intelligence
def evidence_import_cmd(
    file: str = typer.Argument(..., help="CSV/TSV/JSON file to import."),
    source: str = typer.Option("manual_upload", "--source"),
    source_url: str | None = typer.Option(None, "--source-url"),
    license: str | None = typer.Option(None, "--license"),
    doi: str | None = typer.Option(None, "--doi"),
    dataset_version: str | None = typer.Option(None, "--dataset-version"),
) -> None:
    """Import a raw evidence file (preserved + checksummed, not yet validated)."""
    from pathlib import Path as _Path

    from enzyme_x.evidence_integration.service import create_import

    path = _Path(file)
    if not path.exists():
        _fail(f"file not found: {file}")
    _, factory = _session_factory()
    with factory() as session:
        row = create_import(
            session,
            settings=_settings(),
            filename=path.name,
            raw=path.read_bytes(),
            source_name=source,
            source_url=source_url,
            license=license,
            doi=doi,
            dataset_version=dataset_version,
        )
    console.print(
        f"Import {row.id}: {row.format}, {len(row.detected_fields)} fields, status={row.status}"
    )
    console.print_json(data=row.report)


@evidence_app.command("preview")
@_guard_intelligence
def evidence_preview(import_id: str = typer.Argument(...)) -> None:
    """Show detected fields, proposed mapping and first records."""
    from enzyme_x.database.repositories import IntelligenceRepository

    _, factory = _session_factory()
    with factory() as session:
        repo = IntelligenceRepository(session)
        row = repo.get_import(import_id)
        if row is None:
            _fail(f"evidence import not found: {import_id}")
        assert row is not None
        records = repo.import_records(import_id, limit=5)
    console.print_json(
        data={
            "import_id": row.id,
            "detected_fields": row.detected_fields,
            "schema_mapping": row.schema_mapping,
            "report": row.report,
            "sample_records": [
                {"row_number": r.row_number, "raw": r.raw, "mapped": r.mapped} for r in records
            ],
        }
    )


@evidence_app.command("validate")
@_guard_intelligence
def evidence_validate(import_id: str = typer.Argument(...)) -> None:
    """Validate imported records (identity, endpoint, unit, duplicates)."""
    from enzyme_x.evidence_integration.service import validate_import

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=validate_import(session, import_id))


@evidence_app.command("review-record")
@_guard_intelligence
def evidence_review_cmd(
    record_id: str = typer.Argument(...),
    action: str = typer.Option(..., "--action", help="accept|reject"),
    reviewer: str = typer.Option("local-reviewer", "--reviewer"),
    note: str = typer.Option("", "--note"),
) -> None:
    """Record a human review decision on one imported record."""
    from enzyme_x.evidence_integration.service import review_record

    _, factory = _session_factory()
    with factory() as session:
        record = review_record(session, record_id, action=action, reviewer=reviewer, note=note)
    console.print(f"Record {record.id} -> {record.status}")


@evidence_app.command("promote")
@_guard_intelligence
def evidence_promote_cmd(
    import_id: str = typer.Argument(...),
    actor: str = typer.Option("local-reviewer", "--actor"),
    rebuild: bool = typer.Option(
        False, "--rebuild", help="Rebuild Phase 3 datasets for affected targets."
    ),
) -> None:
    """Promote accepted records to trusted experiments."""
    from enzyme_x.evidence_integration.service import promote_import

    _, factory = _session_factory()
    with factory() as session:
        result = promote_import(
            session, import_id, settings=_settings(), actor=actor, rebuild=rebuild
        )
    console.print_json(data=result)


@datasets_app.command("versions")
@_guard_intelligence
def datasets_versions_cmd(limit: int = typer.Option(20, "--limit", min=1)) -> None:
    """List Phase 3 dataset versions + Phase 6 version-change records."""
    from enzyme_x.database.repositories import IntelligenceRepository, PredictionRepository

    _, factory = _session_factory()
    with factory() as session:
        datasets = PredictionRepository(session).list_datasets(limit=limit)
        changes = IntelligenceRepository(session).version_changes(limit=limit)
    table = Table(title="Dataset versions")
    for col in ("Dataset", "Target", "Version", "Status", "Observations"):
        table.add_column(col)
    for dataset in datasets:
        table.add_row(
            dataset.id,
            dataset.target_key,
            str(dataset.version),
            dataset.status,
            str(dataset.observation_count),
        )
    console.print(table)
    console.print(f"{len(changes)} evidence-driven version-change record(s).")


@datasets_app.command("diff")
@_guard_intelligence
def datasets_diff_cmd(
    old_dataset: str = typer.Argument(...),
    new_dataset: str = typer.Argument(...),
) -> None:
    """Diff two dataset versions by experiment membership."""
    from enzyme_x.evidence_integration.service import diff_dataset_versions

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=diff_dataset_versions(session, old_dataset, new_dataset))


# -- Sprint 6: active-learning benchmark/compare/explain + research loop ------
@active_learning_app.command("benchmark")
@_guard_intelligence
def al_benchmark_cmd(
    target: str = typer.Option("tpa_release", "--target"),
    seeds: str = typer.Option("42,43,44", "--seeds"),
    rounds: int = typer.Option(4, "--rounds", min=1),
    batch_size: int = typer.Option(3, "--batch-size", min=1),
    strategies: str = typer.Option("", "--strategies"),
) -> None:
    """Run the retrospective multi-seed benchmark (hidden-label isolated)."""
    from enzyme_x.active_learning.benchmark import run_and_persist_benchmark

    seed_tuple = tuple(int(s) for s in seeds.split(",") if s.strip())
    strat_tuple = tuple(s.strip() for s in strategies.split(",") if s.strip()) or (
        "random",
        "uncertainty",
        "diversity",
        "committee",
        "knowledge_gap",
        "expected_improvement",
        "cost_aware",
        "combined",
        "pareto",
    )
    _, factory = _session_factory()
    with factory() as session:
        result = run_and_persist_benchmark(
            session,
            target_key=target,
            strategies=strat_tuple,
            seeds=seed_tuple,
            rounds=rounds,
            batch_size=batch_size,
        )
    if result.get("status") == "inconclusive":
        console.print(f"Inconclusive: {result.get('reason')}")
        console.print_json(data=result)
        return
    console.print_json(data=result.get("comparison_vs_random", {}))
    console.print(
        f"Benchmark {result.get('benchmark_id')} persisted "
        f"({result.get('persisted_evaluations')} evaluations)."
    )


@active_learning_app.command("compare")
@_guard_intelligence
def al_compare_cmd(run_a: str = typer.Argument(...), run_b: str = typer.Argument(...)) -> None:
    """Compare two acquisition runs: selection overlap + config differences."""
    from enzyme_x.active_learning.service import run_summary

    _, factory = _session_factory()
    with factory() as session:
        a = run_summary(session, run_a)
        b = run_summary(session, run_b)
    sel_a = {c["protein_id"] for c in a["candidates"] if c["selected"]}
    sel_b = {c["protein_id"] for c in b["candidates"] if c["selected"]}
    union = sel_a | sel_b
    console.print_json(
        data={
            "run_a": run_a,
            "run_b": run_b,
            "strategy_a": a["strategy"],
            "strategy_b": b["strategy"],
            "selected_only_a": sorted(sel_a - sel_b),
            "selected_only_b": sorted(sel_b - sel_a),
            "selected_both_count": len(sel_a & sel_b),
            "jaccard": (len(sel_a & sel_b) / len(union)) if union else None,
            "config_a": a["config"],
            "config_b": b["config"],
            "note": "Selection overlap only; neither run's scores are activity predictions.",
        }
    )


@active_learning_app.command("explain")
@_guard_intelligence
def al_explain_cmd(
    run_id: str = typer.Argument(...),
    protein_id: str | None = typer.Argument(None),
) -> None:
    """Explain one candidate's ranking components (or the top selected)."""
    from enzyme_x.active_learning.service import run_summary

    _, factory = _session_factory()
    with factory() as session:
        summary = run_summary(session, run_id)
    candidates = summary["candidates"]
    if protein_id:
        match = [c for c in candidates if c["protein_id"] == protein_id]
    else:
        match = [c for c in candidates if c["selected"]][:1]
    if not match:
        console.print(f"No candidate {protein_id!r} in run {run_id}.")
        return
    cand = match[0]
    comps = cand.get("components") or {}
    console.print_json(
        data={
            "run_id": run_id,
            "protein_id": cand["protein_id"],
            "rank": cand["rank"],
            "selected": cand["selected"],
            "prediction": cand["prediction"],
            "uncertainty": cand["uncertainty"],
            "domain_status": cand["domain_status"],
            "components": comps,
            "rationale": cand["rationale"],
            "reading": (
                "Components prioritise informativeness for measurement; "
                "high uncertainty is not predicted activity."
            ),
        }
    )


research_loop_app = typer.Typer(help="Persistent research iterations (Sprint 6).")
research_app.add_typer(research_loop_app, name="loop")


@research_loop_app.command("create")
@_guard_research
def research_loop_create(
    objective: str = typer.Argument(...),
    max_tasks: int | None = typer.Option(None, "--max-tasks"),
    max_llm_calls: int | None = typer.Option(None, "--max-llm-calls"),
) -> None:
    """Create a research session (iteration container) with an optional budget."""
    from enzyme_x.research.iterations import IterationManager

    _, factory = _session_factory()
    budget = (
        {"max_tasks": max_tasks, "max_llm_calls": max_llm_calls}
        if (max_tasks is not None or max_llm_calls is not None)
        else None
    )
    with factory() as session:
        manager = IterationManager(session, settings=_settings())
        console.print_json(data=manager.create(objective=objective, budget=budget))


@research_loop_app.command("run")
@_guard_research
def research_loop_run(session_id: str = typer.Argument(...)) -> None:
    """Run one iteration of a session (budget-checked, resumable)."""
    from enzyme_x.research.iterations import IterationManager

    _, factory = _session_factory()
    with factory() as session:
        manager = IterationManager(session, settings=_settings())
        iteration = manager.start_iteration(session_id)
        console.print_json(
            data={
                "iteration_id": iteration.id,
                "number": iteration.number,
                "state": iteration.state,
                "result": iteration.result,
            }
        )


@research_loop_app.command("pause")
@_guard_research
def research_loop_pause(session_id: str = typer.Argument(...)) -> None:
    """Pause a session (completed iterations are preserved)."""
    from enzyme_x.research.iterations import IterationManager

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=IterationManager(session).pause(session_id))


@research_loop_app.command("resume")
@_guard_research
def research_loop_resume(session_id: str = typer.Argument(...)) -> None:
    """Resume a paused session."""
    from enzyme_x.research.iterations import IterationManager

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=IterationManager(session).resume(session_id))


@research_loop_app.command("status")
@_guard_research
def research_loop_status(session_id: str = typer.Argument(...)) -> None:
    """Session status incl. iterations, budget consumption and plateau analysis."""
    from enzyme_x.research.iterations import IterationManager

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=IterationManager(session).status(session_id))


@research_loop_app.command("compare")
@_guard_research
def research_loop_compare(
    iteration_a: str = typer.Argument(...), iteration_b: str = typer.Argument(...)
) -> None:
    """Compare two iterations (confound-flagged)."""
    from enzyme_x.research.comparison import compare_iterations

    _, factory = _session_factory()
    with factory() as session:
        console.print_json(data=compare_iterations(session, iteration_a, iteration_b))


@research_loop_app.command("report")
@_guard_research
def research_loop_report(
    session_id: str = typer.Argument(...),
    output_dir: str = typer.Option("", "--output-dir"),
) -> None:
    """Generate the reproducible research report (Markdown + JSON)."""
    from enzyme_x.research.report import build_report, write_reports

    _, factory = _session_factory()
    with factory() as session:
        report = build_report(session, session_id=session_id)
    if output_dir:
        paths = write_reports(report, output_dir)
        console.print_json(data={"paths": paths, "content_sha256": report["content_sha256"]})
    else:
        console.print_json(data=report["executive_summary"])


@research_app.command("gaps")
@_guard_research
def research_gaps_cmd(
    session_id: str | None = typer.Option(None, "--session"),
    status: str | None = typer.Option(None, "--status"),
) -> None:
    """List knowledge gaps (deterministic rules; newest priorities first)."""
    from enzyme_x.database.repositories import ResearchRepository

    _, factory = _session_factory()
    with factory() as session:
        gaps = ResearchRepository(session).gaps_for(session_id=session_id, status=status, limit=100)
    table = Table(title="Knowledge gaps")
    for col in ("Gap key", "Category", "Priority", "Status", "Title"):
        table.add_column(col)
    for gap in gaps:
        table.add_row(
            gap.gap_key, gap.category, str(gap.priority_score), gap.status, gap.title[:80]
        )
    console.print(table)


@research_app.command("iterations")
@_guard_research
def research_iterations_cmd(session_id: str = typer.Argument(...)) -> None:
    """List iterations of a research session."""
    from enzyme_x.research.iterations import IterationManager

    _, factory = _session_factory()
    with factory() as session:
        status = IterationManager(session).status(session_id)
    table = Table(title=f"Iterations of {session_id}")
    for col in ("#", "State", "Result", "Iteration ID"):
        table.add_column(col)
    for it in status["iterations"]:
        table.add_row(str(it["number"]), str(it["state"]), str(it["result"]), it["id"])
    console.print(table)
    console.print_json(data={"plateau": status["plateau"]})


# ---------------------------------------------------------------------------
# Policy & security layer (Milestone 11)
# ---------------------------------------------------------------------------
policy_app = typer.Typer(
    help="Central policy layer: the rule table, decisions and the audit chain."
)
app.add_typer(policy_app, name="policy")


def _policy_engine():  # type: ignore[no-untyped-def]
    from enzyme_x.policy.audit import JsonlPolicyAuditSink
    from enzyme_x.policy.engine import PolicyEngine

    settings = _settings()
    return PolicyEngine.from_settings(
        settings, audit=JsonlPolicyAuditSink(settings.resolved_policy_audit_path)
    )


@policy_app.command("rules")
@_guard_research
def policy_rules(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """Print the permission table that is in force (the only thing that grants anything)."""
    from enzyme_x.policy.defaults import PolicyConfig, describe_defaults

    payload = describe_defaults(PolicyConfig.from_settings(_settings()))
    if as_json:
        console.print_json(data=payload)
        return
    table = Table(title="Enzyme-X policy rules")
    for column in ("Action", "Capability", "Principals", "Ceiling", "Gate"):
        table.add_column(column)
    for rule in payload["rules"]:
        gate = []
        if rule["requires_approval"]:
            gate.append("approval")
        if rule["trusted_write"]:
            gate.append("human-only")
        if rule["requires_registered_runner"]:
            gate.append("runner")
        if rule["requires_service"]:
            gate.append("service")
        if rule["network"]:
            gate.append("network")
        table.add_row(
            rule["action"],
            rule["capability"],
            ",".join(rule["kinds"]),
            rule["max_sensitivity"],
            ", ".join(gate) or "-",
        )
    console.print(table)
    console.print_json(data={"config": payload["config"], "notes": payload["notes"]})


@policy_app.command("decisions")
@_guard_research
def policy_decisions(
    limit: int = typer.Option(20, "--limit", help="How many recent decisions to print."),
    decision: str | None = typer.Option(
        None, "--decision", help="Filter on allow | require_approval | deny."
    ),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Show recent policy decisions (append-only; secrets already redacted)."""
    engine = _policy_engine()
    items = engine.decisions(limit=limit, decision=decision)
    if as_json:
        console.print_json(data={"count": len(items), "items": items})
        return
    table = Table(title="Recent policy decisions")
    for column in ("When", "Principal", "Action", "Decision", "Reason", "Decision id"):
        table.add_column(column)
    for item in items:
        table.add_row(
            item["timestamp"][:19],
            f"{item['principal_id']} ({item['principal_kind']})",
            item["action"],
            item["decision"],
            item["reason"],
            item["decision_id"],
        )
    console.print(table)


@policy_app.command("verify")
@_guard_research
def policy_verify(as_json: bool = typer.Option(False, "--json", help="Raw JSON.")) -> None:
    """Verify the hash chain of the decision log (tamper detection, not repair)."""
    result = _policy_engine().verify_audit()
    if as_json:
        console.print_json(data=result)
        return
    if result.get("ok"):
        console.print(
            f"[green]policy audit chain intact[/green] ({result.get('count', 0)} records)"
        )
    else:
        console.print(f"[red]policy audit chain broken[/red] {result}")
        raise typer.Exit(code=1)


@policy_app.command("check")
@_guard_research
def policy_check(
    action: str = typer.Argument(
        ..., help="Rule name, e.g. evidence.promote (`enzyme-x policy rules` lists them)."
    ),
    kind: str = typer.Option("agent", "--kind", help="human | agent | service | anonymous."),
    role: str = typer.Option("worker", "--role", help="Principal role."),
    destination: str | None = typer.Option(None, "--destination", help="URL to evaluate."),
    capability: str | None = typer.Option(None, "--capability", help="Override the capability."),
    sensitivity: str = typer.Option("internal", "--sensitivity", help="Data classification."),
    approval: str | None = typer.Option(None, "--approval", help="Approval reference held."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Ask the engine what it would decide, and record the answer.

    This is a deployment check for an operator: it evaluates and logs a decision, it never
    performs the action. It cannot mint an approval — a reference passed with ``--approval``
    still has to be one the principal holds.
    """
    from dataclasses import replace

    from enzyme_x.policy.contracts import PolicyRequest, Principal, Resource
    from enzyme_x.policy.semantics import Capability, PrincipalKind, Sensitivity

    engine = _policy_engine()
    kinds = {item.value: item for item in PrincipalKind}
    if kind not in kinds:
        _fail(f"unknown principal kind {kind!r}; choose from {sorted(kinds)}")
    caps = {item.value: item for item in Capability}
    sensitivities = {item.name.lower(): item for item in Sensitivity}
    principal_kind = kinds[kind]
    if principal_kind is PrincipalKind.AGENT:
        principal = Principal.agent(role)
    elif principal_kind is PrincipalKind.ANONYMOUS:
        principal = Principal.anonymous()
    else:
        principal = Principal(
            principal_id=f"{kind}:{role}",
            kind=principal_kind,
            role=role,
            authenticated=principal_kind is PrincipalKind.HUMAN,
        )
    if approval:
        reference = approval if ":" in approval else f"{action}:{approval}"
        principal = replace(principal, approvals=principal.approvals | {reference})
    capability_value = caps.get(capability) if capability else None
    request = PolicyRequest(
        action=action,
        principal=principal,
        resource=Resource(
            kind="cli",
            name=action,
            capability=capability_value or Capability.READ,
            sensitivity=sensitivities.get(sensitivity, Sensitivity.INTERNAL),
            destination=destination,
        ),
    )
    verdict = engine.evaluate(request)
    payload = {
        "action": action,
        "principal": principal.to_dict(),
        "verdict": verdict.to_dict(),
    }
    if as_json:
        console.print_json(data=payload)
        return
    console.print_json(data=payload["verdict"])


# ---------------------------------------------------------------------------
# Evaluation programme (Milestone 12)
# ---------------------------------------------------------------------------
eval_app = typer.Typer(
    help="Evaluation programme: reviewed suite, runs, gates, ablations and human review."
)
app.add_typer(eval_app, name="eval")

kaggle_app = typer.Typer(
    help="Kaggle 2×T4 hardware evidence: measure the box, verify what came back."
)
app.add_typer(kaggle_app, name="kaggle")


def _evaluation_suite(suite_path: str | None = None):  # type: ignore[no-untyped-def]
    from enzyme_x.evaluation.suite import load_suite

    settings = _settings()
    chosen = suite_path or settings.evaluation_suite_file
    return load_suite(chosen)


def _evaluation_store():  # type: ignore[no-untyped-def]
    from enzyme_x.evaluation.store import EvaluationStore

    return EvaluationStore(_settings().evaluation_path)


def _evaluation_system(name: str):  # type: ignore[no-untyped-def]
    """Resolve ``--system``: a registered system, or ``module:function`` wrapped as a system."""

    import importlib

    from enzyme_x.evaluation.contracts import SystemConfig
    from enzyme_x.evaluation.semantics import SystemKind
    from enzyme_x.evaluation.systems import CallableSystem, build_system

    if ":" not in name:
        return build_system(name)
    module_name, _, attribute = name.partition(":")
    module = importlib.import_module(module_name)
    fn = getattr(module, attribute, None)
    if not callable(fn):
        _fail(f"{name!r} does not resolve to a callable")
    return CallableSystem(
        SystemConfig(
            id=f"callable-{attribute}", kind=SystemKind.HARNESS, engine=f"callable:{name}"
        ),
        fn,
    )


def _evaluation_budget(loaded) -> None:  # type: ignore[no-untyped-def]
    """Refuse a run whose declared budgets are beyond the configured ceiling."""

    settings = _settings()
    total_cost = sum(task.budget.cost_usd for task in loaded.suite.tasks)
    total_compute = sum(task.budget.compute_minutes for task in loaded.suite.tasks)
    if total_cost > settings.evaluation_max_cost_usd + 1e-9:
        _fail(
            f"declared suite spend ${total_cost:.2f} exceeds ENZYME_X_EVALUATION_MAX_COST_USD "
            f"({settings.evaluation_max_cost_usd:.2f}); nothing was run"
        )
    if total_compute > settings.evaluation_max_compute_minutes + 1e-9:
        _fail(
            f"declared suite compute {total_compute:.1f} min exceeds "
            f"ENZYME_X_EVALUATION_MAX_COMPUTE_MINUTES "
            f"({settings.evaluation_max_compute_minutes:.1f}); nothing was run"
        )


def _print_metrics_block(block) -> None:  # type: ignore[no-untyped-def]
    table = Table(title=block.label)
    for column in ("Metric", "Value", "95% interval", "n"):
        table.add_column(column)
    for item in block.metrics:
        interval = (
            f"{item.low:.3f}–{item.high:.3f}"
            if item.low is not None and item.high is not None
            else "-"
        )
        table.add_row(item.metric.value, f"{item.value:.4f}", interval, str(item.n))
    console.print(table)


@eval_app.command("suite")
@_guard_research
def eval_suite(
    suite_path: str | None = typer.Option(None, "--suite", help="Suite file (default: packaged)."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Show the loaded suite: version, digest, coverage and review state."""
    loaded = _evaluation_suite(suite_path)
    manifest = loaded.manifest()
    if as_json:
        console.print_json(data=manifest)
        return
    table = Table(title=f"{loaded.suite.suite} v{loaded.version}")
    for column in ("Category", "Tasks"):
        table.add_column(column)
    for name, count in manifest["coverage"].items():
        table.add_row(name, str(count))
    console.print(table)
    console.print_json(
        data={
            "digest": loaded.digest,
            "source": loaded.source,
            "n_tasks": manifest["n_tasks"],
            "missing_categories": manifest["missing_categories"],
            "review_status": loaded.review_status,
        }
    )
    from enzyme_x.evaluation.suite import review_gate

    allowed, reasons = review_gate(loaded.suite)
    if not allowed:
        console.print("[yellow]comparative labels withheld:[/yellow] " + "; ".join(reasons))


@eval_app.command("run")
@_guard_research
def eval_run(
    system: str | None = typer.Option(None, "--system", help="System id, or module:function."),
    suite_path: str | None = typer.Option(None, "--suite", help="Suite file (default: packaged)."),
    task: list[str] = typer.Option([], "--task", help="Restrict to task ids (repeatable)."),
    seed: int = typer.Option(0, "--seed", help="Seed recorded in the manifest."),
    repetitions: int | None = typer.Option(
        None, "--repetitions", help="Runs per task (default: setting)."
    ),
    store: bool = typer.Option(True, "--store/--no-store", help="Persist the run."),
    report_path: str | None = typer.Option(
        None, "--report", help="Write the markdown report here."
    ),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON summary."),
) -> None:
    """Run a suite against a system, score it, and store the run."""
    from pathlib import Path

    from enzyme_x.evaluation.report import render_markdown, report_json
    from enzyme_x.evaluation.runner import EvaluationRunner, RunSpec

    settings = _settings()
    loaded = _evaluation_suite(suite_path)
    _evaluation_budget(loaded)
    runner_system = _evaluation_system(system or settings.evaluation_default_system)
    runner = EvaluationRunner(loaded, workspace=settings.evaluation_path / "scratch")
    output = runner.execute(
        RunSpec(
            system=runner_system,
            task_ids=list(task) or None,
            repetitions=repetitions or settings.evaluation_default_repetitions,
            seed=seed,
        )
    )
    report = render_markdown(output.record, suite_source=loaded.source)
    if store:
        _evaluation_store().save(output.record, raw=output.raw, report=report)
    if report_path:
        Path(report_path).expanduser().write_text(report, encoding="utf-8")
    if as_json:
        console.print_json(data=report_json(output.record))
        return
    console.print(report)


@eval_app.command("runs")
@_guard_research
def eval_runs(
    limit: int = typer.Option(20, "--limit", help="How many runs to list."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """List stored runs, newest first."""
    items = _evaluation_store().list_runs(limit=limit)
    if as_json:
        console.print_json(data={"count": len(items), "items": items})
        return
    if not items:
        console.print("[yellow]no stored runs[/yellow]")
        return
    table = Table(title="Stored evaluation runs")
    for column in ("Run", "System", "Suite", "Tasks", "Completion", "Started"):
        table.add_column(column)
    for item in items:
        table.add_row(
            item["run_id"],
            f"{item['system_id']} ({item['system_kind']})",
            str(item.get("suite_version")),
            str(item.get("n_tasks")),
            "-" if item.get("task_completion") is None else f"{item['task_completion']:.3f}",
            str(item.get("started_at", ""))[:19],
        )
    console.print(table)


@eval_app.command("show")
@_guard_research
def eval_show(
    run_id: str = typer.Argument(..., help="Stored run id."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Show one stored run's metrics and limitations."""
    from enzyme_x.evaluation.report import report_json

    record = _evaluation_store().load(run_id)
    if as_json:
        console.print_json(data=report_json(record))
        return
    if record.metrics is not None:
        _print_metrics_block(record.metrics)
    for limitation in record.limitations:
        console.print(f"[dim]- {limitation}[/dim]")


@eval_app.command("report")
@_guard_research
def eval_report(
    run_id: str = typer.Argument(..., help="Stored run id."),
    output_path: str | None = typer.Option(None, "--output", help="Write to this file."),
) -> None:
    """Render (or re-render) the markdown report for a stored run."""
    from pathlib import Path

    from enzyme_x.evaluation.report import render_markdown

    store = _evaluation_store()
    record = store.load(run_id)
    report = render_markdown(record)
    if output_path:
        Path(output_path).expanduser().write_text(report, encoding="utf-8")
        console.print(f"[green]report written[/green] {output_path}")
    else:
        store.write_report(run_id, report)
        console.print(report)


@eval_app.command("gate")
@_guard_research
def eval_gate(
    baseline: str = typer.Option(..., "--baseline", help="Baseline run id."),
    candidate: str = typer.Option(..., "--candidate", help="Candidate run id."),
    thresholds: str | None = typer.Option(None, "--thresholds", help="Threshold file."),
    override_reviewer: str | None = typer.Option(
        None, "--override-reviewer", help="Named human recording an override."
    ),
    override_reason: str | None = typer.Option(
        None, "--override-reason", help="Why the failed thresholds are accepted (>= 20 chars)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Compare two stored runs against the regression thresholds."""
    from enzyme_x.evaluation.contracts import GateOverride
    from enzyme_x.evaluation.gates import evaluate_gates, load_thresholds

    store = _evaluation_store()
    baseline_record = store.load(baseline)
    candidate_record = store.load(candidate)
    override = None
    if (override_reviewer is None) != (override_reason is None):
        _fail("an override needs both --override-reviewer and --override-reason")
    if override_reviewer is not None and override_reason is not None:
        override = GateOverride(
            reviewer=override_reviewer,
            reason=override_reason,
            baseline_run=baseline,
            candidate_run=candidate,
            failed_metrics=[],
        )
    report = evaluate_gates(
        baseline_record,
        candidate_record,
        load_thresholds(thresholds),
        override=override,
    )
    if as_json:
        console.print_json(data=report.model_dump(mode="json"))
    else:
        table = Table(title=f"Gate: {baseline} → {candidate}")
        for column in ("Metric", "Baseline", "Candidate", "Delta", "Verdict", "Why"):
            table.add_column(column)
        for item in report.outcomes:
            table.add_row(
                item.metric.value,
                "-" if item.baseline is None else f"{item.baseline:.4f}",
                "-" if item.candidate is None else f"{item.candidate:.4f}",
                "-" if item.delta is None else f"{item.delta:+.4f}",
                item.verdict.value,
                item.rationale,
            )
        console.print(table)
        for line in report.disclosed:
            console.print(f"[dim]{line}[/dim]")
        console.print(f"decision: [bold]{report.decision.value}[/bold] ({report.n_failed} failed)")
    if report.decision.value == "fail":
        raise typer.Exit(code=1)


@eval_app.command("ablation")
@_guard_research
def eval_ablation(
    systems: str = typer.Option(..., "--systems", help="Comma-separated system ids."),
    suite_path: str | None = typer.Option(None, "--suite", help="Suite file (default: packaged)."),
    task: list[str] = typer.Option([], "--task", help="Restrict to task ids (repeatable)."),
    iterations: int = typer.Option(1000, "--iterations", help="Bootstrap resamples."),
    repetitions: int = typer.Option(1, "--repetitions", help="Runs per task per system."),
    seed: int = typer.Option(0, "--seed", help="Bootstrap and run seed."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Run several systems on the same tasks and compare them pairwise."""
    from enzyme_x.evaluation.ablation import AblationRunner, ablation_request
    from enzyme_x.evaluation.runner import EvaluationRunner

    settings = _settings()
    loaded = _evaluation_suite(suite_path)
    _evaluation_budget(loaded)
    ids = [item.strip() for item in systems.split(",") if item.strip()]
    if len(ids) < 2:
        _fail("an ablation needs at least two systems")
    resolved = {identifier: _evaluation_system(identifier) for identifier in ids}
    runner = EvaluationRunner(loaded, workspace=settings.evaluation_path / "scratch")
    request = ablation_request(
        loaded.version,
        [resolved[identifier].config for identifier in ids],
        task_ids=list(task) or None,
        repetitions=repetitions,
        bootstrap_iterations=iterations,
        seed=seed,
    )
    outcome = AblationRunner(loaded, runner=runner).run(request, systems=resolved)
    store = _evaluation_store()
    for system_id, record in outcome.runs.items():
        if not store.exists(record.manifest.run_id):
            store.save(record, raw=outcome.raws.get(system_id))
    result = outcome.result
    if as_json:
        console.print_json(data=result.model_dump(mode="json"))
    else:
        table = Table(title="Paired comparisons")
        for column in (
            "Metric",
            "A",
            "B",
            "A value",
            "B value",
            "Difference",
            "95% interval",
            "Verdict",
        ):
            table.add_column(column)
        for item in result.comparisons:
            table.add_row(
                item.metric.value,
                item.a_system,
                item.b_system,
                f"{item.a_value:.4f}",
                f"{item.b_value:.4f}",
                f"{item.difference:+.4f}",
                "-" if item.low is None else f"{item.low:+.4f} to {item.high:+.4f}",
                item.verdict.value,
            )
        console.print(table)
        for line in result.disclosure:
            console.print(f"[dim]{line}[/dim]")
        if result.ranking:
            console.print(f"ranking: [bold]{' > '.join(result.ranking)}[/bold]")
        else:
            console.print(
                "[yellow]no ranking:[/yellow] the comparisons do not separate the systems"
            )
        console.print(f"best: {result.best or '-'} | verdict: {result.verdict.value}")


@eval_app.command("packet")
@_guard_research
def eval_packet(
    run_id: str = typer.Argument(..., help="Stored run id."),
    output_path: str | None = typer.Option(None, "--output", help="Where to write the packet."),
    max_cases: int = typer.Option(40, "--max-cases", help="Maximum cases in the packet."),
    seed: int = typer.Option(0, "--seed", help="Sampling seed."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Build a blinded human-review packet from a stored run."""
    from pathlib import Path

    from enzyme_x.evaluation.review import build_packet, save_packet

    store = _evaluation_store()
    record = store.load(run_id)
    raw = {
        score.task_id: store.load_raw(run_id, score.task_id)
        for score in record.results
        if (store._path_for(run_id) / "raw" / f"{score.task_id}.json").is_file()
    }
    packet, mapping = build_packet(record, raw, seed=seed, max_cases=max_cases)
    destination = Path(output_path or (store.root / run_id / "review_packet.json"))
    save_packet(packet, destination)
    if as_json:
        console.print_json(data=packet.model_dump(mode="json"))
    else:
        console.print(
            f"[green]packet written[/green] {destination} ({len(packet.cases)} cases, "
            f"{len(mapping)} system label(s))"
        )
        console.print(
            "[yellow]keep the label mapping safe[/yellow]: the packet carries only its digest "
            f"({packet.blind_map_digest[:12]}…) so reviewers cannot tell systems apart"
        )


@eval_app.command("review")
@_guard_research
def eval_review(
    packet: str = typer.Option(..., "--packet", help="Packet JSON file."),
    reviews: str = typer.Option(..., "--reviews", help="Reviews JSON (list of HumanReview)."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON."),
) -> None:
    """Ingest human reviews: coverage, Cohen's kappa and adjudication state."""
    import json
    from pathlib import Path

    from enzyme_x.evaluation.contracts import HumanReview
    from enzyme_x.evaluation.review import ingest_reviews, load_packet

    loaded_packet = load_packet(packet)
    payload = json.loads(Path(reviews).expanduser().read_text(encoding="utf-8"))
    entries = payload["reviews"] if isinstance(payload, dict) else payload
    ingestion = ingest_reviews(
        loaded_packet, [HumanReview.model_validate(item) for item in entries]
    )
    if as_json:
        console.print_json(data=ingestion.model_dump(mode="json"))
        return
    console.print_json(
        data={
            "packet": ingestion.packet_id,
            "coverage": ingestion.coverage,
            "kappa": ingestion.kappa,
            "kappa_interpretation": ingestion.kappa_interpretation,
            "needs_adjudication": ingestion.needs_adjudication,
            "unblinded": ingestion.unblinded,
        }
    )


@app.command("benchmark")
@_guard_research
def benchmark(
    system: str | None = typer.Option(None, "--system", help="System id, or module:function."),
    repetitions: int | None = typer.Option(None, "--repetitions", help="Runs per task."),
    min_completion: float | None = typer.Option(
        None, "--min-completion", help="Exit non-zero if task completion is below this."
    ),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON summary."),
) -> None:
    """Run the packaged suite end to end and store the run (the CI benchmark)."""
    from enzyme_x.evaluation.report import render_markdown, report_json
    from enzyme_x.evaluation.runner import EvaluationRunner, RunSpec
    from enzyme_x.evaluation.semantics import MetricName

    settings = _settings()
    loaded = _evaluation_suite(None)
    _evaluation_budget(loaded)
    runner_system = _evaluation_system(system or settings.evaluation_default_system)
    runner = EvaluationRunner(loaded, workspace=settings.evaluation_path / "scratch")
    output = runner.execute(
        RunSpec(
            system=runner_system,
            repetitions=repetitions or settings.evaluation_default_repetitions,
            seed=0,
        )
    )
    report = render_markdown(output.record, suite_source=loaded.source)
    _evaluation_store().save(output.record, raw=output.raw, report=report)
    if as_json:
        console.print_json(data=report_json(output.record))
    else:
        console.print(report)
    if min_completion is not None:
        metrics = output.record.metrics
        completion = metrics.get(MetricName.TASK_COMPLETION) if metrics else None
        if completion is None or completion < min_completion:
            console.print(
                f"[red]task completion {completion} is below "
                f"--min-completion {min_completion}[/red]"
            )
            raise typer.Exit(code=1)


@kaggle_app.command("preflight")
def kaggle_preflight(
    as_json: bool = typer.Option(
        False, "--json", help="Raw JSON (the manifest's preflight block)."
    ),
    no_benchmark: bool = typer.Option(
        False, "--no-benchmark", help="Skip the measured matmul throughput on each GPU."
    ),
) -> None:
    """Measure this machine: GPUs, VRAM, fp16, cross-device copy, throughput.

    Exit code 0 only when every required check measured something. A box without a GPU exits 2
    with the reasons — that is the honest answer, not a failure of the tool.
    """
    from enzyme_x.kaggle import collect_preflight

    report = collect_preflight(run_benchmark=not no_benchmark)
    if as_json:
        console.print_json(data=report)
    else:
        table = Table(title="Kaggle 2xT4 preflight")
        for col in ("Check", "Status", "Detail"):
            table.add_column(col)
        for check in report["checks"]:
            style = {"ok": "green", "failed": "red", "skipped": "yellow"}.get(check["status"], "")
            table.add_row(check["name"], f"[{style}]{check['status']}[/{style}]", check["detail"])
        console.print(table)
        for gpu in report["gpus"]:
            console.print(
                f"  cuda:{gpu['index']}  {gpu['name']}  {gpu['total_memory_gib']} GiB  "
                f"CC {gpu['capability']}"
            )
        for device, measured in (report.get("throughput") or {}).items():
            console.print(
                f"  {device}: {measured['tflops']} TFLOP/s fp16 "
                f"({measured['size']}^3, best of {measured['reps']})"
            )
        console.print(
            "[green]gpu_verified[/green]"
            if report["gpu_verified"]
            else "[yellow]gpu_verified: false[/yellow]"
        )
        for note in report["notes"]:
            console.print(f"  - {note}")
    raise typer.Exit(code=0 if report["gpu_verified"] else 2)


@kaggle_app.command("verify")
def kaggle_verify(
    bundle: str = typer.Argument(..., help="Downloaded results directory or .zip."),
    as_json: bool = typer.Option(False, "--json", help="Raw JSON verdict."),
) -> None:
    """Verify a returned Kaggle bundle: hardware, stages, commit, checksums, declared verdict.

    Exit codes: 0 verified, 3 ran but not GPU-verified, 1 damaged or contradictory.
    """
    from enzyme_x.kaggle import verify_bundle

    verdict = verify_bundle(Path(bundle))
    if as_json:
        console.print_json(data=verdict)
    else:
        style = {"verified": "green", "partial": "yellow", "damaged": "red"}.get(
            verdict["verdict"], "white"
        )
        bundle_label = verdict.get("bundle")
        console.print(
            f"[bold]bundle[/bold] {bundle_label} -> [{style}]{verdict['verdict']}[/{style}]"
        )
        table = Table(title="Evidence")
        for col in ("Check", "Status", "Detail"):
            table.add_column(col)
        for check in verdict["checks"]:
            check_style = {"ok": "green", "failed": "red", "skipped": "yellow"}.get(
                check["status"], ""
            )
            table.add_row(
                check["name"], f"[{check_style}]{check['status']}[/{check_style}]", check["detail"]
            )
        console.print(table)
        package = verdict.get("package") or {}
        if package:
            console.print(
                f"  produced by enzyme-x {package.get('version')} at commit "
                f"{package.get('commit')} on {verdict.get('generated_at')}"
            )
        for reason in verdict["reasons"]:
            console.print(f"  [yellow]why:[/yellow] {reason}")
    raise typer.Exit(code={"verified": 0, "partial": 3}.get(verdict["verdict"], 1))
