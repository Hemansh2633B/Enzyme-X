#!/usr/bin/env python3
"""WP1: fill only missing publication years from configured literature APIs.

Usage (the database schema is never initialised implicitly):
    ENZYME_X_DATABASE_URL=sqlite:////absolute/path/to/kaggle.db \
        PYTHONPATH=src python3 scripts/recover_publication_years.py --out recovery.json

Add ``--dry-run`` to perform lookups without writing.  The command uses the
repository's Crossref and Europe PMC adapters; it does not invent endpoints or
revision identifiers.  Exit 0 means all selected rows were resolved (or there
were no candidates), exit 3 means unresolved/blocked rows remain, and exit 1
means the database or command could not be run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from enzyme_x.config import Settings, get_settings  # noqa: E402
from enzyme_x.database.session import create_engine_and_sessionmaker  # noqa: E402
from enzyme_x.literature.providers.registry import build_providers  # noqa: E402
from enzyme_x.literature.recovery import recover_missing_publication_years  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="SQLAlchemy URL; defaults to ENZYME_X_DATABASE_URL")
    parser.add_argument("--out", type=Path, help="write the JSON report to this path")
    parser.add_argument("--dry-run", action="store_true", help="look up years without writing")
    parser.add_argument("--limit", type=int, help="maximum missing-year rows to inspect")
    parser.add_argument(
        "--providers",
        default="crossref,europe_pmc",
        help="ordered provider names (default: crossref,europe_pmc)",
    )
    return parser


async def _recover(settings: Settings, args: argparse.Namespace) -> dict[str, Any]:
    provider_set = build_providers(
        settings,
        enabled=[item.strip() for item in args.providers.split(",") if item.strip()],
    )
    engine = None
    try:
        engine, factory = create_engine_and_sessionmaker(settings)
        with factory() as session:
            return await recover_missing_publication_years(
                session,
                provider_set.providers,
                dry_run=args.dry_run,
                limit=args.limit,
            )
    finally:
        await provider_set.close()
        if engine is not None:
            engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")
    settings = get_settings()
    if args.database_url:
        settings = settings.model_copy(update={"database_url": args.database_url})
    try:
        report = asyncio.run(_recover(settings, args))
    except (SQLAlchemyError, OSError) as exc:
        report = {
            "status": "blocked",
            "dry_run": args.dry_run,
            "error": f"{type(exc).__name__}: {exc}",
        }
        exit_code = 1
    else:
        exit_code = 0 if report["status"] == "ok" else 3

    rendered = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
