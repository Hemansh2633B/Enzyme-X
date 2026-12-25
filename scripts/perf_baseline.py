"""Reproducible performance baseline measurements (Phase 7, §23).

Measures, on the currently configured database:
- CLI startup (`enzyme-x --help`) in a subprocess;
- FastAPI app construction;
- median latency of health/dashboard/graph endpoints via TestClient;
- incremental graph sync (no-op path) wall time;
- active-learning recommendation (no predictions) wall time;
- peak RSS of this process.

Usage: uv run python scripts/perf_baseline.py [--requests 20]
Output: JSON on stdout. Numbers are environment-specific — record yours
with docs/production/performance-baseline.md as the template.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time


def _time_cli() -> float:
    best = float("inf")
    for _ in range(2):
        started = time.perf_counter()
        subprocess.run(
            [sys.executable, "-m", "enzyme_x.cli.main", "--help"],
            capture_output=True,
            check=False,
        )
        best = min(best, time.perf_counter() - started)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()

    from fastapi.testclient import TestClient

    from enzyme_x import __version__
    from enzyme_x.api.main import create_app
    from enzyme_x.config import get_settings
    from enzyme_x.database.session import create_engine_and_sessionmaker

    settings = get_settings()
    results: dict[str, object] = {
        "enzyme_x_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "database_url_scheme": settings.resolved_database_url.split(":")[0],
    }

    results["cli_help_seconds"] = round(_time_cli(), 3)

    started = time.perf_counter()
    app = create_app(settings=settings)
    factory = app.state.session_factory
    if factory is None:
        _, factory = create_engine_and_sessionmaker(settings)
    results["app_construction_seconds"] = round(time.perf_counter() - started, 3)

    client = TestClient(app, raise_server_exceptions=False)

    def median_latency(path: str) -> float:
        samples = []
        for _ in range(args.requests):
            t0 = time.perf_counter()
            client.get(path)
            samples.append((time.perf_counter() - t0) * 1000)
        return round(statistics.median(samples), 2)

    results["health_live_median_ms"] = median_latency("/health/live")
    results["dashboard_overview_median_ms"] = median_latency("/api/v1/dashboard/overview")
    results["graph_overview_median_ms"] = median_latency("/api/v1/graph/overview")

    protein_nodes = client.get("/api/v1/graph/nodes?entity_type=protein&limit=1").json()
    items = protein_nodes.get("items") or []
    if items:
        key = items[0]["node_key"]
        path = f"/api/v1/graph/subgraph?center={key}&depth=2&limit=200"
        results["graph_subgraph_depth2_median_ms"] = median_latency(path)
        results["graph_subgraph_center"] = key
    else:
        results["graph_subgraph_depth2_median_ms"] = None

    with factory() as session:
        from enzyme_x.knowledge_graph.builder import sync_graph

        t0 = time.perf_counter()
        sync_graph(session)
        results["graph_incremental_sync_seconds"] = round(time.perf_counter() - t0, 3)

        from enzyme_x.active_learning.service import recommend

        t0 = time.perf_counter()
        recommend(
            session,
            settings,
            target_key="tpa_release",
            strategy="combined",
            batch_size=5,
            use_predictions=False,
        )
        results["active_learning_recommend_seconds"] = round(time.perf_counter() - t0, 3)

    results["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
