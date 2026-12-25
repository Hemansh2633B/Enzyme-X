"""Performance regression guards (post-optimisation).

The dashboard statistics were rewritten from per-protein N+1 queries
(910 statements at 300 proteins) to SQL aggregates. These tests pin the
statement count so the regression cannot creep back, and pin the lazy
pandas boundary that keeps CLI startup fast.
"""

from __future__ import annotations

import subprocess
import sys

from sqlalchemy import event

from enzyme_x.database.models import Experiment, Protein
from enzyme_x.knowledge_graph.dashboard import overview, protein_statistics

AA = "ACDEFGHIKLMNPQRSTVWY"


def _seed(db, proteins: int = 25, experiments: int = 40) -> None:
    rows = []
    for i in range(proteins):
        protein = Protein(
            name=f"Perf enzyme {i}",
            sequence=AA * 5,
            sequence_length=len(AA) * 5,
            source="synthetic_test",
            source_id=f"perf-P{i:04d}",
        )
        db.add(protein)
        rows.append(protein)
    db.flush()
    for i in range(experiments):
        db.add(
            Experiment(
                protein_id=rows[i % proteins].id,
                endpoint="TPA_concentration",
                value=1.0,
                unit="mM",
                material_category="polymer",
                source="synthetic_test",
                source_record_id=f"perf-exp-{i}",
                evidence_type="experimental",
            )
        )
    db.commit()


def test_dashboard_statement_count_is_bounded(db) -> None:
    _seed(db)
    engine = db.get_bind()
    counter = {"n": 0}

    def _before(conn, cursor, statement, parameters, context, executemany) -> None:
        counter["n"] += 1

    event.listen(engine, "before_cursor_execute", _before)
    try:
        counter["n"] = 0
        result = overview(db)
        overview_sql = counter["n"]
        counter["n"] = 0
        protein_statistics(db)
        protein_sql = counter["n"]
    finally:
        event.remove(engine, "before_cursor_execute", _before)

    assert result["proteins_total"] == 25
    # Old N+1 implementation issued >75 statements for overview alone
    # (3 per protein) plus full-table loads; aggregates stay constant.
    assert overview_sql < 40, f"overview issued {overview_sql} statements"
    assert protein_sql < 40, f"protein_statistics issued {protein_sql} statements"


def test_exporters_import_stays_pandas_free() -> None:
    code = (
        "import sys, enzyme_x.datasets.exporters as m; "
        "sys.exit(1 if 'pandas' in sys.modules else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr.decode()[-500:]
