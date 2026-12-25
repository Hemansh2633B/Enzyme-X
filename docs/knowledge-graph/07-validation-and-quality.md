# Knowledge Graph — Validation and Quality

`validate_graph(session)` (CLI: `enzyme-x graph validate`) reports:

- total nodes/edges and breakdowns by type/relationship;
- **invalid edges** — stored edges failing registry validation (target: 0);
- **duplicate edges** — collisions on the edge identity (target: 0);
- **orphan nodes** — nodes with no edges (e.g. empty Phase 3 datasets,
  registered data sources nothing references yet); reported, not hidden;
- edges missing provenance (`source_database` empty/unknown);
- latest synchronization status and graph version.

`GET /api/v1/graph/quality` returns the same report for the dashboard.

Healthy operation: run `graph sync`, then check `invalid_edges == 0` and
`duplicate_edges == 0`. Orphans are informational: they usually mean
registered-but-unmeasured entities, which is precisely what active learning
targets.
