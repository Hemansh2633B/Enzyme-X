# Scientific Knowledge Graph — Overview

Phase 5 adds a typed knowledge-graph projection over the existing relational
database. The relational database (Phases 1–4) remains the **single source of
truth**; the graph is a derived, rebuildable projection stored in
`graph_nodes` / `graph_edges` tables and materialized in memory with NetworkX
for analytics. There is no second database and no mandatory graph server
(Neo4j remains an optional future backend).

## Design rules

- Every node and edge is **typed** (see `02-entity-types.md`).
- Every edge carries **provenance**: source database, source record id,
  evidence reference, confidence, review status, evidence status and the
  graph version that created it.
- Edge evidence kinds are distinguished: `experimental`, `literature`,
  `computational`, `hypothesis`, `inferred`. Inferred associations are never
  presented as confirmed activity.
- The projection is built by diff-synchronization (`sync_graph`): unchanged
  rows are untouched, vanished rows are deleted, and validation failures are
  reported on the synchronization record — the graph is never silently
  inconsistent.

## Entry points

| Purpose | API | CLI |
|---|---|---|
| Build / sync | `POST /api/v1/graph/synchronize` | `enzyme-x graph sync` |
| Quality report | `GET /api/v1/graph/quality` | `enzyme-x graph validate` |
| Explore | `GET /api/v1/graph/subgraph` | `enzyme-x graph neighbors` |
