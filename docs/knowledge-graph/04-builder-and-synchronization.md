# Knowledge Graph — Builder and Synchronization

Implementation: `src/enzyme_x/knowledge_graph/builder.py`.

- `compute_projection(session)` walks the relational schema and builds the
  desired node/edge sets in memory, validating every relationship against
  the registry.
- `sync_graph(session, mode="incremental"|"full")` diffs the projection
  against stored `graph_nodes`/`graph_edges`:
  - new rows are inserted, changed rows updated, vanished rows deleted;
  - unchanged rows keep their ids and `graph_version`;
  - a `GraphSynchronization` row records mode, counts, errors and timing.
- Incremental sync is the default; a second consecutive sync on an unchanged
  database performs zero writes (verified by tests).
- `enzyme-x graph build|sync` run the same code path as the API.

Full rebuilds are unnecessary in normal operation: adding a protein,
experiment or claim and re-running sync updates only the affected subgraph.
Deleting a source row removes its projection nodes/edges on the next sync —
the relational row remains the authority for if/when deletion happens.

Performance notes: projection is O(entities + edges); no PLM inference is
invoked during graph building or navigation (cached embedding *metadata*
only).
