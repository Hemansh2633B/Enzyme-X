# Knowledge Graph — Query Service

Implementation: `src/enzyme_x/knowledge_graph/query.py`. All traversals are
**bounded**: depth ≤ 4, node limit ≤ 500, list endpoints paginated. There is
no unbounded traversal and no raw SQL surface.

| Function | API |
|---|---|
| `search_nodes` | `GET /graph/nodes?search=&entity_type=` |
| `get_node` (+ incoming/outgoing edges with provenance) | `GET /graph/nodes/{key}` |
| `neighbors` | `GET /graph/nodes/{key}/neighbors` |
| `subgraph` (bounded BFS, edge-deduplicated) | `GET /graph/subgraph?node=&depth=` |
| `find_path` (shortest path + human explanation with sources) | `GET /graph/paths?from=&to=` |
| `list_edges` | `GET /graph/edges` |

Node keys have the form `<entity_type>:<id>`. Path explanations list each
hop's relationship type and provenance, so a reviewer can trace every claim
back to its source record.

Missing nodes raise `NotFoundError` (HTTP 404) — the API never fabricates
placeholder nodes.
