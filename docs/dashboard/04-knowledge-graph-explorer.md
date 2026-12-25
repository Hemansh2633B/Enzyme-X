# Dashboard — Knowledge Graph Explorer

Route: **Knowledge Graph** tab. Rendering uses Cytoscape.js.

Capabilities:

- bounded subgraph loading around a chosen node (depth 1–4, server-capped);
- node search by accession/name/title with one-click recentering;
- click a node to inspect typed metadata and **edge provenance**
  (evidence status, source database/record, confidence, review status);
- entity-type filter checkboxes (colors per entity type);
- edge styling by evidence kind: solid = experimental, dashed = literature,
  dotted = computational/inferred;
- shortest-path finder with a textual explanation naming each hop;
- JSON export of the currently loaded subgraph.

Zoom (wheel), pan (drag) and selection all work; the canvas is focusable for
keyboard panning. Node degree reflects research attention in the stored
evidence network — not biological importance.

Requires a synced graph: run `enzyme-x graph sync` once after ingestion.
