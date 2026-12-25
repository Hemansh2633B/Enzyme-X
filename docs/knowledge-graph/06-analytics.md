# Knowledge Graph — Analytics

Implementation: `src/enzyme_x/knowledge_graph/analytics.py` (NetworkX over
the stored projection; the graph is loaded in memory only for these calls).

Provided:

- node/edge counts by type and relationship;
- degree ranking (`most_connected`) — always labelled in the UI as
  **research attention** (how heavily an entity is represented in this
  database), never as biological importance;
- connected components and isolated (orphan) nodes;
- research coverage: proteins with/without experiments, weakly represented
  families (including `(unclassified)`), substrate and endpoint coverage.

Endpoints: `GET /graph/overview`, `GET /graph/statistics`,
`GET /dashboard/dataset-coverage`.

Centrality measures, when added, describe position in the *stored evidence
network*. They must not be read as functional importance, activity, or
confidence.
