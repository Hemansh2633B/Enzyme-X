# Dashboard — Limitations

- Read-mostly client: heavyweight operations (training, ingestion, graph
  rebuilds) belong to the CLI/API; the UI triggers only bounded,
  human-reviewed actions (recommendations, reviews, imports, promotion).
- No authentication ships with the dashboard; reviewer/actor strings are
  audit labels only. Deploy behind your own auth gateway for shared use.
- Graph rendering is capped (≤500 nodes per subgraph load); exploration of
  very dense regions requires recentering on specific nodes.
- Charts are intentionally simple bar charts of real aggregates; they state
  unit/filter/sample basis instead of attempting statistical overlays.
- Embedding *projections* (PCA/UMAP scatter) are not rendered: with sparse
  cached embeddings they would be misleading. Distance in embedding space
  is not functional proof in any case.
