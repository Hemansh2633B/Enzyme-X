# Knowledge Graph — Limitations

- The graph is a **projection**; ad-hoc questions it cannot answer should be
  asked of the relational API, not by adding speculative edges.
- Depth cap (4) and node cap (500) mean very large neighborhoods are
  truncated (`truncated` flag in responses); narrow the center node instead.
- Cross-database identity resolution is limited to exact/case-insensitive
  source-name matching for `data_source` nodes.
- Embedding nodes carry metadata only; similarity search belongs to Phase 2
  services, not graph traversal.
- Community detection is not enabled by default: with sparse evidence,
  communities would mostly reflect ingestion batches.
