# Evidence Integration — Overview

The evidence integration module (`src/enzyme_x/evidence_integration/`)
accepts researcher-supplied measurement tables (CSV/TSV/JSON), preserves the
raw files with provenance, validates them, routes them through human review,
and — only on explicit promotion — writes trusted Phase 1 `Experiment` rows
that Phase 3 dataset building can consume.

Pipeline:

```
file → parsers → mapping proposal → import preview → validation
     → human review → promotion → Phase 1 experiments
     → (optional) Phase 3 dataset rebuild → DatasetVersionChange
```

Nothing is auto-promoted and no row is retrained-on immediately: dataset
rebuilds are explicit (`rebuild=True`), dataset versions are immutable, and
the champion model is preserved until a candidate passes Phase 3 gates.
