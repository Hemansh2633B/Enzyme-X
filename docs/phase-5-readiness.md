# Phase 5+6 readiness audit (Milestone A)

Verified against HEAD `58b006a` (Phase 4). Baseline re-run:
**227 passed, 1 skipped** (network opt-in). No frontend exists yet
(Node 22 / npm 10 available in the sandbox; `registry.npmjs.org` reachable).

## Existing systems — verified operational

| Subsystem | Evidence | Reuse for Phase 5+6 |
|---|---|---|
| Proteins/organisms/substrates/publications/experiments | Phase 1 models + repositories + ingestion upserts | Graph nodes/edges source; evidence-integration targets |
| Evidence claims (Phase 1 review queue) | `evidence_claims` + review endpoints | `ScientificClaim` graph nodes |
| Phase 2 features/embeddings/structures | `protein_models` (feature sets, embeddings, structures, analyses), read-only holders | Graph nodes; AL feature-availability checks; never triggers inference |
| Phase 3 datasets/models/predictions | `PredictionService` (build/train/champion/predict), conformal intervals, applicability domain, `prediction_logs` | Graph model/dataset/prediction nodes; AL uncertainty + AD inputs; evidence promotion path |
| Phase 4 research | sessions/iterations/gaps/questions/hypotheses/candidate claims, scoring, governance | Graph research nodes; AL gap-relevance signal; dashboard session explorer |
| API/CLI | FastAPI `/api/v1/*`, Typer groups | Extensions only; no breaking changes |

## Gaps this phase must add (no duplicates)

1. **No graph layer** — new `knowledge_graph/` package + `graph_nodes`/
   `graph_edges`/`graph_synchronizations` projection tables (relational DB
   stays authoritative; NetworkX for analytics; Neo4j optional/out of scope).
2. **No frontend** — new React + TypeScript + Vite app (`frontend/`) with
   Cytoscape.js graph view; served in dev via Vite proxy to the API.
3. **No active-learning engine** — new `active_learning/` package +
   candidate/run/review tables; uncertainty/AD signals come from Phase 3.
4. **No generic evidence importer** — new `evidence_integration/` package +
   import/record/version-change tables; validation reuses Phase 1 identity
   resolution and Phase 3 endpoint/unit rules. Promotion creates Phase 1
   `experiments` rows only after validation + human review.
5. **No auth system exists** (Phase 1–4 are local/single-user). Approval and
   promotion endpoints therefore keep the existing convention (explicit
   `actor`/`reviewer` fields recorded in audit tables) — documented as a
   limitation; no fake auth layer is invented.

## Constraints honoured

Relational DB remains source of truth; graph is a projection with provenance
(direct / experimental / literature / computational / hypothesis edges are
distinguishable). No fabricated proteins, measurements, publications or
relationships. Predictions never enter training labels. Historical rows are
never overwritten; dataset versions stay immutable (Phase 3).
