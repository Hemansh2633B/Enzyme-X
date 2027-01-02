# Phase 4 WP1 — wiring matrix

- **Status:** audit complete on the reconciled code/fixture tree; no live execution
- **Branch/base after reconciliation:** `arena/70ab6e80-enzyme-x` at merge `c63ba3f`, with remote `b9de467` as the second parent
- **Live gate:** WP0 remains fail-closed; this report does not reopen WP4–WP9 or WP10/WP11 live work.

## Method

A standard-library AST/text inventory searched `src`, `scripts`, and `tests` for public functions and classes in the formerly disconnected Phase-2/3 modules. The search was followed by manual inspection of the builder, feature matrix, simulation service/CLI, persistence models, and protein-intelligence service. No database or scientific engine was invoked.

The checkout was initially a grafted base with prior work present only as dirty/untracked files. An exact file-by-file comparison showed that its contents matched fetched remote `b9de467`; a backup was saved under `/tmp/phase4-premerge-backup`, and a normal merge commit (`c63ba3f`) reconciled the histories without force-push or discarding content. The pre-existing Phase 2 report remains untracked.

## Findings and dispositions

| Module / API | Observed caller state | Phase-4 disposition |
|---|---|---|
| `protein_intelligence/features/static.py` (`geometry_features`, `find_sequence_motifs`, `motif_feature_set`, `family_reference_matches`) | Tests only; no service, builder, persistence, or matrix caller. | **Wire in WP2** through explicit fixture extraction, `protein_feature_sets`, builder structure rows, and the structure matrix. Reference matches remain metadata, never family labels. |
| `simulation/ensemble.py` (`summarize_numeric_values`, `summarize_ensemble`, `ensemble_schema_v2`, `ensemble_dispersion`) | Tests only; BioEmu computes scalar summaries but never calls the schema-v2 summarizer. | **Wire in WP3** through BioEmu/fixture ensemble payloads, simulation persistence/service output, builder rows, and an opt-in ensemble matrix block. |
| `simulation/complex_adapter.py`, `simulation/pose.py` | `pose.py` only re-exports the adapter; no production resolver or pose caller. | **Wire as optional structure/pose CLI paths** in the simulation CLI; remote resolution remains `BLOCKED_LIVE` under WP0. Local fixture resolution may be tested. |
| `simulation/parameterization.py` | No caller; docking backend performs its own PDBQT checks. | **Wire into docking validation** so the single prepared-ligand policy is used. No automatic chemistry or live docking is added. |
| `prediction/data/relative_activity.py` | Tests and a settings field only; no builder, CLI, or service caller. | **Deprecated for Phase 4 live use** until WP4 supplies a real corpus and governed references. It must not be silently merged into an absolute-activity target. |
| `prediction/data/endpoint_audit.py` | `audit_endpoints`/`render` are called by `prediction data endpoint-audit`; helper functions are internal/test-facing. | **Already wired**; no live audit run is claimed. |
| `prediction/data/feasibility.py` | `variant_audit` is called by `prediction data variant-audit`. | **Already wired**; live T2 decision remains blocked by WP0. |
| `prediction/evaluation/controls.py` | Called by `prediction controls` and `scripts/pca_width_sweep.py`; lower-level helpers are used by their tests. | **Already wired for synthetic controls**; no real representation grid or locked test is run. |
| `evaluation/annotation.py` | Public export and annotation guideline exist, but no CLI/service selection path. | **Offline library retained and explicitly scoped**: caller-supplied claims only; no gold creation, paper selection, cassettes, or live annotation completion. WP8 live work remains blocked. |
| `simulation/features.py` (`MechanisticFeatureExtractor`) | Functional extractor is wired through CLI/MCP/service/builder; the class wrapper has no caller. | **Compatibility wrapper only**; retain for API compatibility and document that new callers use `extract_mechanistic_features`. |
| `simulation/features.py` (`rmsd_per_frame`, `attach_simulation_to_row`) | `rmsd_per_frame` is used by `rmsd`; row attachment is test-facing while the builder uses `simulation_row_features`. | **Internal/public helper, not a separate orphaned module**; no duplicate execution path is introduced. |

## Wiring acceptance criteria carried forward

1. Static geometry and motif values must have explicit atom/motif inputs, finite numeric values, availability/masks, `computational_prediction` provenance, and checksummed persistence.
2. The dataset builder must select only the exact protein and sequence digest; dataset artifacts and DB fallback rows must retain static and ensemble provenance. Old rows remain missing rather than being backfilled implicitly.
3. The CLI/service paths must be exercised with synthetic fixtures only. No real structure retrieval, embedding, engine, docking, paper selection, gold-label creation, or locked test is permitted by this WP.
4. Missing values must remain missing; zero must not be confused with absence. Predictions and simulation/static features must never become experimental labels.
5. The final reports must list any remaining deprecated/compatibility APIs and the exact live gates that remain closed.

## Verification status

This WP is a read-only source audit and report. Runtime verification is deferred until the WP2/WP3 fixture tests are added; the system Python currently lacks the project dependencies (`typer`, `sqlalchemy`, `pydantic`, and others), so no successful test-suite claim is made here.
