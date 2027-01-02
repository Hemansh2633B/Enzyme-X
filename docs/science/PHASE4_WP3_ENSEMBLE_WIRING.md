# Phase 4 WP3 — ensemble dispersion wiring

- **Status:** offline schema, persistence, dataset, CLI, and fixture wiring complete
- **Gate:** WP0 `FAIL_CLOSED — RIGHT-HOST AND CODE-BASE PRECONDITIONS UNVERIFIED`
- **Evidence scope:** synthetic fixtures and temporary SQLite databases only; no live engine, real structure, real corpus, or scientific result is claimed

## Implemented path

1. `simulation/ensemble.py` provides schema-v2 `simulation.ensemble/2` summaries from explicit observations. It preserves finite means, sample standard deviations (`ddof=1`), sample/missing counts, availability flags, masks, and computational-provenance metadata. Non-finite and non-numeric observations remain missing; an empty ensemble is not converted to zero.
2. Payload validation rejects unsupported schema versions, non-computational or experimental provenance, malformed counts, non-finite statistics, inconsistent SD availability, and contradictory masks. Count-like feature names are retained for audit but excluded from ensemble matrix discovery.
3. `SimulationResult`, simulation run rows, API responses, and `SimulationFeatureSet.metadata` carry the optional ensemble payload. Migration `3598f4250aae` adds the run JSON column additively; existing runs receive `{}` and are never backfilled.
4. `SimulationService.ensemble_fixture` and `enzyme-x sim ensemble` accept explicit observation mappings. Persistence requires a protein or protein-linked run, uses the same normalized sequence SHA-256 as dataset lookup, preserves existing scalar run features, and writes content-addressed SHA-256 artifacts so repeated runless fixtures cannot overwrite earlier artifacts.
5. BioEmu coordinate-frame extraction constructs the optional ensemble payload when a real backend is available. This code path does not execute BioEmu in the fixture tests and remains subject to the live-environment gate.
6. Dataset construction stores the ensemble block with simulation provenance. Dataset artifact loading remains preferred, with `DatasetObservation.simulation_features` as the DB fallback; pre-WP3 rows remain explicitly missing rather than joining later feature sets.
7. `J_ensemble_dispersion` is an opt-in feature configuration. The ensemble matrix exposes only non-count mean/SD values as `ens_<feature>.mean` and `ens_<feature>.sd`; counts, count-like features, availability/missing flags, masks, and provenance are not model columns. Existing configurations do not implicitly include the ensemble block.

## End-to-end fixture proof

`tests/unit/test_phase4_ensemble_wiring.py` invokes the actual Typer CLI against a temporary SQLite database and a mock backend. It verifies:

- observations `[1.0, 3.0, None]` produce mean `2.0`, sample SD `sqrt(2)`, `sample_count=2`, and `missing_count=1`;
- a single-observation `num_samples` summary remains audit metadata and produces no `ens_num_samples.*` or legacy `sim_ensemble.*` model column;
- the run and feature-set rows retain `computational_prediction`, `experimental_validation=false`, explicit fixture provenance, sequence digest, artifact checksum, and existing scalar features;
- dataset artifact and DB fallback rows expose the same ensemble values and provenance;
- a same-protein ensemble row with the wrong sequence digest is rejected rather than joined;
- removing the dataset artifact/raw simulation block does not backfill ensemble values from a later feature-set selection;
- repeated runless fixtures produce distinct content-addressed artifacts with valid checksums;
- malformed, experimental, and contradictory payloads are rejected.

`tests/integration/test_phase4_ensemble_migration.py` upgrades a pre-WP3 SQLite database containing a legacy run, verifies that its new ensemble value is `{}`, and verifies downgrade removes only the additive column while preserving the run.

No real accession, structure, family assignment, gold label, live ensemble sample, or scientific result is asserted.

## Verification

- Focused WP2/WP3 unit and simulation integration selection: **49 passed**, 1 warning.
- Complete unit suite, final background run: **1408 passed, 52 skipped, 139 warnings** in **227.70 s**. An earlier foreground invocation hit the tool timeout; the final run exited 0.
- Migration upgrade/downgrade fixture: **passed** as part of the focused selection.
- Ruff on all changed WP3 Python files: **passed**.
- Focused mypy on eight changed simulation/prediction/CLI/MCP source files: **passed**.
- `git diff --check`: **passed**.

## Remaining gate

WP0 remains fail-closed. Live structure retrieval, real-corpus feature coverage, BioEmu/OpenMM/GROMACS execution, and all live WP4–WP9 and legacy WP10/WP11 work remain blocked. The WP1 relative-activity disposition remains deprecated for Phase-4 live use. `docs/science/PHASE2_ENVIRONMENT_REPORT.md` was left untouched and untracked.
