# Phase 4 WP2 — static geometry and motif wiring

- **Status:** code/fixture wiring complete; real-structure and real-corpus claims remain blocked
- **Gate:** WP0 `FAIL_CLOSED`; no live structure retrieval, corpus audit, engine, or locked test was run.

## Implemented path

1. `protein_intelligence/features/static.py` now builds one explicit payload from caller-supplied coordinates, atom selection, motif patterns, and optional reference sequences. Catalytic residues are never inferred. Reference matches are metadata only and never assign a family.
2. `protein_intelligence/features/static_store.py` validates finite values, availability/masks, sequence digest, and `computational_prediction` provenance. It writes a SHA-256-checksummed JSON artifact and an immutable `protein_feature_sets` row. Content-derived schema suffixes prevent one payload from overwriting another.
3. `ProteinIntelligenceService.extract_static_geometry_features` is the service entry point. `enzyme-x features static <protein> --fixture <json>` exposes the same path through the CLI; `--structure-id` optionally links an already stored structure, and `--no-save` supports read-only fixture inspection.
4. `DatasetBuilder` selects only a verified exact protein/sequence-digest static artifact. Missing, malformed, wrong-digest, checksum-mismatched, or non-computational artifacts are rejected into row provenance. Existing coverage/confidence fields are retained.
5. Dataset artifacts and `DatasetObservation.structure_features` retain static values, masks, names, and provenance. The structure matrix adds validated `struct_static_*` columns; flags/provenance are not model inputs. Empty static blocks do not inflate coverage, and zero is preserved as a real value.

## End-to-end fixture proof

`tests/unit/test_phase4_static_wiring.py` uses only synthetic proteins and coordinates. It invokes the actual Typer CLI against a temporary SQLite database, verifies the persisted feature-set row, builds a new `tpa_release` dataset, reloads both artifact and observation rows, and assembles the structure matrix.

The fixture proves:

- a 5 Angstrom explicitly selected SER–HIS distance;
- overlapping motif counts, including an available zero count;
- exact sequence-digest and feature-set provenance;
- `computational_prediction` and `experimental_validation=false` throughout;
- missing static values becoming NaN in the matrix rather than zero;
- no availability/mask/provenance columns leaking into the model matrix.

No real accession, structure, family assignment, gold label, or scientific result is asserted.

## Verification

- Focused surrounding suite: **27 passed** (`test_static_features.py`, `test_phase4_static_wiring.py`, `test_phase3_simulation_dataset.py`, `test_features.py`, `test_prediction_flow.py`).
- Ruff on all changed WP2 Python files: **passed**.
- Focused mypy on `static.py`, `static_store.py`, and `matrix.py`: **passed**.
- Full-suite result is pending the final WP3 pass; no real-corpus verification is claimed.

## Remaining gate

Live structure retrieval and real-corpus feature coverage remain `BLOCKED_LIVE` under WP0. WP4–WP9 and legacy WP10/WP11 live work remain stopped. The relative-activity module is explicitly deprecated for Phase-4 live use in the WP1 audit until a real governed reference/corpus path is available.
