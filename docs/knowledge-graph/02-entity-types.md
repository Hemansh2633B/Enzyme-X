# Knowledge Graph — Entity Types

Entity types are declared in `src/enzyme_x/knowledge_graph/types.py`
(`ENTITY_TYPES`) and map 1:1 onto existing relational entities — no duplicate
models were introduced.

| Entity type | Source table |
|---|---|
| `protein` | `proteins` |
| `protein_sequence` | sequence text of a protein |
| `enzyme`, `enzyme_family` | protein annotations / family string |
| `organism`, `taxon` | `organisms` + lineage |
| `substrate`, `polymer`, `oligomer` | `substrates` + material category |
| `degradation_product` | experiment degradation products |
| `publication` | `publications` |
| `scientific_claim` | Phase 1 `evidence_claims` |
| `candidate_claim` | Phase 4 `candidate_claims` |
| `experimental_assay`, `experimental_measurement`, `experimental_condition` | `experiments` split by assay/conditions/value |
| `supplementary_dataset` | dataset metadata |
| `data_source` | `data_sources` registry |
| `evidence_record` | reviewed evidence rows |
| `protein_embedding` | cached embedding metadata (never raw vectors in the UI) |
| `protein_feature_set` | Phase 2 feature sets |
| `protein_structure`, `structural_analysis` | Phase 2 structure records |
| `regression_model`, `model_version` | Phase 3 `registered_models` |
| `training_dataset`, `dataset_version` | Phase 3 `prediction_datasets` |
| `prediction`, `prediction_interval` | Phase 3 `prediction_logs` (computational) |
| `model_evaluation` | training-run metrics |
| `research_session`, `research_question` | Phase 4 research tables |
| `knowledge_gap`, `research_hypothesis`, `research_iteration` | Phase 4 |
| `research_recommendation`, `evidence_review` | review/audit rows |
