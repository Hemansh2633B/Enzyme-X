# Feature integration — what the regressors see

Features are assembled per observation from four blocks
(`enzyme_x.prediction.features.matrix`). Assembly is pure: it only joins
and names columns. **All learned preprocessing** (imputation statistics,
scaling, one-hot categories, PCA rotations) is fit inside training folds
by sklearn Pipelines (docs §09) — assembly itself learns nothing from the
data it is given.

## Blocks

| Block | Columns | Source |
|---|---|---|
| `conditions` | `cond_temperature_c`, `cond_ph`, `cond_duration_hours`, `cond_enzyme_loading_normalized`, `cond_substrate_concentration_normalized`, `cond_crystallinity`, `cond_particle_size` (numeric); `cond_assay_method`, `cond_material_category`, `cond_pretreatment`, `cond_buffer` (categorical) | Phase 1 experiment conditions (normalized, docs §04) |
| `descriptors` | `desc_<name>` ×43 | Phase 2 physicochemical descriptors (stored feature set, else computed on the fly and recorded) |
| `embedding` | `emb_0 … emb_{d-1}` | Cached Phase 2 pooled embedding for the dataset's `--embedding-model`; missing → NaN row |
| `structure` | `struct_structure_coverage`, `struct_mean_plddt`, `struct_bfactor_mean` | Latest Phase 2 structure analysis; pLDDT and B-factor stay in separate columns |

## Missingness policy

Missing blocks stay `NaN`/`None` through assembly. Pipelines impute
(median for numeric, constant `"missing"` for categorical) with statistics
fit on the training fold only. Two honest gates sit above that:

- All-NaN numeric columns in the *working* training set are dropped from
  the pipeline input (e.g. a crystallinity column nobody reported) and
  recorded — imputing a constant column would be theatre.
- Embedding-needing configurations require ≥90% embedding coverage in the
  training rows, else the configuration is skipped with a recorded reason
  (docs §07) instead of training on mostly-imputed vectors.

## Provenance per row

Every observation carries protein accession + internal id, sequence
SHA-256, cluster key, replicate-group key, publication id, raw and
normalized values with conversion method, and the full condition/
descriptor/structure dicts. Training artifacts store the exact column
lists (`numeric_cols`, `categorical_cols`, `embedding_cols`,
`descriptor_names`) in the run manifest, so prediction rebuilds the
identical feature vector (docs §13).
