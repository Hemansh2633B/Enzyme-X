# Multimodal Protein Profiles

A protein's intelligence lives in several incommensurable spaces:
sequence descriptors, per-checkpoint embedding spaces, structural features
(experimental and predicted), interaction hypotheses, annotations. The
consolidated profile (Phase 2) already kept categories separate; Sprint 2/3
adds a **multimodal profile** that assembles those groups explicitly and a
**fusion API** that makes any merging an auditable operation.

## Structure

`consolidation/multimodal.py:assemble_multimodal_profile` returns:

```json
{
  "profile_version": "multimodal-profile-v1",
  "protein": {...},
  "groups": {
    "sequence_descriptors": [...],              // computed from sequence
    "embeddings": {"esm2-650m": [...], "esmc-300m": [...]},  // per-model spaces
    "structural_features": [...],               // per-structure, class-stamped
    "interaction_hypotheses": [...],            // computational_prediction
    "experimental_annotations": [...]           // experimental (when present)
  },
  "fusion_manifest": {
    "groups": {name: {"present": bool, "evidence_class": str, "count": int}},
    "fusion_policy": "groups stay separate by default; ..."
  },
  "scientific_notes": [...]
}
```

Rules:

- **Evidence classes never blend.** Each group carries its class
  (`experimental`, `computational_from_sequence`,
  `computational_prediction`, `computational_from_coordinates`); fusion
  manifests record them so a fused matrix can never launder hypotheses
  into measurements.
- **Embedding spaces are never mixed.** Different checkpoints (even of one
  model family) produce different coordinates; the profile keys them by
  model and fusion requires an explicit strategy.
- **Missing stays missing.** Absent modalities report `present=false`
  with counts — never imputed, never treated as negative evidence.
- **Experimental vs predicted structures** remain distinct entries with
  their own confidence namespaces (see STRUCTURAL_FEATURES.md).

## Fusion

`fuse_groups(groups, strategy=...)`:

- `"separate"` (default): returns named arrays unchanged + per-group shape
  manifest.
- `"concat_with_manifest"`: concatenates in sorted group-name order and
  returns exact column blocks, so any downstream result can be decomposed
  back to its groups. Row-count mismatches and unknown strategies raise.

```python
from enzyme_x.protein_intelligence.consolidation.multimodal import fuse_groups
fused = fuse_groups({"descriptors": X1, "esm2": X2}, strategy="concat_with_manifest")
fused["matrix"], fused["manifest"]   # manifest: {"descriptors": [0, d1], "esm2": [d1, d1+d2]}
```

The Phase J ablation harness uses exactly this manifest when it fuses
feature blocks for evaluation.

## Access

```bash
enzyme-x intelligence multimodal <id> [--output profile.json]
enzyme-x intelligence report <id>        # extended profile (structural_features + interaction_hypotheses categories)
```
```bash
GET /api/v1/proteins/{id}/multimodal
GET /api/v1/proteins/{id}/intelligence   # includes new categories when present
```

`get_profile` (report) appends `categories.structural_features` and
`categories.interaction_hypotheses` only when such records exist, so legacy
profile shapes are unchanged for proteins without them.
