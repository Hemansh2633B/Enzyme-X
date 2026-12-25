# Physicochemical features & feature registry

Modules: `features.registry` (definitions, registry version `1.0.0`) and
`features.physicochemical` (extractor, schema version `1.0.0`).

## Descriptor set (43 sequence descriptors)

Extracted by `extract_physicochemical_features(sequence)`:

- **Composition** (stdlib counting): `sequence_length`, per-residue
  fractions `aa_fraction_a … aa_fraction_y` (20 standard amino acids),
  `fraction_hydrophobic/charged/positive/negative/aromatic/polar/nonpolar`,
  `fraction_proline/glycine/cysteine/histidine`, `distinct_residue_count`.
- **Sequence statistics** (stdlib): `sequence_entropy` (Shannon, standard
  residues), `compression_ratio` (zlib), `low_complexity_fraction`
  (12-residue windows with ≤3 distinct residues).
- **Biopython ProtParam** (when every residue is standard —
  `Bio.SeqUtils.ProtParam.ProteinAnalysis`): `molecular_weight`,
  `theoretical_pi`, `gravy`, `instability_index`, `aromaticity`,
  `extinction_coefficient_reduced`, `extinction_coefficient_oxidized`.

## Missing-value policy

Missing is `null`, never zero-filled or imputed:

- No sequence → every descriptor `null` with note `"no sequence available"`.
- Ambiguous/non-standard residues present → ProtParam descriptors `null`
  with a note (ProtParam requires standard residues); composition
  descriptors are still computed over the full normalized length.
- Biopython not installed → ProtParam descriptors `null` with a note;
  everything else still computes. Install with `uv sync --extra structure`.

## Provenance on every value

Each `FeatureValue` carries: `name`, `category`, `value`, `unit`,
`method`, `software`, `software_version`, `sequence_sha256`,
`engineered_at`, `note`. Theoretical values are labelled as such in the
registry (e.g. theoretical pI is not a measured pI; extinction coefficients
assume stated cysteine oxidation states; ProtParam gravy/instability are
predictive scales, not measurements).

## Registry

`FEATURE_REGISTRY` maps names to `FeatureDefinition` records (category,
dtype, unit, extraction method, validity conditions, limitations,
missing-value behaviour). Categories are the `FeatureCategory` enum:
`sequence_descriptor`, `protein_embedding`, `structural_descriptor`,
`structural_confidence`, `database_annotation`, `experimental_annotation`.

The registry also defines three cross-stage descriptors produced outside
the sequence extractor: `embedding_pooled` (protein language model),
`mean_plddt` and `structure_coverage` (structural analysis). Keeping them
in one registry guarantees a single vocabulary across exports.

## Persistence

`ProteinIntelligenceService.analyze_protein()` = validation +
extraction. Results are written to
`data/derived/feature_sets/<sequence_sha256>/features_1.0.0.json` and
registered in `protein_feature_sets` (unique per protein + SHA-256 +
schema version + category) with artifact checksum and provenance.
Re-analysis refreshes the same row/artifact.
