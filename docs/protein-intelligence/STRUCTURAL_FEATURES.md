# Structural Features

`protein_intelligence/structures/features.py` turns any stored structure —
experimental (RCSB) or predicted (OpenFold3/ESMFold2/AF3/AlphaFold DB) —
into versioned descriptors + per-residue records, persisted as a
`ProteinFeatureSet` with full provenance. Experimental and predicted
feature sets live in **distinct rows** (per-structure schema versions
`structural-features-v1:<source>:<coordinate-checksum-prefix>`), so a
predicted model can never overwrite or masquerade as experimental evidence.

## Descriptors (core, coordinate-derived)

Computed from the existing Biopython analysis (`analyze_structure_file`:
chain parsing, global alignment to the target sequence, residue mapping):

- resolved residue/atom/chain counts; sequence coverage and identical
  coverage; missing-residue count/ranges and unresolved fraction
  (missing regions stay missing — never imputed);
- best-chain composition fractions (hydrophobic / positive / negative /
  polar / Gly / Pro) over *mapped* residues;
- confidence in its own namespace (below);
- mean PAE when a PAE sidecar is supplied (predicted models).

## Confidence namespaces (never blended)

- **Predicted** structures: `confidence_plddt_mean/median/min/max` +
  pLDDT band fractions (`<50`, `50–70`, `70–90`, `>90`) as
  `structural_confidence` features, with the explicit note that pLDDT is
  predicted confidence, not an experimental B-factor or resolution.
- **Experimental** structures: `confidence_bfactor_mean/...` only.
- A descriptor name always encodes its kind; consumers can filter by
  `confidence_kind` in the artifact summary. Low-pLDDT regions are reported
  as ranges, not repaired.

## Optional external-tool layers

Requested explicitly (`--dssp`, `--freesasa`); run only if the binary is
present; absence/failure becomes a recorded warning — never fabricated
values, never silent substitution:

- **DSSP** (`mkdssp`/`dssp`, GPL-3.0 binary): per-residue secondary
  structure merged onto mapped residues by author numbering (unmatched
  residues keep `null` + a warning with counts); helix/sheet/coil fractions.
- **FreeSASA** (MIT binary): total SASA (Å²), mean relative ASA, per-residue
  relative ASA merged by residue number.

## Per-residue records

`{sequence_position (1-based, target), aa, target_aa, identical,
auth_seq_id, insertion_code, confidence, confidence_kind,
secondary_structure|null, relative_asa|null}` — the alignment is explicit;
residue numbering is never assumed to match the author numbering.

## Usage

```bash
enzyme-x structures analyze <id> --source rcsb_pdb --external-id 1ABC
enzyme-x structures features <id> --source rcsb_pdb --external-id 1ABC \
    --model-version <ver> --dssp --freesasa
enzyme-x intelligence report <id>     # includes structural_features category
enzyme-x intelligence multimodal <id> # grouped profile incl. structural features
```

API: `POST /api/v1/proteins/{id}/structures/features`,
`GET /api/v1/proteins/{id}/multimodal`.

## Scientific limits

Structural descriptors are computed quantities, not measurements of
function. In particular: catalytic residues are **not** inferred from
geometry/composition alone; confidence is not catalytic efficiency; a
predicted binding pose is not measured binding (see INTERACTION_MODELLING);
coverage gaps bound every downstream claim. The feature engine therefore
ships warnings (coverage < 1, tool mismatches) into the artifact itself.
