# Structural analysis

Module: `enzyme_x.protein_intelligence.structures.analysis`
(analysis version `1.0.0`, Biopython PDB/mmCIF parsers — install with
`uv sync --extra structure`).

## What is computed

For a downloaded coordinate file (first model only):

1. **Chain extraction** — per-chain sequence (three-to-one-letter),
   resolved residue count, atom count, per-residue CA B-factor-column
   values.
2. **Sequence mapping** — the parsed chain sequence is aligned to the
   stored protein sequence with a global pairwise alignment
   (`Bio.Align.PairwiseAligner`, match +2 / mismatch −1 / gap-open −10 /
   gap-extend −1). Residue numbering is **never assumed to match**: every
   mapping entry records the 1-based target position, target/chain
   residues, identity flag, chain id, author sequence id, insertion code,
   and CA value. Coverage and identical-residue coverage are reported
   separately.
3. **Missing/unresolved regions** — target positions absent from the
   mapping are preserved as 1-based inclusive ranges. Unresolved terminal
   and internal regions are first-class outputs, never interpolated.
4. **Confidence summaries** — computed over mapped CA values:
   - AlphaFold (predicted): **pLDDT** mean/median/min/max/stdev, fraction
     bands (<50, 50–70, 70–90, ≥90), and low-confidence regions (<50) as
     ranges. Labelled: *"pLDDT is predicted-model confidence, not an
     experimental B-factor or resolution."*
   - Experimental (RCSB): **B-factors** mean/median/min/max/stdev in the
     separate `bfactor` namespace. *"Experimental B-factors; not
     comparable to AlphaFold pLDDT."*
5. **PAE summary** (AlphaFold, when available): matrix shape, mean/max
   predicted aligned error from the PAE JSON document.

The best chain (highest identical coverage, then coverage) drives the
structure-level `coverage` on `protein_structures`; all chains keep their
own `structure_analyses` rows (unique per structure + analysis version +
chain), refreshable in place on re-analysis.

## Interpretation limits

- Coverage measures the *modelled* region vs the stored sequence — a
  fragment structure covering 16% is reported as 0.16, not rounded up.
- Alignment-based mapping can misplace residues in repetitive regions;
  the full per-residue mapping is stored so mappings can be audited.
- pLDDT bands describe model confidence per residue; they do not measure
  experimental accuracy, flexibility, activity, or stability.
- B-factor summaries describe the deposited model's displacement
  parameters (which also encode refinement choices); they are not
  comparable across structures naively and never comparable to pLDDT.

## Usage

```bash
enzyme-x structures analyze A0A0K8P6T7 --source rcsb_pdb --external-id 5XJH
enzyme-x structures analyze A0A0K8P6T7 --source alphafold_db \
    --external-id AF-A0A0K8P6T7-F1 --model-version v6
```

Or via API: `POST /api/v1/proteins/{id}/structures/analyze`.
Analysis requires a previously downloaded coordinate file
(`structures download` first); missing files raise a clear `StructureError`.
