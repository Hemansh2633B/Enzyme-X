# Structure retrieval: RCSB PDB & AlphaFold DB

Modules: `structures.rcsb`, `structures.alphafold`, `structures.schemas`,
`structures.store`. Experimental and predicted structures are retrieved
through different adapters, stored in different classifications, and never
merged into one record or table row.

## RCSB PDB (experimental)

Current RCSB APIs (verified against live responses):

- **Search API**: `POST https://search.rcsb.org/rcsbsearch/v2/query`
  - by UniProt accession: text terminal query on
    `rcsb_polymer_entity_container_identifiers.uniprot_ids`
    (`exact_match`), `results_content_type=["experimental"]`.
  - by sequence: sequence service, `identity_cutoff=0.9` (opt-in via
    `--sequence-search` / `include_sequence_search`).
- **Data API**: `GET https://data.rcsb.org/rest/v1/core/entry/{PDBID}` and
  `.../core/polymer_entity/{PDBID}_{entity}` — title, experimental method,
  `resolution_combined`, deposited modeled/unmodeled monomer and atom
  counts, primary citation (DOI/PMID), B-iso mean.
- **Files**: `GET https://files.rcsb.org/download/{PDBID}.cif`.

Records are parsed into `StructureRecord` (source `rcsb_pdb`,
classification `experimental`) with chains/entities and the sequence from
`pdbx_seq_one_letter_code_can`. GETs go through the shared cached
`HttpSourceClient`; coordinate downloads bypass the HTTP cache (large
binary) and land in the structure store with a SHA-256 checksum.

## AlphaFold DB (predicted)

Current API (verified against live responses):

- `GET https://alphafold.ebi.ac.uk/api/prediction/{UniProtAccession}`
  returns entries with `entryId` (`AF-…-F1`), `latestVersion`,
  `sequenceChecksum`, `cifUrl`/`pdbUrl`/`bcifUrl`, PAE and pLDDT document
  URLs, `globalMetricValue` (mean pLDDT), and `fractionPlddt*` bands.
- Records: source `alphafold_db`, classification `predicted`,
  `model_version="v<latestVersion>"` (e.g. `v6`), **no** resolution or
  experimental method (always `null`), confidence metadata in a separate
  JSON column. Coordinate/PAE/pLDDT URLs are persisted for download.
  Licence: CC BY 4.0 (see AlphaFold DB terms; kinome subset CC BY-NC).

## Storage

`protein_structures` rows are unique per (source, external_id,
model_version) and linked to exactly one protein. If a structure id is
already linked to a different protein, the ambiguity is recorded in
provenance instead of silently re-linking. Coordinate files live under
`data/derived/structures/<source>/<external_id>/<version>/` with SHA-256
checksums; re-downloads are idempotent.

## Usage

```bash
enzyme-x structures search A0A0K8P6T7                 # both sources
enzyme-x structures search A0A0K8P6T7 --sources rcsb  # experimental only
enzyme-x structures download A0A0K8P6T7 --source alphafold_db \
    --external-id AF-A0A0K8P6T7-F1 --model-version v6
enzyme-x structures analyze A0A0K8P6T7 --source rcsb_pdb --external-id 5XJH
enzyme-x structures status --protein A0A0K8P6T7
```

Per-source failures during search are isolated: one source failing does
not discard the other's results (errors are returned with the payload).
