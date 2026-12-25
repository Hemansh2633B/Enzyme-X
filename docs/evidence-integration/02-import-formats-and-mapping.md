# Evidence Integration — Formats and Schema Mapping

Supported inputs (`parsers.parse_table`):

- CSV and TSV (header row required), parsed with the stdlib `csv` module;
- JSON: a list of objects, or an object wrapping the list under
  `results|records|data|experiments|rows`.

Canonical fields (22) live in `mapping.CANONICAL_FIELDS` with alias tables
(e.g. `accession`, `uniprot`, `protein_accession` → `protein_accession`;
`reaction_temperature`, `temp_c` → `temperature_c`).

`propose_mapping(fields)` returns:

- `mapping`: canonical → source column proposals;
- `ambiguous`: canonical fields with multiple candidate columns (a human
  must confirm — the importer never guesses between two plausible columns);
- `missing_required`: canonical fields with no proposal
  (`protein_accession`, `endpoint`, `value`, `unit` are required).

Explicit mappings (API/CLI) override proposals and are stored on the import.
**Units are never inferred from numeric ranges**; unknown units are flagged
at validation time. Unmapped columns are reported, never silently discarded.
