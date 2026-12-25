# Dashboard — Protein Explorer

Route: **Protein Explorer** tab.

- Paginated, searchable protein list (accession/name/family).
- Detail panel: identity, family, organism, sequence (truncated preview),
  length, source and linked publications.
- Feature sets and the Phase 2 intelligence summary are shown as key/value
  tables straight from `/proteins/{id}/features` and
  `/proteins/{id}/intelligence`.
- **Embedding metadata only**: model name/id, dimension, sequence-match flag
  and creation time. Raw vectors are never sent to or rendered in the
  browser.
- Assays, predictions and research history for a protein are available via
  the Evidence, Predictions and Research tabs and in the Knowledge Graph
  explorer (center the protein node).

Empty states are explicit ("No sequence stored", "No cached embedding
metadata") rather than placeholder values.
