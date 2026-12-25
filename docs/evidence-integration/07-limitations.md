# Evidence Integration — Limitations

- One table per import; multi-sheet workbooks must be split beforehand
  (FASTA sequence attachments are metadata-only at this stage).
- Identity resolution needs an existing protein (accession or unambiguous
  name) — importing *new* proteins belongs to the Phase 1 ingestion flow.
- Unit conversion is limited to the Phase 1 converter's registry; exotic
  units are rejected for human mapping rather than guessed.
- Contradiction detection is pairwise against existing experiments
  (>50% relative difference); it does not adjudicate which value is right.
- Promotion writes experiments but does not train models; use
  `enzyme-x predict train` / Phase 3 gates explicitly.
