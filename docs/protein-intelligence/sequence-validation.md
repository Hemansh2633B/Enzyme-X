# Sequence validation

Module: `enzyme_x.protein_intelligence.sequence.validation`
(analysis version `1.0.0`).

## Normalization policy (analysis space only)

`normalize_sequence_for_analysis()` is the *only* transformation applied
before analysis, and it never alters the stored Phase 1 sequence:

1. Remove all whitespace.
2. Uppercase.
3. Strip a **single** trailing `*` termination marker (formatting
   convention). `**` or internal `*` characters are left intact so
   validation can flag them as errors.

Everything downstream (checksums, features, embeddings, windowing) operates
on this normalized form and records its SHA-256.

## Checksums

- **SHA-256** of the normalized sequence — the Phase 2 identity key.
- **Phase 1 MD5** is carried alongside (`sequence_md5_phase1`) for
  backward compatibility; the two are never conflated.

## Validation rules

`validate_sequence()` returns a structured report
(status / is_valid / length / errors / warnings / model_supported):

| Condition | Outcome |
|---|---|
| Missing/empty sequence | `invalid` (error) |
| Internal `*`, gap characters (`-`, `.`) | `invalid` (error) — residues are never silently removed |
| Digits, `%`, `@`, … (unsupported symbols) | `invalid` (error), unless `allow_unsupported_symbols=True` is explicitly passed by a caller who owns the consequences |
| Ambiguous codes `B Z X U O J` | valid **with warnings** — preserved as-is and reported per symbol count |
| Length > model single-window capacity | valid **with warnings**; `model_supported` reported, and the embedding layer covers the sequence with overlapping windows (never truncated) |
| Standard 20 amino acids only | `valid` |

Statuses: `valid`, `valid_with_warnings`, `invalid`, `unsupported`
(the last reserved for sequences a downstream model cannot tokenize at all).

The standard residue set is `ACDEFGHIKLMNPQRSTVWY`. Ambiguous residues are
passed through untouched (they are *preserved*, never replaced with X or
alanine); downstream, Biopython ProtParam descriptors become `null` with an
explanatory note instead of guessed values (see `features.md`).

## Persistence

`ProteinIntelligenceService.validate_protein()` stores one
`sequence_analyses` row per (protein, SHA-256, analysis version) with the
full JSON report, and writes Phase 1-style provenance. Re-validating the
same sequence is idempotent.

## FASTA

`sequence.fasta` provides streaming parsing (`parse_fasta_file`,
gzip-aware), `parse_fasta(text)`, and `write_fasta(records, path)`.
Records preserve the original sequence text verbatim alongside the
normalized sequence and its SHA-256; identifiers/descriptions come from the
header line. Write wraps at 60 columns and never mutates record content.

## Duplicate detection

`find_duplicate_sequences([(id, sequence), ...])` groups identifiers by
SHA-256 of the normalized sequence and returns only groups with >1 member —
useful for auditing stored proteins that share an identical sequence.
