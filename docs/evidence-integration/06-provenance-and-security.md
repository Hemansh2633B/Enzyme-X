# Evidence Integration — Provenance and Security

Every import stores:

- raw file bytes under `data_dir/evidence_imports/<import_id>/` (preserved
  verbatim; never overwritten);
- SHA-256 `file_checksum`, detected fields, schema mapping, report JSON;
- source name/URL, license, DOI, dataset version, import timestamp and the
  importer format;
- per-record raw row, mapped row, resolved ids, issues and review metadata.

Security posture:

- uploads arrive as base64 in JSON (API) or as a local file path (CLI);
  server-side paths are generated from the import id — client-supplied
  paths are never used;
- size/format checks happen before parsing; malformed JSON/CSV raises a
  validation error instead of partial writes;
- promotion requires an explicit actor string (audit label — deploy behind
  real auth for shared instances; no auth system ships with Enzyme-X);
- experiment rows created by promotion are indistinguishable in schema from
  curated rows but carry `evidence_import:` source tags for audit queries.
