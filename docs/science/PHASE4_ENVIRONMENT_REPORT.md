# Phase 4 WP0 — right-host environment gate

- **Status:** `FAIL_CLOSED — RIGHT-HOST AND CODE-BASE PRECONDITIONS UNVERIFIED`
- **Date:** 2027-01-01 (session date; raw sandbox probe timestamp is retained in the evidence)
- **Session branch:** `arena/70ab6e80-enzyme-x`
- **Local HEAD at probe:** `b66994d44bbf02cb200f0ff8a231130f2189e639`
- **Requested Phase-4 base in the task text:** `2a54d69d2eb5f6ce6df2421d990888a35c621845`
- **Locked test:** not created and not evaluated.

## Gate decision

This host does **not** prove the real-corpus precondition. The configured/default
SQLite path is absent, no database URL or `.env` file is present, and the local
checkout is a base-commit reconstruction with pre-existing uncommitted Phase-3
changes rather than the requested `2a54d69` code base. No corpus count is
available. In particular, `N/A` is not zero and is not evidence that the real
corpus has fewer than 1,000 experiments.

All live work is stopped. Only the explicitly code/fixture WP1–WP3 wiring work
may be considered, and only with the branch/base discrepancy recorded here. No
`enzyme-x init`, migration, audit, year-recovery write, embedding, simulation,
docking, or other live scientific run was performed.

## Configuration and database evidence

The probe did not instantiate `Settings`, because doing so creates data
subdirectories, and did not create a database engine, because SQLite engine
creation can create an empty file.

| Item | Observed result |
|---|---|
| `ENZYME_X_DATABASE_URL` | unset |
| `ENZYME_X_DATA_DIR` | unset |
| `.env` | absent |
| Default data directory | `/home/user/Enzyme-X/data` (absent at probe) |
| Default SQLite path | `/home/user/Enzyme-X/data/enzyme_x.db` |
| SQLite file exists | **no** |
| Size / SHA-256 | `N/A` — file absent |
| Corpus counts | `N/A` — no DB; not zero |
| experiments / proteins / sequenced denominator | `N/A` |
| publications missing year | `N/A` |
| simulation_runs / feature_sets / prediction_datasets | `N/A` |
| PostgreSQL URL | not configured; no reachability claim |
| DB backup copy / hash | `N/A` — no DB file to copy |
| Write-mode work | none; no backup was needed or fabricated |

The default URL was resolved statically as
`sqlite:////home/user/Enzyme-X/data/enzyme_x.db`; it was **not** instantiated.
The post-probe check still found that file absent. No empty database was
initialised or used as a corpus substitute.

### Source-code/base gate

| Item | Observed result |
|---|---|
| Local branch | `arena/70ab6e80-enzyme-x` |
| Local HEAD | `b66994d44bbf02cb200f0ff8a231130f2189e639` |
| Remote `main` at probe | `2a54d69d2eb5f6ce6df2421d990888a35c621845` (merge of PR #50) |
| Requested branch in task text | `feat/phase4-wiring-real-execution` (not the session branch) |
| Working tree | pre-existing modified and untracked Phase-3 reconstruction; WP0 did not stage or commit it |

This is an independent reason not to claim that the requested Phase-4 code base
was tested. WP0 does not reset, force-push, or overwrite the reconstruction.

## Probe evidence

Raw evidence is external to Git at `/tmp/phase4-wp0/probe.json` and
`/tmp/phase4-wp0/commands.log`.

| Artifact | SHA-256 |
|---|---|
| `probe.json` | `788627ce1c414c59dedd9158ec22f4939b09a8ab004bf4c20393306e8c302b56` |
| `commands.log` | `4b0a8b9422d81f4b305a1d42a63449e622072868098ae03ff0dd73b57ea70da5` |

### Command results

| Probe | Exit | Result |
|---|---:|---|
| `python -m enzyme_x sim doctor --json` | 1 | `ModuleNotFoundError: No module named 'typer'` before command execution. |
| `python -m enzyme_x models pins --json` | 1 | Same missing-`typer` import failure; no pin result was obtained. |
| `python -m enzyme_x sources uniprot-diagnose Q6A0I4 --json` | 1 | Same missing-`typer` import failure; no diagnosis was obtained. |
| `python -m enzyme_x smoke --json` | 1 | Same missing-`typer` import failure. It did not reach its isolated temporary-DB smoke body. |
| `python -m enzyme_x doctor --json` | not run | No verified non-empty corpus DB; running could create an empty SQLite file. |
| `python -m enzyme_x harness doctor --json` | not run | Same DB-safety reason; no health result is claimed. |
| `nvidia-smi` | 127 | Executable not found. |

The CLI failures are local environment/dependency failures, not evidence about
the upstream services or the real corpus.

### Import and executable truth table

`importlib.util.find_spec` reported all of the following unavailable in the
system Python 3.11.2 environment: `torch`, `transformers`, `openmm`, `bioemu`,
`vina`, `rdkit`, `meeko`, `freesasa`, `Bio`, `numpy`, `pandas`, `pydantic`,
`sqlalchemy`, and `typer`.

`shutil.which` found none of `nvidia-smi`, `vina`, `gmx`, `gmx_mpi`, `freesasa`,
or `mkdssp`. No engine, GPU, chemistry, or structure-tool result is claimed.
The mock backend, where present in a properly provisioned environment, would
only be a plumbing fixture and is not a scientific engine.

### Network probes

Each request used an 8-second timeout. No HTTP status was obtained.

| Provider / exact URL | Observed result |
|---|---|
| Crossref — `https://api.crossref.org/works?rows=1` | TLS/SSL EOF; no status |
| Europe PMC — `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=protein&format=json&pageSize=1` | TLS/SSL EOF; no status |
| UniProt search — `https://rest.uniprot.org/uniprotkb/search?query=protein&size=1&format=json` | TLS/SSL EOF; no status |
| UniProt entry — `https://rest.uniprot.org/uniprotkb/Q6A0I4?format=json` | TLS/SSL EOF; no status |
| InterPro entry API — `https://www.ebi.ac.uk/interpro/api/entry/interpro?size=1` | TLS/SSL EOF; no status |
| Hugging Face Hub — `https://huggingface.co/api/models?limit=1` | TLS/SSL EOF; no status |

This is a local network/proxy failure, not evidence of an upstream outage. No
pin hash, accession, year, family annotation, cassette, or embedding was
invented.

## WP1–WP11 decision table

The Phase-4 prompt renumbers work relative to Phase 3. This table uses the
Phase-4 WP1–WP9 sequencing and retains WP10/WP11 as explicit legacy live gates;
it does not silently reopen any Phase-3 live item.

| WP | Scope | Decision and reason |
|---|---|---|
| WP1 | Wiring audit | **GO (code/fixture only)** — inventory can be produced from the supplied reconstruction; no live claim. |
| WP2 | Static geometry/motif wiring | **GO (code/fixture only)** — synthetic PDB/builder proof is permitted; real structures remain blocked. |
| WP3 | Ensemble dispersion wiring | **GO (code/fixture only)** — mock ensemble/persistence/builder proof is permitted; real extraction remains blocked. |
| WP4 | Real audits, years, rebuilds, completeness | **BLOCKED_LIVE** — no verified DB, counts, backup, or real corpus. |
| WP5 | Pins, embeddings, segment/PLL, family enrichment | **BLOCKED_LIVE** — no sequenced denominator, verified pins, Torch, or working hub/UniProt access. |
| WP6 | PCA plumbing and real representation grid | **BLOCKED_LIVE for real execution** — no real datasets/embeddings; no grid or locked-test evaluation. |
| WP7 | Real engines, ligand preparation, docking boxes | **BLOCKED_LIVE** — no corpus proteins/structures, engines, chemistry stack, or Vina; no real run attempted. |
| WP8 | Contingent T2, annotation completion, cassettes | **BLOCKED_LIVE for T2, live selection, and cassettes** — no feasible real audit or provider access. Offline annotation CLI is not started under the WP1–WP3-only sequencing. |
| WP9 | `discover` and AL science rerun | **BLOCKED_LIVE** — no InterPro/Torch/corpus/winning representation or ≥10-seed real AL data. |
| WP10 | Legacy Phase-3 annotation/cassette live completion | **BLOCKED_LIVE for live selection/captures** — the offline kit in the reconstruction is not treated as a real gold set. |
| WP11 | Legacy Phase-3 discover/AL science | **BLOCKED_LIVE** — same missing corpus, network, model, and execution preconditions. |

## Required unblocking evidence

1. Configure the actual corpus host through the operator-approved environment;
   verify an existing non-empty SQLite file or reachable PostgreSQL DB, record
   path/size/SHA-256, and query the counts without initialising schema.
2. Reconcile the session branch and code base with the requested `2a54d69`
   Phase-4 starting point without discarding the current uncommitted work.
3. Provision the frozen dependencies and optional engines deliberately; rerun
   the doctor/harness/simulation/import probes and record actual outputs.
4. Repeat the exact network probes above. Only after verified responses may
   pins, years, family enrichment, selection, or cassettes proceed.
5. Before any write-mode year recovery, copy the verified DB and record the
   backup path and SHA-256 in a new report.

**WP0 conclusion:** live WP4–WP9 and legacy live WP10/WP11 remain stopped.
WP1–WP3 are code/fixture-only and must carry the branch/base limitation forward.
