# Phase 3 WP0 — environment gate

**Status:** WP0 complete; this commit contains the environment report only.  
**Base:** `5d692bc3e6378ef2809e75ad71829cdd3107cd55`  
**Session branch:** `arena/70ab6e80-enzyme-x`  
**Locked test:** not created and not evaluated.

## Scope and isolation

The probes used a fresh external CPython 3.11.2 environment and an isolated data
directory, `/tmp/phase3-wp0/data`. No database file was present in the checkout.
The isolated database was initialized only after the first missing-schema probes;
it is an **empty schema probe, not a corpus**. No historical evidence value,
accession, revision hash, year, or experimental count was invented. Simulation
outputs remain `computational_prediction` with `experimental_validation=false`.

The external environment was synced from the frozen lock with:

```bash
uv sync --extra dev --extra structure --extra prediction --frozen
```

Probe logs and JSON outputs are under `/tmp/phase3-wp0/`; they are evidence for
this report, not committed datasets or scientific artifacts.

## Command results

| Probe | Exit | Observed result |
|---|---:|---|
| `enzyme-x doctor` | 0 | Python 3.11.2; isolated SQLite reachable; BioEmu, OpenMM, Vina, and GROMACS unavailable. |
| `enzyme-x harness doctor` | 0 | Degraded: MCP, model providers, LangGraph, and Deep Agents optional packages absent. |
| `enzyme-x smoke` | 0 | **9 passed, 0 failed, 0 skipped**. It created its own temporary database; this is not a corpus result. GPU explicitly not verified because Torch is absent. |
| `enzyme-x sim doctor --json` | 0 | `record_type=computational_prediction`; mock available for tests; BioEmu/OpenMM/Vina/GROMACS unavailable; hardware is CPU-only. |
| `enzyme-x prediction data list` | 1 before init | Missing `prediction_datasets` table. After isolated `enzyme-x init`: exit 0, empty dataset table. |
| `enzyme-x datasets audit` | 1 before init | Missing `experiments` table. After isolated init: exit 0 with zero stored experimental records. |
| `enzyme-x prediction data endpoint-audit --out endpoint_audit.json` | 1 before init | Missing `experiments` table; no real audit JSON produced. After isolated init, the equivalent initialized probe exited 0 with `experiments=0`, `distinct_endpoints=0`. |
| `enzyme-x prediction data variant-audit --out variant_audit.json` | 1 before init | Missing `proteins` table. After isolated init: exit 0, `decision=insufficient_data`, 0 usable sequences. |
| `enzyme-x sources uniprot-diagnose Q6A0I4` | 3 | `blocked_network`; entry, FASTA, and stream requests failed with TLS/SSL EOF after retries. |
| `enzyme-x models pins --json` | 0 | All three registered ESM-2 models have `pinned=false`, `revision=null`, and `source=null`. |
| `nvidia-smi` | 127 | Executable not found. |
| `command -v vina`; `command -v gmx` | 1 each | No executable found. |
| `enzyme-x discover --help` | 2 | No `discover` command exists in this tree. |

The pre-init audit failures are missing-schema evidence, not evidence that a real
corpus contains zero records. The post-init zero counts likewise describe only
the newly initialized empty database.

## Database and denominator probe

Before initialization, the SQLAlchemy inspector returned `tables: []`; therefore
corpus counts and the sequenced denominator were **N/A**, not zero.

After `enzyme-x init` on the isolated path, the inspector found 59 tables
(58 application tables plus `alembic_version`). The following counts were read
from those tables:

| Table / quantity | Initialized-empty result |
|---|---:|
| `experiments` | 0 |
| `proteins` | 0 |
| `publications` | 0 |
| `simulation_runs` | 0 |
| `simulation_feature_sets` | 0 |
| `protein_embeddings` | 0 |
| `protein_structures` | 0 |
| `prediction_datasets` | 0 |
| Sequenced denominator | 0, using `COUNT(*)` over `proteins` where `sequence IS NOT NULL AND TRIM(sequence) <> ''` |

The initialized endpoint audit reported 0 experiments and 0 distinct endpoints.
The initialized variant audit reported `insufficient_data` because
`0 usable sequences < min_proteins=10`; its policy also records 3 parents,
5 variants per parent, and 3 publications as minima. **None of these zeros is a
real-corpus measurement or a T2 feasibility decision for the historical corpus.**

## Engine, executable, and hardware truth table

| Component | WP0 result |
|---|---|
| Torch / Transformers / TensorFlow | Import failed: module not installed. |
| BioEmu | Import failed; `sim doctor` reports unavailable (`sim-bioemu`). |
| OpenMM | Import failed; no platforms; `sim doctor` reports unavailable (`sim-openmm`). |
| Vina Python / executable | Python import failed; `vina` executable absent; unavailable (`sim-docking`). |
| GROMACS | `gmx` and `gmx_mpi` absent; unavailable. |
| RDKit / Meeko / FreeSASA | Imports failed; `freesasa` executable absent. No chemistry conversion or SASA result is claimed. |
| Mock backend | Available, but is a test adapter only and is not a scientific engine. |
| GPU | `nvidia-smi` absent; `sim doctor` reports `cuda=false`, `gpus=[]`, `recommended_profile=cpu_local`. No GPU timing or memory measurement exists. |

## Network probes

Each request was made with a 20-second timeout. No HTTP status code was obtained;
all five failed with `TLS/SSL connection has been closed (EOF)`. This is a local
network/proxy failure, not evidence about the upstream services.

| Host | Exact URL probed | Status |
|---|---|---|
| Crossref | `https://api.crossref.org/works?rows=1` | No status; TLS EOF |
| Europe PMC | `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=protein&format=json&pageSize=1` | No status; TLS EOF |
| UniProt | `https://rest.uniprot.org/uniprotkb/search?query=protein&size=1&format=json` | No status; TLS EOF |
| InterPro | `https://www.ebi.ac.uk/interpro/api/entry/interpro?size=1` | No status; TLS EOF |
| Hugging Face Hub | `https://huggingface.co/api/models?limit=1` | No status; TLS EOF |

## WP decision table

“GO (code/fixture)” means only implementation and synthetic/fixture testing may
proceed after this WP0 commit. It does not authorize a live scientific run.

| Work package | WP0 decision | Reason / remaining live precondition |
|---|---|---|
| WP1 simulation features in prediction | **GO (code/fixture)** | Builder and manifest changes need no GPU; real coverage remains blocked by the absent corpus. |
| WP2 AL compute governor | **GO (code/fixture)** | Estimation, caps, dry-run, and persistence can be tested with fixtures; live AL execution is blocked. |
| WP3 real BioEmu/OpenMM runs | **BLOCKED_LIVE** | No engines, GPU, corpus sequences, or network. See B3/B1. |
| WP4 ensemble dispersion/schema v2 | **GO (code/fixture)** | Mean/sd/sample-count logic can be fixture-tested; real extraction is blocked. |
| WP5 real audits, years, rebuilds | **BLOCKED_LIVE** | No real DB or bibliographic network. The empty audits are not a substitute. See B1/B2. |
| WP6 pins and embeddings | **BLOCKED_LIVE** | No verified hub hashes, Torch, network, or sequenced denominator. See B2/B4. |
| WP7 real representation grid | **BLOCKED_LIVE for real experiments** | No real embeddings/datasets; code plumbing may be fixture-tested. Locked test remains untouched. |
| WP8 ligand prep/docking boxes | **BLOCKED_LIVE for live chemistry** | RDKit/Meeko/Vina absent; fixture geometry code may proceed, but no converter or real docking result is claimed. See B5. |
| WP9 static geometry/motifs/family | **GO (code/fixture); live items BLOCKED_LIVE** | Geometry/motif code needs no GPU; structures, sequences, and family enrichment need corpus/network. |
| WP10 T2, annotation kit, cassettes | **T2 and cassettes BLOCKED_LIVE; kit GO (code/fixture)** | T2 awaits the real WP5 audit; annotation template/scorer need no network; live cassettes need network. |
| WP11 discover and AL science rerun | **BLOCKED_LIVE** | `discover` is absent; InterPro, Torch, corpus, and real AL data are unavailable. |

## Blocked-live probes and exact rerun/unblocking commands

The following commands are probes or provisioning instructions, **not claims that
the unblocking action succeeded here**. Placeholders in angle brackets must be
replaced only with verified values; no placeholder is a revision, accession, or
result.

### B1 — real corpus and audits

Probe (already run): the pre-init commands above failed on missing tables; the
initialized empty probe returned zero rows. After provisioning a real initialized
DB at the isolated path, rerun:

```bash
ENZYME_X_DATA_DIR=/tmp/phase3-wp0/data enzyme-x prediction data endpoint-audit --out endpoint_audit.json
ENZYME_X_DATA_DIR=/tmp/phase3-wp0/data enzyme-x prediction data variant-audit --out variant_audit.json
ENZYME_X_DATA_DIR=/tmp/phase3-wp0/data enzyme-x datasets audit
```

For a different corpus location, set `ENZYME_X_DATABASE_URL` to that database's
actual SQLAlchemy URL and repeat the same commands. Do not use the empty probe as
a corpus substitute.

### B2 — bibliographic/protein network

Probe (already run): `enzyme-x sources uniprot-diagnose Q6A0I4` exited 3. On a
host with working network access, repeat:

```bash
curl -sS -o /dev/null -w 'uniprot %{http_code}\n' 'https://rest.uniprot.org/uniprotkb/Q6A0I4?format=json'
ENZYME_X_DATA_DIR=/tmp/phase3-wp0/data enzyme-x sources uniprot-diagnose Q6A0I4
```

Repeat the exact Crossref, Europe PMC, InterPro, and Hugging Face URLs in the
network table before any live year recovery, family enrichment, cassette capture,
or model-pin claim.

### B3 — simulation engines and GPU

Probe (already run): `enzyme-x sim doctor --json`, the import probe, and
`nvidia-smi`. On a networked host with reviewed optional dependencies, the
candidate provisioning command is:

```bash
uv sync --extra protein --extra sim-bioemu --extra sim-openmm --extra sim-docking --frozen
nvidia-smi
enzyme-x sim doctor --json
```

This provisioning command was **not executed** in WP0 and is not a promise of
resolution or GPU availability. A real run additionally requires corpus input and
a verified prepared structure; use the CLI `--help` output before execution.

### B4 — model pins and embeddings

Probe (already run): `enzyme-x models pins --json` reported all revisions/sources
null; Torch and the Hub probe were unavailable. After obtaining real hub
responses, record only verified values and rerun:

```bash
enzyme-x models pin <verified-model-id> --revision <verified-40-hex-hash> --source <actual-source>
enzyme-x models pins --json
uv sync --extra protein --frozen
ENZYME_X_PROTEIN_REQUIRE_PINNED_REVISION=1 enzyme-x embeddings generate --all --model-name esm2 --model-id <verified-model-id> --revision <verified-40-hex-hash>
```

The embedding command spelling was verified with `--help`; the angle-bracketed
values are intentionally not filled in. No embedding coverage percentage can be
computed until the real sequenced denominator exists.

### B5 — chemistry/converter and discover

Probe (already run): RDKit, Meeko, FreeSASA, and Vina imports failed; Vina/GROMACS
executables were absent. No `sim-chem` profile or `discover` command exists yet.
The required unblocking action is to provision and review those optional tools,
add an explicit optional chemistry profile if desired, and then verify:

```bash
python -c "import rdkit, meeko"
enzyme-x sim dock --help
enzyme-x discover --help
```

No live ligand, structure, family, or candidate-generation run is authorized by
this report. A real docking case additionally needs validated receptor/ligand
inputs and a derived/override box; no such input or result was fabricated.

## WP0 conclusion

WP1 and WP2 may proceed as code/fixture work after this report commit. WP3–WP11
live scientific execution remains blocked as itemized above. The locked test was
not created or evaluated, no gate was relaxed, and no historical evidence section
was edited.
