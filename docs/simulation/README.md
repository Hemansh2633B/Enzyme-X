# Default simulation and biophysics layer

Simulation adapters are available through explicit `sim-*` installation
profiles. OpenMM, BioEmu 1.4, and Vina are **not core dependencies**: keeping
their heavy ML stacks optional avoids imposing legacy or vulnerable transitive
dependencies on every installation. Adapters import heavy dependencies lazily,
so importing the database, literature, API, or CLI modules does not load an
engine. GROMACS and other external executables must be provisioned on the host;
their availability is reported rather than assumed.

> **Evidence policy:** simulation outputs are `computational_prediction` with
> `experimental_validation=false`. They never become experimental measurements.
> Simulation-derived Phase 3 columns are opt-in and preserve missing/NaN values
> and explicit availability/missing masks; they are never silently zero-filled.

## Installation profiles

```bash
pip install -e .                 # core only; simulation engines are opt-in
pip install -e '.[sim-openmm]'   # OpenMM only
pip install -e '.[sim-bioemu]'   # BioEmu 1.4 and its ML dependencies
pip install -e '.[sim-docking]'  # Vina Python bindings
pip install -e '.[sim-all]'      # all three simulation engines
# core + prediction + dev for local CPU tests without simulation engines
pip install -e '.[dev,prediction]'
```

The `sim-*` profiles are isolated dependency choices, not aliases for a core
installation. Install only the engines required by the host and review their
transitive dependencies and licenses before deployment.

No AMBER `pmemd`, NAMD, commercial engine, OpenFF force-field download, or
automatic SMILES-to-PDBQT conversion is included. OpenMM accepts prepared
protein PDB/mmCIF structures. Vina accepts validated receptor and ligand PDBQT
files and an explicit docking box; this avoids inventing ligand parameters for
PET oligomers, MHET, or BHET. The `sim-docking` profile supplies Vina's Python
API; an external `vina` executable can alternatively be configured. PDBFixer
and other chemistry converters, when used, must be provisioned separately and
reviewed for licensing.

GROMACS is **LGPL-2.1-or-later** and is deliberately not a Python or wheel
dependency. Install a compatible GROMACS/MPI build separately on the HPC host.
See [`hpc/gromacs/README.md`](../../hpc/gromacs/README.md). The exporter writes
PDB input, minimization/NVT/NPT/production MDP files as applicable, a checksum
manifest, Slurm submission, and an MPI-aware run script. It does not execute a
remote job. For production length, `--steps` takes precedence when explicitly
supplied; otherwise `--length-ns` and the timestep determine the step count.
Complex systems still require validated topology/ligand
parameterization before production use.

## Active-learning candidate workflow

`POST /active-learning/recommend`, `enzyme-x active-learning recommend`, and
`active_learning.service.recommend` automatically submit computational follow-up
for the complete scored candidate pool. A finite persisted optimization/acquisition
score is sufficient; there is **no top-N limit, ranking cutoff, or score threshold**.
The acquisition `batch_size` still controls only the recommendation shortlist.

BioEmu 1.4 is the default candidate engine and uses a one-sample computational test
(`simulation_num_samples=1`) for candidates with a stored sequence. BioEmu 1.4
receives the configured seed as `base_seed` when deterministic execution is
requested. OpenMM can be
selected with `simulation_engine="openmm"` when a prepared structure exists. A
candidate with an invalid score or missing required input receives an explicit
`candidate_computation` outcome; no ligand, coordinates, or assay condition is
invented. Runs are persisted as `computational_prediction` with
`experimental_validation=false` and linked to the acquisition candidate.

Install the relevant `sim-*` profile for real engine execution. Without it,
the run records an explicit missing-dependency failure; no mock or CPU engine
is silently substituted. Engine execution is otherwise automatic by default
and persists completed or failed status. Set `execute_simulations=false` in the REST request, pass
`--no-execute-simulations` to the CLI, or set `simulation_auto_execute=false` to
queue without loading an engine. Queued runs can also be polled/executed through
`/simulation/runs`.

## CLI

```bash
# Backend, executable, directory and CPU/GPU diagnostics.
enzyme-x sim doctor --json

# Replace path/to/prepared.pdb with your own validated structure.
# Dry-run validates inputs and hashes; it does not require OpenMM.
enzyme-x sim run-openmm --structure path/to/prepared.pdb --steps 1000 --dry-run

# Real runs persist pending/running/completed/failed rows and artifacts.
enzyme-x sim run-openmm --structure path/to/prepared.pdb --steps 100000 \
  --temperature-k 310 --platform CUDA

# BioEmu is monomer-only; multi-chain input is explicitly rejected.
enzyme-x sim run-bioemu --sequence ACDEFGHIKL --num-samples 8 --seed 42

# Prepared Vina inputs and a required search box (coordinates in Angstrom).
enzyme-x sim dock --structure receptor.pdbqt --ligand ligand.pdbqt \
  --center 10,20,30 --size 20,20,20

# Export only; review and submit on the target cluster.
enzyme-x sim export-gromacs --structure input.pdb --output-dir runs/petase \
  --nodes 4 --ranks-per-node 8

# Extract deterministic, versioned mechanistic features from a trajectory.
enzyme-x sim features --input trajectory.json --output-dir features \
  --protein PROTEIN_ID --run-id RUN_ID

# Summarize explicitly supplied observations without invoking an engine.
# The input is {"observations": {"feature_name": [1.0, 2.0, null]}}.
enzyme-x sim ensemble --input ensemble-observations.json --output-dir ensemble \
  --protein PROTEIN_ID --run-id RUN_ID
```

Use `enzyme-x sim <command> --help` for platform, loop-residue, output, and JSON
options. For direct library use, construct `SimulationConfig`, then
`SimulationService.submit`/`execute` (or call a backend's `validate`/`run`).
When a direct backend run or GROMACS export omits `output_dir`, its artifacts
use the configured simulation cache under `derived/simulation/cache/<cache_key>`
rather than the process working directory; persistent service runs use the run
directory. CLI examples refer to user-supplied prepared structures; no example
PDB is bundled.

## REST and MCP

REST is under `/api/v1/simulation/`:

- `GET /backends` — backend/executable availability and hardware diagnostics.
- `POST /runs` — submit a typed `SimulationConfig`; synchronous `wait=true`
  returns a completed/failed/dry-run record, otherwise returns `202` with a run id.
- `GET /runs/{run_id}` — inspect a run and verify artifact checksums.
- `POST /runs/{run_id}/execute` — execute or retry a queued run.
- `GET /runs/{run_id}/features` — typed values plus availability and mask maps.
- `GET /features/{protein_id}` — latest versioned Phase 2 simulation feature set.
- `POST /export-gromacs` — export an HPC bundle without launching GROMACS.

Existing API RBAC and rate limits apply: reads require `readonly`; submissions,
execution, and other mutations require `researcher` by default. A request body
cannot select experimental provenance.

The default MCP registry remains read-only. Compute/write-enabled registries
also expose typed `protein.check_simulation_backends`,
`protein.run_bioemu_ensemble`, `protein.run_openmm_equilibration`,
`protein.extract_active_site_features`, and `hpc.export_gromacs_job` tools.
Tool inputs and outputs use the same checksums, run records, provenance, and
explicit masks as REST.

## Deterministic features and leakage safety

Feature extraction supports rigid-alignment RMSD, catalytic-triad distances and
H-bond persistence, substrate contacts, oxyanion-hole persistence, and
BioEmu/pseudo-RMSF summaries. Synthetic coordinates are useful for tests; they
are not scientific validation of a real enzyme.

Every feature set has a schema version, availability map, and mask map:

- `availability[name] == false`: the feature cannot be computed for the complete input.
- `masks[name] == true`: the value is missing; downstream matrix assembly keeps
  it unset/NaN rather than replacing it with zero.
- A genuine numeric zero has both `availability=true` and `masks=false`.

The `simulation_feature_sets` Phase 2 table stores values, masks, run id,
sequence SHA-256, configuration hash, artifact path, and artifact checksum.
Run-linked writes are idempotent on retry; separate runs remain distinct. The
persistent database run id is canonical in backend results and feature artifacts;
it is runtime metadata and does not change scientific cache identity. Phase 3
simulation blocks are opt-in (`I_simulation`); existing sequence-cluster,
publication, and strict combined split audits remain in force. Missing
publication ids are grouped explicitly as `unknown_publication`, not treated as
different publications.

Ensemble dispersion has a separate opt-in block (`J_ensemble_dispersion`). The
schema-v2 payload retains per-feature means, sample standard deviations
(`ddof=1`), sample/missing counts, availability flags, masks, and computational
provenance. Only non-count mean/SD columns enter the ensemble matrix; counts,
count-like features, masks, availability flags, and provenance remain audit
metadata. `sim ensemble` is an explicit offline fixture/plumbing path, not a
BioEmu or other live-engine execution. Real engine and real-corpus coverage
remain subject to the WP0 environment gate.

## GPU and HPC

CUDA is detected only through available hardware/tooling; OpenCL and Apple
Metal follow, then CPU. Missing hardware is reported, not assumed. OpenMM
platform names and versions are recorded in runtime metadata.

See `docs/hpc/GPU_PACKAGING.md` for the optional CUDA container/Compose example
and `docs/hpc/REAL_GPU_BENCHMARKS.md` for benchmark status. GPU availability,
BioEmu sampling quality, Vina scientific results, and multi-node GROMACS
execution require separate validation on the target system. CPU unit and
integration tests mock heavy backends and do not claim GPU or scientific accuracy.
