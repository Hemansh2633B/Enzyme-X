# Apptainer / Singularity Guide

Academic HPC rarely allows a Docker daemon; Apptainer (formerly
Singularity) is the standard unprivileged container runtime there.
Enzyme-X treats containers as an **optional reproducibility layer**:
the engine runs identically bare-metal, in venvs, or in containers —
only the environment activation changes.

## Definition files

`hpc/containers/apptainer/EnzymeX.def` defines the core image (Python +
Enzyme-X core deps). Heavy stacks stay in separate images/venvs because
their weights live in external caches, never inside images:

| Image/venv | Contents | Weights |
|---|---|---|
| core | enzyme-x + prediction extras | none |
| esm | `esm` extra (ESMC/ESMFold2/ESM3-open) | HF cache bind-mounted |
| chai | `chai` extra (Chai-1) | `CHAI_DOWNLOADS_DIR` bind-mounted |
| boltz/openfold3 | CLI stacks | params dirs bind-mounted |

## Build & run (facility-typical pattern)

```bash
apptainer build enzyme-x-core.sif hpc/containers/apptainer/EnzymeX.def

# Model caches and data are bind mounts, read/write as needed:
apptainer exec \
  --bind /scratch/$USER/enzyme-x-data:/data \
  --bind $HF_HOME:/root/.cache/huggingface \
  --nv enzyme-x-core.sif \
  enzyme-x hpc hardware
```

- `--nv` enables NVIDIA GPU passthrough where the facility supports it;
  verify with `enzyme-x hpc hardware` inside the container (discovery
  reports exactly what is visible — containers must not hide hardware
  silently).
- Environment activation inside the image is the image's own shell
  entrypoint; Enzyme-X itself only needs `PYTHONPATH=src` when running
  from a checkout instead of an installed wheel.
- Offline use: pre-pull base images and model weights on a networked
  stage, then bind-mount read-only caches on compute nodes
  (`HF_HUB_OFFLINE=1`, `ENZYME_X_PROTEIN_LOCAL_FILES_ONLY=true`).

## Verification status

The definition file exists from Phase 7 and the design above is
documented; **no container build/execution was performed in the
development sandbox** (no Apptainer binary). Treat container deployment
as unverified until a facility build log exists; the bare-metal/venv
path (MODEL_INSTALLATION.md) is the verified reference.
