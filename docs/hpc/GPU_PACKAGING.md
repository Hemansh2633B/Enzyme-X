# Simulation GPU packaging

This example is an optional deployment profile, not a claim that GPU execution
has been validated. Python simulation packages are installed through the
optional `sim-*` profiles; the GPU container and its CUDA toolkit remain a
separate host-specific choice.

`docker/Dockerfile.simulation` uses an Ubuntu 24.04 NVIDIA CUDA base image,
creates a Python 3.12 virtualenv, and installs the project with `.[sim-all]`.
OpenMM selects CUDA when its CUDA platform is
available; automatic selection may fall back to OpenCL/Apple/CPU according to the host.
An explicitly requested unavailable platform is an error, not a silent CPU run.
Pin the CUDA toolkit, driver, OpenMM build, and BioEmu/PyTorch versions to the
cluster's tested environment before production use.

```yaml
# compose/gpu-simulation.yaml — override for compose/compose.yaml
services:
  simulation-api:
    build:
      context: ..
      dockerfile: docker/Dockerfile.simulation
    environment:
      ENZYME_X_DATABASE_URL: ${ENZYME_X_DATABASE_URL:-sqlite:////data/enzyme_x.db}
      ENZYME_X_DATA_DIR: /data
    volumes:
      - simulation-data:/data
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    ports:
      - "8000:8000"

volumes:
  simulation-data:
```

Run with NVIDIA Container Toolkit and a compatible host driver:

```bash
docker compose -f compose/compose.yaml -f compose/gpu-simulation.yaml up --build simulation-api
docker exec <simulation-api-container> enzyme-x sim doctor --json
```

For multi-node GROMACS, do **not** bake an LGPL binary into the wheel. Install
GROMACS and MPI on each target node, export an input bundle, review
`submit.slurm` and `run_gromacs.sh`, and submit through the site's scheduler.
Use the module loads and launcher conventions of that site; the generated
script is a starting point, not proof of multi-node correctness.

GPU tests must include a small real OpenMM equilibration, BioEmu ensemble quality
checks, and a multi-rank GROMACS integration job. Those tests are intentionally
not part of the CPU CI suite. Record device, driver, engine, force-field,
dependency, and wall-clock versions with every run.
