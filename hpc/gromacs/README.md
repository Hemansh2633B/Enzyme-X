# Optional GROMACS HPC target

Enzyme-X can **export** a GROMACS job bundle; it does not install or require
GROMACS in the Python wheel. GROMACS is distributed under LGPL-2.1-or-later and
must be provisioned separately by the HPC operator. No AMBER `pmemd`, NAMD, or
commercial engine is used.

```bash
enzyme-x sim export-gromacs --structure prepared.pdb --output-dir runs/petase-gromacs \
  --length-ns 100 --nodes 2 --ranks-per-node 4
```

The bundle contains `manifest.json`, `dag.json`, the applicable `.mdp` files,
`run_gromacs.sh`, and `submit.slurm`. For NPT, the DAG records prepare → minimize
→ NVT → NPT → production dependencies; NVT-only exports stop after NVT/production
as configured. Inspect and adapt the run script for the site's launcher and
validated topology before submitting. A ligand-containing complex needs validated
ligand parameters; the exporter does not invent them. GRO input is rejected by
the automatic exporter because it needs a matching topology and site-specific
script.

For a multi-node MPI run, use the generated Slurm template or an equivalent
approved launcher. The Python export step itself never executes GROMACS.
