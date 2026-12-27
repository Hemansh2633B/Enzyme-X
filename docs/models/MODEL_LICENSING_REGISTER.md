# Model Licensing Register

Researched 2026-12-27 (web research + upstream cards). Code licence ≠
weight licence: both columns are recorded separately. **Re-verify at the
pinned revision before any download or redistribution.** No restricted
weights are stored in this repository.

| Model | Code licence | Weight licence (as researched) | Status |
|---|---|---|---|
| ESM-2 (facebook/*) | MIT | MIT | verified |
| ProtT5-XL (Rostlab) | Apache-2.0 | Apache-2.0 | verified |
| SaProt (westlake-repl) | MIT | MIT | verified |
| OpenFold3 | Apache-2.0 | Apache-2.0 (via `setup_openfold`) | verified |
| Boltz-2 | MIT | MIT | verified |
| ESMC-300M/600M/6B (biohub/*) | MIT (Biohub/esm) | MIT per Biohub cards (ungated); original EvolutionaryScale Cambrian terms were **non-commercial** for some sizes | ⚠️ conflicting — verify card at pinned revision |
| ESMFold2 / 2.1 / Fast (biohub/*) | MIT (Biohub/esm) | MIT per Biohub cards; Biohub Acceptable Use Policy applies additionally | unverified (confirm at pinned revision) |
| ESM3-sm-open (biohub/*) | MIT (Biohub/esm) | Biohub card researched as MIT/ungated vs EvolutionaryScale Cambrian non-commercial agreement on original | ⚠️ conflicting — do not use until resolved |
| AlphaFold 3 (official) | see upstream repo (code availability restricted) | **Non-commercial terms; organisational eligibility required** | unverified — not integrated |
| Chai-1 | Apache-2.0 (code) | verify checkpoint terms | unverified — not integrated |
| RFdiffusion / RFD4 / ProteinMPNN / LigandMPNN | verify per upstream (mostly academic/open repos) | verify | unverified — not integrated |
| GROMACS / OpenMM | LGPL / MIT resp. | n/a (simulation engines) | unverified — not integrated |

## Rules

- Pin revisions (commit hashes) and record them in experiment manifests;
  `latest` is never a reproducible identity.
- API/NIM access (BioNeMo etc.) is not assumed free or redistributable;
  credentials live only in environment configuration, never in git.
- If a card's licence cannot be confirmed, the model stays
  `evaluated-not-integrated` regardless of technical attractiveness.
