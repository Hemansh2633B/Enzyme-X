# Model Licensing Register (verified 2026-12-27)

Code licence and weights licence are recorded **separately** everywhere in
Enzyme-X (registry cards, provenance, this register) because they frequently
differ. "Verified" below means the licence text was read from the upstream
repository/card on the stated date — not inferred from memory. Re-verify at
the pinned revision before any redistribution or commercial use; upstream
terms change.

## Foundation / representation models

| Model | Code licence | Weights licence | Access | Verified how |
|---|---|---|---|---|
| ESM-2 family (`facebook/esm2_*`) | MIT | MIT | Local (HF) | Upstream Meta card (pre-existing registry entry) |
| ProtT5 (`Rostlab/prot_t5_xl_uniref50`) | Apache-2.0 | Apache-2.0 | Local (HF) | Upstream card (pre-existing) |
| SaProt (`westlake-repl/SaProt-*`) | MIT | MIT | Local (HF) | Upstream card (pre-existing) |
| ESMC 300M/600M/6B (`biohub/ESMC-*`) | MIT — Biohub/esm `LICENSE.md` read verbatim | MIT (Biohub HF checkpoint card) | Local (HF, ungated) | GitHub Biohub/esm README + LICENSE.md fetched 2026-12-27 |
| ESM3-open (`esm3-open` via Biohub `esm`) | MIT (Biohub/esm package) | MIT (open weights) | Local | Biohub/esm docs: "Open weights, MIT-licensed — no account, no licence acceptance" |
| ESM3 small/medium/large/multimer | MIT (package) | **Hosted-only; non-commercial terms; `ESM_API_KEY` required** | API only | Biohub/esm README + ESM3 README references. **Deliberately not integrated.** |
| Legacy `esm3-sm-open` card | MIT (package) | Conflicting reports (Biohub card MIT vs original Cambrian non-commercial) | — | Kept `evaluated-not-integrated`; supported local path is `esm3-open` |
| AMPLIFY | — | No permissively licensed checkpoint confirmed | — | `evaluated-not-integrated` |

Note on ESMC provenance: the original EvolutionaryScale Cambrian releases
carried non-commercial terms for some sizes. Enzyme-X registers only the
**Biohub** checkpoints (`biohub/ESMC-*`, MIT) and only the Biohub `esm`
package entry points. If a future checkpoint's terms differ, the card must
be updated before use — probe output carries the licence strings into every
provenance record.

## Structure / interaction models

| Model | Code licence | Weights licence | Access | Verified how |
|---|---|---|---|---|
| OpenFold3 | Apache-2.0 | Apache-2.0 (via `setup_openfold`) | Subprocess (local) | Pre-existing registry entry |
| AlphaFold 3 (official) | **Apache-2.0** | **AlphaFold 3 Model Parameters Terms of Use** (`WEIGHTS_TERMS_OF_USE.md`) — request-gated; self-hosted use is non-commercial research | Subprocess against an **operator-supplied** checkout + parameters | Repo README "Licence and Disclaimer" + `docs/installation.md` fetched 2026-12-27. Weights are never downloaded, bundled, cached or redistributed by Enzyme-X. A commercial route exists via Google Cloud (upstream docs) and is out of scope |
| ESMFold2 / 2.1 (`biohub/ESMFold2*`) | MIT (Biohub/esm) | MIT (Biohub checkpoint) | Local (HF) | Biohub/esm README fetched 2026-12-27 |
| ESMFold2-Fast (`biohub/ESMFold2-Fast`) | MIT | MIT | Local (HF); hosted equivalent needs Biohub API key (not wired) | Biohub/esm README |
| ESMFold v1 (legacy) | — | — | — | `evaluated-not-integrated` (superseded by ESMFold2) |
| Boltz-2 | MIT | MIT | Subprocess (local) | GitHub API licence endpoint (`jwohlwend/boltz` → MIT), 2026-12-27 |
| Chai-1 (`chai_lab`) | Apache-2.0 | Apache-2.0 (weights distributed with package; auto-download on first use) | Subprocess CLI (local) | GitHub API (`chaidiscovery/chai-lab` → Apache-2.0) + README fetched 2026-12-27 |

## Providers

| Provider | Terms | Notes |
|---|---|---|
| BioNeMo NIM (self-hosted container or hosted API) | NVIDIA BioNeMo / NIM service terms (deployment-specific) | Endpoint from `ENZYME_X_BIONEMO_ENDPOINT`; key from env var named by `ENZYME_X_BIONEMO_API_KEY_ENV`. No endpoint or key is bundled. Availability/terms of hosted variants change — confirm against your deployment |
| Biohub hosted inference (`esmfold2-fast-2026-05`, ESMC/ESM3 Forge API) | Biohub platform terms; API token required | **Not wired** (weights are MIT locally; hosted convenience is unnecessary) |

## External tools (invoked as subprocesses only)

| Tool | Licence | Notes |
|---|---|---|
| MMseqs2 | MIT | GitHub API verified 2026-12-27 |
| Foldseek | GPL-3.0 | `steineggerlab/foldseek` LICENSE.md via GitHub API, 2026-12-27 |
| DSSP (`mkdssp`) | GPL-3.0 | `cmbi/dssp` via GitHub API, 2026-12-27 |
| FreeSASA | MIT | Upstream project licence (no LICENSE SPDX detected via API) |
| HMMER | BSD-style custom licence (see upstream COPYRIGHT) | GitHub API reports NOASSERTION/"Other" |
| InterProScan | Apache-2.0 (code); member databases carry their own terms | Provision per upstream's licence page |

Copyleft tools are only *executed*; their code is never linked into or
redistributed with Enzyme-X. Their factual outputs (assignments, areas,
hits) are stored with tool attribution in provenance.

## BioNeMo NIM service terms and hosted access (checked 2026-12-28)

NIMs add a **third** licensing layer that is not a model licence at all: the
container/service terms. These are recorded separately from code and weight
licences, and hosted inference is never described as free. Machine-readable
source: `enzyme_x/model_zoo/gateway/licensing.py`; print with
`enzyme-x models nim-licences`.

| NIM | Version | Upstream model weights | Container / service terms | Hosted free? | Status |
|---|---|---|---|---|---|
| Boltz-2 | 1.10.0 | MIT (verified 2026-12-27, upstream `jwohlwend/boltz`) | NVIDIA AI Enterprise / NGC (self-hosted); NVIDIA API Trial Service Terms (hosted) | No | verified |
| OpenFold3 | 1.7.0 | Apache-2.0 (verified 2026-12-27, upstream OpenFold) | same | No | verified |
| OpenFold2 | 2.6.0 | Not re-verified in this project | same | No | unverified |
| MSA Search | 2.6.0 | Not re-verified in this project (ColabFold/MMseqs2 lineage) | same | No | unverified |
| ProteinMPNN | 1.2.0 | Not re-verified in this project (IPD upstream) | same | No | unverified |
| RFdiffusion | 2.3.0 | Not re-verified in this project (IPD upstream) | same | No | unverified |
| ESM-2 (NIM) | unverified current | Not re-verified in this project | same | No (hosted endpoint reported retired) | unverified |
| Evo 2 | 2.2.0 | Not re-verified | same | No | unverified, not integrated |
| RFD4-Proteina | 1.0.0 | Not re-verified | same | No | unverified, not integrated |

Rules the gateway enforces:

- The NGC key is an **access** credential, not a licence to redistribute weights.
- `conflicting` or `unresolved` status blocks use (`NimLicenceBlocked`) unless
  `ENZYME_X_NIM_LICENCE_POLICY=permit-conflicting` is set explicitly.
- `unverified` weight licences are allowed but always surfaced as a warning in the
  result envelope and the execution record, so no downstream artefact can claim a
  licence the project never checked.

## Governance rules enforced in code

- No hardcoded API keys or provider endpoints (settings/env only; the env
  var *name* is recorded, never the value).
- No licence/acceptance bypass: gated weights (AlphaFold 3 parameters,
  hosted ESM3) cannot be fetched by any Enzyme-X code path.
- Refusing to load is always an option: every gated adapter raises
  `ModelNotInstalledError` with provisioning guidance instead of degrading
  silently.
- Gateway NIMs keep code licence, weight licence and service terms separate, block
  on conflicting/unresolved terms, and never label hosted inference as free
  (see the NIM table above and `docs/models/NIM_GATEWAY.md`).

## Harness and agent model choices

The execution harness ships **no model weights**. An operator selects a provider (or a local
checkpoint) and remains responsible for its licence and terms. The harness records which alias a role
used, so a run's report can be tied back to this register.

| Route | Licence position | Notes |
|---|---|---|
| `deterministic` engine (no model) | Apache-2.0 (this repository) | the only route that needs no licence review |
| Provider APIs (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `NVIDIA_NIM_API_KEY`, …) | the provider's terms | credentials are referenced by variable name and never stored; usage is billed to the operator |
| Local open-weight checkpoints | per checkpoint — see the tables above | several are non-commercial or gated; the harness does not redistribute weights |
| `deep_agent` engine | the selected provider's terms | optional extra; not installed in any default profile |

`enzyme-x harness models` reports the configured routes and whether each credential name is present.
It does not claim a model is licensed for a purpose.
