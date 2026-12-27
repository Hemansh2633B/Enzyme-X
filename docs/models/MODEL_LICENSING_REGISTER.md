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

## Governance rules enforced in code

- No hardcoded API keys or provider endpoints (settings/env only; the env
  var *name* is recorded, never the value).
- No licence/acceptance bypass: gated weights (AlphaFold 3 parameters,
  hosted ESM3) cannot be fetched by any Enzyme-X code path.
- Refusing to load is always an option: every gated adapter raises
  `ModelNotInstalledError` with provisioning guidance instead of degrading
  silently.
