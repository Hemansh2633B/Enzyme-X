# BioNeMo / NIM model gateway

The gateway (`enzyme_x.model_zoo.gateway`) is the one place where Enzyme-X decides
*which* implementation of a scientific capability runs and *how* it talks to an
NVIDIA NIM when a remote deployment is the answer. It is deliberately a set of
capability-specific typed adapters rather than one generic "POST some JSON to a
model" helper, because the NIMs have genuinely different schemas and guessing
between them is how silent scientific errors happen.

Nothing here changes the existing local paths: the embedding-only
`BioNeMoProvider` is **extended**, not replaced, and the local adapters
(ESM-2/ESMC, OpenFold3, Boltz-2, Chai-1, …) keep working exactly as before.

```
capabilities  typed request/result models + output envelope (evidence class)
nim_catalog   one verified entry per NIM (version, path, schemas, limits, …)
deployments   self-hosted vs hosted profiles; secrets by name, read per call
transport     retries, timeouts, request ids, NVCF async polling, cancellation
artifacts     checksummed CIF/PDB/FASTA/A3M/JSON + execution record
licensing     code vs weight vs service terms; block conflicting/unresolved
router        local↔NIM policy routing with written reasons
adapters      one typed adapter per NIM
```

## Verified NIM catalog

Every row was read from that NIM's **own version-specific documentation** on the
date shown; paths and payloads are never inferred from another NIM. Source of
truth in code: `nim_catalog.py`, printable with `enzyme-x models nim-catalog`.

| NIM key | Capability | Version | Inference path (self-hosted) | Health | Evidence class |
|---|---|---|---|---|---|
| `bionemo-esm2` | embedding | *unverified current* | `/esm2/embeddings` | `/v1/health/ready` | computational_prediction |
| `nim-msa-search` | MSA | 2.6.0 | `/biology/colabfold/msa-search/predict` | `/v1/health/ready` | computational_prediction |
| `nim-openfold2` | structure | 2.6.0 | `/biology/openfold/openfold2/predict-structure-from-msa-and-template` | `/v1/health/ready` | computational_prediction |
| `nim-openfold3` | structure | 1.7.0 | `/biology/openfold/openfold3/predict` | `/v1/health/ready` | computational_prediction |
| `nim-boltz2` | complex / interaction | 1.10.0 | `/biology/mit/boltz2/predict` | `/v1/health/ready` | computational_prediction |
| `nim-proteinmpnn` | sequence design (PET scope) | 1.2.0 | `/biology/ipd/proteinmpnn/predict` | `/v1/health/ready` | generated_hypothesis |
| `nim-rfdiffusion` | backbone design (PET scope) | 2.3.0 | `/biology/ipd/rfdiffusion/generate` | `/v1/health/ready` | generated_hypothesis |
| `nim-evo2` | genomics | 2.2.0 | `/biology/arc/evo2/generate` | `/v1/health/ready` | **evaluated-not-integrated** |
| `nim-rfd4-proteina` | generative design | 1.0.0 | `/biology/ipd/rfd4-proteina/generative` | — | **evaluated-not-integrated** |

Hosted deployments serve the same path **with a `/v1` prefix**
(`https://health.api.nvidia.com/v1/biology/...`) and require
`Authorization: Bearer <key>`; the documented self-hosted inference calls need no
auth header (the NGC key is only needed to pull the container). A 404 usually
means one of those two prefixes was used with the wrong profile — the gateway
says so explicitly instead of retrying.

### Per-NIM request/response contracts

**ESM-2 NIM (embedding)** — request `{"sequence": "..."}`; response
`{"embedding": [...]}` or `{"embeddings": [[...]]}` (per residue; averaged with a
recorded warning). Sequences over ~1022 residues are truncated by the model, so
the adapter validates length. The current NIM documentation set does not document
this endpoint and a public report says the hosted ESM2-650M endpoint was retired
(HTTP 410), so the spec is `unverified_current` and refused unless
`ENZYME_X_NIM_ALLOW_UNVERIFIED_ENDPOINTS=true`.

**MSA Search 2.6.0** — request `sequence`, `databases`, `search_type`, `e_value`,
`iterations`, `output_alignment_formats`, and `max_msa_sequences` *only when the
caller sets it* (2.x rejects a value that differs from the container's
`NIM_GLOBAL_MAX_MSA_DEPTH`, default 500). Response `{"alignments": {db: {fmt:
text}}, "metrics": {...}}`. Database profile decides disk: `uniref30` ≈ 500 GB,
`all` ≈ 1.2 TB.

**OpenFold3 1.7.0** — request `{"inputs": [{"input_id", "molecules": [{type,
sequence, id, msa: {db: {"a3m": {"alignment", "format"}}}, paired_msa,
templates: [{cif, chain_id}]}], "diffusion_samples", "output_format"}]}`; at most
4 molecules, at most 3 MSA databases per protein, lowercase `a3m`/`csv` only and
the first MSA row must equal the input sequence. Response
`outputs[].structures_with_scores[]` with `confidence_score`,
`complex_plddt_score`, `complex_pde_score`, `ptm_score`, `iptm_score`.

**OpenFold2 2.6.0** — flat request `sequence` + `alignments` +
`selected_models`; response `structures_in_ranked_order` + `metrics`. Documented
management endpoints include `/v1/health/live`, `/v1/health/ready`,
`/v2/health/ready`, `/v1/metadata`, `/v1/manifest`, `/v1/license`, `/v1/metrics`
and `/openapi.json`.

**Boltz-2 1.10.0** — request `polymers[]` (≤12, `molecule_type`
protein/dna/rna, `sequence` ≤4096, `cyclic`, protein-only `structural_templates[]`
≤4, `msa: {db: {"alignment", "format", "rank"}}`), `ligands[]` (≤20, `ccd` xor
`smiles`, `predict_affinity` on exactly one), `constraints[]`,
`recycling_steps` 1–10, `sampling_steps` 10–1000, `diffusion_samples` 1–25,
`step_scale`, `without_potentials`, `output_format` (`mmcif` only). Unknown fields
are rejected with **422** and the body is `{"error": "..."}`; the adapter
validates client-side first. Response carries parallel per-structure score arrays
(confidence, pTM, ipTM, ligand ipTM, complex pLDDT/PDE, always returned) plus
`affinities` (`affinity_pic50`, `affinity_pred_value`,
`affinity_probability_binary`). `write_full_pae`/`write_full_pde` write `.npz`
files to the container's `NIM_OUTPUT_PATH`, not to JSON.

**ProteinMPNN 1.2.0** — request `input_pdb` (or `input_pdb_asset`),
`input_pdb_chains[]`, `ca_only`, `use_soluble_model`, `random_seed`,
`num_seq_per_target` 1–100, `sampling_temp` **as a list**, and the optional
`pssm_*`/`fixed_positions_jsonl`/`omit_AAs`/`bias_AA_jsonl`/`tied_positions_jsonl`
fields. Response `{"mfasta", "scores", "probs"}`. The **first `mfasta` record
echoes the input backbone**; the adapter drops it, records the drop, and errors if
nothing else was produced (an earlier pipeline ranked poly-glycine as a design).

**RFdiffusion 2.3.0** — request `input_pdb`, `contigs` (required DSL, e.g.
`A10-100/0 50-150`), `hotspot_res` (`["A50"]`), `diffusion_steps` 1–50,
`random_seed`. Response `{"output_pdb", "elapsed_ms"}`. The service **relabels
chains**: the designed region becomes chain A and retained target segments are
concatenated into chain B, so original numbering is lost — this is written into the
result's limitations.

**Evo 2 2.2.0** — `/biology/arc/evo2/generate` (`sequence`, `num_tokens`, `top_k`,
`top_p`, `random_seed`) and `/biology/arc/evo2/forward`. Not integrated: this
project's questions are protein-level (PETase backbone/sequence and PET-oligomer
binding), so a genomic generative model has no grounded role yet.

**RFD4-Proteina 1.0.0** — `/v1/biology/ipd/rfd4-proteina/generative` with
`task`/`input`/`sampling`/`search`/`metrics`/`output` dialects. Not integrated:
its reward-guided search needs an evaluated objective function this project does
not have, and its "in-silico success rate" is a simulation metric that must never
be presented as measured activity.

## Deployment profiles

| | self-hosted | hosted |
|---|---|---|
| base URL | `ENZYME_X_NIM_SELF_HOSTED_ENDPOINT` (e.g. `http://localhost:8000`) | `ENZYME_X_NIM_HOSTED_ENDPOINT` (e.g. `https://health.api.nvidia.com`) |
| per-NIM override | `ENZYME_X_NIM_<KEY>_ENDPOINT` (e.g. `ENZYME_X_NIM_BOLTZ2_ENDPOINT`) | same |
| auth | none for documented inference calls | `Authorization: Bearer <secret>` |
| long calls | synchronous | `202` + `nvcf-reqid` → poll `/v2/nvcf/pexec/status/{reqid}` |
| cost | own GPU | metered under the NVIDIA API Trial Service Terms |

Selected with `ENZYME_X_NIM_PROFILE=self-hosted|hosted` (or per-call
`profile=`). The secret is read **at call time** from the env var/secret-manager
key named by `ENZYME_X_NIM_API_KEY_ENV` (default `NGC_API_KEY`); it is never
stored on a deployment object, logged, put in an exception, or written to
provenance. Redaction is tested, and `key_fingerprint()` exists for support
matters without exposing the key.

States are explicit, never guessed:

* `not_configured` — no endpoint (or, for hosted, no secret); the reason names
  the missing setting;
* `unavailable` / `unreachable` — connection failure or 5xx after retries;
* `not_ready` — readiness probe reports loading (503) or the payload says so;
* `ready` — `/v1/health/ready` answered 200 with `{"status": "ready"}`.

`enzyme-x models nim-health` prints these per NIM without any network dependency
in tests.

## Requests: ids, retries, timeouts, cancellation, artefacts

* Every call sends `X-Request-ID` and records the provider id (`nvcf-reqid`)
  when present, in both the envelope and the execution record.
* 429/5xx are retried with exponential backoff honouring `Retry-After`; 4xx
  validation errors are raised immediately carrying the NIM's own message.
* Timeouts are per request (`ENZYME_X_NIM_REQUEST_TIMEOUT_SECONDS`) and per async
  job (`ENZYME_X_NIM_POLL_TIMEOUT_SECONDS`); polling uses
  `ENZYME_X_NIM_POLL_INTERVAL_SECONDS`.
* A `cancel=` callable is checked before sending and between polls →
  `NimCancelled`. Hosted NVCF cancellation is not documented, so the gateway
  stops polling rather than pretending it revoked the job.
* mmCIF/PDB/FASTA/A3M/JSON outputs are written to
  `<artifact_dir>/<nim>/<date>/<request_id>/` with a SHA-256, byte count and media
  type, verified on read. Structure text is sniffed first: an HTML error page is a
  failure, not an artefact.
* Each call also writes `execution.json`: capability, evidence class, model key,
  NIM version, deployment identity (profile, host, path, auth mode), request and
  response checksums, timings, attempts, polled flag, parameters (credential-like
  keys stripped) and artefact list. `local_checkpoint` is always `false`, so a
  hosted result can never be mistaken for a local-weight result.

## Routing

`Router`/`ModelGateway` choose between local adapters and NIM deployments by
capability and input compatibility, readiness, hardware (GPU/VRAM), expected
runtime, reproducibility (pinned/deterministic), licence, locality and budget.
The ranking tuple is documented and deterministic:

1. reproducibility (only when the caller asks for it),
2. configured preference (`local-first`, `hosted-first`, `local-only`,
   `hosted-only`),
3. expected runtime, 4. cost, 5. key (tie-break only).

No candidate ever wins because its name sounds more advanced, and every rejected
candidate is reported with a machine-readable reason (`not_ready`,
`hardware_unavailable`, `licence_blocked`, `over_budget`, `scope_blocked`,
`input_too_large`, …). `enzyme-x models nim-route <capability>` prints the
comparison and the chosen candidate with reasons;
`ModelGateway.benchmark()` returns the same table for tooling.

`ENZYME_X_NIM_ROUTING_POLICY` sets the default (a `benchmark` value is accepted as
an explicit alias for the comparison workflow, not as an automatic verdict).

## Licences and access

`licence_record()` keeps six things apart per NIM: code licence, weight licence,
service terms, access mode, gated status and verification date. The register is in
`MODEL_LICENSING_REGISTER.md` and printable with `enzyme-x models nim-licences`.

* Hosted inference is **never** described as free: it is metered under the NVIDIA
  API Trial Service Terms, and production use needs an agreement.
* Weight licences are only claimed when verified in the project register
  (Boltz-2 MIT, OpenFold3 Apache-2.0, both 2026-12-27). Everything else is
  recorded as `unverified` with the exact wording, and every result carries that
  warning.
* `conflicting` or `unresolved` status blocks use and raises `NimLicenceBlocked`
  unless the operator sets `ENZYME_X_NIM_LICENCE_POLICY=permit-conflicting`, an
  explicit and auditable decision.

## Output classification

Every result carries an `OutputEnvelope` with `evidence_class`:

* `computational_prediction` — embeddings, MSAs, predicted structures and
  complexes, predicted affinities;
* `generated_hypothesis` — ProteinMPNN sequences, RFdiffusion backbones.

There is deliberately no "measured" member. Predicted binding values
(`affinity_pic50`) are never reported as measured activity, binding constants or
plastic degradation, `is_experimental_measurement` is always `false`, and no
gateway code path can create an `Experiment` row or promote evidence.

## Generative design is PET-scoped

`nim-proteinmpnn` and `nim-rfdiffusion` are gated twice: the settings flag
`ENZYME_X_PET_DESIGN_SCOPE_ENABLED` must be true, *and* each request must declare
`project_scope="pet_degradation"` plus a written `design_rationale`. A mismatch
raises `NimScopeBlocked` before any payload is built. Generative output remains a
hypothesis that needs fold-back checks, expression, activity assays and stability
measurements; the adapters say so in `limitations`.

## Deliberately not integrated

* **Evo 2** — no documented PET-degradation use case.
* **RFD4-Proteina** — research track without a justified PET workflow or an
  evaluated reward function.
* **Hosted ESM-2 650M** — the legacy path is kept for already-running
  deployments but the spec is `unverified_current`; the hosted variant is retired
  per public reports and is not offered.

These stay `evaluated-not-integrated` in the registry; there is no speculative
adapter and no fallback that silently substitutes another model.

## Configuration

See `.env.example`. Highlights:

```bash
ENZYME_X_NIM_PROFILE=self-hosted
ENZYME_X_NIM_SELF_HOSTED_ENDPOINT=http://localhost:8000
ENZYME_X_NIM_HOSTED_ENDPOINT=https://health.api.nvidia.com
ENZYME_X_NIM_API_KEY_ENV=NGC_API_KEY     # name only; value from the environment
ENZYME_X_NIM_LICENCE_POLICY=enforce
ENZYME_X_NIM_ROUTING_POLICY=local-first
ENZYME_X_PET_DESIGN_SCOPE_ENABLED=false
```

## Tests

`tests/unit/test_model_gateway.py` is hermetic: a fake transport replays
per-NIM responses, so no GPU, container or network is needed. Coverage includes
per-model request/response validation, auth redaction, retries/timeouts, 4xx
pass-through, 202 polling, health failures, artefacts and checksums, routing
(including unavailable hardware and budget), licence blocking, the ProteinMPNN
echoed-record rule, the RFdiffusion chain relabel limitation, and the
`evaluated-not-integrated` statuses. CI runs it with every other unit test.
