# ESM3 Integration

ESM3 is a generative multimodal protein model. Enzyme-X integrates **only**
the locally runnable, MIT-licensed `esm3-open` variant through the Biohub
`esm` package (`ESM3.from_pretrained("esm3-open")`). The larger ESM3
variants (small/medium/large/multimer) are hosted-only behind a Biohub API
key under non-commercial terms; they are deliberately **not** wired, and
the legacy `esm3-sm-open` card remains `evaluated-not-integrated` (its
licence reporting was conflicting across sources). This is a licence-driven
scope decision, not a capability judgement.

## Adapter (`model_zoo/design/esm3.py`)

- **Embeddings**: `encode(ESMProtein)` → `forward_and_sample(tensor,
  SamplingConfig(return_per_residue_embeddings=True))` →
  `per_residue_embedding` (verified SDK shape from upstream docs), with a
  `logits(...).embeddings` fallback. Anything else fails loudly.
- **Generation**: `generate(ESMProtein(sequence="ACD_EFG"),
  GenerationConfig(track="sequence", num_steps=8))` completes masked
  positions. The result type `ESM3GenerationResult` hard-codes
  `evidence_class="generated_hypothesis"` and carries the conditioning
  config (track, steps, masked count).

## Scientific governance (non-negotiable)

- Generated sequences/tracks are **hypotheses**: never measurements, never
  training labels for regression/active-learning, never quoted as enzyme
  properties. They can seed *candidate* generation for experimental
  follow-up, labelled as such.
- ESM3 embeddings are ordinary computed representations (same provenance/
  cache rules as ESMC); they live in their own model-keyed space.
- No ESM3 output may enter the experimental evidence class under any
  configuration. There is no flag to change this.

## Status

Unit-tested against a fake SDK implementing the documented calls
(embeddings + generation + hypothesis labelling). Not real-inference-tested
(no `esm` package/GPU in the dev sandbox). Provisioning:
`pip install 'esm>=3'` in an isolated env (see MODEL_INSTALLATION.md),
then `enzyme-x models probe esm3-open`.
