# Prediction targets — one property, one substrate class

A *target* is a precisely defined experimental property. `pet_mass_loss`
(%), `tpa_release` (mM) and `mhet_release` (mM) are three different
targets with different eligibility rules and scientific meaning; records
are never merged across targets. The registry is code-defined in
`enzyme_x.prediction.targets.registry` and mirrored in the
`prediction_targets` table (`enzyme-x prediction targets`).

## Registered targets

| Target | Dimension | Canonical unit | Eligible material |
|---|---|---|---|
| `pet_mass_loss` | percent | percent | PET, category `polymer` |
| `tpa_release` | molar_concentration | mM | PET, category `polymer` |
| `mhet_release` | molar_concentration | mM | PET, category `polymer` |

Oligomer hydrolysis assays (e.g. MHET-as-substrate) are **ineligible** for
these polymer-degradation targets — the same Phase 1 invariant that
separates oligomer from polymer assays.

## Endpoint mapping (auditable, ordered)

Raw PAZy endpoint strings map to targets by:

1. exact match against the target's normalized alias list
   (`mass_loss_percent`, `TPA_concentration`, …);
2. documented contains-rules (mass+loss → `pet_mass_loss`;
   TPA/terephthalic + concentration/release → `tpa_release`;
   MHET + concentration/release → `mhet_release`);
3. otherwise **unmapped** — excluded with reason, never guessed.
   Endpoints mentioning both TPA and MHET are rejected as ambiguous.

After mapping, substrate abbreviation (PET) and material category are
checked; failures exclude with reasons such as
`material_category_ineligible:oligomer` or `substrate_not_supported:PLA`.

## Interpretation & limitations (per target, stored in the registry)

- **PET mass loss** integrates erosion, solubilization and each study's
  mass-balance methodology; strongly protocol-dependent (film vs powder,
  crystallinity). Cross-study comparability is limited — conditions are
  features, not assumed standard.
- **TPA release** is soluble monomer at assay endpoint; it conflates
  production rate with duration and enzyme loading.
- **MHET release** is net accumulation of an intermediate that is also
  further hydrolysed; sensitive to downstream MHETase-type activity.

## Adding a target

Add a `TargetDefinition` (dimension, canonical unit, supported units,
aliases, eligible categories, interpretation, limitations). The dataset
engine, gates, training and prediction all key off the registry — no
other code changes are needed for a new substrate-independent target.
