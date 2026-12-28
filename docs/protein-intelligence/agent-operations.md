# Protein operations for agents (Milestone 6)

Milestone 6 turns the protein-intelligence layer into **agent tools**: every
operation an agent can call returns a structured result *and* a checksummed
artefact, together with the software identity, the parameters and thresholds
actually used, warnings, limitations, source identifiers and a **claim class**.

Nothing is re-implemented. The operations package
(`enzyme_x.protein_intelligence.operations`) wraps the services that already
exist: `ProteinIntelligenceService` (sequence validation, descriptors, embeddings,
RCSB/AlphaFold structures, structure analysis, consolidated profiles),
`structures/tools.py` (HMMER, InterProScan, DSSP, FreeSASA, Foldseek),
`structures/search.py` (MMseqs2), the OpenFold3/Boltz-2/Chai-1 runners and the
Milestone 5 model gateway.

## 1. The envelope

Every call returns an `OperationOutcome`:

| field | meaning |
| --- | --- |
| `operation` | stable operation name, e.g. `sequence.mmseqs_search` |
| `status` | `ok` · `partial` · `unavailable` · `failed` · `skipped` |
| `claim_class` | `experimental_measurement` · `database_annotation` · `sequence_derived` · `structure_derived` · `model_prediction` · `generated_hypothesis` · `literature_report` |
| `result` | the structured payload (never a bare number) |
| `artifacts` | `uri`, `checksum`, `size_bytes`, `media_type`, `kind`, `description` |
| `checksums` | sequence/structure digests the result depends on |
| `parameters` | exactly the values used, including the threshold preset |
| `software` | tool name → version (`null` when it cannot be established) |
| `warnings` | what was skipped, downgraded or could not be established |
| `limitations` | what the result must not be used for |
| `source_ids` | ids a citation can point at |
| `generated_at` | UTC timestamp |

`status` is never a silent exception: a missing binary is `unavailable` with the
reason and a hint, unparseable output is `failed`, and a degenerate input (one
sequence to cluster) is `skipped`. An empty `ok` is a bug, not a state.

Artefacts live in a content-addressed store
(`<root>/<kind>/<name>-<sha8>.<ext>`, default
`data/artifacts/protein_operations`). Reads verify the checksum and raise when the
bytes changed after the write.

## 2. Operation catalogue

| operation | function | external tool | claim class |
| --- | --- | --- | --- |
| `protein.resolve` | `service.resolve_protein` | — | database_annotation |
| `protein.sequence_annotation` | `service.retrieve_sequence_and_annotation` | — | database_annotation |
| `protein.assay_context` | `service.experimental_assay_context` | — | experimental_measurement |
| `protein.structures` / `protein.structure_fetch` | `service.list_structures`, `service.fetch_structure` | RCSB, AlphaFold DB | structure_derived / model_prediction |
| `protein.descriptors` | `service.compute_descriptors` | Biopython | sequence_derived |
| `protein.embedding_coverage` | `service.embedding_coverage` | — | model_prediction |
| `protein.embedding_models` | `service.list_embedding_models` | — | — |
| `protein.embedding` | `service.generate_embeddings` | ESM-2 / ProtT5 / SaProt / ESMC | model_prediction |
| `protein.structural_features` | `service.compute_structural_features` | structural feature extractor (+DSSP/FreeSASA) | structure_derived / model_prediction |
| `protein.structure_prediction` | `service.predict_structure_hypothesis` | model gateway (OpenFold3 by default) | model_prediction |
| `protein.interaction_hypothesis` | `service.predict_interaction_hypothesis` | model gateway (Boltz-2) | model_prediction |
| `annotation.pfam_hmmscan` | `external.annotate_protein_families` | `hmmscan` + Pfam HMM | database_annotation |
| `annotation.interproscan` | `external.annotate_protein_interpro` | `interproscan` | database_annotation |
| `structure.dssp` | `external.analyse_secondary_structure` | `mkdssp` | structure_derived |
| `structure.freesasa` | `external.analyse_solvent_accessibility` | `freesasa` | structure_derived |
| `sequence.mmseqs_search` | `external.search_sequence_homologues` | `mmseqs easy-search` | sequence_derived |
| `sequence.mmseqs_cluster` | `external.cluster_sequences` | `mmseqs easy-cluster` | sequence_derived |
| `structure.foldseek_search` | `external.search_structural_homologues` | `foldseek easy-search` | structure_derived |
| `structure.foldseek_3di` | `external.generate_three_di_tokens` | `foldseek structureto3di` | structure_derived |
| `tools.catalogue` | `external.tool_catalogue_status` | — | — |

Tool runners are injectable (`ToolRunner = Callable[[list[str], Path, float, str],
CompletedProcess]`), so the parsers and the failure paths are testable without the
binaries installed.

## 3. Scientific semantics

### Claim classes

Similarity, homology, family membership, predicted structure and designed variant
are four different statements. The envelope carries the distinction; nothing in
the codebase may relabel it.

- `structure_claim_class("experimental") → experimental_measurement`; every other
  classification is `model_prediction`.
- `material_claim_note(category)` states that an oligomer or monomer observation is
  not breakdown of solid PET polymer.
- `interpretation_limits("structure_prediction")` always returns the
  "predicted pose ≠ solid PET breakdown" caveat.

### Thresholds are named configuration, reported with their sensitivity

`SimilarityThresholds` is fixed configuration, versioned
(`threshold_version`) and **never tuned per candidate**:

| setting | default |
| --- | --- |
| `protein_identity_homology_min` | 0.30 |
| `protein_identity_similar_min` | 0.15 |
| `protein_coverage_min` | 0.70 |
| `protein_homology_evalue_max` | 1e-3 |
| `protein_foldseek_prob_min` | 0.50 |

`similarity` is the fraction of aligned pairs with a positive BLOSUM62 score;
`identity` is exact matches; `coverage` is the shorter of query/target coverage.
Every comparison returns the relation at the configured thresholds **and** at the
`strict` and `loose` presets, so a reviewer can see whether a hit is an artefact of
the cut-off. Relations: `identical`, `homologue_inferred`,
`similar_relation_uncertain` (including homology claimed with an E-value above the
maximum), `below_similarity_threshold`, `not_comparable` (coverage below the
minimum — an unalignable pair is *not comparable*, not "similar").

### Embeddings, structural features and interaction hypotheses

- **`protein.embedding`** reuses the existing content-addressed cache: sequence,
  model revision, layer, pooling and windowing are part of the cache key, and the
  revision travels with the artefact because embeddings from different revisions
  are not comparable. A missing backend (`torch`/`transformers`) or a missing
  SaProt token source is an explicit `unavailable`, never a zero vector.
- **`protein.structural_features`** reuses `extract_structural_features`; the
  claim class follows the stored structure (an experimental entry yields
  `structure_derived`, a predicted entry `model_prediction`), and DSSP/FreeSASA
  layers degrade to warnings when their binaries are absent.
- **`protein.interaction_hypothesis`** builds a Boltz-2 complex request through the
  gateway only, and the caller must declare a scope. The scope decides the caveats:
  `soluble_substrate_binding` carries the oligomer note, `polymer_surface_association`
  says a material assay is still required, and `protein_protein_interaction` says the
  result says nothing about substrate turnover. Predicted affinities are returned
  with `is_measured: false`.

## 4. The protein dossier

`build_protein_dossier(identifier, service=..., settings=...)` composes the narrow
operations into one explainable view. Sections, each with its own claim class,
limitations and citations:

`identity` · `sequence_consistency` · `experimental_evidence` · `families` ·
`homologues` · `structure` · `active_site` · `descriptors` · `embeddings`

Each measurement in `experimental_evidence` carries the substrate (name,
abbreviation, polymer/chemical classification, properties), the assay conditions,
the degradation products and its material note, so the assay context is readable
without a second call.

and, separately:

- **gaps** — one `EvidenceGap` per missing item, with a `resolution_hint` and a
  `blocks_claim` flag (no sequence, invalid sequence, no experiments, no
  polymer-material evidence, unclassified material, no experimental structure,
  unresolved active site, missing embeddings, tool not installed).
- **contradictions** — stored `sequence_length` mismatch, annotation/sequence
  checksum mismatch, structure file no longer matching its checksum, embeddings
  computed from a different sequence.
- **status** — `blocked` when a blocking gap or an error-severity contradiction
  exists, `partial` when anything is missing, `complete` only when nothing is.

Measurements carry their `material_category` and the matching `material_note`, so
oligomer-only evidence cannot be read as polymer degradation. Active-site residues
appear **only** when a source record annotated them; the absence is a gap, not an
invitation to infer residues from a predicted model.

`render_markdown(dossier)` produces the review-ready text; the
`enzyme-x://protein/{identifier}/dossier` MCP resource exposes the projection.

## 5. Candidate design is a gate, not a generator

`enzyme_x.protein_intelligence.operations.candidates` allows exactly one thing:
constrained planning for **variants of an existing, experimentally characterised
PET-degrading enzyme**.

1. **Scope** — the target must have at least one stored measurement whose
   `material_category` is `polymer` and whose `evidence_status` is `experimental`.
   A homologue, a family assignment or a predicted structure is not enough.
   Anything else raises `DesignScopeViolation` with the observed material
   categories.
2. **Approved definition** — work names one of
   `APPROVED_TASK_DEFINITIONS` (`petase-variant-redesign-v1`: ProteinMPNN inverse
   folding + Boltz-2 fold-back, ≤ 8 variants, ≤ 5 substitutions, models
   `nim-proteinmpnn` / `nim-boltz2`). Unknown keys raise `DesignScopeError`.
3. **Constraints** — mutations are parsed (`A45G`), must match the parent residue,
   stay inside the sequence, respect the per-variant ceiling and avoid annotated
   active-site/binding positions (`DesignConstraintError` otherwise).
4. **Human review** — a plan is `awaiting_human_review` until a `DesignApproval`
   (reviewer, reference, rationale ≥ 10 characters) is attached. Only an approved
   plan yields requests, and those requests still go through the model gateway
   (`project_scope="pet_degradation"`). Every planned variant is
   `generated_hypothesis`; nothing is expressed or assayed here.

## 6. MCP surface

`protein_ops` server — 7 read tools, 12 compute tools, 1 resource:

| tier | tools |
| --- | --- |
| read (default) | `resolve`, `sequence`, `assay_context`, `structures`, `descriptors`, `embedding_coverage`, `embedding_models`, `tool_status`, `dossier` |
| compute (`ENZYME_X_MCP_ENABLE_COMPUTE_TOOLS=true` or write tools) | `structure_fetch`, `generate_embeddings`, `structural_features`, `interaction_hypothesis`, `family_scan`, `interproscan`, `secondary_structure`, `sasa`, `three_di`, `sequence_search`, `cluster`, `structural_search`, `structure_prediction`, `design_definitions`, `design_plan` |

There is deliberately no `analyze_everything`: composition is the caller's job, and
the dossier is the one composed view. `cluster` and `structural_search` accept
record identifiers, never filesystem paths, so a caller cannot enumerate the disk.
`structure_prediction` and `structure_fetch` declare pinned upstream hosts; the URL
is built from the record or from operator configuration, never from the request.

## 7. Worked example

```python
from enzyme_x.protein_intelligence.service import ProteinIntelligenceService
from enzyme_x.protein_intelligence.operations import build_protein_dossier, render_markdown

service = ProteinIntelligenceService(session, settings=settings)
dossier = build_protein_dossier("A0A0K8P6T7", service=service, settings=settings)
print(dossier.status)          # "partial" or "blocked" — never optimistic
print(dossier.gap_codes())     # ['no_polymer_material_evidence', ...]
print(render_markdown(dossier))
```

A specialist can therefore answer "what do we know about this enzyme?" *and* "what
is missing, and what would close the gap?" without inventing a value.
