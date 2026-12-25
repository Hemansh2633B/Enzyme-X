# Dashboard — Active Learning Workspace

Route: **Active Learning** tab.

Workflow:

1. choose a target (`tpa_release`, `pet_mass_loss`, `mhet_release`), a
   strategy (combined / uncertainty / committee / diversity / cluster /
   gap-driven), batch size, and whether champion-model predictions may be
   used;
2. run **Recommend batch** — the run is persisted with a reproducibility
   checksum;
3. inspect each candidate's five transparent components (calibrated
   uncertainty, ensemble disagreement, sequence novelty, scarcity,
   knowledge-gap relevance) plus its combined score and rationale;
4. reviewers can **Approve / Reject / Defer / Mark investigated** with an
   optional note; decisions are stored as `ActiveLearningReview` rows;
5. acquisition history lists past runs; the simulation panel summarises
   offline true-label-reveal evaluations (or reports *inconclusive* when
   data is too small).

Guardrails shown in the UI: out-of-domain uncertainty is discounted
(limited model support ≠ low activity); candidates are always *stored*
proteins missing a target measurement — never invented proteins.
