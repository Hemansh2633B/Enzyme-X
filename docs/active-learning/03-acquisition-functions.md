# Active Learning — Acquisition Functions

Five transparent components, each in [0, 1], shown separately in the UI/API
(no black-box aggregate):

| Component | Source | Meaning |
|---|---|---|
| `uncertainty` | champion conformal interval width (Phase 3), min–max normalized per pool | how much the model does not know |
| `disagreement` | std across committee members (champion + other registered models for the target) | model-family disagreement |
| `novelty` | 1 − max k-mer Jaccard similarity to any measured protein (min distance) | sequence-space novelty |
| `scarcity` | 1/(1+cluster size) + 1/(1+family experiments), normalized | under-represented regions |
| `gap_relevance` | Phase 4 knowledge gaps referencing the protein/family | relevance to tracked gaps |

Combined score weights (configurable in `functions.DEFAULT_WEIGHTS`):
uncertainty 0.30, disagreement 0.15, novelty 0.20, scarcity 0.20, gap 0.15.

Important: when the champion reports **out-of-domain**, the uncertainty and
disagreement components are discounted — limited model support is not
evidence of low activity. When no champion exists, uncertainty components
are 0 and the run remains valid on structural components (novelty, scarcity,
gaps); predictions are never invented to fill the gap.
