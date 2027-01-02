# Active Learning Engine — Overview

The active learning engine (`src/enzyme_x/active_learning/`) recommends
which **stored, under-characterized proteins** would most inform Phase 3
models if measured next. It never invents proteins, never writes
measurements, and never presents a recommendation as experimental
validation.

Components:

| Module | Role |
|---|---|
| `candidates.py` | candidate pool construction from existing proteins |
| `acquisition/functions.py` | scoring components, strategies, ranking |
| `service.py` | persisted runs (`AcquisitionRun`, `ActiveLearningCandidate`), reviews, default candidate computation |
| `computation.py` | all-valid-candidate simulation submission/execution and provenance linkage |
| `simulation.py` | offline true-label-reveal simulation |

Entry points: `POST /api/v1/active-learning/recommend`,
`GET /api/v1/active-learning/candidates`,
`enzyme-x active-learning candidates|recommend|simulate|history`.

Recommendation automatically attempts computational follow-up for every
finite-score candidate, not only the selected batch. There is no score cutoff or
top-N simulation limit; missing input and invalid optimization results are
recorded explicitly. Queue-only mode is available through the runtime setting
or API/CLI execution flag. See `docs/simulation/README.md` for details.
