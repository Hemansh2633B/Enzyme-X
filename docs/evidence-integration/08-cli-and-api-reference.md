# Evidence Integration — CLI and API Reference

CLI:

```bash
enzyme-x evidence import measurements.csv --source lab_upload --doi 10.1/x --license CC-BY
enzyme-x evidence preview <import_id>
enzyme-x evidence validate <import_id>
enzyme-x evidence review-record <record_id> --action accept --reviewer alice
enzyme-x evidence promote <import_id> --actor alice --rebuild
enzyme-x datasets versions
enzyme-x datasets diff <old_dataset_id> <new_dataset_id>
```

API (all under `/api/v1`):

| Method & path | Purpose |
|---|---|
| `POST /evidence/imports` | create import (base64 content) |
| `GET /evidence/imports` / `GET /evidence/imports/{id}` | list / detail + records |
| `POST /evidence/imports/{id}/validate` | run validation |
| `POST /evidence/imports/{id}/records/{rid}/review` | accept/reject a record |
| `POST /evidence/imports/{id}/promote` | promote accepted records |
| `GET /datasets/versions` | Phase 3 datasets + version changes |
| `GET /datasets/versions/{id}/diff?other=` | membership diff |
| `POST /datasets/versions/{id}/approve` | record approval decision |

Graph/dashboard/active-learning references: see the companion doc sets.
