# Install from a checkout (uv / pip)

The development and evaluation path. For a host you operate, prefer the
[Debian package](debian.md) or the [RPM package](rpm.md); for the API and dashboard without
touching the host Python, use [Docker](../production/docker.md).


## Requirements

- Python ≥ 3.11 (CI checks Python 3.11 and 3.12; Python 3.13 is not yet validated)
- [`uv`](https://docs.astral.sh/uv/) (recommended environment manager)
- No GPU, no paid API keys

## From a checkout

```bash
git clone https://github.com/Hemansh2633B/Enzyme-X
cd Enzyme-X
uv sync --extra dev     # creates .venv, installs runtime + dev dependencies
uv run enzyme-x init    # data dirs + Alembic migrations (SQLite by default)
uv run enzyme-x doctor
```

## Configuration (optional)

```bash
cp .env.example .env   # adjust paths/timeouts; LLM settings stay blank unless wanted
```

Data lives under `ENZYME_X_DATA_DIR` (default `./data`): `enzyme_x.db`,
`cache/` (HTTP cache), `raw/` (downloaded source files), `datasets/`
(exports). Everything under `data/` is git-ignored.

## PostgreSQL (optional)

Set `ENZYME_X_DATABASE_URL=postgresql+psycopg://user:pass@host:5432/enzymex`
and run `enzyme-x init`. Models use portable types; no code changes needed.

## Optional local LLM

Point `ENZYME_X_LLM_BASE_URL` at any OpenAI-compatible endpoint (e.g.
Ollama `http://localhost:11434/v1`, vLLM, llama.cpp) and set
`ENZYME_X_LLM_MODEL`. Enzyme-X works fully without it (see
`docs/scientific-evidence.md`).

## Ports for the API demo

`enzyme-x serve --host 127.0.0.1 --port 8000` (FastAPI docs at `/docs`).

## Optional extras

| Extra | What it adds | Needed for |
|---|---|---|
| `dev` | ruff, mypy, pytest | contributing |
| `harness` | LangGraph engine | the durable-graph engine (the deterministic one needs nothing) |
| `mcp` | MCP server/sdk | `enzyme-x mcp serve`, MCP tooling |
| `prediction` | scikit-learn, matplotlib | prediction datasets/models |
| `protein`, `structure` | torch, transformers, biopython | embeddings, structure work |

```bash
uv sync --extra dev --extra harness --extra mcp
uv run enzyme-x harness doctor
uv run enzyme-x harness tui --once
```

## Packaging this checkout

[`packaging/README.md`](../../packaging/README.md) turns a checkout into a `.deb` or `.rpm` with
the same verified payload; the build scripts refuse to guess at a Python version and check their
own output before declaring success.
