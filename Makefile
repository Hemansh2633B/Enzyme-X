# Enzyme-X — the commands a contributor or an operator actually types.
#
#   make help          every target with a one-line explanation
#   make check         the same gates CI runs (lint, format, types, tests)
#   make package-deb   a Debian package from this checkout
#   make package-rpm   an RPM from the same payload (needs rpmbuild)
#
# Everything runs through `$(PY)`, which prefers the local virtualenv.

PY ?= .venv/bin/python
UV ?= uv
DATA_DIR ?= $(CURDIR)/data
VENV ?= .venv

.DEFAULT_GOAL := help
.PHONY: help install init doctor demo serve tui smoke test test-fast lint format typecheck frontend \
        check wheel package-deb package-rpm clean clean-data repro-artifacts repro-pins

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}'

# --------------------------------------------------------------------------- development

install: ## Create the virtualenv and install runtime + dev dependencies
	$(UV) sync --extra dev
	@echo "next: make init"

init: ## Create the data directory and apply migrations (idempotent)
	$(PY) -m enzyme_x init

doctor: ## Deployment readiness, with a remediation per failing check
	$(PY) -m enzyme_x harness doctor

demo: ## Offline demo: EGIR session -> 3 read-only tools -> report
	$(PY) -m enzyme_x harness demo --no-report

serve: ## Run the API on 127.0.0.1:8000 (docs at /docs)
	$(PY) -m uvicorn enzyme_x.api.main:app --reload --host 127.0.0.1 --port 8000

tui: ## Live terminal board for the harness
	$(PY) -m enzyme_x harness tui

smoke: ## Prove the install works; writes smoke-report.txt
	$(PY) -m enzyme_x smoke --out smoke-report.txt
	@cat smoke-report.txt

# WP1: a dataset as versioned, checksummed files (docs/science/PROTOCOL_reproducibility_artifacts.md).
# Needs a built dataset: `make repro-artifacts DATASET_ID=<id> [OUT=<dir>]`. On a fresh clone with
# an empty database this fails with "unknown dataset id" — that is the honest answer, and
# `docs/science/WP1_REPRODUCIBILITY_REPORT.md` lists the commands that build the dataset first.
OUT ?= artifacts/$(DATASET_ID)
repro-artifacts: ## Export + verify one dataset bundle (DATASET_ID=..., OUT=...)
	@test -n "$(DATASET_ID)" || (echo "set DATASET_ID=<prediction dataset id> (enzyme-x prediction data list)"; exit 2)
	$(PY) -m enzyme_x prediction data export-artifacts $(DATASET_ID) --out $(OUT)
	$(PY) -m enzyme_x prediction data verify-artifacts $(OUT)

repro-pins: ## Show embedding-model revision pins (WP1)
	$(PY) -m enzyme_x models pins

# -------------------------------------------------------------------------------- checks

lint: ## ruff check (src + tests, the same scope CI uses)
	$(PY) -m ruff check src tests

format: ## Apply ruff formatting
	$(PY) -m ruff format src tests

typecheck: ## mypy over the package
	$(PY) -m mypy src/enzyme_x

test: ## Full offline test suite
	$(PY) -m pytest -q

test-fast: ## Tests without the slow integration modules
	$(PY) -m pytest -q -x -m "not slow"

frontend: ## Type-check and build the dashboard
	cd frontend && npm ci && npx tsc -b && npm run build

check: lint format typecheck test ## CI's gates, in the same order

# ------------------------------------------------------------------------------ packaging

wheel: ## Build the distributable wheel into packaging/build/dist
	$(PY) -m build --wheel --outdir packaging/build/dist

package-deb: ## Build a Debian package (needs dpkg-deb)
	packaging/deb/build-deb.sh

package-rpm: ## Build an RPM from the same payload (needs rpmbuild)
	packaging/rpm/build-rpm.sh

# -------------------------------------------------------------------------------- cleanup

clean: ## Remove build outputs, caches and byte-code (keeps the virtualenv)
	rm -rf packaging/build build dist src/*.egg-info .pytest_cache .mypy_cache .ruff_cache \
		htmlcov .coverage coverage.xml
	find . -path ./$(VENV) -prune -o -path ./frontend/node_modules -prune -o \
		-name '__pycache__' -type d -print0 | xargs -0 rm -rf
	find . -path ./$(VENV) -prune -o -path ./frontend/node_modules -prune -o \
		-name '*.pyc' -print0 | xargs -0 rm -f
	@echo "cleaned (data in $(DATA_DIR) untouched)"

clean-data: ## Delete the local data directory (irreversible)
	@printf 'delete %s ? [y/N] ' '$(DATA_DIR)'; read answer; \
		case "$$answer" in y|Y) rm -rf '$(DATA_DIR)' && echo "deleted";; *) echo "kept";; esac
