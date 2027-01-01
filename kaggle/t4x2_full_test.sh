#!/usr/bin/env bash
# =============================================================================
# Enzyme-X — full verification on Kaggle, GPU T4 x2
#
# Before running, set the notebook options:
#     Accelerator: GPU T4 x2        Internet: ON
# (Settings → Accelerator / Internet, then Restart Session.)
#
# Usage, first cell of a fresh notebook:
#     !bash <(curl -fsSL https://raw.githubusercontent.com/Hemansh2633B/Enzyme-X/arena/33cb3ef5-enzyme-x/kaggle/t4x2_full_test.sh)
# or, if you already cloned the repo:
#     !bash /kaggle/working/Enzyme-X/kaggle/t4x2_full_test.sh
#
# Knobs (prefix the command, e.g. STAGES="0 1 2 4 5 6" bash …):
#     REF=<branch|tag|sha>  what to test           (default arena/33cb3ef5-enzyme-x)
#     WORK=/kaggle/working  persistent scratch root
#     STAGES="0 1 2 3 4 5 6" GPU stages to run     (drop 3 to skip ESM-2 embeddings)
#     FULL_PYTEST=1         run the whole pytest suite, not just unit + integration
#     SKIP_TESTS=1          GPU stages only
#     SKIP_INSTALL=1        already installed (keeps Kaggle's torch untouched)
#     WITH_HARNESS_EXTRA=1  also install langgraph + langgraph-checkpoint-sqlite (durable
#                           checkpoints). Kaggle ships langgraph without the sqlite plugin, so
#                           the checkpoint-durability test skips unless you ask for this.
#     CODE=<path>           use this checkout instead of cloning
#
# Nothing here fabricates a result: every stage logs its own exit code, a GPU check
# that cannot run is recorded as skipped, and the bundle ships a manifest that a
# maintainer re-verifies offline with `enzyme-x kaggle verify`.
# =============================================================================
set -uo pipefail

REPO_URL=${REPO_URL:-https://github.com/Hemansh2633B/Enzyme-X.git}
REF=${REF:-arena/33cb3ef5-enzyme-x}
WORK=${WORK:-/kaggle/working}
CODE=${CODE:-$WORK/Enzyme-X}
PY=${PY:-python}
PIP=${PIP:-pip}
STAGES=${STAGES:-"0 1 2 3 4 5 6"}
TARGET=${TARGET:-tpa_release}

export ENZYME_X_DATA_DIR=${ENZYME_X_DATA_DIR:-$WORK/enzyme_x_data}
export ENZYME_X_DATABASE_URL=${ENZYME_X_DATABASE_URL:-sqlite:///$WORK/enzyme_x_data/enzyme_x.db}
export ENZYME_X_RESULTS_DIR=${ENZYME_X_RESULTS_DIR:-$WORK/enzyme_x_results}
export HF_HOME=${HF_HOME:-$WORK/hf_cache}
export TOKENIZERS_PARALLELISM=false
LOGS=$ENZYME_X_RESULTS_DIR/logs
mkdir -p "$ENZYME_X_DATA_DIR" "$LOGS" "$HF_HOME"

# Prefer the installed console script; fall back to `python -m enzyme_x` so the script also works
# in a checkout where `pip install -e .` has not run yet (or in a venv not on PATH).
resolve_ex() {
  if command -v enzyme-x >/dev/null 2>&1; then EXE=(enzyme-x); else EXE=($PY -m enzyme_x); fi
}
ex() { "${EXE[@]}" "$@"; }
resolve_ex

PASSED=(); FAILED=(); SKIPPED=()
log()  { printf '\n\033[1;36m=== %s ===\033[0m\n' "$*"; }
note() { printf '\033[0;90m%s\033[0m\n' "$*"; }
pass() { PASSED+=("$*"); printf '\033[1;32m  PASS\033[0m %s\n' "$*"; }
fail() { FAILED+=("$*"); printf '\033[1;31m  FAIL\033[0m %s\n' "$*"; }
skip() { SKIPPED+=("$*"); printf '\033[1;33m  SKIP\033[0m %s\n' "$*"; }

# what the optional extras actually provide on this box (the suites skip on absence)
optional_engines() {
  local lg plugin mcp
  lg=$($PY -c 'import importlib.util as u; print("present" if u.find_spec("langgraph") else "absent")' 2>/dev/null || echo unknown)
  plugin=$($PY -c 'import langgraph.checkpoint.sqlite' >/dev/null 2>&1 && echo present || echo absent)
  mcp=$($PY -c 'import importlib.util as u; print("present" if u.find_spec("mcp") else "absent")' 2>/dev/null || echo unknown)
  printf 'langgraph=%s sqlite_checkpointer=%s mcp=%s' "$lg" "$plugin" "$mcp"
}

# step NAME command...  → logs to logs/NAME.log, PASS/FAIL from the exit code
step() {
  local name=$1; shift
  local logfile="$LOGS/${name}.log"
  note "-> $name"
  if "$@" >"$logfile" 2>&1; then
    pass "$name"
  else
    fail "$name (logs/${name}.log)"
    tail -6 "$logfile" | sed 's/^/       /'
    return 1
  fi
}

# ---------------------------------------------------------------- 0. hardware
log "0. hardware (before touching the repo)"
printf '  ENZYME_X_RESULTS_DIR=%s\n  python=%s (%s)\n' \
  "$ENZYME_X_RESULTS_DIR" "$($PY -V 2>&1)" "$(command -v "$PY")"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader \
    | tee "$ENZYME_X_RESULTS_DIR/nvidia-smi.txt" | sed 's/^/  /'
  GPU_ROWS=$(wc -l < "$ENZYME_X_RESULTS_DIR/nvidia-smi.txt")
  [ "$GPU_ROWS" -ge 2 ] && pass "nvidia-smi reports $GPU_ROWS GPU(s)" \
                        || fail "nvidia-smi reports $GPU_ROWS GPU(s) — set Accelerator: GPU T4 x2"
else
  fail "nvidia-smi not found — wrong accelerator setting?"
fi

if $PY -c "import torch" >/dev/null 2>&1; then
  $PY - <<'PY' | tee "$ENZYME_X_RESULTS_DIR/torch.txt"
import torch
print(f"torch {torch.__version__} (cuda build {torch.version.cuda})")
print(f"cuda available: {torch.cuda.is_available()} | devices: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} {p.name} {p.total_memory/1024**3:.1f} GiB CC {p.major}.{p.minor}")
PY
else
  fail "torch is not importable — Kaggle images ship it; do not install a second one"
fi

# --------------------------------------------------------------- 1. code + env
log "1. code and install (reusing Kaggle's torch)"
if [ "${SKIP_INSTALL:-0}" = "1" ]; then
  skip "install (SKIP_INSTALL=1)"
elif [ -d "$CODE/.git" ]; then
  step git_update git -C "$CODE" fetch --depth 1 origin "$REF" \
    && step git_checkout git -C "$CODE" checkout -q FETCH_HEAD
else
  step git_clone git clone --depth 1 --branch "$REF" "$REPO_URL" "$CODE"
fi
cd "$CODE" || { echo "cannot enter $CODE"; exit 1; }
git rev-parse HEAD | tee "$ENZYME_X_RESULTS_DIR/git_commit.txt" >/dev/null || true
note "testing $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown commit') from $REF"

if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  # --no-deps keeps Kaggle's tested torch stack; only the light runtime deps are added.
  step pip_install_editable $PIP install -q -e . --no-deps
  step pip_install_deps $PIP install -q "pydantic>=2" "pydantic-settings>=2" sqlalchemy alembic \
    fastapi typer rich httpx biopython networkx pyyaml pandas scipy python-dateutil \
    scikit-learn matplotlib transformers safetensors
  step pip_install_test $PIP install -q pytest pytest-asyncio respx
  if [ "${WITH_HARNESS_EXTRA:-0}" = "1" ]; then
    step pip_install_harness_extra $PIP install -q \
      "langgraph>=1.3,<2.0" "langgraph-checkpoint-sqlite>=3.2,<4.0"
  fi
fi
# `pip install -e .` puts the console script in the interpreter's bin; make sure children see it.
PY_BIN=$(dirname "$(command -v "$PY" 2>/dev/null || echo "$PY")")
[ -x "$PY_BIN/enzyme-x" ] && export PATH="$PY_BIN:$PATH"
resolve_ex
note "CLI: ${EXE[*]}"
step console_script ex version

# ------------------------------------------------------------------ 2. smoke
log "2. install smoke: migrations, offline demo, harness"
step init ex init
step doctor ex doctor
step harness_doctor ex harness doctor --json
step harness_demo ex harness demo --no-report
step harness_tui ex harness tui --once
step harness_tools ex harness tools --json
step harness_models ex harness models --json
step smoke_report ex smoke --out "$ENZYME_X_RESULTS_DIR/smoke-report.txt"
step api_import $PY -c "import enzyme_x.api.main as m; print('api import ok')"
note "optional engines: $(optional_engines)"

# Measure this box for the manifest. Exit 2 means "no GPU evidence": that is a
# finding, not a crash, so it is recorded rather than treated as a failure here.
log "3. GPU preflight (the manifest's hardware evidence)"
if ex kaggle preflight --json > "$ENZYME_X_RESULTS_DIR/preflight.json" 2>"$LOGS/preflight.log"; then
  pass "kaggle preflight (2×T4 measured)"
else
  fail "kaggle preflight: GPU evidence incomplete — read preflight.json and logs/preflight.log"
fi
$PY - "$ENZYME_X_RESULTS_DIR/preflight.json" <<'PY' 2>/dev/null || true
import json, sys
try:
    data = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
print(f"  gpu_verified={data.get('gpu_verified')} devices={data.get('cuda', {}).get('device_count')}")
for gpu in data.get("gpus", []):
    print(f"  cuda:{gpu['index']} {gpu['name']} {gpu['total_memory_gib']} GiB")
for device, t in (data.get("throughput") or {}).items():
    print(f"  {device}: {t['tflops']} TFLOP/s fp16")
PY

# ------------------------------------------------------------------- 4. tests
log "4. test suite"
if [ "${SKIP_TESTS:-0}" = "1" ]; then
  skip "pytest (SKIP_TESTS=1)"
elif [ "${FULL_PYTEST:-0}" = "1" ]; then
  step pytest_all $PY -m pytest -q --maxfail=5
else
  step pytest_unit $PY -m pytest tests/unit -q --maxfail=5
  step pytest_integration $PY -m pytest tests/integration -q --maxfail=5
fi

# ------------------------------------------------------------ 5. GPU stages
log "5. GPU stages (scripts/kaggle_t4_run.py)"
: > "$ENZYME_X_RESULTS_DIR/stages.jsonl"
for s in $STAGES; do
  started=$(date +%s)
  if step "stage${s}" $PY scripts/kaggle_t4_run.py --stage "$s" --target "$TARGET"; then
    status=ok
  else
    status=failed
  fi
  seconds=$(( $(date +%s) - started ))
  printf '{"stage": %s, "status": "%s", "seconds": %s, "log": "logs/stage%s.log"}\n' \
    "$s" "$status" "$seconds" "$s" >> "$ENZYME_X_RESULTS_DIR/stages.jsonl"
done

# --------------------------------------------------------- 6. manifest + zip
log "6. manifest (checksums) and bundle"
HARNESS_JSON=$ENZYME_X_RESULTS_DIR/harness.json
ex harness doctor --json > "$HARNESS_JSON" 2>/dev/null || echo '{}' > "$HARNESS_JSON"
$PY - "$ENZYME_X_RESULTS_DIR" <<'PY'
import json, sys
from pathlib import Path

results = Path(sys.argv[1])
preflight = {}
if (results / "preflight.json").is_file():
    try:
        preflight = json.loads((results / "preflight.json").read_text())
    except json.JSONDecodeError:
        preflight = {}
stages = []
if (results / "stages.jsonl").is_file():
    for line in (results / "stages.jsonl").read_text().splitlines():
        line = line.strip()
        if line:
            stages.append(json.loads(line))
harness = {}
if (results / "harness.json").is_file():
    try:
        raw = json.loads((results / "harness.json").read_text())
        harness = {"doctor_status": raw.get("status"), "checks": len(raw.get("checks", []))}
    except json.JSONDecodeError:
        harness = {}

try:
    from enzyme_x.kaggle import build_manifest

    manifest = build_manifest(preflight=preflight, stages=stages, artifacts_dir=results,
                              harness=harness)
except ImportError:  # REF without the kaggle module: still leave a checksummed bundle
    import hashlib
    manifest = {
        "schema": "enzyme-x.kaggle-t4x2/1",
        "package": {"commit": (results / "git_commit.txt").read_text().strip()
                    if (results / "git_commit.txt").is_file() else "unknown"},
        "preflight": preflight,
        "stages": stages,
        "harness": harness,
        "artifacts": [
            {"path": p.relative_to(results).as_posix(), "bytes": p.stat().st_size,
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(results.rglob("*")) if p.is_file() and p.name != "manifest.json"
        ],
    }
    manifest["gpu_verified"] = bool(preflight.get("gpu_verified"))
(results / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"  manifest: gpu_verified={manifest.get('gpu_verified')} "
      f"stages={len(manifest.get('stages', []))} artifacts={len(manifest.get('artifacts', []))}")
PY

cd "$WORK" || cd "$ENZYME_X_RESULTS_DIR"
BUNDLE=${BUNDLE:-$WORK/enzyme_x_kaggle_results.zip}
rm -f "$BUNDLE"
zip -qr "$BUNDLE" \
  "$(basename "$ENZYME_X_RESULTS_DIR")" \
  "$(realpath --relative-to="$WORK" "$ENZYME_X_DATA_DIR")/enzyme_x.db" 2>/dev/null \
  || zip -qr "$BUNDLE" "$ENZYME_X_RESULTS_DIR"
[ -f "$BUNDLE" ] && pass "bundle $BUNDLE ($(du -h "$BUNDLE" | cut -f1))" \
                 || fail "could not write the bundle"

# ---------------------------------------------------------------- 7. summary
log "7. summary"
printf '  passed %d | failed %d | skipped %d\n' "${#PASSED[@]}" "${#FAILED[@]}" "${#SKIPPED[@]}"
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '  failures:\n'
  for item in "${FAILED[@]}"; do printf '    - %s\n' "$item"; done
fi
if [ "${#SKIPPED[@]}" -gt 0 ]; then
  printf '  skipped:\n'
  for item in "${SKIPPED[@]}"; do printf '    - %s\n' "$item"; done
fi
printf '\n  bundle:  %s\n' "$BUNDLE"
printf '  verify (on your machine):  enzyme-x kaggle verify %s\n' "$(basename "$BUNDLE")"
printf '  download: right-hand panel → Output → %s\n' "$(basename "$BUNDLE")"
printf '\n  A FAIL here is a finding, not something to retry with looser settings.\n'
[ "${#FAILED[@]}" -eq 0 ] && exit 0 || exit 1
