#!/usr/bin/env bash
#
# Build the install tree that both the .deb and the .rpm package from.
#
# The tree is the same in both formats, which is the point: one payload, two
# wrappers, so a Debian operator and a RHEL operator get the same bits.
#
#   packaging/build/payload/
#     opt/enzyme-x/venv/            isolated interpreter + dependencies + enzyme_x
#     opt/enzyme-x/VERSION          which wheel this tree contains
#     usr/bin/enzyme-x              launcher (sources /etc/enzyme-x/enzyme-x.env)
#     usr/lib/systemd/system/enzyme-x.service
#     usr/share/bash-completion/completions/enzyme-x
#     etc/enzyme-x/enzyme-x.env     conffile: paths and bind address, no secrets
#     usr/share/doc/enzyme-x/       README, CHANGELOG, LICENSE, docs subset
#
# Usage:
#   packaging/build-payload.sh [--wheel PATH] [--wheelhouse DIR] [--extras harness,mcp]
#                              [--out DIR] [--skip-docs]
#
# --wheelhouse is for air-gapped builds: it installs dependencies only from that
# directory, so the build never reaches the network.
#
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PREFIX=/opt/enzyme-x
BUILD_DIR=$REPO_ROOT/packaging/build
OUT_DIR=$BUILD_DIR/payload
WHEEL=""
WHEELHOUSE=""
EXTRAS=""
COPY_DOCS=1

note() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) WHEEL=${2:?--wheel needs a path}; shift 2 ;;
    --wheelhouse) WHEELHOUSE=${2:?--wheelhouse needs a path}; shift 2 ;;
    --extras) EXTRAS=${2:?--extras needs a value}; shift 2 ;;
    --out) OUT_DIR=${2:?--out needs a path}; shift 2 ;;
    --skip-docs) COPY_DOCS=0; shift ;;
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

command -v python3 >/dev/null || die "python3 is required to build the payload"
PYTHON_VERSION=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
[[ ${PYTHON_VERSION} == 3.1[1-9] ]] || die "Enzyme-X needs Python >= 3.11 (found ${PYTHON_VERSION})"

VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$REPO_ROOT/pyproject.toml" | head -1)
[[ -n $VERSION ]] || die "could not read the version from pyproject.toml"

note "payload for enzyme-x ${VERSION} (Python ${PYTHON_VERSION})"

# --------------------------------------------------------------------------- wheel
if [[ -z $WHEEL ]]; then
  mkdir -p "$BUILD_DIR/dist"
  if python3 -c 'import build' >/dev/null 2>&1; then
    note "building the wheel with python -m build"
    (cd "$REPO_ROOT" && python3 -m build --wheel --outdir "$BUILD_DIR/dist" >/dev/null)
  elif command -v uv >/dev/null 2>&1; then
    note "building the wheel with uv"
    (cd "$REPO_ROOT" && uv build --wheel --out-dir "$BUILD_DIR/dist" >/dev/null)
  else
    note "building the wheel with pip wheel"
    (cd "$REPO_ROOT" && python3 -m pip wheel . --no-deps -w "$BUILD_DIR/dist" >/dev/null)
  fi
  WHEEL=$(ls -t "$BUILD_DIR/dist"/enzyme_x-*.whl 2>/dev/null | head -1 || true)
fi
[[ -n $WHEEL && -f $WHEEL ]] || die "no wheel found; install 'build' (pip install build) or pass --wheel"
note "wheel: $(basename "$WHEEL")"

# ---------------------------------------------------------------------------- tree
rm -rf "$OUT_DIR"
VENV=$OUT_DIR$PREFIX/venv
mkdir -p "$VENV" "$OUT_DIR/usr/bin" "$OUT_DIR/usr/lib/systemd/system" \
  "$OUT_DIR/etc/enzyme-x" "$OUT_DIR/usr/share/doc/enzyme-x" \
  "$OUT_DIR/usr/share/bash-completion/completions"

note "creating the isolated interpreter at ${PREFIX}/venv"
python3 -m venv --clear "$VENV"

note "installing enzyme-x and its runtime dependencies"
PIP_ARGS=(install --disable-pip-version-check --no-cache-dir)
if [[ -n $WHEELHOUSE ]]; then
  note "offline install from wheelhouse ${WHEELHOUSE}"
  PIP_ARGS+=(--no-index --find-links "$WHEELHOUSE")
fi
"$VENV/bin/python" -m pip "${PIP_ARGS[@]}" "$WHEEL" >/dev/null
if [[ -n $EXTRAS ]]; then
  # Extras are metadata on the distribution, so they are installed by name, not by wheel.
  note "installing optional extras: ${EXTRAS}"
  "$VENV/bin/python" -m pip "${PIP_ARGS[@]}" "enzyme-x[${EXTRAS}]==${VERSION}" >/dev/null \
    || die "could not install the extras '${EXTRAS}' (an offline build needs them in --wheelhouse)"
fi

note "generating bash completion from the installed command tree"
COMPLETION=$OUT_DIR/usr/share/bash-completion/completions/enzyme-x
if python3 "$REPO_ROOT/packaging/completions.py" "$VENV/bin/python" > "$COMPLETION" 2>/dev/null; then
  bash -n "$COMPLETION" 2>/dev/null || printf '# completion failed its syntax check\n' > "$COMPLETION"
else
  printf '# completion could not be generated; see packaging/completions.py\n' > "$COMPLETION"
fi

# The venv was created at the staging path; rewrite the console-script shebangs to the
# installed path so the tree works after dpkg/rpm copies it into place.
note "rewriting venv shebangs for ${PREFIX}/venv"
find "$VENV/bin" -maxdepth 1 -type f -exec sed -i "1s|#!${OUT_DIR}|#!|" {} +
"$VENV/bin/python" -c "import enzyme_x; print('  installed enzyme_x', enzyme_x.__version__)"

# Byte-code and vendored test suites are build noise in a package; drop them so the payload is
# roughly half the size. The first run recompiles what it needs.
note "trimming byte-code and vendored tests"
find "$VENV" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
find "$VENV" -type d -name tests -prune -exec rm -rf {} + 2>/dev/null || true
find "$VENV" -type d -name test -prune -exec rm -rf {} + 2>/dev/null || true
find "$VENV" -name '*.pyc' -delete 2>/dev/null || true

printf '%s\n' "$VERSION" > "$OUT_DIR$PREFIX/VERSION"

# ------------------------------------------------------------------------ launcher
cat > "$OUT_DIR/usr/bin/enzyme-x" <<'LAUNCHER'
#!/bin/sh
# Enzyme-X launcher for packaged installs.
#
# The interpreter lives in /opt/enzyme-x/venv so the system Python is never modified.
# /etc/enzyme-x/enzyme-x.env is shared with systemd (plain KEY=value lines), which is why it
# is sourced rather than parsed: an operator sets a path once and both the CLI and the
# service see it.
set -e
PREFIX=/opt/enzyme-x
if [ -r /etc/enzyme-x/enzyme-x.env ]; then
  # shellcheck disable=SC1091
  . /etc/enzyme-x/enzyme-x.env
fi
exec "$PREFIX/venv/bin/python" -m enzyme_x "$@"
LAUNCHER
chmod 0755 "$OUT_DIR/usr/bin/enzyme-x"

# --------------------------------------------------------------------------- systemd
cp "$REPO_ROOT/packaging/systemd/enzyme-x.service" "$OUT_DIR/usr/lib/systemd/system/enzyme-x.service"
cp "$REPO_ROOT/packaging/systemd/enzyme-x.env" "$OUT_DIR/etc/enzyme-x/enzyme-x.env"
chmod 0640 "$OUT_DIR/etc/enzyme-x/enzyme-x.env"

# ------------------------------------------------------------------------------ docs
if [[ $COPY_DOCS -eq 1 ]]; then
  install -m 0644 "$REPO_ROOT/README.md" "$OUT_DIR/usr/share/doc/enzyme-x/README.md"
  install -m 0644 "$REPO_ROOT/CHANGELOG.md" "$OUT_DIR/usr/share/doc/enzyme-x/CHANGELOG.md"
  install -m 0644 "$REPO_ROOT/LICENSE" "$OUT_DIR/usr/share/doc/enzyme-x/copyright"
  mkdir -p "$OUT_DIR/usr/share/doc/enzyme-x/docs"
  for sub in install harness examples; do
    if [[ -d $REPO_ROOT/docs/$sub ]]; then
      cp -r "$REPO_ROOT/docs/$sub" "$OUT_DIR/usr/share/doc/enzyme-x/docs/"
    fi
  done
fi

note "payload ready: $(du -sh "$OUT_DIR" | cut -f1) at $OUT_DIR"
printf '%s\n' "$OUT_DIR"
