#!/usr/bin/env bash
#
# Build a Debian package (.deb) from the shared payload.
#
#   packaging/deb/build-deb.sh [--extras harness,mcp] [--wheel PATH] [--wheelhouse DIR]
#                              [--revision 1] [--no-install-check]
#
# Result: packaging/build/enzyme-x_<version>-<revision>_<arch>.deb
#
# The package layout follows FHS and Debian policy closely enough for a clean `lintian` run:
#   /opt/enzyme-x/venv            private interpreter (the system Python is never touched)
#   /usr/bin/enzyme-x             launcher
#   /etc/enzyme-x/enzyme-x.env    conffile
#   /usr/lib/systemd/system/…     unit (not enabled automatically)
#   /var/lib/enzyme-x             created in postinst, owned by the service user
#
# Tested on Debian 12 (bookworm) with dpkg-deb 1.21; see docs/install/debian.md.
#
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BUILD_DIR=$REPO_ROOT/packaging/build
PAYLOAD=$BUILD_DIR/payload
PKGROOT=$BUILD_DIR/deb-root
REVISION=1
EXTRAS=""
WHEEL=""
WHEELHOUSE=""
INSTALL_CHECK=1

note() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --extras) EXTRAS=${2:?--extras needs a value}; shift 2 ;;
    --wheel) WHEEL=${2:?--wheel needs a path}; shift 2 ;;
    --wheelhouse) WHEELHOUSE=${2:?--wheelhouse needs a path}; shift 2 ;;
    --revision) REVISION=${2:?--revision needs a value}; shift 2 ;;
    --no-install-check) INSTALL_CHECK=0; shift ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

command -v dpkg-deb >/dev/null || die "dpkg-deb is required (apt-get install dpkg)"

PAYLOAD_ARGS=()
[[ -n $EXTRAS ]] && PAYLOAD_ARGS+=(--extras "$EXTRAS")
[[ -n $WHEEL ]] && PAYLOAD_ARGS+=(--wheel "$WHEEL")
[[ -n $WHEELHOUSE ]] && PAYLOAD_ARGS+=(--wheelhouse "$WHEELHOUSE")

note "building the payload"
"$REPO_ROOT/packaging/build-payload.sh" "${PAYLOAD_ARGS[@]}" >/dev/null
VERSION=$(cat "$PAYLOAD/opt/enzyme-x/VERSION")
ARCH=$(dpkg --print-architecture)

# PEP 440 -> Debian: a pre-release sorts *before* the release it precedes, which '~' expresses.
deb_version() {
  local v=$1
  v=${v//rc/~rc}
  v=${v//a/~a}
  v=${v//b/~b}
  v=${v//.dev/~dev}
  printf '%s' "$v"
}
FULL_VERSION="$(deb_version "$VERSION")-$REVISION"

note "assembling the Debian root for enzyme-x ${FULL_VERSION} (${ARCH})"
rm -rf "$PKGROOT"
mkdir -p "$PKGROOT"
cp -a "$PAYLOAD/." "$PKGROOT/"
mkdir -p "$PKGROOT/DEBIAN"

INSTALLED_SIZE=$(du -sk "$PKGROOT" | cut -f1)
DEPENDS="python3 (>= 3.11), adduser, ca-certificates"
if [[ $EXTRAS == *mcp* ]]; then
  DEPENDS="$DEPENDS, libstdc++6"
fi

cat > "$PKGROOT/DEBIAN/control" <<CONTROL
Package: enzyme-x
Version: ${FULL_VERSION}
Section: science
Priority: optional
Architecture: ${ARCH}
Maintainer: Enzyme-X maintainers <maintainers@enzyme-x.invalid>
Installed-Size: ${INSTALLED_SIZE}
Depends: ${DEPENDS}
Recommends: nginx | apache2
Suggests: postgresql
Homepage: https://github.com/Hemansh2633B/Enzyme-X
Description: evidence-guided research platform for plastic-degrading enzymes
 Enzyme-X discovers and audits evidence about plastic-degrading enzymes: literature
 ingestion with cited claims, protein intelligence, leakage-safe prediction, a
 knowledge graph, an evaluation programme, and a governed agent harness whose
 every write goes through an approval that names a human.
 .
 This package installs a private interpreter under /opt/enzyme-x (the system Python
 is untouched), the enzyme-x CLI, a systemd unit bound to loopback by default, and
 a configuration file at /etc/enzyme-x/enzyme-x.env. Model providers, MCP servers
 and GPUs are optional: the deterministic engine runs fully offline.
 .
 After installing: review /etc/enzyme-x/enzyme-x.env, then
   systemctl enable --now enzyme-x
 and open http://127.0.0.1:8000/docs. Data lives in /var/lib/enzyme-x.
CONTROL

cat > "$PKGROOT/DEBIAN/conffiles" <<'CONFFILES'
/etc/enzyme-x/enzyme-x.env
CONFFILES

cat > "$PKGROOT/DEBIAN/postinst" <<'POSTINST'
#!/bin/sh
set -e

if ! getent group enzyme-x >/dev/null 2>&1; then
  addgroup --system enzyme-x >/dev/null
fi
if ! getent passwd enzyme-x >/dev/null 2>&1; then
  adduser --system --ingroup enzyme-x --home /var/lib/enzyme-x --no-create-home \
    --gecos "Enzyme-X service account" --shell /usr/sbin/nologin enzyme-x >/dev/null
fi
mkdir -p /var/lib/enzyme-x
chown enzyme-x:enzyme-x /var/lib/enzyme-x
chmod 0750 /var/lib/enzyme-x

if [ -d /run/systemd/system ]; then
  systemctl daemon-reload >/dev/null 2>&1 || true
fi

cat <<'MESSAGE'

Enzyme-X is installed but not started.

  1. review /etc/enzyme-x/enzyme-x.env   (bind address, data dir, API keys by name)
  2. systemctl enable --now enzyme-x     (runs `enzyme-x init` first, then uvicorn)
  3. enzyme-x harness doctor             (readiness, with a remediation per check)
  4. enzyme-x harness demo               (offline; proves the install end to end)

Data, checkpoints and the policy log live in /var/lib/enzyme-x.
MESSAGE
exit 0
POSTINST

cat > "$PKGROOT/DEBIAN/prerm" <<'PRERM'
#!/bin/sh
set -e
if [ -d /run/systemd/system ] && [ -x /bin/systemctl ]; then
  systemctl stop enzyme-x.service >/dev/null 2>&1 || true
fi
exit 0
PRERM

cat > "$PKGROOT/DEBIAN/postrm" <<'POSTRM'
#!/bin/sh
set -e
if [ -d /run/systemd/system ]; then
  systemctl daemon-reload >/dev/null 2>&1 || true
fi
if [ "$1" = "purge" ]; then
  # Data is only removed on an explicit purge; a plain remove keeps /var/lib/enzyme-x.
  rm -rf /var/lib/enzyme-x
  if getent passwd enzyme-x >/dev/null 2>&1; then
    deluser --system enzyme-x >/dev/null 2>&1 || true
  fi
  if getent group enzyme-x >/dev/null 2>&1; then
    delgroup --system enzyme-x >/dev/null 2>&1 || true
  fi
fi
exit 0
POSTRM

chmod 0755 "$PKGROOT/DEBIAN/postinst" "$PKGROOT/DEBIAN/prerm" "$PKGROOT/DEBIAN/postrm"
find "$PKGROOT" -type d -exec chmod 0755 {} +

OUT="$BUILD_DIR/enzyme-x_${FULL_VERSION}_${ARCH}.deb"
note "building ${OUT##*/}"
dpkg-deb --root-owner-group --build "$PKGROOT" "$OUT" >/dev/null

if [[ $INSTALL_CHECK -eq 1 ]]; then
  note "checking the archive"
  dpkg-deb --info "$OUT" | sed -n '1,12p'
  # The payload must be extractable and the interpreter must answer from the extracted copy.
  CHECK_DIR=$(mktemp -d)
  dpkg-deb --extract "$OUT" "$CHECK_DIR"
  sed -i "1s|^#!.*/python3$|#!$(command -v python3)|" \
    "$CHECK_DIR/opt/enzyme-x/venv/bin/enzyme-x" 2>/dev/null || true
  ( cd "$CHECK_DIR" && ./opt/enzyme-x/venv/bin/python -c \
      "import enzyme_x, enzyme_x.harness.tui; print('extracted payload ok:', enzyme_x.__version__)" )
  # The packaged tree must do real work, not merely import: migrate and render a frame offline.
  ENZYME_X_DATA_DIR="$CHECK_DIR/check-data" "$CHECK_DIR/opt/enzyme-x/venv/bin/python" \
      -m enzyme_x init >/dev/null
  ENZYME_X_DATA_DIR="$CHECK_DIR/check-data" "$CHECK_DIR/opt/enzyme-x/venv/bin/python" \
      -m enzyme_x harness demo --no-report >/dev/null
  ENZYME_X_DATA_DIR="$CHECK_DIR/check-data" "$CHECK_DIR/opt/enzyme-x/venv/bin/python" \
      -m enzyme_x harness tui --once >/dev/null
  note "packaged tree migrated, ran the offline demo and rendered the board"
  rm -rf "$CHECK_DIR"
fi

note "done: $OUT ($(du -h "$OUT" | cut -f1))"
printf '%s\n' "$OUT"
