#!/usr/bin/env bash
#
# Build an RPM from the same payload the .deb uses.
#
#   packaging/rpm/build-rpm.sh [--extras harness,mcp] [--wheel PATH] [--wheelhouse DIR]
#                              [--release N]
#
# Result: packaging/build/enzyme-x-<version>-<release>.<dist>.<arch>.rpm
# (or packaging/build/RPMS/<arch>/… under rpmbuild's own tree)
#
# Needs rpm-build and a C toolchain-free environment: there is nothing to compile, the payload
# already contains the interpreter and the wheels.
#
# NOTE ON VERIFICATION: this script has not been executed in the Enzyme-X CI environment (no
# rpmbuild available there). The Debian build is exercised; see docs/install/rpm.md for the
# manual verification steps a maintainer runs on Fedora/RHEL before publishing.
#
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BUILD_DIR=$REPO_ROOT/packaging/build
RPM_TOPDIR=$BUILD_DIR/rpmbuild
PAYLOAD=$BUILD_DIR/payload
RELEASE=1
EXTRAS=""
WHEEL=""
WHEELHOUSE=""

note() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --extras) EXTRAS=${2:?--extras needs a value}; shift 2 ;;
    --wheel) WHEEL=${2:?--wheel needs a path}; shift 2 ;;
    --wheelhouse) WHEELHOUSE=${2:?--wheelhouse needs a path}; shift 2 ;;
    --release) RELEASE=${2:?--release needs a value}; shift 2 ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

command -v rpmbuild >/dev/null || die "rpmbuild is required: dnf install rpm-build (or yum)"

PAYLOAD_ARGS=()
[[ -n $EXTRAS ]] && PAYLOAD_ARGS+=(--extras "$EXTRAS")
[[ -n $WHEEL ]] && PAYLOAD_ARGS+=(--wheel "$WHEEL")
[[ -n $WHEELHOUSE ]] && PAYLOAD_ARGS+=(--wheelhouse "$WHEELHOUSE")

note "building the payload"
"$REPO_ROOT/packaging/build-payload.sh" "${PAYLOAD_ARGS[@]}" >/dev/null
VERSION=$(cat "$PAYLOAD/opt/enzyme-x/VERSION")

note "preparing rpmbuild's tree"
rm -rf "$RPM_TOPDIR"
mkdir -p "$RPM_TOPDIR"/{BUILD,BUILDROOT,RPMS,SOURCES,SPECS,SRPMS}
tar -czf "$RPM_TOPDIR/SOURCES/enzyme-x-payload-${VERSION}.tar.gz" -C "$PAYLOAD" .

# A short changelog entry keeps rpmlint quiet and gives an operator the release date.
CHANGELOG=$(printf '* %s Enzyme-X maintainers <maintainers@enzyme-x.invalid> - %s-%s\n- Packaged build of Enzyme-X %s\n' \
  "$(LC_ALL=C date '+%a %b %d %Y')" "$VERSION" "$RELEASE" "$VERSION")

sed -e "s/@VERSION@/${VERSION}/g" -e "s/@RELEASE@/${RELEASE}/g" \
  "$REPO_ROOT/packaging/rpm/enzyme-x.spec.in" > "$RPM_TOPDIR/SPECS/enzyme-x.spec"
python3 - "$RPM_TOPDIR/SPECS/enzyme-x.spec" "$CHANGELOG" <<'PY'
import sys
from pathlib import Path

spec = Path(sys.argv[1])
spec.write_text(spec.read_text().replace("@CHANGELOG@", sys.argv[2]))
PY

note "building the RPM"
rpmbuild --define "_topdir $RPM_TOPDIR" --define "_release ${RELEASE}" \
  -bb "$RPM_TOPDIR/SPECS/enzyme-x.spec" 2>&1 | tail -15

RPM_FILE=$(find "$RPM_TOPDIR/RPMS" -name '*.rpm' -print -quit)
[[ -n $RPM_FILE ]] || die "rpmbuild produced no package"
cp "$RPM_FILE" "$BUILD_DIR/"

note "done: $BUILD_DIR/$(basename "$RPM_FILE")"
printf '%s\n' "$BUILD_DIR/$(basename "$RPM_FILE")"
