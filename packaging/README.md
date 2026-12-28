# Packaging

Native packages for Debian-family and RPM-family hosts, built from **one payload** so the two
formats cannot drift.

```
packaging/
├── build-payload.sh          # wheel -> private venv -> FHS tree (shared by both formats)
├── completions.py            # emits bash completion from the installed command tree
├── deb/build-deb.sh          # payload -> .deb (dpkg-deb, tested on Debian 12)
├── rpm/build-rpm.sh          # payload -> .rpm (rpmbuild)
├── rpm/enzyme-x.spec.in      # spec template (version/release/changelog substituted)
├── systemd/enzyme-x.service  # unit: loopback bind, hardening, ExecStartPre=enzyme-x init
└── systemd/enzyme-x.env      # conffile shipped to /etc/enzyme-x/enzyme-x.env
```

## What the package installs

| Path | Contents |
|---|---|
| `/opt/enzyme-x/venv` | private interpreter + dependencies + `enzyme_x` (the system Python is untouched) |
| `/opt/enzyme-x/VERSION` | which wheel the tree contains — the only place to ask "what is installed?" |
| `/usr/bin/enzyme-x` | launcher; sources `/etc/enzyme-x/enzyme-x.env` |
| `/etc/enzyme-x/enzyme-x.env` | conffile: data dir, bind address, harness switches, MCP posture. **No secrets.** |
| `/usr/lib/systemd/system/enzyme-x.service` | unit, `ExecStartPre` runs the idempotent `enzyme-x init` |
| `/usr/share/bash-completion/completions/enzyme-x` | completion for top-level and `harness` commands |
| `/usr/share/doc/enzyme-x/` | README, CHANGELOG, `copyright`, and the install/harness/example docs |
| `/var/lib/enzyme-x` | data, checkpoints, artefacts, policy log (created in the scriptlet, `enzyme-x`-owned) |

The service is installed but **not enabled**: binding a port is an operator decision, and the
scriptlet says so with the exact next commands.

## Build

```bash
# Debian / Ubuntu (needs dpkg-deb; `apt-get install dpkg-dev` if missing)
packaging/deb/build-deb.sh                       # -> packaging/build/enzyme-x_<ver>-1_<arch>.deb
packaging/deb/build-deb.sh --extras harness,mcp  # with the optional agent engines and MCP

# Fedora / RHEL / Rocky / AlmaLinux (needs rpm-build)
packaging/rpm/build-rpm.sh                       # -> packaging/build/enzyme-x-<ver>-1.<arch>.rpm

# air-gapped: pre-download the wheels once, then build with no index access
packaging/deb/build-deb.sh --wheelhouse /srv/wheels --wheel /srv/wheels/enzyme_x-*.whl
```

Outputs land in `packaging/build/` (git-ignored). Nothing in this directory is imported at
runtime: a bug here cannot break an installed deployment, only the build.

## Verification status

| Format | Built here | Details |
|---|---|---|
| `.deb` | **yes**, on Debian 12 (bookworm), dpkg-deb 1.21 | archive inspected, payload extracted, interpreter + `enzyme_x` + TUI exercised from the extracted copy; see `docs/install/debian.md` |
| `.rpm` | **no** — `rpmbuild` is not available in the development environment | the spec and script are written but not executed; `docs/install/rpm.md` lists the checks a maintainer runs on a Fedora/RHEL host before publishing |

Say so when asked: an untested spec is a draft, not a package. CI builds the wheel and checks it
with `twine`; it does not build native packages (no rpmbuild in the runner image either).

## Signing and repositories

Nothing here signs anything. A release is expected to be signed *outside* this repository
(`dpkg-sig`/`reprepro` or `rpm --addsign` with your key), and the `.deb`/`.rpm` are published to
your own archive. The packages contain no telemetry and make no outbound call on install.
