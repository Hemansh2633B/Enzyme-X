# Fedora / RHEL / Rocky / AlmaLinux package

The spec builds the **same payload** as the Debian package: one private interpreter under
`/opt/enzyme-x`, one launcher, one conffile, one systemd unit.

> **Status: the spec and script are written but have not been executed in this repository's
> environment** (`rpmbuild` is not installed there, and CI does not build native packages). The
> `.deb` build is exercised. Treat a first RPM as a draft until the checklist at the bottom has
> been run on a real host — do not publish an unverified package.

## Build

```bash
sudo dnf install -y rpm-build python3 python3-pip git
git clone https://github.com/Hemansh2633B/Enzyme-X
cd Enzyme-X

packaging/rpm/build-rpm.sh
# -> packaging/build/enzyme-x-1.0.0rc1-1.fc41.x86_64.rpm
```

Options mirror the Debian script: `--extras harness,mcp`, `--wheel PATH`, `--wheelhouse DIR`
(air-gapped), `--release N`.

`rpmbuild` keeps its tree in `packaging/build/rpmbuild/` (`SOURCES` holds the payload tarball,
`SPECS` the rendered spec), so a failed build can be inspected without guesswork.

## Install

```bash
sudo dnf install -y ./packaging/build/enzyme-x-*.rpm
```

The scriptlets:

- `%pre` creates the `enzyme-x` user/group and `/var/lib/enzyme-x` (mode `0750`, owned by the
  service user) — before any file is unpacked, so the unit can start immediately;
- `%post` runs `systemctl daemon-reload` through the standard `%systemd_post` macro and prints the
  next four commands;
- the service is **not** enabled: `sudo systemctl enable --now enzyme-x`.

`/etc/enzyme-x/enzyme-x.env` is `%config(noreplace)`: your edits survive an upgrade, and a changed
default appears as `.rpmnew` for you to merge.

```bash
sudoedit /etc/enzyme-x/enzyme-x.env
sudo systemctl enable --now enzyme-x
enzyme-x harness doctor
enzyme-x harness demo --no-report
```

## SELinux

On an enforcing host, the unit runs from `/opt/enzyme-x` and writes to `/var/lib/enzyme-x`.
That combination is normally fine because systemd's `StateDirectory=` labels `/var/lib/enzyme-x`
correctly at start. If the service is denied:

```bash
sudo ausearch -m avc -ts recent            # see what was denied
sudo semanage fcontext -a -t bin_t "/opt/enzyme-x/venv/bin(/.*)?"
sudo restorecon -Rv /opt/enzyme-x
```

There is **no** shipped SELinux policy module; a site that needs a confined domain must write one.
Say that plainly rather than claiming "SELinux ready".

## Firewall

The unit binds `127.0.0.1:8000`. If you expose it, open the port deliberately and put TLS in front:

```bash
sudo firewall-cmd --permanent --add-service=https   # your reverse proxy
sudo firewall-cmd --reload
```

Do not open 8000 itself to the network unless a proxy already terminates TLS.

## Verify before publishing (maintainer checklist)

On a clean Fedora VM (or a `podman run --rm -it fedora:41` with systemd):

```bash
sudo dnf install -y ./enzyme-x-*.rpm
rpm -q --scripts enzyme-x | head -30          # scriptlets are what you wrote
rpm -ql enzyme-x | head -20                   # layout is FHS: /opt, /etc, /usr, no /var/lib files
sudo systemctl enable --now enzyme-x
systemctl is-active enzyme-x
curl -fsS localhost:8000/health/ready | head -c 200
sudo -u enzyme-x enzyme-x harness demo --no-report
sudo -u enzyme-x enzyme-x harness tui --once   # the board renders from the packaged tree
sudo rpm -e enzyme-x && test -d /var/lib/enzyme-x   # data survives removal
rpm -q --last enzyme-x >/dev/null && sudo dnf install -y ./enzyme-x-*.rpm && sudo dnf remove enzyme-x
rpmlint enzyme-x-*.rpm                        # optional, if your archive enforces it
```

Record the result (host, distro version, date) in the pull request that adds a release; an
untested spec is a draft, not a package.

## Package-manager differences worth knowing

| | Debian | RPM |
|---|---|---|
| Config file | `conffile` — a changed default prompts | `%config(noreplace)` — a changed default appears as `.rpmnew` |
| Purge | `apt-get purge` runs `postrm` and deletes data | `dnf remove` never deletes `/var/lib/enzyme-x`; delete it yourself |
| Service macros | `systemctl daemon-reload` in `postinst` | `%systemd_post` / `%systemd_preun` / `%systemd_postun_with_restart` |
| Architecture | `amd64`, `arm64` from `dpkg --print-architecture` | `%{_arch}` from `rpm --eval '%{_arch}'` |

Both formats install a package whose size is dominated by `numpy`, `scipy`, `pandas` and
`biopython` wheels: the `.deb` is around 84 MB, compressed, on x86_64.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `%pre` fails: user exists with another UID | a previous manual install created `enzyme-x` | `userdel enzyme-x` or accept the existing account |
| service cannot write `/var/lib/enzyme-x` | SELinux label or ownership | `ls -Zd /var/lib/enzyme-x`, `restorecon -Rv`, `chown enzyme-x:` |
| `rpmlint` complains about `/opt` | some policies forbid `/opt` for interpreted apps | that is a policy choice for your archive; the venv needs a stable path |
| `enzyme-x init` fails at start | database URL points somewhere unwritable | check `ENZYME_X_DATA_DIR` in the conffile |
