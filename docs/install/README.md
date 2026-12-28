# Install Enzyme-X

Four ways in, in increasing order of "someone else runs the machine". Pick one; you do not need
the others.

| Path | Use it when | Guide |
|---|---|---|
| **Debian / Ubuntu `.deb`** | a Debian-family host, systemd, you want `apt`-style install and a service | [debian.md](debian.md) |
| **Fedora / RHEL / Rocky `.rpm`** | an RPM-family host, systemd | [rpm.md](rpm.md) |
| **Docker Compose** | you want the API and dashboard without touching the host Python | [../production/docker.md](../production/docker.md) |
| **From a checkout** (`uv`/`pip`) | you are developing or evaluating | [python.md](python.md) |

Every path installs the same program. The only difference is where the interpreter lives and who
supervises the process.

## What "installed" should look like

Whatever path you took, these four commands are the acceptance test:

```bash
enzyme-x version                      # prints the version
enzyme-x init                         # creates data dirs, applies migrations (idempotent)
enzyme-x harness doctor               # readiness, each failing check names a fix
enzyme-x harness demo --no-report     # offline: EGIR session -> 3 read-only tools
```

`doctor` reporting **degraded** on a fresh machine is correct: no model provider is configured and
the optional `mcp` extra is not installed. `unavailable` is not correct and its check tells you
what to fix.

Then the board:

```bash
enzyme-x harness tui                  # live terminal board; --once for a single frame
```

## Files a packaged install owns

| Path | Purpose | Back it up? |
|---|---|---|
| `/opt/enzyme-x/venv` | private interpreter and dependencies | no: reinstall |
| `/etc/enzyme-x/enzyme-x.env` | data dir, bind address, harness/MCP posture | yes (it is small and it is config) |
| `/var/lib/enzyme-x` | database, checkpoints, artefacts, policy log | **yes** |
| `/usr/lib/systemd/system/enzyme-x.service` | unit | no |

Credentials never live in `/etc/enzyme-x/enzyme-x.env` or in any file the package writes: a model
provider is declared by *variable name*, and the value comes from the process environment (a
systemd drop-in, a secrets manager, or your shell). See
[../harness/08-deployment-profiles.md](../harness/08-deployment-profiles.md).

## Upgrading

The database schema is unchanged between 1.0.0 pre-releases, so an upgrade is:

```bash
sudo dpkg -i enzyme-x_<new>.deb       # or: sudo rpm -U enzyme-x-<new>.rpm
sudo systemctl restart enzyme-x       # ExecStartPre applies any migration
enzyme-x harness doctor
```

`enzyme-x init` is idempotent and runs at every service start, which is why the unit does not
depend on the operator remembering it.

## Removing

```bash
sudo apt-get remove enzyme-x           # keeps /var/lib/enzyme-x
sudo apt-get purge enzyme-x            # deletes data, the user and the group
sudo dnf remove enzyme-x               # RPM: data is kept
```

Data is only destroyed on an explicit purge. If you are unsure, copy `/var/lib/enzyme-x` first.
