# Debian / Ubuntu package

Target: Debian 12 (bookworm) or Ubuntu 24.04, systemd, Python ≥ 3.11 on the host (used only to
run the bundled interpreter).

## Build

```bash
git clone https://github.com/Hemansh2633B/Enzyme-X
cd Enzyme-X

# needs: python3, python3-venv, dpkg-dev (for dpkg-deb), and network for the wheel + dependencies
packaging/deb/build-deb.sh
# -> packaging/build/enzyme-x_1.0.0~rc1-1_amd64.deb
```

Options:

| Flag | Effect |
|---|---|
| `--extras harness,mcp` | installs the optional LangGraph engine and the MCP server surface |
| `--wheel PATH` | use a prebuilt wheel instead of building one |
| `--wheelhouse DIR` | install dependencies **only** from that directory (air-gapped) |
| `--revision N` | Debian revision, appended as `-N` |
| `--no-install-check` | skip the extract-and-import check the script runs on its own output |

`packaging/build-payload.sh` is what actually assembles the tree; the `.deb` script only adds
`DEBIAN/`. Read it once — it is short, and it is the honest description of what goes on the disk.

## Install

```bash
sudo apt-get install -y ./packaging/build/enzyme-x_1.0.0~rc1-1_amd64.deb
```

The package:

- creates the system user and group `enzyme-x` (no shell, home `/var/lib/enzyme-x`);
- installs a private interpreter at `/opt/enzyme-x/venv` — **your system Python is not modified**
  and no dependency is visible to other applications;
- installs `/usr/bin/enzyme-x`, the systemd unit and the bash completion;
- writes `/etc/enzyme-x/enzyme-x.env` as a **conffile** (an upgrade will not silently overwrite
  your edits; a changed default is reported as a prompt);
- does **not** enable or start the service. Binding a port is your decision.

The post-install message repeats the next four steps:

```bash
sudoedit /etc/enzyme-x/enzyme-x.env     # data dir, bind address, harness/MCP posture
sudo systemctl enable --now enzyme-x    # ExecStartPre runs `enzyme-x init`, then uvicorn
enzyme-x harness doctor
enzyme-x harness demo --no-report
```

Dashboard/API: `http://127.0.0.1:8000/docs`. The unit binds to loopback by default; put nginx,
Caddy or your ingress in front of it for anything else. The React dashboard is not shipped in the
`.deb` (it needs a separate static build); use it from the Docker image or serve
`frontend/dist` yourself behind the same proxy.

## Configure

`/etc/enzyme-x/enzyme-x.env` is read by systemd **and** sourced by `/usr/bin/enzyme-x`, so keep it
to plain `KEY=value` lines:

```ini
ENZYME_X_DATA_DIR=/var/lib/enzyme-x
ENZYME_X_ENVIRONMENT=production
ENZYME_X_BIND_HOST=127.0.0.1
ENZYME_X_BIND_PORT=8000
ENZYME_X_HARNESS_ENABLED=true
ENZYME_X_HARNESS_DEFAULT_ENGINE=deterministic
ENZYME_X_MCP_NETWORK_ENABLED=false
ENZYME_X_MCP_ENABLE_WRITE_TOOLS=false
```

Secrets are **never** written there. For a model provider, use a drop-in so the value stays out of
the packaged conffile:

```bash
sudo systemctl edit enzyme-x      # writes /etc/systemd/system/enzyme-x.service.d/override.conf
# [Service]
# Environment="OPENAI_API_KEY=..."   # or EnvironmentFile=/etc/enzyme-x/secrets.env (0600 root)
sudo chmod 600 /etc/enzyme-x/secrets.env
```

`enzyme-x harness models` then reports the provider as configured — and prints only the variable
name, never the value.

## Operate

```bash
systemctl status enzyme-x
journalctl -u enzyme-x -f                    # structured logs, request ids, no request bodies
curl -fsS localhost:8000/health/ready
curl -fsS localhost:8000/metrics | grep enzyme_x_harness_
enzyme-x harness tui                         # terminal board (readiness, runs, approvals)
```

Day-two procedures — approvals, pause/resume, failure modes, backup and restore — are in
[../harness/09-operations-runbook.md](../harness/09-operations-runbook.md).

## Verify a build before shipping it

The build script already does the mechanical part (`dpkg-deb --info`, extract, import `enzyme_x`
from the extracted copy). For a release, also run on a clean VM:

```bash
sudo apt-get install -y ./enzyme-x_*.deb
sudo systemctl start enzyme-x && sleep 3
systemctl is-active enzyme-x
curl -fsS localhost:8000/health/ready | head -c 200
sudo -u enzyme-x enzyme-x harness demo --no-report
sudo apt-get purge -y enzyme-x && test ! -e /var/lib/enzyme-x   # purge removes data
```

`lintian` on the `.deb` is worth running if your archive enforces it; the package keeps to FHS
(`/opt` for the private tree, `/etc` for config, `/var/lib` for state, `/usr/bin` for the
launcher).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `enzyme-x: not found` after install | `/usr/bin` not on `PATH` for this shell | `hash -r`, or run `/usr/bin/enzyme-x` |
| service exits immediately | data dir not writable, or `enzyme-x init` failed | `journalctl -u enzyme-x -n 50`; `sudo -u enzyme-x enzyme-x init` |
| `harness doctor` says `unavailable` | harness disabled in the env file, or DB unreachable | read the failing check's remediation |
| `ModuleNotFoundError` on start | an extra was expected but not installed | rebuild with `--extras harness,mcp` |
| `dpkg` complains about dependencies | host Python < 3.11 | upgrade the host, or use the Docker image |
