"""Acceptance: the core package works with no ``mcp`` dependency.

Runs in a subprocess with a meta-path blocker so an earlier test importing the
SDK cannot mask a missing lazy-import boundary.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )


BLOCKER = """
import sys
from importlib.abc import MetaPathFinder

BLOCKED = ("mcp", "mcp_types", "httpx2")

class Blocker(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"blocked optional dependency: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())
"""


def test_mcp_layer_imports_and_builds_registry_without_the_sdk() -> None:
    code = BLOCKER + textwrap.dedent(
        """
        import enzyme_x
        import enzyme_x.mcp as mcp_layer
        from enzyme_x.mcp.native import build_native_toolset
        from enzyme_x.mcp.registry import build_registry
        from enzyme_x.mcp.discovery import doctor, list_servers

        registry = build_registry()
        assert registry.tools(), "no tools registered without the SDK"
        assert registry.verify_bindings() == []
        toolset = build_native_toolset()
        assert toolset.executor.registry is not None
        assert [server["name"] for server in list_servers()] == [
            "evidence",
            "hpc",
            "literature",
            "ml",
            "models",
            "protein",
            "protein_ops",
            "web",
            "workforce",
        ]
        report = doctor()
        assert any(check["name"] == "sdk" and check["status"] == "fail"
                   for check in report["checks"]), report
        leaked = [name for name in sys.modules if name.split(".")[0] in BLOCKED]
        assert not leaked, f"optional SDKs imported: {leaked}"
        print("core-safe")
        """
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "core-safe" in result.stdout


def test_cli_imports_without_the_sdk() -> None:
    code = BLOCKER + textwrap.dedent(
        """
        from typer.testing import CliRunner
        from enzyme_x.cli.main import app

        result = CliRunner().invoke(app, ["mcp", "list", "--json"])
        assert result.exit_code == 0, result.output
        assert "literature" in result.output
        assert "protein_ops" in result.output
        print("cli-safe")
        """
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "cli-safe" in result.stdout
