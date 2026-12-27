"""Acceptance: the core install works with no optional agent dependencies.

Runs in a subprocess with a meta-path blocker so the assertion cannot be
influenced by SDKs another test already imported.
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

BLOCKED = ("deepagents", "langgraph", "langchain", "langchain_core", "openai", "anthropic")

class Blocker(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ModuleNotFoundError(f"blocked optional dependency: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())
"""


def test_agent_harness_imports_without_optional_sdks() -> None:
    code = BLOCKER + textwrap.dedent(
        """
            import enzyme_x
            import enzyme_x.agent_harness as ah
            from enzyme_x.agent_harness.config import HarnessConfig
            from enzyme_x.agent_harness.factory import create_harness
            from enzyme_x.agent_harness.routing import ModelRouter
            from enzyme_x.agent_harness.schemas import AgentRole

            config = HarnessConfig.fake()
            decision = ModelRouter(config).route(AgentRole.SUPERVISOR)
            assert decision.selected is not None, decision.rationale
            leaked = [
                name
                for name in sys.modules
                if name.split(".")[0] in BLOCKED
            ]
            assert not leaked, f"optional SDKs imported: {leaked}"
            print("core-safe")
            """
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "core-safe" in result.stdout


def test_missing_optional_extras_are_reported_not_raised_at_import() -> None:
    code = BLOCKER + textwrap.dedent(
        """
            from enzyme_x.agent_harness.config import HarnessConfig
            from enzyme_x.agent_harness.factory import UnavailableAdapter, create_harness

            config = HarnessConfig.fake(engine="deep_agents")
            adapter = UnavailableAdapter("deep_agents", "missing optional packages")
            assert adapter.available() == (False, "missing optional packages")
            print("adapter-unavailable-ok")
            """
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "adapter-unavailable-ok" in result.stdout


def test_deep_agents_adapter_reports_missing_extras_without_import_error() -> None:
    code = BLOCKER + textwrap.dedent(
        """
            from enzyme_x.agent_harness.config import HarnessConfig
            from enzyme_x.agent_harness.runtime import DeepAgentsAdapter

            adapter = DeepAgentsAdapter(config=HarnessConfig.fake(), checkpointer=None)
            available, reason = adapter.available()
            assert available is False
            assert "deepagents" in reason
            print("reported")
            """
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "reported" in result.stdout


def test_core_database_import_does_not_pull_agent_sdks() -> None:
    code = BLOCKER + textwrap.dedent(
        """
            import enzyme_x.database.session  # noqa: F401
            import enzyme_x.database.agent_harness_models  # noqa: F401
            import enzyme_x.research.orchestrator  # noqa: F401

            leaked = [n for n in sys.modules if n.split(".")[0] in BLOCKED]
            assert not leaked, leaked
            print("core-ok")
            """
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "core-ok" in result.stdout
