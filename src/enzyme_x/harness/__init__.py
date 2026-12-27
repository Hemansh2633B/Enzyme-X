"""Execution harness for Enzyme-X (Milestone H1).

A bounded, checkpointed tool-execution layer that sits *under* EGIR:

* EGIR (`research/`) remains the authoritative scientific control plane.
* The harness owns run execution: typed tools, policy gating, approvals,
  checkpoints, budgets and provenance.
* Optional engines (LangGraph, Deep Agents) orchestrate the same step machine;
  neither of them stores scientific state.

Installation: the package itself is part of the core install. LangGraph, Deep
Agents and MCP live in the ``harness``/``mcp`` extras and are detected at
runtime; see `enzyme_x.harness.service.engine_capabilities`.

Typical use::

    from enzyme_x.harness import HarnessService

    service = HarnessService(db, settings)
    run = service.create_run("Audit and verify evidence", session_id=session_id)
    run = service.execute(run.run_id)
    run = service.approve_step(run.run_id, run.pending_step, actor="curator")
    run = service.resume(run.run_id)
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "HarnessCapabilities",
    "HarnessEngine",
    "HarnessPolicy",
    "HarnessRunOptions",
    "HarnessRunState",
    "HarnessService",
    "HarnessStateError",
    "ToolRegistry",
    "ToolRisk",
    "build_default_registry",
    "engine_capabilities",
]


def __getattr__(name: str) -> Any:
    """Lazily expose the public API without importing optional dependencies."""
    if name in {"HarnessService", "engine_capabilities"}:
        from enzyme_x.harness import service as service_module

        return getattr(service_module, name)
    if name in {"build_default_registry", "tool_risk"}:
        from enzyme_x.harness import toolset as toolset_module

        return getattr(toolset_module, name)
    if name in {"HarnessPolicy", "BudgetTracker"}:
        from enzyme_x.harness import policy as policy_module

        return getattr(policy_module, name)
    if name in {"HarnessStateError", "HarnessError"}:
        from enzyme_x.harness import errors as errors_module

        return getattr(errors_module, name)
    if name in {"ToolRegistry", "ToolContext", "ToolSpec"}:
        from enzyme_x.harness import tools as tools_module

        return getattr(tools_module, name)
    if name in {
        "HarnessCapabilities",
        "HarnessEngine",
        "HarnessRunOptions",
        "HarnessRunState",
        "HarnessRunView",
        "ToolRisk",
        "StepStatus",
    }:
        from enzyme_x.harness import contracts as contracts_module

        return getattr(contracts_module, name)
    raise AttributeError(name)
