"""Versioned agent prompt loading (Phase 4 §17).

Prompts are plain files under ``research_agents/prompts/``. The version
of a prompt is the SHA-256 of its content (first 12 hex chars), recorded
on every agent execution so results remain reproducible after edits.
"""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path

from enzyme_x.core.enums import AgentRole

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

_PROMPT_FILES: dict[str, str] = {
    AgentRole.SUPERVISOR.value: "supervisor.md",
    AgentRole.RESEARCHER.value: "researcher.md",
    AgentRole.PROTEIN_ANALYST.value: "protein_analyst.md",
    AgentRole.EXTRACTOR.value: "extractor.md",
    AgentRole.CRITIC.value: "critic.md",
    AgentRole.AUDITOR.value: "auditor.md",
    AgentRole.PREDICTOR.value: "predictor.md",
    AgentRole.SYNTHESIZER.value: "synthesizer.md",
}


@cache
def load_prompt(role: str) -> tuple[str, str]:
    """Return (prompt_text, version) for an agent role."""
    filename = _PROMPT_FILES.get(role)
    if filename is None:
        raise ValueError(f"unknown agent role {role!r}")
    text = (PROMPTS_DIR / filename).read_text(encoding="utf-8")
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return text, version


def list_prompts() -> list[dict[str, str]]:
    return [
        {"role": role, "file": filename, "version": load_prompt(role)[1]}
        for role, filename in sorted(_PROMPT_FILES.items())
    ]
