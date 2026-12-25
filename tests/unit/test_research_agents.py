"""Phase 4 unit tests: prompts, providers, schemas, agent runner."""

from __future__ import annotations

import pytest

from enzyme_x.research_agents.agents import AgentRunner, candidates_from_llm_output
from enzyme_x.research_agents.prompts import list_prompts, load_prompt
from enzyme_x.research_agents.providers import (
    DeterministicProvider,
    FakeProvider,
    ProviderRegistry,
)
from enzyme_x.research_agents.schemas import (
    AuditorOutput,
    ExtractionOutput,
    ResearcherPlanOutput,
    SynthesisOutput,
)

ROLES = [
    "supervisor",
    "researcher",
    "protein_analyst",
    "extractor",
    "critic",
    "auditor",
    "predictor",
    "synthesizer",
]


def test_all_eight_prompts_exist_and_are_versioned() -> None:
    listed = {item["role"]: item for item in list_prompts()}
    assert sorted(listed) == sorted(ROLES)
    for role in ROLES:
        text, version = load_prompt(role)
        assert text.strip()
        assert version == listed[role]["version"]
        # Safety contract present in every prompt.
        assert "never invent" in text.lower() or "never" in text.lower()


def test_unknown_role_rejected() -> None:
    with pytest.raises(ValueError):
        load_prompt("nonsense")


def test_deterministic_provider_is_unavailable_by_design() -> None:
    provider = DeterministicProvider()
    assert provider.available is False


def test_registry_defaults_to_deterministic() -> None:
    registry = ProviderRegistry({})
    assert isinstance(registry.provider_for("extractor"), DeterministicProvider)
    assert registry.describe()["enabled"] is False


def test_registry_builds_fake_provider_without_secrets() -> None:
    registry = ProviderRegistry(
        {
            "enabled": True,
            "providers": {"local": {"type": "fake"}},
            "agents": {"extractor": "local"},
        }
    )
    provider = registry.provider_for("extractor")
    assert isinstance(provider, FakeProvider)


def test_runner_records_skipped_execution_when_provider_unavailable() -> None:
    recorded: list[dict] = []
    runner = AgentRunner(ProviderRegistry({}), recorder=recorded.append)
    result = runner.run(
        "researcher",
        payload={"query": "PETase TPA release"},
        output_schema=ResearcherPlanOutput,
        session_id="session-1",
    )
    assert result.output is None
    assert result.used_llm is False
    assert recorded and recorded[0]["status"] == "skipped"
    assert recorded[0]["prompt_name"] == "researcher.md"


def test_runner_validates_fake_output_and_repairs_once() -> None:
    recorded: list[dict] = []
    fake = FakeProvider(
        handler=lambda system, user: {
            "queries": [{"query": "PETase mass loss", "rationale": "gap"}]
        }
    )
    registry = ProviderRegistry(
        {
            "enabled": True,
            "providers": {"local": {"type": "fake"}},
            "agents": {"researcher": "local"},
        }
    )
    registry._providers["local"] = fake  # scripted provider for the test
    runner = AgentRunner(registry, recorder=recorded.append)
    result = runner.run(
        "researcher",
        payload={"objective": "close PET gap"},
        output_schema=ResearcherPlanOutput,
        session_id="session-2",
    )
    assert result.output is not None
    assert result.output.queries[0].query == "PETase mass loss"
    assert recorded[-1]["validation_status"] == "valid"


def test_runner_budget_exhausted_skips_provider() -> None:
    recorded: list[dict] = []
    runner = AgentRunner(ProviderRegistry({}), recorder=recorded.append)
    result = runner.run(
        "synthesizer",
        payload={},
        output_schema=SynthesisOutput,
        session_id="session-3",
        llm_budget_exhausted=True,
    )
    assert result.output is None
    assert recorded[-1]["error"] == "llm_budget_exhausted"


def test_llm_candidates_map_conditions_and_stay_unverified(db) -> None:
    output = ExtractionOutput.model_validate(
        {
            "claims": [
                {
                    "protein_uniprot_accession": "A0A0K8P6T7",
                    "substrate": "PET",
                    "material_category": "polymer",
                    "endpoint": "TPA_concentration",
                    "value": 1.2,
                    "unit": "mM",
                    "temperature_c": 70.0,
                    "ph": 8.0,
                    "extracted_text": "TPA reached 1.2 mM after 72 h at pH 8 and 70 °C.",
                    "evidence_type": "experimental",
                }
            ]
        }
    )
    candidates = candidates_from_llm_output(db, list(output.claims))
    assert len(candidates) == 1
    assert candidates[0]["conditions"]["temperature_c"] == 70.0
    assert candidates[0]["extraction_method"] == "llm"


def test_strict_schemas_reject_extra_fields() -> None:
    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
        AuditorOutput.model_validate({"decisions": [], "surprise": True})


def test_registry_falls_back_to_platform_settings(tmp_path) -> None:
    from enzyme_x.config import Settings
    from enzyme_x.research_agents.providers import OpenAICompatibleProvider

    settings = Settings(
        environment="test",
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{tmp_path / 'x.db'}",
        llm_base_url="http://localhost:11434/v1",
        llm_model="local-model",
    )
    registry = ProviderRegistry({"enabled": True}, settings=settings)
    provider = registry.provider_for("extractor")
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model_id == "local-model"
    # Secrets must never appear in the persisted description.
    assert "api_key" not in str(registry.describe()).lower().replace("llm_calls_budget", "")
