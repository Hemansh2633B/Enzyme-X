"""Milestone 9: the roster has to justify every role.

These tests hold the roster to its own claim. Each of the eight roles must have one
responsibility, a bounded concrete tool set at or below its risk ceiling, a strict output
schema, a context budget and an evaluation test — and ``may_approve`` must be false for
every one of them. The grants are checked against the *full* compute-enabled registry, so a
typo or an over-reach fails here rather than at run time.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.registry import ServerOptions, build_registry
from enzyme_x.workforce.delegation import delegation, validate_delegation
from enzyme_x.workforce.roster import (
    PAYLOAD_MODELS,
    RISK_RANK,
    ROSTER,
    check_requested_tools,
    get_role,
    resolve_grants,
    roster_view,
    validate_payload,
)
from enzyme_x.workforce.semantics import (
    DelegationRefusedError,
    SchemaRefusedError,
    ToolNotGrantedError,
    WorkforceRole,
)


def test_roster_has_exactly_the_eight_specialist_roles() -> None:
    assert set(ROSTER) == set(WorkforceRole)
    assert len(roster_view()) == 8


@pytest.mark.parametrize("role", list(WorkforceRole))
def test_every_role_justifies_itself(role: WorkforceRole) -> None:
    spec = get_role(role)
    assert spec.responsibility.strip()
    assert spec.not_responsible_for, "a role must say what it does not do"
    assert spec.tools, "a role without tools cannot answer"
    assert len(set(spec.tools)) == len(spec.tools), "duplicate tools in the grant"
    assert spec.output_schema in PAYLOAD_MODELS
    assert 1_000 <= spec.context_budget_bytes <= 200_000
    assert 0 <= spec.max_tool_calls <= 25
    assert spec.evaluation.get("test", "").startswith("tests/unit/")
    assert spec.evaluation.get("asserts", "").strip()
    assert spec.may_approve is False


def test_grants_resolve_against_the_full_compute_registry() -> None:
    registry = build_registry(ServerOptions(include_compute_tools=True))
    grants = resolve_grants(registry, strict=True)
    assert {grant.role for grant in grants} == set(WorkforceRole)
    for grant in grants:
        assert grant.resolved
        assert not grant.missing
        assert grant.tools, f"{grant.role} resolved to no tools"
        assert len(grant.tools) == len(get_role(grant.role).tools)


def test_every_tool_is_at_or_below_the_role_risk_ceiling() -> None:
    registry = build_registry(ServerOptions(include_compute_tools=True))
    available = {spec.name: spec for spec in registry.tools()}
    for role, spec in ROSTER.items():
        ceiling = RISK_RANK[spec.max_risk]
        for name in spec.tools:
            assert RISK_RANK[available[name].harness_risk] <= ceiling, (role, name)


def test_only_the_roles_that_run_compute_hold_compute_tools() -> None:
    read_only = set(WorkforceRole) - {
        WorkforceRole.PROTEIN,
        WorkforceRole.ML,
        WorkforceRole.HPC,
        WorkforceRole.AUDITOR,
        WorkforceRole.LITERATURE,
        WorkforceRole.EVIDENCE,
    }
    assert read_only == {WorkforceRole.SUPERVISOR, WorkforceRole.DATASET}
    for role in read_only:
        assert get_role(role).max_risk is ToolRisk.READ_ONLY
    # The supervisor reads; it never plans a submission on its own behalf.
    assert "hpc.submit_job" not in get_role(WorkforceRole.SUPERVISOR).tools


def test_a_role_cannot_be_asked_for_another_roles_tool() -> None:
    with pytest.raises(ToolNotGrantedError):
        check_requested_tools(WorkforceRole.LITERATURE, ["hpc.submit_job"])
    assert check_requested_tools(WorkforceRole.LITERATURE, ["literature.search"]) == [
        "literature.search"
    ]


def test_an_undeclared_tool_in_a_deployment_is_reported_not_silently_granted() -> None:
    registry = build_registry()  # compute tools off by default
    grants = {grant.role: grant for grant in resolve_grants(registry)}
    protein = grants[WorkforceRole.PROTEIN]
    assert protein.missing, "interpretable downscoping must be reported"
    assert set(protein.missing) <= set(get_role(WorkforceRole.PROTEIN).tools)
    with pytest.raises(Exception):
        resolve_grants(registry, strict=True)


def test_may_approve_is_a_literal_false() -> None:
    with pytest.raises(ValidationError):
        # A deployment cannot configure a role into approving its own work.
        get_role(WorkforceRole.EVIDENCE).model_copy(update={"may_approve": True}).model_validate(
            {**get_role(WorkforceRole.EVIDENCE).model_dump(), "may_approve": True}
        )


def test_payload_validation_is_strict() -> None:
    payload = validate_payload(
        WorkforceRole.LITERATURE,
        {"claims": [{"statement": "kcat rises with pH 7", "citations": []}], "gaps": ["no assays"]},
    )
    assert payload.model_dump()["gaps"] == ["no assays"]
    with pytest.raises(ValidationError):
        validate_payload(WorkforceRole.LITERATURE, {"claims": [], "approved_by": "the agent"})


def test_delegation_requires_a_purpose_and_the_declared_schema() -> None:
    with pytest.raises(DelegationRefusedError):
        delegation(
            WorkforceRole.LITERATURE,
            task_id="t1",
            question="what is known?",
            purpose="  ",
        )
    good = delegation(
        WorkforceRole.LITERATURE,
        task_id="t1",
        question="what is known?",
        purpose="establish which claims have a source",
    )
    validate_delegation(good)
    wrong = good.model_copy(update={"output_schema": "MlExperimentPayload"})
    with pytest.raises(SchemaRefusedError):
        validate_delegation(wrong)


def test_a_delegation_cannot_ask_for_more_tool_calls_than_the_role_allows() -> None:
    spec = get_role(WorkforceRole.DATASET)
    with pytest.raises(DelegationRefusedError):
        delegation(
            WorkforceRole.DATASET,
            task_id="t4",
            question="is the dataset clean?",
            purpose="block leaking data",
            max_tool_calls=spec.max_tool_calls + 1,
        )
