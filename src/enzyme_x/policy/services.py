"""Service-layer gates for the trusted state.

Each function here maps a governance operation onto a rule in the policy table, so the call
site reads as the operation it performs ("promote evidence") rather than a bag of flags. The
wrappers never change the underlying service; they refuse to call it.

The protected state is small and known:

============================  =====================================  ======================
state                         only writer                            gate
============================  =====================================  ======================
trusted ``Experiment``        ``research.governance.apply_claim``    human, APPROVED claim
evidence promotion            ``research.governance.review_claim``   human reviewer
model champion                ``governance.promote_model_manual``    human
locked-test protocol          ``ml_operations.service.freeze_*``     human
external/HPC job              operations submission                  named approval
dataset version               ``services.ingestion.register_dataset`` service routing
destructive database action   migration / maintenance scripts        denied to agents
============================  =====================================  ======================
"""

from __future__ import annotations

from typing import Any

from enzyme_x.policy.bridge import enforce_service_action
from enzyme_x.policy.contracts import PolicyVerdict, Principal
from enzyme_x.policy.engine import PolicyEngine
from enzyme_x.policy.semantics import Capability, Sensitivity


def gate_evidence_promotion(
    principal: Principal,
    *,
    claim_id: str,
    project: str = "",
    payload: dict[str, Any] | None = None,
    engine: PolicyEngine | None = None,
) -> PolicyVerdict:
    """Trusted evidence is promoted by a human reviewer, never by an agent."""

    return enforce_service_action(
        "evidence.promote",
        principal=principal,
        capability=Capability.WRITE,
        sensitivity=Sensitivity.SENSITIVE,
        resource=claim_id,
        project=project or None,
        payload=payload,
        engine=engine,
    )


def gate_trusted_experiment(
    principal: Principal,
    *,
    experiment_key: str,
    project: str = "",
    payload: dict[str, Any] | None = None,
    engine: PolicyEngine | None = None,
) -> PolicyVerdict:
    """Creating a trusted ``Experiment`` row is a human action."""

    return enforce_service_action(
        "experiment.create_trusted",
        principal=principal,
        capability=Capability.WRITE,
        sensitivity=Sensitivity.SENSITIVE,
        resource=experiment_key,
        project=project or None,
        payload=payload,
        engine=engine,
    )


def gate_model_promotion(
    principal: Principal, *, model_key: str, engine: PolicyEngine | None = None
) -> PolicyVerdict:
    return enforce_service_action(
        "model.promote",
        principal=principal,
        capability=Capability.WRITE,
        resource=model_key,
        engine=engine,
    )


def gate_locked_test(
    principal: Principal, *, protocol_id: str, engine: PolicyEngine | None = None
) -> PolicyVerdict:
    """Evaluating (or changing) the locked partition is an operator action."""

    return enforce_service_action(
        "locked_test.evaluate",
        principal=principal,
        capability=Capability.READ,
        sensitivity=Sensitivity.SENSITIVE,
        resource=protocol_id,
        engine=engine,
    )


def gate_locked_test_change(
    principal: Principal, *, protocol_id: str, engine: PolicyEngine | None = None
) -> PolicyVerdict:
    return enforce_service_action(
        "test_partition.write",
        principal=principal,
        capability=Capability.WRITE,
        sensitivity=Sensitivity.SENSITIVE,
        resource=protocol_id,
        engine=engine,
    )


def gate_claim_staging(
    principal: Principal,
    *,
    claim_id: str,
    project: str = "",
    payload: dict[str, Any] | None = None,
    engine: PolicyEngine | None = None,
) -> PolicyVerdict:
    """Staging is a proposal; the claim stays untrusted until reviewed."""

    return enforce_service_action(
        "claim.stage",
        principal=principal,
        capability=Capability.WRITE,
        resource=claim_id,
        project=project or None,
        service="enzyme_x.research.claims.persist_candidates",
        payload=payload,
        engine=engine,
    )


def gate_claim_review(
    principal: Principal, *, claim_id: str, engine: PolicyEngine | None = None
) -> PolicyVerdict:
    return enforce_service_action(
        "claim.review",
        principal=principal,
        capability=Capability.WRITE,
        sensitivity=Sensitivity.SENSITIVE,
        resource=claim_id,
        engine=engine,
    )


def gate_dataset_version(
    principal: Principal,
    *,
    dataset_name: str,
    service: str = "enzyme_x.services.ingestion.IngestionService.register_dataset",
    engine: PolicyEngine | None = None,
) -> PolicyVerdict:
    """A dataset version is created through the ingestion service only."""

    return enforce_service_action(
        "dataset.version.propose",
        principal=principal,
        capability=Capability.WRITE,
        resource=dataset_name,
        service=service,
        engine=engine,
    )


def gate_external_submission(
    principal: Principal,
    *,
    target: str,
    approval_id: str | None = None,
    project: str = "",
    payload: dict[str, Any] | None = None,
    engine: PolicyEngine | None = None,
) -> PolicyVerdict:
    """Anything that leaves the deployment needs a named approval."""

    return enforce_service_action(
        "external.submit",
        principal=principal,
        capability=Capability.NETWORK,
        sensitivity=Sensitivity.PUBLIC,
        resource=target,
        project=project or None,
        approval_id=approval_id,
        payload=payload,
        engine=engine,
    )


def gate_hpc_submission(
    principal: Principal,
    *,
    job_key: str,
    approval_id: str | None = None,
    project: str = "",
    compute_minutes: float = 0.0,
    payload: dict[str, Any] | None = None,
    engine: PolicyEngine | None = None,
) -> PolicyVerdict:
    """HPC submissions are approval-gated by default, for every principal kind."""

    return enforce_service_action(
        "hpc.submit",
        principal=principal,
        capability=Capability.COMPUTE,
        resource=job_key,
        project=project or None,
        approval_id=approval_id,
        compute_minutes=compute_minutes,
        payload=payload,
        engine=engine,
    )


def gate_compute(
    principal: Principal,
    *,
    action: str = "compute.local",
    minutes: float = 0.0,
    tokens: int = 0,
    cost_usd: float = 0.0,
    resource: str = "",
    runner: str = "",
    project: str = "",
    payload: dict[str, Any] | None = None,
    engine: PolicyEngine | None = None,
) -> PolicyVerdict:
    """Local compute and training are budget-controlled, not forbidden."""

    return enforce_service_action(
        action,
        principal=principal,
        capability=Capability.COMPUTE,
        resource=resource or action,
        project=project or None,
        compute_minutes=minutes,
        tokens=tokens,
        cost_usd=cost_usd,
        runner=runner,
        payload=payload,
        engine=engine,
    )


def gate_destructive(
    principal: Principal, *, target: str, engine: PolicyEngine | None = None
) -> PolicyVerdict:
    """Destructive database actions are denied to agents and services."""

    return enforce_service_action(
        "db.destructive",
        principal=principal,
        capability=Capability.DESTRUCTIVE,
        sensitivity=Sensitivity.SENSITIVE,
        resource=target,
        engine=engine,
    )


def gate_package_install(
    principal: Principal, *, package: str, engine: PolicyEngine | None = None
) -> PolicyVerdict:
    """Agents never install packages."""

    return enforce_service_action(
        "package.install",
        principal=principal,
        capability=Capability.DESTRUCTIVE,
        resource=package,
        engine=engine,
    )


__all__ = [
    "gate_claim_review",
    "gate_claim_staging",
    "gate_compute",
    "gate_dataset_version",
    "gate_destructive",
    "gate_evidence_promotion",
    "gate_external_submission",
    "gate_hpc_submission",
    "gate_locked_test",
    "gate_locked_test_change",
    "gate_model_promotion",
    "gate_package_install",
    "gate_trusted_experiment",
]
