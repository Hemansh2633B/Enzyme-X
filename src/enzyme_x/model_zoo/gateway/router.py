"""Policy-aware routing between local adapters and NIM deployments.

The router answers one question: *given this capability, this input and this
operator policy, which implementation should run?* It never answers "the one
whose name sounds most advanced". Candidates are ranked by an explicit,
documented tuple:

1. reproducibility — when the caller asks for it, a pinned deterministic
   implementation outranks a non-deterministic one regardless of preference;
2. preference class — local or hosted first, as configured;
3. expected runtime for the same input size;
4. monetary cost (self-hosted is zero marginal cost, hosted is not free);
5. the candidate key, purely as a deterministic tie-break.

Each rejected candidate is kept with a machine-readable reason, so a run can be
audited ("Boltz-2 NIM was skipped: over budget") rather than merely re-run.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from enzyme_x.model_zoo.gateway.capabilities import Capability, EvidenceClass
from enzyme_x.model_zoo.gateway.errors import RoutingError
from enzyme_x.model_zoo.gateway.licensing import LicenceDecision
from enzyme_x.model_zoo.gateway.nim_catalog import NimSpec, supported_nims


class Locality(StrEnum):
    ANY = "any"
    LOCAL = "local"
    HOSTED = "hosted"


class Preference(StrEnum):
    LOCAL_FIRST = "local-first"
    HOSTED_FIRST = "hosted-first"
    LOCAL_ONLY = "local-only"
    HOSTED_ONLY = "hosted-only"


class RejectionReason(StrEnum):
    WRONG_CAPABILITY = "wrong_capability"
    UNSUPPORTED_INPUT = "unsupported_input"
    INPUT_TOO_LARGE = "input_too_large"
    NOT_READY = "not_ready"
    NOT_INSTALLED = "not_installed"
    LICENCE_BLOCKED = "licence_blocked"
    OVER_BUDGET = "over_budget"
    LOCALITY = "locality"
    SCOPE_BLOCKED = "scope_blocked"
    UNVERIFIED_VERSION = "unverified_version"
    HARDWARE_UNAVAILABLE = "hardware_unavailable"
    UNSUPPORTED_RUNTIME = "runtime_too_slow"


@dataclass(frozen=True)
class Candidate:
    """One implementation of a capability, local or remote."""

    key: str
    capability: Capability
    kind: str  # "local" | "nim"
    accepts: frozenset[str]  # input kinds: sequence | msa | pdb | complex | ligand
    ready: bool = True
    unavailable_reason: str | None = None
    max_input_length: int | None = None
    requires_gpu: bool = False
    gpu_vram_gb: float | None = None
    expected_runtime_seconds: float | None = None
    deterministic: bool = True
    evidence_class: EvidenceClass = EvidenceClass.COMPUTATIONAL_PREDICTION
    licence: LicenceDecision | None = None
    cost_usd: float | None = 0.0
    scope: str | None = None
    version: str | None = None
    verified_docs: bool = True
    deployment_profile: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def hosted(self) -> bool:
        return self.kind == "nim" and self.deployment_profile == "hosted"

    def describe(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "capability": self.capability.value,
            "kind": self.kind,
            "deployment_profile": self.deployment_profile,
            "version": self.version,
            "ready": self.ready,
            "max_input_length": self.max_input_length,
            "requires_gpu": self.requires_gpu,
            "gpu_vram_gb": self.gpu_vram_gb,
            "expected_runtime_seconds": self.expected_runtime_seconds,
            "deterministic": self.deterministic,
            "evidence_class": self.evidence_class.value,
            "cost_usd": self.cost_usd,
            "scope": self.scope,
            "licence_status": self.licence.status.value if self.licence else None,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RouteRequest:
    capability: Capability
    inputs: frozenset[str] = frozenset({"sequence"})
    input_length: int | None = None
    scope: str | None = None
    requires_reproducibility: bool = False


@dataclass(frozen=True)
class RoutePolicy:
    preference: Preference = Preference.LOCAL_FIRST
    locality: Locality = Locality.ANY
    budget_usd: float | None = None
    gpu_available: bool = False
    available_vram_gb: float | None = None
    allow_unverified_versions: bool = False
    allow_blocked_licence: bool = False
    max_runtime_seconds: float | None = None

    @classmethod
    def from_settings(
        cls, settings: Any, *, gpu_available: bool = False, vram_gb: float | None = None
    ) -> RoutePolicy:
        raw = str(getattr(settings, "nim_routing_policy", "local-first")).lower()
        mapping = {
            "local-first": Preference.LOCAL_FIRST,
            "hosted-first": Preference.HOSTED_FIRST,
            "local-only": Preference.LOCAL_ONLY,
            "hosted-only": Preference.HOSTED_ONLY,
            "benchmark": Preference.LOCAL_FIRST,
        }
        return cls(
            preference=mapping.get(raw, Preference.LOCAL_FIRST),
            budget_usd=getattr(settings, "nim_hosted_budget_usd", None),
            gpu_available=gpu_available,
            available_vram_gb=vram_gb,
            allow_unverified_versions=bool(
                getattr(settings, "nim_allow_unverified_endpoints", False)
            ),
            allow_blocked_licence=str(getattr(settings, "nim_licence_policy", "enforce")).lower()
            == "permit-conflicting",
        )


@dataclass(frozen=True)
class RouteRejection:
    key: str
    reason: RejectionReason
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "reason": self.reason.value, "detail": self.detail}


@dataclass(frozen=True)
class RouteDecision:
    candidate: Candidate
    reasons: tuple[str, ...]
    rejected: tuple[RouteRejection, ...] = ()
    warnings: tuple[str, ...] = ()
    policy: RoutePolicy = field(default_factory=RoutePolicy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chosen": self.candidate.describe(),
            "reasons": list(self.reasons),
            "rejected": [item.to_dict() for item in self.rejected],
            "warnings": list(self.warnings),
            "policy": {
                "preference": self.policy.preference.value,
                "locality": self.policy.locality.value,
                "budget_usd": self.policy.budget_usd,
            },
        }


def _licence_allows(candidate: Candidate, policy: RoutePolicy) -> tuple[bool, str]:
    if candidate.licence is None:
        return True, ""
    if candidate.licence.allowed:
        return True, ""
    if policy.allow_blocked_licence:
        return True, ""
    return False, f"licence status {candidate.licence.status.value} blocks use"


def evaluate_candidate(
    candidate: Candidate, request: RouteRequest, policy: RoutePolicy
) -> RouteRejection | None:
    """Return the first hard rejection, or ``None`` when the candidate is usable."""
    if candidate.capability is not request.capability:
        return RouteRejection(
            candidate.key,
            RejectionReason.WRONG_CAPABILITY,
            f"provides {candidate.capability.value}, request needs {request.capability.value}",
        )
    if request.inputs - candidate.accepts:
        missing = sorted(request.inputs - candidate.accepts)
        return RouteRejection(
            candidate.key,
            RejectionReason.UNSUPPORTED_INPUT,
            f"cannot accept {missing}",
        )
    if (
        request.input_length is not None
        and candidate.max_input_length is not None
        and request.input_length > candidate.max_input_length
    ):
        return RouteRejection(
            candidate.key,
            RejectionReason.INPUT_TOO_LARGE,
            f"input length {request.input_length} exceeds {candidate.max_input_length}",
        )
    if (
        request.scope is not None
        and candidate.scope is not None
        and request.scope != candidate.scope
    ):
        return RouteRejection(
            candidate.key,
            RejectionReason.SCOPE_BLOCKED,
            f"restricted to scope {candidate.scope!r}",
        )
    if candidate.scope is not None and request.scope is None:
        return RouteRejection(
            candidate.key,
            RejectionReason.SCOPE_BLOCKED,
            f"generative candidate requires the declared {candidate.scope!r} scope",
        )
    if not candidate.ready:
        reason = (
            RejectionReason.NOT_INSTALLED
            if candidate.kind == "local"
            else RejectionReason.NOT_READY
        )
        return RouteRejection(candidate.key, reason, candidate.unavailable_reason or "not ready")
    if policy.locality is Locality.LOCAL and candidate.hosted:
        return RouteRejection(
            candidate.key, RejectionReason.LOCALITY, "data locality requires local execution"
        )
    if policy.locality is Locality.HOSTED and candidate.kind == "local":
        return RouteRejection(
            candidate.key, RejectionReason.LOCALITY, "policy permits hosted execution only"
        )
    if policy.preference is Preference.LOCAL_ONLY and candidate.kind != "local":
        return RouteRejection(candidate.key, RejectionReason.LOCALITY, "policy is local-only")
    if policy.preference is Preference.HOSTED_ONLY and candidate.kind == "local":
        return RouteRejection(candidate.key, RejectionReason.LOCALITY, "policy is hosted-only")
    if not candidate.verified_docs and not policy.allow_unverified_versions:
        return RouteRejection(
            candidate.key,
            RejectionReason.UNVERIFIED_VERSION,
            "endpoint contract not verified against current documentation",
        )
    allowed, detail = _licence_allows(candidate, policy)
    if not allowed:
        return RouteRejection(candidate.key, RejectionReason.LICENCE_BLOCKED, detail)
    if (
        policy.budget_usd is not None
        and candidate.cost_usd is not None
        and candidate.cost_usd > policy.budget_usd
    ):
        return RouteRejection(
            candidate.key,
            RejectionReason.OVER_BUDGET,
            f"estimated cost {candidate.cost_usd:.2f} USD exceeds budget {policy.budget_usd:.2f}",
        )
    if (
        policy.max_runtime_seconds is not None
        and candidate.expected_runtime_seconds is not None
        and candidate.expected_runtime_seconds > policy.max_runtime_seconds
    ):
        return RouteRejection(
            candidate.key,
            RejectionReason.UNSUPPORTED_RUNTIME,
            f"expected runtime {candidate.expected_runtime_seconds:.0f}s exceeds the budget",
        )
    if candidate.requires_gpu and candidate.kind == "local" and not policy.gpu_available:
        return RouteRejection(
            candidate.key,
            RejectionReason.HARDWARE_UNAVAILABLE,
            "requires a GPU that this host does not have",
        )
    if (
        policy.available_vram_gb is not None
        and candidate.kind == "local"
        and candidate.gpu_vram_gb is not None
        and candidate.gpu_vram_gb > policy.available_vram_gb
    ):
        return RouteRejection(
            candidate.key,
            RejectionReason.HARDWARE_UNAVAILABLE,
            f"needs {candidate.gpu_vram_gb:.0f} GB VRAM, "
            f"{policy.available_vram_gb:.0f} GB available",
        )
    return None


def _rank_key(candidate: Candidate, request: RouteRequest, policy: RoutePolicy) -> tuple:
    if policy.preference is Preference.HOSTED_FIRST:
        preferred = candidate.kind != "nim"
    elif policy.preference is Preference.LOCAL_FIRST:
        preferred = candidate.kind != "local"
    else:  # single-kind policies are already filtered
        preferred = False
    reproducibility = 0 if (not request.requires_reproducibility or candidate.deterministic) else 1
    runtime = (
        candidate.expected_runtime_seconds
        if candidate.expected_runtime_seconds is not None
        else float("inf")
    )
    cost = candidate.cost_usd if candidate.cost_usd is not None else float("inf")
    return (reproducibility, int(preferred), runtime, cost, candidate.key)


class Router:
    """Deterministic, auditable selection over a fixed candidate set."""

    def __init__(self, candidates: Sequence[Candidate]) -> None:
        keys = [candidate.key for candidate in candidates]
        if len(set(keys)) != len(keys):
            raise ValueError("candidate keys must be unique")
        self._candidates = tuple(candidates)

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        return self._candidates

    def decide(self, request: RouteRequest, policy: RoutePolicy | None = None) -> RouteDecision:
        policy = policy or RoutePolicy()
        usable: list[Candidate] = []
        rejected: list[RouteRejection] = []
        for candidate in self._candidates:
            rejection = evaluate_candidate(candidate, request, policy)
            if rejection is None:
                usable.append(candidate)
            else:
                rejected.append(rejection)
        if not usable:
            raise RoutingError(
                f"no candidate can serve {request.capability.value} with inputs "
                f"{sorted(request.inputs)} under the current policy",
                details={"rejected": [item.to_dict() for item in rejected]},
            )
        chosen = min(usable, key=lambda candidate: _rank_key(candidate, request, policy))
        reasons = _explain(chosen, usable, request, policy)
        warnings: list[str] = []
        if chosen.licence is not None:
            warnings.extend(chosen.licence.warnings)
        if chosen.evidence_class is EvidenceClass.GENERATED_HYPOTHESIS:
            warnings.append("output is a generated hypothesis; it needs experimental validation")
        return RouteDecision(
            candidate=chosen,
            reasons=tuple(reasons),
            rejected=tuple(rejected),
            warnings=tuple(dict.fromkeys(warnings)),
            policy=policy,
        )

    def compare(
        self, request: RouteRequest, policy: RoutePolicy | None = None
    ) -> list[dict[str, Any]]:
        """Side-by-side view of every candidate for benchmark tooling.

        Reports the *evidence*, not a verdict: the caller compares metrics, licence
        and cost. No candidate is marked "better" because of its name.
        """
        policy = policy or RoutePolicy()
        rows: list[dict[str, Any]] = []
        for candidate in self._candidates:
            if candidate.capability is not request.capability:
                continue
            rejection = evaluate_candidate(candidate, request, policy)
            row = candidate.describe()
            row["eligible"] = rejection is None
            row["rejection"] = rejection.to_dict() if rejection else None
            rows.append(row)
        return sorted(rows, key=lambda row: (not row["eligible"], row["kind"], row["key"]))


def _explain(
    chosen: Candidate,
    usable: Iterable[Candidate],
    request: RouteRequest,
    policy: RoutePolicy,
) -> list[str]:
    reasons = [
        f"{chosen.key} provides {chosen.capability.value} and accepts {sorted(request.inputs)}",
        f"profile: {chosen.deployment_profile or chosen.kind}; version: {chosen.version or 'n/a'}",
        f"policy preference {policy.preference.value}"
        + (f", locality {policy.locality.value}" if policy.locality is not Locality.ANY else ""),
    ]
    if request.requires_reproducibility:
        reasons.append(
            "deterministic/pinned implementation preferred because reproducibility was requested"
        )
    if chosen.expected_runtime_seconds is not None:
        reasons.append(f"expected runtime ~{chosen.expected_runtime_seconds:.0f}s")
    if chosen.cost_usd:
        reasons.append(f"estimated cost {chosen.cost_usd:.2f} USD")
    alternates = sorted({candidate.key for candidate in usable} - {chosen.key})
    if alternates:
        reasons.append(f"alternatives kept: {alternates}")
    return reasons


def nim_candidates(
    *,
    deployments: Mapping[str, Any] | None = None,
    policy: RoutePolicy | None = None,
    lead_time_by_profile: dict[str, float] | None = None,
) -> list[Candidate]:
    """Build routing candidates from the catalog and resolved deployments.

    ``deployments`` maps NIM key → deployment (or ``None`` when unconfigured), so
    readiness problems stay visible instead of silently removing a candidate.
    """
    from enzyme_x.model_zoo.gateway.licensing import evaluate_licence  # noqa: PLC0415

    policy = policy or RoutePolicy()
    lead_times = lead_time_by_profile or {"self-hosted": 60.0, "hosted": 120.0}
    candidates: list[Candidate] = []
    for spec in supported_nims():
        deployment = (deployments or {}).get(spec.key)
        profile = getattr(
            deployment, "profile", "hosted" if spec.hosted_available else "self-hosted"
        )
        configured = bool(getattr(deployment, "configured", False))
        hosted = profile == "hosted"
        licence = evaluate_licence(
            spec,
            hosted=hosted,
            policy="permit-conflicting" if policy.allow_blocked_licence else "enforce",
        )
        candidates.append(
            Candidate(
                key=spec.key,
                capability=spec.capability,
                kind="nim",
                accepts=_accepts_for(spec),
                ready=configured,
                unavailable_reason=None
                if configured
                else getattr(deployment, "reason", "no deployment configured"),
                max_input_length=spec.limits.max_sequence_length,
                requires_gpu=False,
                expected_runtime_seconds=_expected_runtime(spec, lead_times, profile),
                deterministic=True,
                evidence_class=spec.evidence_class,
                licence=licence,
                cost_usd=0.0 if not hosted else None,
                scope=spec.scope,
                version=spec.nim_version,
                verified_docs=spec.verification == "verified_docs",
                deployment_profile=profile,
                notes=(spec.notes[0],) if spec.notes else (),
            )
        )
    return candidates


def _accepts_for(spec: NimSpec) -> frozenset[str]:
    mapping = {
        "embedding": {"sequence"},
        "msa": {"sequence"},
        "structure": {"sequence", "msa", "pdb"},
        "complex": {"sequence", "msa", "ligand", "complex", "pdb"},
        "candidate_generation": {"pdb", "sequence"},
        "genomics": {"dna"},
    }
    return frozenset(mapping.get(spec.capability.value, {"sequence"}))


def _expected_runtime(spec: NimSpec, lead_times: dict[str, float], profile: str) -> float:
    queue = lead_times.get(profile, 120.0)
    base = {
        "embedding": 2.0,
        "msa": 60.0,
        "structure": 180.0,
        "complex": 240.0,
        "candidate_generation": 150.0,
        "genomics": 30.0,
    }.get(spec.capability.value, 120.0)
    return base + queue


__all__ = [
    "Candidate",
    "Locality",
    "Preference",
    "RejectionReason",
    "RouteDecision",
    "RoutePolicy",
    "RouteRejection",
    "RouteRequest",
    "Router",
    "evaluate_candidate",
    "nim_candidates",
]
