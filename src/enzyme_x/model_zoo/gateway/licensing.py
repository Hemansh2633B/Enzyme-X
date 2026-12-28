"""Licence and access gate for gateway routing.

Two separate questions are kept separate, because conflating them is how
projects end up claiming "MIT" for a service that charges per call:

1. **The model artefact** — code licence and weight licence, verified from the
   model card on a stated date.
2. **The service** — the NIM container terms (NVIDIA AI Enterprise / NGC) and,
   for hosted endpoints, the NVIDIA API Trial Service Terms. Hosted use is never
   described as free: it is trial-metered and production use needs an agreement.

Status values are ``verified``, ``unverified``, ``conflicting`` and
``unresolved``. ``conflicting`` and ``unresolved`` block use unless the operator
sets ``ENZYME_X_NIM_LICENCE_POLICY=permit-conflicting``, which is an explicit,
auditable decision. ``unverified`` is allowed but always surfaced as a warning in
the execution record.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from enzyme_x.model_zoo.gateway.errors import NimLicenceBlocked
from enzyme_x.model_zoo.gateway.nim_catalog import NIM_CONTAINER_TERMS, NIM_HOSTED_TERMS, NimSpec

#: Registration dates from docs/models/MODEL_LICENSING_REGISTER.md.
REGISTER_DATE = "2026-12-27"


class LicenceStatus(StrEnum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    CONFLICTING = "conflicting"
    UNRESOLVED = "unresolved"


BLOCKING = {LicenceStatus.CONFLICTING, LicenceStatus.UNRESOLVED}


@dataclass(frozen=True)
class LicenceRecord:
    """Everything a reviewer needs, including what was *not* established."""

    key: str
    display_name: str
    code_licence: str
    weights_licence: str
    service_terms: str | None
    access_mode: str
    version: str
    source_url: str
    citation: str
    gated: bool
    hosted_is_free: bool | None
    status: LicenceStatus
    verification_date: str
    notes: tuple[str, ...] = ()

    @property
    def blocks_use(self) -> bool:
        return self.status in BLOCKING

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "code_licence": self.code_licence,
            "weights_licence": self.weights_licence,
            "service_terms": self.service_terms,
            "access_mode": self.access_mode,
            "version": self.version,
            "source_url": self.source_url,
            "citation": self.citation,
            "gated": self.gated,
            "hosted_is_free": self.hosted_is_free,
            "status": self.status.value,
            "blocks_use": self.blocks_use,
            "verification_date": self.verification_date,
            "notes": list(self.notes),
        }


_UPSTREAM = {
    # Upstream model terms as recorded in the project licensing register. Absent
    # models are deliberately *not* guessed.
    "nim-boltz2": (
        "Boltz-2 model code and weights: MIT (verified 2026-12-27 in the project "
        "licensing register; github.com/jwohlwend/boltz)"
    ),
    "nim-openfold3": (
        "OpenFold3 upstream: Apache-2.0 (verified 2026-12-27 in the project licensing register)"
    ),
}

_CITATIONS = {
    "nim-boltz2": "Passaro et al., Boltz-2 (2025)",
    "nim-openfold3": "OpenFold Consortium, OpenFold3 (2025)",
    "nim-openfold2": "Ahdritz et al., OpenFold (Nature Methods 2024)",
    "nim-msa-search": "Mirdita et al., ColabFold (Nature Methods 2022)",
    "nim-proteinmpnn": "Dauparas et al., ProteinMPNN (Science 2022)",
    "nim-rfdiffusion": "Watson et al., RFdiffusion (Nature 2023)",
    "nim-rfd4-proteina": "NVIDIA IPD, RFD4-Proteina (2026)",
    "nim-evo2": "Nguyen et al., Evo 2 (2026)",
    "bionemo-esm2": "Lin et al., ESM-2 / ESMFold (Science 2023)",
}


def licence_record(spec: NimSpec) -> LicenceRecord:
    """Build the licence record for one catalogued NIM."""
    upstream = _UPSTREAM.get(spec.key)
    if upstream:
        weights = upstream
        status = LicenceStatus.VERIFIED
        verification_date = REGISTER_DATE
    else:
        weights = spec.weights_licence
        status = LicenceStatus.UNVERIFIED
        verification_date = spec.verified_on

    access_mode = "hosted-api" if spec.hosted_available else "self-hosted-nim"
    if spec.hosted_available:
        access_mode = "self-hosted-nim-or-hosted-api"

    notes = [
        "Container distribution is covered by NVIDIA AI Enterprise / NGC terms, which is "
        "a separate grant from the upstream model licence.",
    ]
    if spec.hosted_available:
        notes.append(
            "Hosted calls are billed/metered under the NVIDIA API Trial Service Terms; "
            "this project never treats hosted inference as free."
        )
    if spec.gated:
        notes.append("Access is gated: an NGC API key and licence acceptance are required.")
    return LicenceRecord(
        key=spec.key,
        display_name=spec.display_name,
        code_licence=(
            "NVIDIA NIM container: proprietary packaging; the upstream code licence was "
            "not re-verified here"
        ),
        weights_licence=weights,
        service_terms=f"{NIM_CONTAINER_TERMS}. Hosted: {NIM_HOSTED_TERMS}",
        access_mode=access_mode,
        version=spec.nim_version,
        source_url=spec.doc_url,
        citation=_CITATIONS.get(spec.key, "see NIM model card"),
        gated=True,
        hosted_is_free=False if spec.hosted_available else None,
        status=status,
        verification_date=verification_date,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class LicenceDecision:
    """The gate's verdict plus exactly why, ready to log or attach to a record."""

    allowed: bool
    status: LicenceStatus
    record: LicenceRecord
    hosted: bool
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def require(self) -> None:
        if not self.allowed:
            raise NimLicenceBlocked(
                f"{self.record.key} is blocked by licence policy: {self.reasons[0]}",
                details={
                    "nim_key": self.record.key,
                    "status": self.status.value,
                    "reasons": list(self.reasons),
                    "verification_date": self.record.verification_date,
                },
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "status": self.status.value,
            "hosted": self.hosted,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "record": self.record.to_dict(),
        }


def evaluate_licence(
    spec: NimSpec,
    *,
    hosted: bool,
    policy: str = "enforce",
    record: LicenceRecord | None = None,
) -> LicenceDecision:
    """Decide whether this NIM may be used under the current policy."""
    record = record or licence_record(spec)
    warnings: list[str] = []
    if record.status is LicenceStatus.UNVERIFIED:
        warnings.append(
            "model-weight licence not verified for this NIM; verify the current model "
            "card before publishing or commercial use"
        )
    if hosted:
        warnings.append(
            "hosted inference is metered under the NVIDIA API Trial Service Terms; record "
            "the budget and never label the output free"
        )

    if record.status in BLOCKING:
        permit = policy.strip().lower() in {"permit-conflicting", "permit_conflicting", "warn"}
        reason = (
            f"licence status is {record.status.value}: conflicting or unresolved terms "
            "cannot be used unless the operator explicitly permits it"
        )
        return LicenceDecision(
            allowed=permit,
            status=record.status,
            record=record,
            hosted=hosted,
            reasons=(() if permit else (reason,)),
            warnings=tuple(warnings + ([reason] if permit else [])),
        )

    return LicenceDecision(
        allowed=True, status=record.status, record=record, hosted=hosted, warnings=tuple(warnings)
    )


def licence_register() -> dict[str, Any]:
    """Secret-free register for docs/CLI: one row per catalogued NIM."""
    from enzyme_x.model_zoo.gateway.nim_catalog import list_nim_specs  # noqa: PLC0415

    rows = [licence_record(spec).to_dict() for spec in list_nim_specs()]
    return {
        "register_date": REGISTER_DATE,
        "rows": rows,
        "blocked": [row["key"] for row in rows if row["blocks_use"]],
        "unverified": [
            row["key"] for row in rows if row["status"] == LicenceStatus.UNVERIFIED.value
        ],
    }


__all__ = [
    "BLOCKING",
    "REGISTER_DATE",
    "LicenceDecision",
    "LicenceRecord",
    "LicenceStatus",
    "evaluate_licence",
    "licence_record",
    "licence_register",
]
