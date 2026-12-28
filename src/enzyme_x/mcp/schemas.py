"""Registry metadata for Enzyme-X MCP tools, resources and prompts.

Every exposure carries the metadata an operator or an agent needs to decide
whether calling it is appropriate: what it does, which canonical service backs
it, how dangerous it is, how expensive it is, which data it can return, what
provenance it must carry, whether it needs an approval, and which agent roles
may call it. Nothing in this module imports the MCP SDK.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel

from enzyme_x.core.enums import EvidenceType
from enzyme_x.harness.contracts import ToolRisk


class PermissionClass(str, Enum):
    """What a call is allowed to do to the world."""

    READ = "read"
    WRITE = "write"
    COMPUTE = "compute"
    NETWORK = "network"


class EgressProfile(str, Enum):
    """How a call is allowed to touch the network.

    ``NONE`` never leaves the process. ``PINNED_UPSTREAM`` may call a fixed,
    operator-configured set of official hosts (bibliographic APIs): the URL is
    built by Enzyme-X, never supplied by the caller. ``ARBITRARY_URL`` fetches a
    caller-supplied URL and therefore needs the full network policy.
    """

    NONE = "none"
    PINNED_UPSTREAM = "pinned_upstream"
    ARBITRARY_URL = "arbitrary_url"


class ResourceIntensity(str, Enum):
    """How much of the machine a call may consume."""

    LIGHT = "light"
    MODERATE = "moderate"
    HEAVY = "heavy"


class DataClassification(str, Enum):
    """Sensitivity of everything the call may return."""

    PUBLIC = "public"
    INTERNAL = "internal"
    SENSITIVE = "sensitive"
    RESTRICTED = "restricted"


class ProvenanceLevel(str, Enum):
    """Provenance a caller may rely on for this exposure."""

    NONE = "none"
    REFERENCE = "reference"
    CHECKSUM = "checksum"
    FULL = "full"


class McpTransport(str, Enum):
    """Transports we support. stdio is local; streamable HTTP is remote."""

    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable-http"


READ_ONLY_ROLES: tuple[str, ...] = ("supervisor", "worker", "critic")
WRITE_ROLES: tuple[str, ...] = ("supervisor",)
"""Only the supervisor may ask for writes; workers and critics are read-only."""

AGENT_ROLES: tuple[str, ...] = ("supervisor", "worker", "critic")


@dataclass(frozen=True)
class PromptArgument:
    name: str
    description: str
    required: bool = True


@dataclass(frozen=True)
class McpToolSpec:
    """Static, honest description of one exposed operation."""

    name: str
    """Namespaced name, ``<server>.<verb>`` — stable across releases."""

    description: str
    server: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    service: str
    """Dotted path of the canonical Enzyme-X function this exposure calls."""

    permission: PermissionClass = PermissionClass.READ
    harness_risk: ToolRisk = ToolRisk.READ_ONLY
    intensity: ResourceIntensity = ResourceIntensity.LIGHT
    timeout_seconds: float = 10.0
    data_classification: DataClassification = DataClassification.INTERNAL
    provenance: ProvenanceLevel = ProvenanceLevel.CHECKSUM
    approval_required: bool = False
    allowed_roles: frozenset[str] = frozenset(READ_ONLY_ROLES)
    tool_version: str = "1.0.0"
    service_version: str = "1.0.0"
    evidence_class: EvidenceType = EvidenceType.UNKNOWN
    network: bool = False
    egress: EgressProfile = EgressProfile.NONE
    pinned_hosts: tuple[str, ...] = ()
    """Hosts a ``PINNED_UPSTREAM`` exposure is allowed to call (for the manifest)."""

    needs_db: bool = True
    limitations: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if "." not in self.name:
            raise ValueError(f"tool name must be namespaced as '<server>.<verb>': {self.name!r}")
        if self.name.split(".", 1)[0] != self.server:
            raise ValueError(f"tool {self.name!r} does not belong to server {self.server!r}")
        if self.network and self.egress is EgressProfile.NONE:
            # Legacy spelling: ``network=True`` means a caller-supplied URL.
            object.__setattr__(self, "egress", EgressProfile.ARBITRARY_URL)
        if self.egress is not EgressProfile.NONE and not self.network:
            raise ValueError(f"tool {self.name!r} declares egress but network=False")
        if self.egress is EgressProfile.ARBITRARY_URL and (
            self.permission is not PermissionClass.NETWORK
        ):
            raise ValueError(
                f"arbitrary-URL tool {self.name!r} must use the NETWORK permission class"
            )
        if self.permission is PermissionClass.NETWORK and self.egress is EgressProfile.NONE:
            raise ValueError(f"NETWORK tool {self.name!r} must set network=True")
        if self.egress is EgressProfile.PINNED_UPSTREAM and not self.pinned_hosts:
            raise ValueError(f"pinned-upstream tool {self.name!r} must declare pinned_hosts")

    @property
    def is_write(self) -> bool:
        return self.permission in {PermissionClass.WRITE, PermissionClass.COMPUTE}

    def input_schema(self) -> dict[str, Any]:
        return self.input_model.model_json_schema()

    def output_schema(self) -> dict[str, Any]:
        return self.output_model.model_json_schema()

    def manifest(self, *, include_schemas: bool = True) -> dict[str, Any]:
        """Secret-free description for discovery, docs and audit."""
        payload: dict[str, Any] = {
            "name": self.name,
            "tool_version": self.tool_version,
            "server": self.server,
            "description": self.description,
            "service": self.service,
            "service_version": self.service_version,
            "permission": self.permission.value,
            "harness_risk": self.harness_risk.value,
            "intensity": self.intensity.value,
            "timeout_seconds": self.timeout_seconds,
            "data_classification": self.data_classification.value,
            "provenance": self.provenance.value,
            "approval_required": self.approval_required,
            "allowed_roles": sorted(self.allowed_roles),
            "evidence_class": self.evidence_class.value,
            "network": self.network,
            "egress": self.egress.value,
            "pinned_hosts": list(self.pinned_hosts),
            "needs_db": self.needs_db,
            "limitations": list(self.limitations),
            "requires": list(self.requires),
        }
        if include_schemas:
            payload["input_schema"] = self.input_schema()
            payload["output_schema"] = self.output_schema()
        return payload


@dataclass(frozen=True)
class McpResourceSpec:
    """Read-only URI exposure of an Enzyme-X record."""

    uri_template: str
    name: str
    description: str
    server: str
    service: str
    mime_type: str = "application/json"
    data_classification: DataClassification = DataClassification.INTERNAL
    provenance: ProvenanceLevel = ProvenanceLevel.REFERENCE
    allowed_roles: frozenset[str] = frozenset(READ_ONLY_ROLES)
    visible_fields: tuple[str, ...] = ()
    """Empty means "the service's declared public projection"; never raw rows."""
    intensity: ResourceIntensity = ResourceIntensity.LIGHT
    timeout_seconds: float = 10.0
    needs_db: bool = True
    limitations: tuple[str, ...] = ()

    def manifest(self) -> dict[str, Any]:
        return {
            "uri_template": self.uri_template,
            "name": self.name,
            "description": self.description,
            "server": self.server,
            "service": self.service,
            "mime_type": self.mime_type,
            "data_classification": self.data_classification.value,
            "provenance": self.provenance.value,
            "allowed_roles": sorted(self.allowed_roles),
            "visible_fields": list(self.visible_fields),
            "intensity": self.intensity.value,
            "timeout_seconds": self.timeout_seconds,
            "needs_db": self.needs_db,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class McpPromptSpec:
    """Reusable, versioned prompt template with declared arguments."""

    name: str
    description: str
    server: str
    template: str
    """Dotted path of the pure function rendering the messages."""

    arguments: tuple[PromptArgument, ...] = ()
    allowed_roles: frozenset[str] = frozenset(AGENT_ROLES)
    prompt_version: str = "1.0.0"
    limitations: tuple[str, ...] = ()

    def manifest(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "prompt_version": self.prompt_version,
            "server": self.server,
            "description": self.description,
            "template": self.template,
            "arguments": [
                {
                    "name": argument.name,
                    "description": argument.description,
                    "required": argument.required,
                }
                for argument in self.arguments
            ],
            "allowed_roles": sorted(self.allowed_roles),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class ServerDescriptor:
    """One first-party MCP server (a module that registers exposures)."""

    name: str
    title: str
    description: str
    instructions: str = ""
    transports: tuple[McpTransport, ...] = (McpTransport.STDIO, McpTransport.STREAMABLE_HTTP)
    owner: str = "enzyme-x"
    limitations: tuple[str, ...] = field(default_factory=tuple)


__all__ = [
    "AGENT_ROLES",
    "READ_ONLY_ROLES",
    "WRITE_ROLES",
    "DataClassification",
    "McpPromptSpec",
    "McpResourceSpec",
    "McpToolSpec",
    "McpTransport",
    "PermissionClass",
    "PromptArgument",
    "ProvenanceLevel",
    "ResourceIntensity",
    "ServerDescriptor",
]
