"""Provider discovery and configuration.

Canonical providers are configured by default; optional ones must be named
explicitly (and carry their credentials). A provider whose required setting is
missing is *skipped with a reason*, never silently degraded: a search that did
not consult Europe PMC says so.
"""

from __future__ import annotations

import httpx
from pydantic import Field

from enzyme_x.config import Settings, get_settings
from enzyme_x.literature.providers.base import LiteratureProvider, ProviderCapabilities
from enzyme_x.literature.providers.crossref import CrossrefProvider
from enzyme_x.literature.providers.europepmc import EuropePMCProvider
from enzyme_x.literature.providers.openalex import OpenAlexProvider
from enzyme_x.literature.providers.pubmed import PubMedProvider
from enzyme_x.literature.providers.semantic_scholar import SemanticScholarProvider
from enzyme_x.literature.providers.unpaywall import UnpaywallProvider
from enzyme_x.literature.records import LiteratureModel

PROVIDER_CLASSES: dict[str, type[LiteratureProvider]] = {
    "europe_pmc": EuropePMCProvider,
    "crossref": CrossrefProvider,
    "openalex": OpenAlexProvider,
    "pubmed": PubMedProvider,
    "unpaywall": UnpaywallProvider,
    "semantic_scholar": SemanticScholarProvider,
}

CANONICAL_PROVIDERS: tuple[str, ...] = ("europe_pmc", "crossref", "openalex", "pubmed")
OPTIONAL_PROVIDERS: tuple[str, ...] = ("unpaywall", "semantic_scholar")


class ProviderStatus(LiteratureModel):
    """One provider's configuration state, safe to show an operator."""

    name: str
    enabled: bool
    kind: str
    capabilities: dict[str, bool] = Field(default_factory=dict)
    reason: str | None = None
    requires: list[str] = Field(default_factory=list)


class ProviderSet:
    """The providers a search may consult, plus why others were skipped."""

    def __init__(
        self,
        providers: list[LiteratureProvider],
        skipped: list[ProviderStatus] | None = None,
    ) -> None:
        self.providers = providers
        self.skipped = skipped or []

    @property
    def names(self) -> list[str]:
        return [provider.name for provider in self.providers]

    def get(self, name: str) -> LiteratureProvider | None:
        for provider in self.providers:
            if provider.name == name:
                return provider
        return None

    async def close(self) -> None:
        for provider in self.providers:
            await provider.close()

    def statuses(self) -> list[ProviderStatus]:
        return [
            ProviderStatus(
                name=provider.name,
                enabled=True,
                kind="optional" if provider.name in OPTIONAL_PROVIDERS else "canonical",
                capabilities=provider.capabilities.model_dump(exclude={"notes"}),
                requires=list(provider.requires),
            )
            for provider in self.providers
        ] + self.skipped


def _configured_names(settings: Settings) -> list[str]:
    raw = getattr(settings, "literature_providers", None) or ",".join(CANONICAL_PROVIDERS)
    names = [item.strip().lower() for item in str(raw).split(",") if item.strip()]
    optional_raw = getattr(settings, "literature_optional_providers", None) or ""
    names.extend(item.strip().lower() for item in str(optional_raw).split(",") if item.strip())
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return seen


def _missing_requirements(
    provider_class: type[LiteratureProvider], settings: Settings
) -> list[str]:
    missing: list[str] = []
    for attribute in provider_class.requires:
        if not getattr(settings, attribute, None):
            missing.append(f"ENZYME_X_{attribute.upper()}")
    return missing


def build_providers(
    settings: Settings | None = None,
    *,
    enabled: list[str] | None = None,
    overrides: dict[str, LiteratureProvider] | None = None,
    transports: dict[str, httpx.AsyncBaseTransport] | None = None,
) -> ProviderSet:
    """Construct the enabled providers; report the ones that cannot run."""
    effective = settings or get_settings()
    names = enabled if enabled is not None else _configured_names(effective)
    providers: list[LiteratureProvider] = []
    skipped: list[ProviderStatus] = []
    for name in names:
        if overrides and name in overrides:
            providers.append(overrides[name])
            continue
        provider_class = PROVIDER_CLASSES.get(name)
        if provider_class is None:
            skipped.append(
                ProviderStatus(name=name, enabled=False, kind="unknown", reason="unknown provider")
            )
            continue
        missing = _missing_requirements(provider_class, effective)
        if missing:
            skipped.append(
                ProviderStatus(
                    name=name,
                    enabled=False,
                    kind="optional" if name in OPTIONAL_PROVIDERS else "canonical",
                    reason="missing configuration: " + ", ".join(missing),
                    requires=[f"ENZYME_X_{item.upper()}" for item in provider_class.requires],
                )
            )
            continue
        transport = (transports or {}).get(name)
        providers.append(provider_class(settings=effective, transport=transport))
    return ProviderSet(providers, skipped)


def provider_capabilities(name: str) -> ProviderCapabilities:
    """Static capabilities, available without constructing a provider."""
    provider_class = PROVIDER_CLASSES.get(name)
    return provider_class.capabilities if provider_class else ProviderCapabilities()


__all__ = [
    "CANONICAL_PROVIDERS",
    "OPTIONAL_PROVIDERS",
    "PROVIDER_CLASSES",
    "ProviderSet",
    "ProviderStatus",
    "build_providers",
    "provider_capabilities",
]
