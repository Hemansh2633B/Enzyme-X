"""Optional LLM evidence extraction interface.

Design constraints (prompt §8):

* Works against any OpenAI-compatible local endpoint (Ollama, vLLM,
  llama.cpp, ...); no paid API and no hardcoded model.
* The application is fully functional with the LLM disabled — this is the
  default. ``LLMExtractor.from_settings`` returns ``None`` when no endpoint
  and model are configured.
* Output must validate against :class:`ExtractedClaim`; claims without a
  supporting source text are dropped, never repaired by guessing.
* LLM claims are always ``extraction_method="llm"``, review-status
  ``pending``, and ``experimental_validation=False`` — a model can never
  manufacture experimental ground truth or citations.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.enums import EvidenceType, ExtractionMethod, TransformationVersion
from enzyme_x.core.exceptions import ExtractionError
from enzyme_x.core.schemas import ExperimentRecord, ProteinRecord, PublicationRecord
from enzyme_x.extraction.base import EvidenceExtractor
from enzyme_x.extraction.schemas import ExtractedClaim
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You extract structured scientific claims about plastic-degrading enzymes "
    "from the supplied source text. Respond with JSON only: an object with a "
    '"claims" list. Each claim must include claim_type, substrate (or null), '
    "content (object describing the assertion), and extracted_text (the exact "
    "supporting text, copied verbatim). Never invent measurements, units, "
    "conditions, DOIs, or citations that are not in the source text. If the "
    "text does not support a claim, omit it. Do not mark anything as "
    "experimentally validated."
)


class LLMExtractor(EvidenceExtractor):
    """Structured extraction via an OpenAI-compatible chat endpoint."""

    method_name = ExtractionMethod.LLM.value

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.extra_headers = extra_headers or {}
        self.timeout = timeout
        self._transport = transport
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> LLMExtractor | None:
        """Return an extractor when configured, else ``None`` (disabled)."""
        effective = settings or get_settings()
        if not effective.llm_enabled:
            logger.info("LLM extraction disabled (no ENZYME_X_LLM_BASE_URL/MODEL set)")
            return None
        headers = effective.llm_headers()
        if effective.llm_api_key:
            headers.setdefault("Authorization", f"Bearer {effective.llm_api_key}")
        return cls(
            base_url=effective.llm_base_url or "",
            model=effective.llm_model or "",
            api_key=effective.llm_api_key,
            extra_headers=headers,
            timeout=max(effective.request_timeout, 30.0),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)

    async def extract_from_text_async(
        self,
        text: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> list[ExtractedClaim]:
        if not self.enabled:
            raise ExtractionError("LLM extraction is not configured (no endpoint/model)")
        if not text.strip():
            return []
        ctx = context or {}
        user_prompt = (
            f"Context (identifiers only, do not invent others): {json.dumps(ctx, default=str)}\n\n"
            f"Source text:\n{text[:12000]}"
        )
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json", **self.extra_headers}
        try:
            if self._client is not None:
                response = await self._client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
            else:
                async with httpx.AsyncClient(
                    timeout=self.timeout, transport=self._transport
                ) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions", json=payload, headers=headers
                    )
        except httpx.HTTPError as exc:
            raise ExtractionError(f"LLM endpoint request failed: {exc}") from exc
        if response.status_code >= 400:
            raise ExtractionError(
                f"LLM endpoint returned HTTP {response.status_code}: {response.text[:300]!r}"
            )
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ExtractionError(f"could not parse LLM response: {exc}") from exc

        raw_claims = parsed.get("claims") if isinstance(parsed, dict) else None
        if not isinstance(raw_claims, list):
            raise ExtractionError("LLM response did not contain a 'claims' list")

        claims: list[ExtractedClaim] = []
        ctx_text_lower = text.lower()
        for raw in raw_claims:
            if not isinstance(raw, dict):
                continue
            extracted_text = raw.get("extracted_text")
            # Every claim must be anchored in the supplied source text.
            if not extracted_text or str(extracted_text).strip().lower() not in ctx_text_lower:
                logger.warning("dropping LLM claim without verbatim source support")
                continue
            try:
                claim = ExtractedClaim.model_validate(
                    {
                        **raw,
                        "protein_source_id": ctx.get("protein_source_id"),
                        "protein_uniprot_accession": ctx.get("protein_uniprot_accession"),
                        "publication_doi": ctx.get("publication_doi"),
                        "source_database": ctx.get("source_database", "unknown"),
                        "source_record_id": ctx.get("source_record_id"),
                        "source_url": ctx.get("source_url"),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - invalid model output is dropped
                logger.warning("dropping invalid LLM claim: %s", exc)
                continue
            claim.extraction_method = ExtractionMethod.LLM.value
            claim.review_status = "pending"
            claim.experimental_validation = False
            if claim.evidence_type == EvidenceType.EXPERIMENTAL.value:
                claim.evidence_type = EvidenceType.LITERATURE_ASSERTION.value
            claims.append(claim)
        return claims

    # Synchronous extractors are intentionally unsupported for the LLM path:
    # the research coordinator calls extract_from_text_async explicitly.
    def extract_from_protein(self, protein: ProteinRecord) -> list[ExtractedClaim]:
        raise ExtractionError(
            "LLMExtractor requires async text extraction; use extract_from_text_async"
        )

    def extract_from_publication(
        self,
        publication: PublicationRecord,
        *,
        protein: ProteinRecord | None = None,
    ) -> list[ExtractedClaim]:
        raise ExtractionError(
            "LLMExtractor requires async text extraction; use extract_from_text_async"
        )

    def extract_from_experiment(self, experiment: ExperimentRecord) -> list[ExtractedClaim]:
        raise ExtractionError(
            "LLMExtractor requires async text extraction; use extract_from_text_async"
        )

    def transformation_version(self) -> str:
        return TransformationVersion.LLM_EVIDENCE.value
