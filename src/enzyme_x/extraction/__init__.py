"""Structured scientific evidence extraction.

Two extractors are provided:

* :class:`DeterministicExtractor` — rule-based, fully offline, produces
  curated/literature-assertion claims (and experimental claims only from
  structured assay measurements).
* :class:`LLMExtractor` — optional OpenAI-compatible local-model interface.
  Disabled by default; its claims are always machine-extracted, pending
  review, and never experimental ground truth.
"""

from enzyme_x.extraction.base import EvidenceExtractor
from enzyme_x.extraction.deterministic import DeterministicExtractor
from enzyme_x.extraction.llm import LLMExtractor
from enzyme_x.extraction.schemas import ExtractedClaim

__all__ = [
    "DeterministicExtractor",
    "EvidenceExtractor",
    "ExtractedClaim",
    "LLMExtractor",
]
