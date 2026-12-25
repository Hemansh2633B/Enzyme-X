"""Strict structured-output schemas for agents (Phase 4 §4).

Every model config forbids extra fields: unknown keys are a validation
failure, never silently accepted. Free-form model output can therefore
never become a database instruction — only validated instances of these
schemas cross the agent boundary, and even then only through the
verification/governance pipeline.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QuerySpec(StrictModel):
    query: str
    rationale: str = ""


class ResearcherPlanOutput(StrictModel):
    queries: list[QuerySpec] = Field(default_factory=list)


class ExtractedCandidate(StrictModel):
    """One LLM-extracted candidate claim (pre-verification)."""

    protein_uniprot_accession: str | None = None
    protein_name: str | None = None
    substrate: str | None = None
    material_category: str | None = None
    endpoint: str | None = None
    value: float | None = None
    value_text: str | None = None
    unit: str | None = None
    temperature_c: float | None = None
    ph: float | None = None
    duration_value: float | None = None
    duration_unit: str | None = None
    enzyme_concentration_value: float | None = None
    enzyme_concentration_unit: str | None = None
    assay_method: str | None = None
    degradation_products: list[str] = Field(default_factory=list)
    claim_type: str = "substrate_activity"
    evidence_type: str = "literature_assertion"
    extracted_text: str | None = None
    confidence: float | None = None


class ExtractionOutput(StrictModel):
    claims: list[ExtractedCandidate] = Field(default_factory=list)


class CriticFlag(StrictModel):
    claim_index: int | None = None
    category: str
    severity: str = "medium"
    message: str = ""


class CriticOutput(StrictModel):
    flags: list[CriticFlag] = Field(default_factory=list)


class AuditorDecision(StrictModel):
    claim_index: int
    eligible: bool
    reasons: list[str] = Field(default_factory=list)


class AuditorOutput(StrictModel):
    decisions: list[AuditorDecision] = Field(default_factory=list)


class ProteinContextOutput(StrictModel):
    protein_id: str | None = None
    resolved: bool = False
    sequence_available: bool = False
    descriptors_available: bool = False
    embedding_models: list[str] = Field(default_factory=list)
    structure_count: int = 0
    experiment_count: int = 0
    notes: list[str] = Field(default_factory=list)


class PredictorFinding(StrictModel):
    category: str
    message: str = ""
    related_ids: list[str] = Field(default_factory=list)


class PredictorOutput(StrictModel):
    findings: list[PredictorFinding] = Field(default_factory=list)


class ProposedQuestion(StrictModel):
    question: str
    objective: str = ""
    success_criteria: str = ""


class QuestionGenerationOutput(StrictModel):
    questions: list[ProposedQuestion] = Field(default_factory=list)


class SynthesisOutput(StrictModel):
    findings: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    outstanding_questions: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
