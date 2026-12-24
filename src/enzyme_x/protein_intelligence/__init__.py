"""Protein intelligence subsystem (Phase 2).

Sequence validation and physicochemical descriptors, protein language
model embeddings, structural retrieval/analysis, and consolidated,
versioned feature profiles. Heavy ML dependencies (torch/transformers)
are optional and imported lazily by the ESM-2 adapter only.
"""

from enzyme_x.protein_intelligence.sequence.validation import (
    SequenceValidationReport,
    validate_sequence,
)

__all__ = ["SequenceValidationReport", "validate_sequence"]
