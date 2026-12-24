"""Feature registry (Phase 2 §9).

Every descriptor declares name, category, data type, description, origin,
unit, extraction method, version, missing-value behaviour, validity
conditions, and limitations. Categories keep sequence descriptors,
embeddings, structural data, and experimental annotations distinct.
"""

from __future__ import annotations

from enzyme_x.core.enums import FeatureCategory
from enzyme_x.core.schemas import NormalizedModel

FEATURE_REGISTRY_VERSION = "1.0.0"


class FeatureDefinition(NormalizedModel):
    name: str
    category: FeatureCategory
    dtype: str = "float"
    description: str
    origin: str = "sequence_derived"
    unit: str | None = None
    extraction_method: str
    version: str = FEATURE_REGISTRY_VERSION
    missing_value_behavior: str = "null (never imputed or zero-filled)"
    validity_conditions: str = "standard amino-acid sequence passing validation"
    limitations: str = ""


def _seq(
    name: str, description: str, *, unit: str | None = None, method: str, limitations: str = ""
) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        category=FeatureCategory.SEQUENCE_DESCRIPTOR,
        description=description,
        unit=unit,
        extraction_method=method,
        limitations=limitations or "Sequence-derived descriptor; not an experimental measurement.",
    )


_STDLIB_METHOD = "Direct residue counting on the normalized sequence"
_BIOPYTHON_METHOD = "Biopython ProtParam (ProteinAnalysis)"

_DEFINITIONS: list[FeatureDefinition] = [
    _seq(
        "sequence_length",
        "Number of residues in the normalized sequence.",
        unit="residues",
        method=_STDLIB_METHOD,
    ),
    _seq(
        "fraction_hydrophobic",
        "Fraction of hydrophobic residues (A,V,I,L,M,F,W,Y).",
        method=_STDLIB_METHOD,
    ),
    _seq("fraction_charged", "Fraction of charged residues (D,E,K,R,H).", method=_STDLIB_METHOD),
    _seq(
        "fraction_positive",
        "Fraction of positively charged residues (K,R,H).",
        method=_STDLIB_METHOD,
    ),
    _seq(
        "fraction_negative", "Fraction of negatively charged residues (D,E).", method=_STDLIB_METHOD
    ),
    _seq("fraction_aromatic", "Fraction of aromatic residues (F,W,Y).", method=_STDLIB_METHOD),
    _seq("fraction_polar", "Fraction of polar residues (S,T,N,Q,C,Y).", method=_STDLIB_METHOD),
    _seq(
        "fraction_nonpolar",
        "Fraction of nonpolar residues (A,V,I,L,M,F,W,P,G).",
        method=_STDLIB_METHOD,
    ),
    _seq("fraction_proline", "Fraction of proline residues.", method=_STDLIB_METHOD),
    _seq("fraction_glycine", "Fraction of glycine residues.", method=_STDLIB_METHOD),
    _seq("fraction_cysteine", "Fraction of cysteine residues.", method=_STDLIB_METHOD),
    _seq("fraction_histidine", "Fraction of histidine residues.", method=_STDLIB_METHOD),
    _seq(
        "distinct_residue_count",
        "Number of distinct residue symbols observed.",
        unit="count",
        method=_STDLIB_METHOD,
    ),
    _seq(
        "sequence_entropy",
        "Shannon entropy of the residue distribution.",
        unit="nats",
        method="Shannon entropy over residue frequencies",
        limitations="Distribution statistic only; not a functional annotation.",
    ),
    _seq(
        "compression_ratio",
        "zlib-compressed length / raw length of the normalized sequence.",
        method="zlib compression ratio (complexity proxy)",
        limitations="Crude complexity proxy dependent on the compression algorithm.",
    ),
    _seq(
        "low_complexity_fraction",
        "Fraction of residues in 12-residue windows containing <=3 distinct residues.",
        method="Sliding-window distinct-residue heuristic",
    ),
    _seq(
        "molecular_weight",
        "Theoretical molecular weight of the sequence.",
        unit="Da",
        method=_BIOPYTHON_METHOD,
        limitations=(
            "Theoretical value; excludes post-translational modifications and prosthetic groups."
        ),
    ),
    _seq(
        "theoretical_pi",
        "Theoretical isoelectric point.",
        unit="pH",
        method=_BIOPYTHON_METHOD,
        limitations=(
            "Theoretical pI is not an experimentally measured pI; ignores PTMs and environment."
        ),
    ),
    _seq(
        "gravy",
        "Grand average of hydropathy (Kyte-Doolittle).",
        method=_BIOPYTHON_METHOD,
        limitations="Sequence-derived hydrophobicity; not experimental solubility.",
    ),
    _seq(
        "instability_index",
        "Guruprasad instability index.",
        method=_BIOPYTHON_METHOD,
        limitations="Statistical stability predictor; not proof of real-world stability.",
    ),
    _seq(
        "aromaticity",
        "Relative frequency of aromatic residues (F+W+Y)/length.",
        method=_BIOPYTHON_METHOD,
    ),
    _seq(
        "extinction_coefficient_reduced",
        "Molar extinction coefficient at 280 nm assuming all cysteines reduced.",
        unit="M^-1 cm^-1",
        method=_BIOPYTHON_METHOD,
    ),
    _seq(
        "extinction_coefficient_oxidized",
        (
            "Molar extinction coefficient at 280 nm assuming all cysteines oxidized "
            "(disulfide-bonded)."
        ),
        unit="M^-1 cm^-1",
        method=_BIOPYTHON_METHOD,
    ),
    FeatureDefinition(
        name="mean_plddt",
        category=FeatureCategory.STRUCTURAL_CONFIDENCE,
        description="Mean per-residue pLDDT of a predicted (AlphaFold) model.",
        unit="pLDDT (0-100)",
        extraction_method="AlphaFold confidence JSON / B-factor column of predicted model",
        origin="alphafold_db",
        limitations=(
            "pLDDT is model confidence, not experimental B-factor, resolution, "
            "activity, or stability."
        ),
    ),
    FeatureDefinition(
        name="structure_coverage",
        category=FeatureCategory.STRUCTURAL_DESCRIPTOR,
        description="Fraction of the protein sequence resolved/mapped in a structure.",
        extraction_method="Pairwise sequence alignment residue mapping",
        origin="structure_mapping",
        validity_conditions="Requires a parsed structure file and the target sequence",
        limitations=(
            "Coverage of the modeled region only; unresolved regions are reported separately."
        ),
    ),
    FeatureDefinition(
        name="embedding_pooled",
        category=FeatureCategory.PROTEIN_EMBEDDING,
        dtype="float32 vector",
        description=(
            "Pooled protein language model embedding (see embedding record metadata for "
            "model/revision/layer/pooling)."
        ),
        extraction_method="Mean pooling over residue tokens (special/padding tokens excluded)",
        origin="protein_language_model",
        validity_conditions=(
            "Requires the named model revision; dimensions are model-specific "
            "and not interchangeable across models"
        ),
        limitations=(
            "Embeddings are numerical representations, not experimental activities; "
            "similarity does not prove identical function."
        ),
    ),
]

for _aa in "ACDEFGHIKLMNPQRSTVWY":
    _DEFINITIONS.append(
        _seq(
            f"aa_fraction_{_aa.lower()}",
            f"Relative frequency of {_aa} in the normalized sequence.",
            method=_STDLIB_METHOD,
        )
    )

FEATURE_REGISTRY: dict[str, FeatureDefinition] = {d.name: d for d in _DEFINITIONS}


def get_feature_definition(name: str) -> FeatureDefinition | None:
    return FEATURE_REGISTRY.get(name)


def definitions_for_category(category: FeatureCategory) -> list[FeatureDefinition]:
    return [d for d in FEATURE_REGISTRY.values() if d.category is category]
