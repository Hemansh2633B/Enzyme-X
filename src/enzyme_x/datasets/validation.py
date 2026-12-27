"""Dataset/record validation.

Validation never invents data: problems are reported, missing values stay
missing, and original reported units are required to be preserved.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from enzyme_x.core.identifiers import sequence_length, validate_sequence
from enzyme_x.core.schemas import ExperimentRecord, ProteinRecord


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    records_checked: int = 0

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.valid = False

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump()


def validate_protein_record(record: ProteinRecord) -> ValidationReport:
    report = ValidationReport(records_checked=1)
    for problem in validate_sequence(record.sequence):
        report.add_error(f"protein {record.source_id or record.name}: {problem}")
    computed = sequence_length(record.sequence)
    reported = record.raw_payload.get("length") if isinstance(record.raw_payload, dict) else None
    if computed is not None and reported is not None:
        try:
            if int(reported) != computed:
                report.add_warning(
                    f"protein {record.source_id}: reported length {reported} "
                    f"differs from sequence length {computed}"
                )
        except (TypeError, ValueError):
            pass
    if record.sequence and record.sequence_md5:
        from enzyme_x.core.identifiers import sequence_md5

        if sequence_md5(record.sequence) != record.sequence_md5:
            report.add_warning(f"protein {record.source_id}: sequence_md5 does not match sequence")
    if not record.name and not record.source_id and not record.uniprot_accession:
        report.add_error("protein record has no name, source id, or accession")
    return report


def validate_experiment_record(record: ExperimentRecord) -> ValidationReport:
    report = ValidationReport(records_checked=1)
    label = record.source_record_id or record.endpoint
    if not record.endpoint:
        report.add_error(f"experiment {label}: missing endpoint")
    if record.value is None and not record.value_text:
        report.add_warning(f"experiment {label}: no numeric or textual value reported")
    if record.value is not None and not record.unit:
        report.add_warning(
            f"experiment {label}: numeric value without a unit (unit kept as unknown, not guessed)"
        )
    if record.ph is not None and not (0 <= record.ph <= 14):
        report.add_error(f"experiment {label}: pH {record.ph} outside 0-14")
    if record.temperature_c is not None and not (-50 <= record.temperature_c <= 200):
        report.add_warning(f"experiment {label}: unusual temperature_c {record.temperature_c}")
    if record.uncertainty_value is not None and record.uncertainty_value < 0:
        report.add_error(
            f"experiment {label}: negative uncertainty_value {record.uncertainty_value}"
        )
    if record.replicate_n is not None and record.replicate_n < 0:
        report.add_error(f"experiment {label}: negative replicate_n {record.replicate_n}")
    if record.value_is_digitized:
        report.add_warning(
            f"experiment {label}: value was digitized from a figure — "
            "treat as lower-precision evidence"
        )
    if record.material_category.value == "oligomer" and (
        record.substrate_abbreviation in {"PET", "PEF"}
    ):
        report.add_warning(
            f"experiment {label}: oligomer material for substrate "
            f"{record.substrate_abbreviation} — keep distinct from polymer evidence"
        )
    return report


def validate_protein_records(records: list[ProteinRecord]) -> ValidationReport:
    report = ValidationReport(records_checked=len(records))
    for record in records:
        sub = validate_protein_record(record)
        report.errors.extend(sub.errors)
        report.warnings.extend(sub.warnings)
    report.valid = not report.errors
    return report


def validate_experiment_records(records: list[ExperimentRecord]) -> ValidationReport:
    report = ValidationReport(records_checked=len(records))
    for record in records:
        sub = validate_experiment_record(record)
        report.errors.extend(sub.errors)
        report.warnings.extend(sub.warnings)
    report.valid = not report.errors
    return report
