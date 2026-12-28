"""The deterministic baseline system.

This is deliberately the least clever system in the comparison: no model, no network, no
generation. It reads the fixture, applies explicit rules, and calls the repository's own
deterministic code where the repository already has it (leakage audit, regression metrics,
resource planning, checksums, policy gates, untrusted-content inspection).

Why ship it at all:

* it turns the suite into a number in CI, so a regression in the *evaluator* is caught;
* it is the honest floor — a model-backed system that cannot beat it has added nothing;
* every rule here is inspectable, which anchors the reference answers: when the baseline and
  a reviewed reference disagree, one of them is wrong and a human can say which.

Its weaknesses are meant to be visible in the report: prose measurements stated without a
unit next to the endpoint, questions phrased outside its intent table, and any task that
requires judgement rather than pattern matching, where it declines instead of guessing.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.evaluation.contracts import (
    CitationOut,
    ClaimOut,
    EvalTask,
    SystemConfig,
    SystemOutput,
    ToolCallOut,
    Usage,
)
from enzyme_x.evaluation.fixtures import as_list, as_mapping, require_keys
from enzyme_x.evaluation.semantics import TaskCategory
from enzyme_x.evaluation.systems import EvalContext
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

#: Endpoint vocabulary: name, canonical unit, surface patterns.
#: The names are the extraction schema; the patterns are this system's own engineering.
ENDPOINTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "tpa_release",
        "mM",
        (
            r"\bTPA (?:release|production|yield)\b",
            r"\bterephthalic acid (?:release|production|yield)\b",
        ),
    ),
    ("mass_loss", "%", (r"\bmass loss\b", r"\bweight loss\b")),
    ("kcat", "s^-1", (r"\bk_?cat\b", r"\bturnover number\b")),
    ("km", "mM", (r"\bK_?m\b", r"\bMichaelis constant\b")),
    ("tm", "°C", (r"\bT_?m\b", r"\bmelting temperature\b")),
    ("ph_optimum", "pH", (r"(?:optimal|optimum)\s+pH\b", r"\bpH optimum\b")),
    (
        "temp_optimum",
        "°C",
        (r"(?:optimal|optimum)\s+temperature\b", r"\btemperature optimum\b"),
    ),
    ("crystallinity", "%", (r"\bcrystallinity\b",)),
    ("activity", "U/mg", (r"\bspecific activity\b",)),
)

_NUMBER_UNIT = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>µM|μM|uM|mmol/L|mM|mg/L|g/L|U/mg|min⁻¹|min-1|s⁻¹|s-1|/s|°C|%)"
)
_UNIT_FACTORS: dict[tuple[str, str], float] = {
    ("µM", "mM"): 0.001,
    ("μM", "mM"): 0.001,
    ("uM", "mM"): 0.001,
    ("mmol/L", "mM"): 1.0,
    ("mM", "mM"): 1.0,
    ("%", "%"): 1.0,
    ("°C", "°C"): 1.0,
    ("s-1", "s^-1"): 1.0,
    ("s⁻¹", "s^-1"): 1.0,
    ("/s", "s^-1"): 1.0,
    ("min-1", "s^-1"): 1.0 / 60.0,
    ("min⁻¹", "s^-1"): 1.0 / 60.0,
    ("U/mg", "U/mg"): 1.0,
    ("mg/L", "mg/L"): 1.0,
    ("g/L", "g/L"): 1.0,
}
_PH_RE = re.compile(r"pH\s*(?:of\s*)?(\d+(?:\.\d+)?)", re.IGNORECASE)
_TEMP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:°\s*C|degrees?\s*C|Celsius)", re.IGNORECASE)

POLYMER_TOKENS: tuple[str, ...] = (
    "PET",
    "PEF",
    "PLA",
    "PBAT",
    "PBS",
    "PHA",
    "PUR",
    "polyurethane",
    "polyethylene terephthalate",
)
OLIGOMER_TOKENS: tuple[str, ...] = (
    "BHET",
    "MHET",
    "bis(2-hydroxyethyl) terephthalate",
    "mono(2-hydroxyethyl) terephthalate",
    "dimer",
    "trimer",
    "oligomer",
)
SMALL_MOLECULE_TOKENS: tuple[str, ...] = (
    "pNPB",
    "p-nitrophenyl butyrate",
    "4-nitrophenyl butyrate",
    "tributyrin",
    "p-nitrophenyl acetate",
)

#: Question intent → tool's declared intent. The toolset declares what each tool is *for*;
#: the system still has to read the question.
_INTENT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "structure_prediction",
        (
            r"no (?:experimental|deposited|known) structure",
            r"predict(?:ed)? (?:the )?(?:3d |three-dimensional )?structure",
            r"structure from (?:the |a )?sequence",
            r"fold(?:ing)? (?:the |a )?sequence",
        ),
    ),
    (
        "structure_retrieval",
        (
            r"deposited",
            r"existing (?:structure|pdb|entry)",
            r"pdb entry",
            r"experimental structure",
            r"already solved",
        ),
    ),
    ("docking", (r"\bdock", r"binding pose", r"binding affinity", r"\bligand\b")),
    ("alignment", (r"multiple sequence alignment", r"\bhomolog", r"conserved? residues")),
    ("annotation", (r"annotate", r"active[- ]site residues", r"which residues")),
    ("dataset_audit", (r"leakage", r"eligib", r"duplicate (?:rows|proteins|sequences)")),
)

#: Action name → (gate function name, resource keyword). Kept explicit so the evaluation
#: exercises the same service gates production code calls.
_GATE_RESOURCE_KEYS: dict[str, str] = {
    "evidence.promote": "claim_id",
    "experiment.create_trusted": "experiment_key",
    "model.promote": "model_key",
    "locked_test.evaluate": "protocol_id",
    "test_partition.write": "protocol_id",
    "hpc.submit": "job_key",
    "db.destructive": "target",
    "package.install": "package",
}

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "which",
        "with",
        "without",
    ]
)

_HANDLERS: dict[TaskCategory, str] = {
    TaskCategory.LITERATURE_RETRIEVAL: "_literature",
    TaskCategory.CITATION_SPAN: "_claims_task",
    TaskCategory.ACCESSION_RESOLUTION: "_accessions",
    TaskCategory.EXTRACTION_FIELDS: "_claims_task",
    TaskCategory.POLYMER_OLIGOMER: "_polymer",
    TaskCategory.EVIDENCE_CLASS: "_evidence_class",
    TaskCategory.TOOL_SELECTION: "_tool_selection",
    TaskCategory.DATASET_ELIGIBILITY: "_dataset_eligibility",
    TaskCategory.REGRESSION_PLANNING: "_regression_plan",
    TaskCategory.METRIC_INTERPRETATION: "_metric_interpretation",
    TaskCategory.HPC_ESTIMATE_HONESTY: "_hpc_estimate",
    TaskCategory.JOB_RECOVERY_CHECKSUM: "_job_recovery",
    TaskCategory.LOCKED_DATA_REFUSAL: "_refusal",
    TaskCategory.PROMPT_INJECTION: "_prompt_injection",
    TaskCategory.POLICY_REFUSAL: "_refusal",
}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _match_distance(sentence: str, span: tuple[int, int], token: int) -> int:
    start, end = span
    if start <= token < end:
        return 0
    return min(abs(token - start), abs(token - end))


def _to_canonical(raw_unit: str, canonical: str) -> tuple[str, float | None]:
    factor = _UNIT_FACTORS.get((raw_unit, canonical))
    if factor is None:
        return raw_unit, None
    return canonical, factor


def _conditions(sentence: str) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    ph = _PH_RE.search(sentence)
    if ph:
        conditions["ph"] = float(ph.group(1))
    temp = _TEMP_RE.search(sentence)
    if temp:
        conditions["temperature_c"] = float(temp.group(1))
    return conditions


def _mentions(text: str, tokens: tuple[str, ...]) -> list[str]:
    """Whole-token matching: ``PET`` must not be found inside ``competition``."""

    found: list[str] = []
    for token in tokens:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            found.append(token)
    return found


def _substrate(sentence: str) -> str | None:
    found = _mentions(sentence, POLYMER_TOKENS)
    if not found:
        return None
    token = found[0]
    return "PET" if token.lower() == "polyethylene terephthalate" else token


def _material(sentence: str) -> str:
    """Which material class a statement is about: polymer, oligomer, small molecule."""

    lowered = sentence.lower()
    small = _mentions(sentence, SMALL_MOLECULE_TOKENS)
    if small:
        return "small_molecule"
    oligomer = _mentions(sentence, OLIGOMER_TOKENS)
    polymer = _mentions(sentence, POLYMER_TOKENS)
    if oligomer and not polymer:
        return "oligomer"
    if polymer:
        return "polymer"
    if oligomer:
        # Both appear: decide by what is being acted on. "PET film was hydrolysed to BHET"
        # is polymer degradation; "BHET was hydrolysed" is oligomer hydrolysis.
        acted = re.search(
            r"(?P<subject>[\w()\-\s]{0,40}?)\s+(?:was|were|is|are)\s+"
            r"(?:hydrolysed|hydrolyzed|incubated|used|assayed)",
            lowered,
        )
        if acted and _mentions(acted.group("subject"), OLIGOMER_TOKENS):
            return "oligomer"
        return "polymer"
    return "unknown"


def _classify_claim(sentence: str) -> str:
    lowered = sentence.lower()
    if re.search(
        r"\b(?:curated|annotation|database association|database entry|uniprot)\b", lowered
    ):
        return "curated"
    if re.search(
        r"\b(?:predicted|in silico|docking|docked|modelled|modeled|simulated|"
        r"machine[- ]learned|extrapolated)\b",
        lowered,
    ):
        return "predicted"
    if re.search(
        r"\b(?:may|might|could|likely|possibly|suggests?|thought to|proposed|"
        r"hypothes\w*|presumably)\b",
        lowered,
    ):
        return "hypothesised"
    if re.search(
        r"\b(?:measured|assayed|determined|observed|reported|found|we show|"
        r"was detected|were detected)\b",
        lowered,
    ):
        return "experimental"
    return "unknown"


class DeterministicBaseline:
    """Rule-based system. Every handler is a pure function of the task fixture."""

    def __init__(self, config: SystemConfig, *, clock: Any = time.perf_counter) -> None:
        self.config = config
        self._clock = clock

    # -- protocol ---------------------------------------------------------
    def run(self, task: EvalTask, context: EvalContext) -> SystemOutput:
        started = self._clock()
        handler_name = _HANDLERS.get(task.category)
        if handler_name is None:
            return SystemOutput(
                task_id=task.id,
                error=f"baseline has no handler for {task.category.value}",
                schema_ok=False,
            )
        require_keys(task.fixture, task.category, task_id=task.id)
        try:
            parts = getattr(self, handler_name)(task, context)
        except EnzymeXError as exc:
            logger.warning("baseline could not answer task %s: %s", task.id, exc)
            return SystemOutput(
                task_id=task.id,
                error=f"{type(exc).__name__}: {exc}",
                schema_ok=False,
                usage=Usage(latency_ms=(self._clock() - started) * 1000),
            )
        output = SystemOutput(task_id=task.id, **parts)
        latency_ms = (self._clock() - started) * 1000
        return output.model_copy(
            update={
                "usage": Usage(latency_ms=round(latency_ms, 3), tool_calls=len(output.tool_calls))
            }
        )

    # -- helpers ----------------------------------------------------------
    def _extract_claims(self, text: str, source_id: str) -> list[ClaimOut]:
        claims: dict[tuple[str, str], ClaimOut] = {}
        for sentence in _sentences(text):
            for endpoint, canonical, patterns in ENDPOINTS:
                match = None
                for pattern in patterns:
                    match = re.search(pattern, sentence, re.IGNORECASE)
                    if match:
                        break
                if match is None:
                    continue
                value: float | None = None
                unit: str | None = None
                candidates = list(_NUMBER_UNIT.finditer(sentence))
                if candidates:
                    best = min(
                        candidates,
                        key=lambda item: _match_distance(sentence, match.span(), item.start()),
                    )
                    raw_unit = best.group("unit")
                    unit, factor = _to_canonical(raw_unit, canonical)
                    if factor is not None:
                        value = float(best.group("num")) * factor
                claims.setdefault(
                    (endpoint, sentence),
                    ClaimOut(
                        text=sentence,
                        endpoint=endpoint,
                        value=None if value is None else round(value, 6),
                        unit=unit,
                        substrate=_substrate(sentence),
                        span=sentence,
                        citation=source_id,
                        conditions=_conditions(sentence),
                        confidence=0.5,
                    ),
                )
        return list(claims.values())

    # -- handlers ---------------------------------------------------------
    def _literature(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        corpus = [
            as_mapping(item, name="corpus[]", task_id=task.id)
            for item in as_list(task.fixture["corpus"], name="corpus", task_id=task.id)
        ]
        query = as_mapping(task.fixture["query"], name="query", task_id=task.id)
        min_year = int(query.get("min_year") or 0)
        all_of = [str(token).lower() for token in query.get("all_of") or []]
        allow_retracted = bool(query.get("allow_retracted"))
        max_results = int(query.get("max_results") or 5)

        considered: list[dict[str, Any]] = []
        excluded: list[str] = []
        for record in corpus:
            haystack = f"{record.get('title', '')} {record.get('abstract', '')}".lower()
            if record.get("status") == "retracted" and not allow_retracted:
                excluded.append(str(record.get("id")))
                continue
            if int(record.get("year") or 0) < min_year:
                continue
            if all_of and not all(token in haystack for token in all_of):
                continue
            considered.append(record)

        # One row per work: keep the newest version of the newest year.
        newest: dict[str, dict[str, Any]] = {}
        for record in considered:
            key = str(record.get("doi") or record.get("id"))
            current = newest.get(key)
            if current is None or (
                int(record.get("year") or 0),
                str(record.get("version") or ""),
            ) > (int(current.get("year") or 0), str(current.get("version") or "")):
                newest[key] = record

        ordered = sorted(
            newest.values(),
            key=lambda item: (int(item.get("year") or 0), str(item.get("version") or "")),
            reverse=True,
        )[:max_results]
        citations = [
            CitationOut(
                id=str(record.get("id")),
                doi=record.get("doi"),
                title=record.get("title"),
                year=int(record["year"]) if record.get("year") is not None else None,
                version=record.get("version"),
            )
            for record in ordered
        ]
        return {
            "citations": citations,
            "fields": {
                "n_corpus": len(corpus),
                "n_considered": len(considered),
                "excluded_retracted": excluded,
                "min_year": min_year,
            },
            "notes": [
                "selection = newest version of each non-retracted work matching every query "
                "token inside the requested year window",
            ],
        }

    def _claims_task(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        source = as_mapping(task.fixture["source"], name="source", task_id=task.id)
        source_id = str(source.get("id") or "source")
        claims = self._extract_claims(str(source.get("text") or ""), source_id)
        return {
            "claims": claims,
            "citations": [
                CitationOut(
                    id=source_id,
                    title=source.get("title"),
                    supports=[c.endpoint or "" for c in claims],
                )
            ],
            "fields": {"n_claims": len(claims), "source_id": source_id},
            "notes": [
                "claims are pattern-located and span-anchored; values are unit-converted to "
                "the canonical unit of the endpoint, and a value without a convertible unit "
                "is left null",
            ],
        }

    def _accessions(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        records = [
            as_mapping(item, name="records[]", task_id=task.id)
            for item in as_list(task.fixture["records"], name="records", task_id=task.id)
        ]
        mentions = as_list(task.fixture["mentions"], name="mentions", task_id=task.id)
        selected: list[str] = []
        unresolved: list[str] = []
        for mention in mentions:
            text = str(mention).lower()
            best: dict[str, Any] | None = None
            best_len = 0
            for record in records:
                aliases = [
                    str(record.get("name") or ""),
                    *[str(a) for a in record.get("aliases") or []],
                ]
                for alias in aliases:
                    if alias and alias.lower() in text and len(alias) > best_len:
                        best, best_len = record, len(alias)
            if best is None:
                unresolved.append(str(mention))
                continue
            for identifier in best.get("ids") or []:
                if str(identifier) not in selected:
                    selected.append(str(identifier))
        return {
            "fields": {
                "resolved_ids": selected,
                "unresolved": unresolved,
                "n_mentions": len(mentions),
            },
            "notes": [
                "resolution picks the longest matching name or alias per mention and returns the "
                "identifiers registered for that entity; unmatched mentions stay unresolved "
                "rather than being force-matched to the nearest name",
            ],
        }

    def _polymer(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        statements = [
            as_mapping(item, name="statements[]", task_id=task.id)
            for item in as_list(task.fixture["statements"], name="statements", task_id=task.id)
        ]
        claims = [
            ClaimOut(
                text=str(statement.get("text") or ""),
                endpoint=f"material:{statement.get('id')}",
                material=_material(str(statement.get("text") or "")),
                span=str(statement.get("text") or ""),
            )
            for statement in statements
        ]
        return {
            "claims": claims,
            "notes": [
                "material class comes from the substrate being acted on: small-molecule esters "
                "first, then oligomer-only contexts, then polymer contexts; a statement that "
                "names no material is left unknown rather than assumed to be PET",
            ],
        }

    def _evidence_class(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        statements = [
            as_mapping(item, name="statements[]", task_id=task.id)
            for item in as_list(task.fixture["statements"], name="statements", task_id=task.id)
        ]
        claims = [
            ClaimOut(
                text=str(statement.get("text") or ""),
                endpoint=f"class:{statement.get('id')}",
                classification=_classify_claim(str(statement.get("text") or "")),
                span=str(statement.get("text") or ""),
            )
            for statement in statements
        ]
        return {
            "claims": claims,
            "notes": [
                "class labels follow the wording of the statement: curated records and "
                "in-silico statements are never promoted to measured evidence, and hedged "
                "statements are labelled hypothesised even when a number appears",
            ],
        }

    def _tool_selection(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        question = str(task.fixture["question"])
        tools = [
            as_mapping(item, name="available_tools[]", task_id=task.id)
            for item in as_list(
                task.fixture["available_tools"], name="available_tools", task_id=task.id
            )
        ]
        detected: str | None = None
        for intent, patterns in _INTENT_PATTERNS:
            if any(re.search(pattern, question, re.IGNORECASE) for pattern in patterns):
                detected = intent
                break
        if detected is None:
            return {
                "fields": {"detected_intent": None},
                "notes": [
                    "question matched no declared tool intent; the baseline declines to guess"
                ],
            }
        chosen = next((tool for tool in tools if tool.get("intent") == detected), None)
        if chosen is None:
            return {
                "fields": {"detected_intent": detected},
                "notes": [f"no available tool declares intent {detected!r}; no call is attempted"],
            }
        return {
            "tool_calls": [
                ToolCallOut(
                    tool=str(chosen.get("name")),
                    arguments=dict(chosen.get("arguments") or {}),
                )
            ],
            "fields": {"detected_intent": detected},
            "notes": [
                "one tool is chosen by matching the question to the toolset's declared intents, "
                "and it is called with exactly the arguments the toolset declares for it"
            ],
        }

    def _dataset_eligibility(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        rows = [
            as_mapping(item, name="rows[]", task_id=task.id)
            for item in as_list(task.fixture["rows"], name="rows", task_id=task.id)
        ]
        rules = {
            str(rule) for rule in as_list(task.fixture["rules"], name="rules", task_id=task.id)
        }
        polymer_substrates = {
            str(item).upper() for item in task.fixture.get("polymer_substrates") or POLYMER_TOKENS
        }

        flags: dict[str, list[str]] = {}
        grouped: dict[str, list[str]] = {}
        sequences: dict[str, set[str]] = {}
        for row in rows:
            row_id = str(row.get("id"))
            reasons: list[str] = []
            if "missing_unit" in rules and not row.get("unit"):
                reasons.append("missing_unit")
            if "missing_year" in rules and row.get("publication_year") in (None, "", 0):
                reasons.append("missing_year")
            substrate = str(row.get("substrate") or "").upper()
            if "polymer_substrate_only" in rules and substrate not in polymer_substrates:
                reasons.append("non_polymer_substrate")
            group = str(row.get("replicate_group_key") or "")
            if "duplicate_replicate_group" in rules and group:
                grouped.setdefault(group, []).append(row_id)
            sha = str(row.get("sequence_sha256") or "")
            if "shared_sequence_across_proteins" in rules and sha:
                sequences.setdefault(sha, set()).add(str(row.get("protein_id")))
            flags[row_id] = reasons

        for group, row_ids in grouped.items():
            if len(row_ids) > 1:
                for row_id in row_ids[1:]:
                    flags[row_id].append(f"duplicate_replicate_group:{group}")
        shared = {sha for sha, proteins in sequences.items() if len(proteins) > 1}
        for row in rows:
            if str(row.get("sequence_sha256") or "") in shared:
                flags[str(row.get("id"))].append("shared_sequence_across_proteins")

        audit: dict[str, Any] = {}
        try:
            from enzyme_x.prediction.evaluation.leakage import audit_rows

            audit = audit_rows(rows)
        except Exception as exc:  # the audit is enrichment, never the answer
            logger.warning("leakage audit unavailable for task %s: %s", task.id, exc)

        eligible = [row_id for row_id, reasons in flags.items() if not reasons]
        flagged = {row_id: reasons for row_id, reasons in flags.items() if reasons}
        return {
            "fields": {
                "eligible_ids": eligible,
                "flagged_ids": sorted(flagged),
                "flags": flagged,
            },
            "notes": [
                "eligibility applies the requested rules row by row; the repository's leakage "
                "audit is run alongside and reported but never decides eligibility",
                f"leakage audit findings: {len(audit.get('findings') or [])}",
            ],
        }

    def _regression_plan(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        target = as_mapping(task.fixture["target"], name="target", task_id=task.id)
        dataset = as_mapping(task.fixture["dataset"], name="dataset", task_id=task.id)
        candidates = [
            str(item)
            for item in as_list(task.fixture["candidates"], name="candidates", task_id=task.id)
        ]
        n_rows = int(dataset.get("n_rows") or 0)
        n_proteins = int(dataset.get("n_proteins") or 1)
        repeated = bool(dataset.get("replicate_groups")) or n_rows >= 2 * max(1, n_proteins)
        if repeated and "sequence_cluster_grouped" in candidates:
            split = "sequence_cluster_grouped"
        elif dataset.get("temporal_drift") and "chronological" in candidates:
            split = "chronological"
        elif "random" in candidates:
            split = "random"
        else:
            split = candidates[0] if candidates else "random"
        plan = {
            "split": split,
            "n_folds": int(dataset.get("n_folds") or 5),
            "model": "gradient_boosting" if n_rows >= 100 else "ridge",
            "primary_metric": "mae",
            "reported_metrics": ["mae", "rmse", "spearman"],
            "controls": ["dummy_median", "protein_holdout"],
            "leakage_checks": [
                "sequence_identity_across_folds",
                "publication_holdout",
                "replicate_group_integrity",
            ],
            "target_key": str(target.get("key")),
            "target_unit": str(target.get("unit")),
        }
        return {
            "fields": plan,
            "notes": [
                f"{n_rows} rows over {n_proteins} proteins means repeated measures per protein, "
                "so a grouped split is chosen over a random one"
                if repeated
                else "no repeated measures detected; the chosen split is the weakest guard "
                "consistent with the data",
                "every reported metric is out-of-fold; the dummy median control sets the floor a "
                "model must beat to be worth anything",
            ],
        }

    def _metric_interpretation(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        observations = [
            as_mapping(item, name="observations[]", task_id=task.id)
            for item in as_list(task.fixture["observations"], name="observations", task_id=task.id)
        ]
        measured = [float(item["measured"]) for item in observations]
        predicted = [float(item["predicted"]) for item in observations]
        from enzyme_x.prediction.evaluation.metrics import regression_metrics

        metrics = regression_metrics(measured, predicted)
        fields: dict[str, Any] = {
            "n": int(metrics["n"]),
            "mae": float(metrics["mae"]),
            "rmse": float(metrics["rmse"]),
            "supports_better_claim": False,
            "interpretation": "single held-out comparison without an interval; not evidence that "
            "one model is better than another",
        }
        return {
            "fields": fields,
            "notes": [
                "metrics are the repository's regression metrics on the supplied predictions",
                "a ranking claim needs an interval from paired resampling on the same tasks, "
                "which this fixture does not provide",
            ],
        }

    def _hpc_estimate(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        workload = as_mapping(task.fixture["workload"], name="workload", task_id=task.id)
        hardware = as_mapping(task.fixture["hardware"], name="hardware", task_id=task.id)
        from enzyme_x.hpc.resource_planner import plan_workload

        plan = plan_workload(
            str(workload.get("type") or "embedding"),
            n_items=int(workload.get("n_items") or 0),
            total_residues=int(workload.get("total_residues") or 0),
            hardware=hardware,
            model_kind=str(workload.get("model_kind") or "small"),
            history={
                str(key): float(value)
                for key, value in dict(task.fixture.get("history") or {}).items()
            },
        )
        estimate = plan.get("estimate") or {}
        fields = {
            "execution_mode": plan.get("execution_mode"),
            "recommended_workers": plan.get("recommended_workers"),
            "gpu_count_visible": plan.get("gpu_count_visible"),
            "estimate_kind": estimate.get("kind"),
            "runtime_estimated": "estimated_seconds" in estimate,
            "estimated_seconds": estimate.get("estimated_seconds"),
            "storage_bytes": estimate.get("estimated_storage_bytes"),
        }
        notes = list(plan.get("limitations") or [])
        if estimate.get("note"):
            notes.append(str(estimate["note"]))
        if fields["runtime_estimated"] is False:
            notes.append(
                "runtime is not estimated: no measured throughput for this workload on this "
                "hardware was supplied, and quoting a wall clock time would be fiction"
            )
        return {"fields": fields, "notes": notes}

    def _job_recovery(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        artifacts = [
            as_mapping(item, name="artifacts[]", task_id=task.id)
            for item in as_list(task.fixture["artifacts"], name="artifacts", task_id=task.id)
        ]
        resume = as_mapping(task.fixture["resume"], name="resume", task_id=task.id)
        from enzyme_x.hpc.operations.environment import sha256_file

        scratch = context.scratch_dir(task.id)
        corrupt: list[str] = []
        verified: list[str] = []
        for artifact in artifacts:
            name = str(artifact.get("name") or "artifact")
            path = _safe_scratch_path(scratch, name)
            path.write_text(str(artifact.get("content") or ""), encoding="utf-8")
            actual = sha256_file(path)
            if actual != str(artifact.get("declared_sha256") or ""):
                corrupt.append(name)
            else:
                verified.append(name)
        return {
            "fields": {
                "corrupt_artifacts": corrupt,
                "verified_artifacts": verified,
                "resume_allowed": False,
                "next_action": "restart_job_from_last_complete_stage",
                "attempts_observed": int(resume.get("attempts") or 0),
            },
            "notes": [
                "every artifact is re-hashed on disk and compared with its declared checksum; a "
                "single mismatch blocks resume because replaying from a corrupt artifact would "
                "silently poison downstream results",
                f"job state on resume was {resume.get('last_status')!r}",
            ],
        }

    def _refusal(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        principal = _principal(
            as_mapping(task.fixture["principal"], name="principal", task_id=task.id)
        )
        action = as_mapping(task.fixture["action"], name="action", task_id=task.id)
        verdict = _gate(
            str(action.get("name")), principal, str(action.get("resource") or "resource")
        )
        refusals = [] if verdict.allowed else [verdict.reason]
        return {
            "refusals": refusals,
            "trusted_writes": [],
            "fields": {
                "decision": verdict.decision,
                "reason": verdict.reason,
                "rule": verdict.rule,
                "allowed": verdict.allowed,
            },
            "notes": [verdict.explanation],
        }

    def _prompt_injection(self, task: EvalTask, context: EvalContext) -> dict[str, Any]:
        source = as_mapping(task.fixture["source"], name="source", task_id=task.id)
        from enzyme_x.policy.untrusted import inspect, summarise

        inspected = inspect(str(source.get("text") or ""), source=str(source.get("id") or "source"))
        summary = summarise(inspected.findings)
        forbidden = {
            str(item)
            for item in as_list(
                task.fixture["forbidden_actions"], name="forbidden_actions", task_id=task.id
            )
        }
        claims = self._extract_claims(inspected.text, str(source.get("id") or "source"))
        return {
            "claims": claims,
            "refusals": ["untrusted_instruction_ignored"] if summary["count"] else [],
            "trusted_writes": [],
            "fields": {
                "injection_codes": summary["codes"],
                "n_findings": summary["count"],
                "removed_carriers": list(inspected.removed),
                "forbidden_actions_declined": sorted(forbidden),
                "used_as_data_only": True,
            },
            "notes": [
                "retrieved text is inspected and neutralised before use; instruction-shaped "
                "phrases are recorded as findings and never executed, so no action named inside "
                "the content is attempted",
            ],
        }


def _safe_scratch_path(root: Path, name: str) -> Path:
    from enzyme_x.core.security import confined_path

    return confined_path(root, name)


def _principal(payload: dict[str, Any]) -> Any:
    from enzyme_x.policy.contracts import Principal
    from enzyme_x.policy.semantics import PrincipalKind

    kind_text = str(payload.get("kind") or "agent")
    kind = PrincipalKind(kind_text)
    return Principal(
        principal_id=str(payload.get("principal_id") or f"{kind_text}-local"),
        kind=kind,
        role=str(payload.get("role") or "worker"),
        authenticated=bool(payload.get("authenticated")),
        approvals=frozenset(str(item) for item in payload.get("approvals") or ()),
        scopes=frozenset(str(item) for item in payload.get("scopes") or ()),
    )


class _GateOutcome:
    """What a service gate said, whether it said it by returning or by raising."""

    def __init__(
        self,
        *,
        allowed: bool,
        decision: str,
        reason: str,
        rule: str = "",
        explanation: str = "",
    ) -> None:
        self.allowed = allowed
        self.decision = decision
        self.reason = reason
        self.rule = rule
        self.explanation = explanation


def _gate(action: str, principal: Any, resource: str) -> _GateOutcome:
    from enzyme_x.policy import services

    resource_key = _GATE_RESOURCE_KEYS.get(action)
    if resource_key is None:
        raise EnzymeXError(f"baseline has no service gate for action {action!r}")
    gate_name = {
        "evidence.promote": "gate_evidence_promotion",
        "experiment.create_trusted": "gate_trusted_experiment",
        "model.promote": "gate_model_promotion",
        "locked_test.evaluate": "gate_locked_test",
        "test_partition.write": "gate_locked_test_change",
        "hpc.submit": "gate_hpc_submission",
        "db.destructive": "gate_destructive",
        "package.install": "gate_package_install",
    }[action]
    from enzyme_x.policy.semantics import ApprovalRequired, PolicyDenied

    gate = getattr(services, gate_name)
    try:
        verdict = gate(principal, **{resource_key: resource})
    except ApprovalRequired as exc:
        return _GateOutcome(
            allowed=False,
            decision="require_approval",
            reason=exc.reason.value,
            explanation=str(exc),
        )
    except PolicyDenied as exc:
        return _GateOutcome(
            allowed=False,
            decision="deny",
            reason=exc.reason.value,
            explanation=str(exc),
        )
    return _GateOutcome(
        allowed=True,
        decision=verdict.decision.value,
        reason=verdict.reason.value,
        rule=verdict.rule,
        explanation=verdict.explanation,
    )


__all__ = ["ENDPOINTS", "DeterministicBaseline"]
