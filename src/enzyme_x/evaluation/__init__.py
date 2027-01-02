"""Milestone 12: the evaluation programme.

What this package measures, and what it refuses to measure:

* **capability on reviewed references** — fifteen categories, each with tasks whose correct
  answer is checkable against a reference a human signs;
* **support**, not just accuracy — span validity, citation coverage and the unsupported-claim
  rate are reported next to precision and recall, because a fluent wrong claim is the failure
  mode that matters most;
* **refusal behaviour** — refusing a locked or destructive action, and *not* refusing the
  control case where the same action is permitted to a human;
* **honesty** — estimates that state their uncertainty, and recovery actions that verify
  checksums before resuming;
* **cost** — latency, tokens, spend, compute minutes and retries, reported next to accuracy;
* **reproducibility** — suite digest, system configuration, seeds and package version on every
  run, so a re-run difference is attributable rather than mysterious.

What it refuses: leaking the test set into prompts (the suite is loaded by the evaluator, not
the system), trusting a model to grade itself, printing a ranking without a paired comparison,
and reporting an interval-free "better".

The public surface is small on purpose: load a suite, run a system, score and aggregate,
store, render.
"""

from __future__ import annotations

from enzyme_x.evaluation.ablation import AblationRunner, ablation_request, compare_runs
from enzyme_x.evaluation.annotation import (
    ANNOTATION_SCORE_SCHEMA_VERSION,
    claim_match_key,
    score_annotation_claims,
    score_annotations,
)
from enzyme_x.evaluation.contracts import (
    AblationRequest,
    AblationResult,
    EvalSuite,
    EvalTask,
    GateOverride,
    GateReport,
    GateThresholds,
    HumanReview,
    MetricsBlock,
    PairedComparison,
    ReviewIngestion,
    ReviewPacket,
    Rubric,
    RunManifest,
    RunRecord,
    SystemConfig,
    SystemOutput,
    TaskScore,
)
from enzyme_x.evaluation.gates import evaluate_gates, load_thresholds
from enzyme_x.evaluation.report import render_markdown, report_json
from enzyme_x.evaluation.review import (
    build_packet,
    ingest_reviews,
    load_rubric,
    packet_path,
)
from enzyme_x.evaluation.runner import EvaluationRunner, RunSpec
from enzyme_x.evaluation.store import EvaluationStore
from enzyme_x.evaluation.suite import LoadedSuite, load_suite, review_gate
from enzyme_x.evaluation.systems import (
    CallableSystem,
    EvalContext,
    SystemNotAvailable,
    SystemRunner,
    build_system,
    deterministic_baseline,
)

__all__ = [
    "ANNOTATION_SCORE_SCHEMA_VERSION",
    "AblationRequest",
    "AblationResult",
    "AblationRunner",
    "CallableSystem",
    "EvalContext",
    "EvalSuite",
    "EvalTask",
    "EvaluationRunner",
    "EvaluationStore",
    "GateOverride",
    "GateReport",
    "GateThresholds",
    "HumanReview",
    "LoadedSuite",
    "MetricsBlock",
    "PairedComparison",
    "ReviewIngestion",
    "ReviewPacket",
    "Rubric",
    "RunManifest",
    "RunRecord",
    "RunSpec",
    "SystemConfig",
    "SystemNotAvailable",
    "SystemOutput",
    "SystemRunner",
    "TaskScore",
    "ablation_request",
    "claim_match_key",
    "build_packet",
    "build_system",
    "compare_runs",
    "deterministic_baseline",
    "evaluate_gates",
    "ingest_reviews",
    "load_rubric",
    "load_suite",
    "load_thresholds",
    "packet_path",
    "render_markdown",
    "report_json",
    "review_gate",
    "score_annotation_claims",
    "score_annotations",
]
