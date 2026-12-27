"""Reproducible research report generation (Sprint 6F, §25).

Builds a structured report dict from persisted records only (session,
iterations, gaps, claims, acquisition runs, budgets) and renders it as
Markdown; the dict itself is the JSON report. Every section names its
evidence class; hypotheses and unverified claims are labelled as such
and never upgraded in prose. Deterministic given the same DB state:
no timestamps inside section bodies except the explicit generated_at.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.intelligence_models import AcquisitionEvaluation, AcquisitionRun
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import ResearchIteration


def build_report(
    session: Session, *, session_id: str, iteration_id: str | None = None
) -> dict[str, Any]:
    repo = ResearchRepository(session)
    sess = repo.get_session(session_id)
    if sess is None:
        raise NotFoundError("research_session", session_id)
    iterations = repo.iterations_for(session_id)
    iteration: ResearchIteration | None = None
    if iteration_id:
        iteration = session.get(ResearchIteration, iteration_id)
        if iteration is None or iteration.session_id != session_id:
            raise NotFoundError("research_iteration", iteration_id)
    elif iterations:
        iteration = iterations[-1]

    gaps = repo.gaps_for(session_id, limit=1000)
    open_gaps = [g for g in gaps if g.status not in {"resolved", "archived"}]
    claims = (
        repo.claims_for(session_id=session_id, limit=500) if hasattr(repo, "claims_for") else []
    )
    try:
        contradictions = repo.claims_for(status="contradictory", limit=500)
    except Exception:  # noqa: BLE001 - repo signature variance guard
        contradictions = []
    al_runs = (
        session.query(AcquisitionRun).order_by(AcquisitionRun.created_at.desc()).limit(20).all()
    )
    al_evals = (
        session.query(AcquisitionEvaluation)
        .order_by(AcquisitionEvaluation.created_at.desc())
        .limit(50)
        .all()
    )

    from enzyme_x.research.iterations import IterationManager, detect_plateau

    manager = IterationManager(session)
    budget = manager.budget_for(session_id)

    report: dict[str, Any] = {
        "report_type": "enzyme_x_research_report",
        "report_version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "evidence_classes": [
            "experimental",
            "literature_claim",
            "computational",
            "hypothesis",
            "synthetic",
        ],
        "executive_summary": {
            "research_question": sess.objective,
            "session_status": sess.status,
            "iterations_completed": len(iterations),
            "latest_iteration_number": iteration.number if iteration else None,
            "latest_iteration_result": iteration.result if iteration else None,
            "principal_limitations": [
                "Predictions are computational, not experimental evidence.",
                "Unverified/contradictory claims are listed, never promoted silently.",
                "Retrospective AL gains require the random-baseline comparison "
                "in the simulation records.",
            ],
        },
        "evidence": {
            "open_gap_count": len(open_gaps),
            "top_open_gaps": [
                {
                    "gap_key": g.gap_key,
                    "category": g.category,
                    "priority_score": g.priority_score,
                    "title": g.title,
                }
                for g in open_gaps[:10]
            ],
            "candidate_claims_in_session": len(claims),
            "contradictory_claims_total": len(contradictions),
            "note": (
                "Candidate claims are literature-derived and unverified until "
                "deterministic verification + human review; see claim statuses."
            ),
        },
        "iteration": (
            {
                "id": iteration.id,
                "number": iteration.number,
                "state": iteration.state,
                "result": iteration.result,
                "indicators_before": iteration.indicators_before,
                "indicators_after": iteration.indicators_after,
                "scorecard": iteration.scorecard,
                "synthesis": iteration.synthesis,
            }
            if iteration
            else None
        ),
        "plateau_analysis": detect_plateau(session, session_id),
        "active_learning": {
            "recent_runs": [
                {
                    "run_id": r.id,
                    "target_key": r.target_key,
                    "strategy": r.strategy,
                    "candidate_count": r.candidate_count,
                    "selected_count": r.selected_count,
                }
                for r in al_runs
            ],
            "retrospective_evaluations": [
                {
                    "benchmark_id": e.benchmark_id,
                    "strategy": e.strategy,
                    "seed": e.seed,
                    "final_mae": (e.curve[-1].get("mae") if e.curve else None),
                    "evidence_class": e.evidence_class,
                }
                for e in al_evals[:20]
            ],
            "note": (
                "Acquisition prioritises informative measurements; scores are "
                "not activity predictions. Simulation curves are retrospective "
                "evidence about strategies, on synthetic or historical data as recorded."
            ),
        },
        "resources": {
            "budget": (
                {
                    "id": budget.id,
                    "max_tasks": budget.max_tasks,
                    "max_llm_calls": budget.max_llm_calls,
                    "max_literature_requests": budget.max_literature_requests,
                    "consumed": budget.consumed,
                }
                if budget
                else None
            ),
            "note": "Estimated vs measured costs are distinguished in HPC job records.",
        },
        "limitations": [
            "Dataset eligibility gates (Sprint 1) may leave targets "
            "not_eligible; the report inherits that honesty.",
            "No section of this report upgrades a hypothesis or prediction into a measurement.",
            "PDF rendering uses the text report; numbers must be read with their evidence classes.",
        ],
    }
    canonical = json.dumps(report, sort_keys=True, default=str).encode()
    report["content_sha256"] = hashlib.sha256(canonical).hexdigest()
    return report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["executive_summary"]
    lines = [
        "# Enzyme-X Research Report",
        "",
        f"Generated: {report['generated_at']} · content SHA-256: `{report['content_sha256']}`",
        "",
        "## Executive scientific summary",
        "",
        f"- **Research question:** {summary['research_question']}",
        f"- **Session status:** {summary['session_status']}",
        f"- **Iterations completed:** {summary['iterations_completed']}",
        "",
        "### Principal limitations",
        "",
    ]
    for item in summary["principal_limitations"]:
        lines.append(f"- {item}")
    lines += ["", "## Evidence (literature claims — verification required)", ""]
    ev = report["evidence"]
    lines.append(f"- Open knowledge gaps: {ev['open_gap_count']}")
    lines.append(f"- Candidate claims in session: {ev['candidate_claims_in_session']}")
    lines.append(f"- Contradictory claims (all sessions): {ev['contradictory_claims_total']}")
    lines.append(f"- {ev['note']}")
    if ev["top_open_gaps"]:
        lines += ["", "Top open gaps:"]
        for gap in ev["top_open_gaps"]:
            lines.append(
                f"- `{gap['gap_key']}` ({gap['category']}, {gap['priority_score']}): {gap['title']}"
            )
    it = report.get("iteration")
    lines += ["", "## Iteration outcome (computational indicators)", ""]
    if it:
        lines.append(f"- Iteration #{it['number']}: state={it['state']}, result={it['result']}")
        lines.append(
            f"- Indicators before: `{json.dumps(it['indicators_before'], default=str)[:400]}`"
        )
        lines.append(
            f"- Indicators after: `{json.dumps(it['indicators_after'], default=str)[:400]}`"
        )
    else:
        lines.append("- No iterations recorded.")
    plateau = report["plateau_analysis"]
    lines += [
        "",
        "## Plateau analysis",
        "",
        f"- Plateau detected: **{plateau['plateau_detected']}**",
    ]
    for finding in plateau.get("findings", []):
        lines.append(f"- {finding.get('signal')}: {finding.get('interpretation')}")
    for direction in plateau.get("proposed_directions", []):
        lines.append(f"- Proposed direction: {direction}")
    al = report["active_learning"]
    lines += ["", "## Active learning (computational prioritisation)", ""]
    lines.append(f"- Recent acquisition runs: {len(al['recent_runs'])}")
    lines.append(f"- Retrospective evaluations recorded: {len(al['retrospective_evaluations'])}")
    lines.append(f"- {al['note']}")
    lines += [
        "",
        "## Computational resources",
        "",
        f"- Budget: `{json.dumps(report['resources']['budget'], default=str)[:300]}`",
        "",
    ]
    lines += ["## Scientific limitations", ""]
    for item in report["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("_Hypotheses and predictions in this report are not established conclusions._")
    return "\n".join(lines) + "\n"


def write_reports(report: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = report["content_sha256"][:12]
    json_path = out / f"research_report_{stamp}.json"
    md_path = out / f"research_report_{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
