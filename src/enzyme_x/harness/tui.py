"""A terminal board for the harness: readiness, runs, approvals and provenance.

The board is deliberately read-only. Decisions stay in the CLI and the API because they must name
an accountable human; the board's job is to make the *next* command obvious, not to approve on
someone's behalf.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from enzyme_x.harness import production
from enzyme_x.harness.contracts import HarnessRunState, StepStatus
from enzyme_x.harness.service import HarnessService

TERMINAL_STATES = {
    HarnessRunState.COMPLETED,
    HarnessRunState.COMPLETED_WITH_LIMITATIONS,
    HarnessRunState.FAILED,
    HarnessRunState.CANCELLED,
}

STATE_STYLE = {
    "completed": "green",
    "completed_with_limitations": "yellow",
    "awaiting_approval": "magenta",
    "paused": "cyan",
    "running": "blue",
    "failed": "red",
    "cancelled": "red",
    "budget_exhausted": "yellow",
    "pending": "white",
    "blocked": "red",
    "skipped": "yellow",
    "unavailable": "red",
}

EVIDENCE_STYLE = {
    "experimental": "green",
    "literature_assertion": "cyan",
    "computational": "blue",
    "hypothesis": "magenta",
}

EVIDENCE_LABEL = {
    "experimental": "experimental evidence",
    "literature_assertion": "literature claim",
    "computational": "computational prediction",
    "hypothesis": "hypothesis",
}


@dataclass(slots=True)
class TuiState:
    """What the operator asked to look at."""

    run_id: str | None = None
    session_id: str | None = None
    limit: int = 10
    interval: float = 3.0
    # "auto" puts runs and approvals side by side when the terminal is wide enough.
    layout: str = "auto"
    watch: bool = False


def _short(value: str | None, length: int = 8) -> str:
    if not value:
        return "—"
    return value if len(value) <= length else f"{value[:length]}…"


def _state_text(value: Any) -> Text:
    raw = str(getattr(value, "value", value) or "unknown")
    return Text(raw, style=STATE_STYLE.get(raw, "white"))


def _seconds(start: datetime | None, end: datetime | None) -> str:
    if not start or not end:
        return "—"
    try:
        delta = (end - start).total_seconds()
    except TypeError:  # pragma: no cover - naive vs aware datetimes from an old row
        return "—"
    return f"{delta * 1000:.0f} ms" if delta < 1 else f"{delta:.1f} s"


def _ago(value: str | datetime | None, *, now: datetime | None = None) -> str:
    """Human age of a timestamp: "12 s ago", "4 m ago", "3 h ago", or the date when older."""

    moment = value if isinstance(value, datetime) else _parse(value)
    if moment is None:
        return "—"
    reference = now or datetime.now(UTC)
    try:
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        delta = (reference - moment).total_seconds()
    except TypeError:  # pragma: no cover - exotic row
        return "—"
    if delta < 0:
        return "just now"
    if delta < 90:
        return f"{int(delta)} s ago"
    if delta < 5400:
        return f"{int(delta / 60)} m ago"
    if delta < 172800:
        return f"{int(delta / 3600)} h ago"
    return moment.strftime("%Y-%m-%d")


def _bar(done: int, total: int, width: int = 16) -> ProgressBar:
    """A tiny progress bar that never invents a total it does not have."""

    return ProgressBar(
        total=max(total, 1),
        completed=min(done, max(total, 0)),
        width=width,
        complete_style="green",
        finished_style="green",
        pulse_style="yellow",
    )


def _evidence_text(evidence_class: str | None) -> Text:
    label = EVIDENCE_LABEL.get(str(evidence_class or ""), "unclassified")
    return Text(label, style=EVIDENCE_STYLE.get(str(evidence_class or ""), "yellow"))


class HarnessTui:
    """Renders one frame of the board from the database, never from cached process state."""

    def __init__(
        self, session_factory: Any, settings: Any, *, state: TuiState | None = None
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self.state = state or TuiState()

    # ------------------------------------------------------------------ snapshot

    def snapshot(self) -> dict[str, Any]:
        """Everything one frame needs, read in a short-lived session of its own.

        Each query is isolated: a broken section becomes an ``errors`` entry that the frame shows
        with a hint, instead of a traceback that hides the sections which still work.
        """

        errors: list[dict[str, str]] = []

        def safe(label: str, function: Any, fallback: Any, hint: str) -> Any:
            try:
                return function()
            except Exception as exc:  # noqa: BLE001 - the board must render what it can
                text = str(exc).strip()
                message = text.splitlines()[0][:240] if text else type(exc).__name__
                errors.append({"section": label, "message": message, "hint": hint})
                return fallback

        with self._factory() as session:
            service = HarnessService(session, self._settings)
            health = safe(
                "readiness",
                lambda: production.harness_health(session, self._settings, service=service),
                {
                    "status": "unavailable",
                    "checks": [],
                    "engines_available": [],
                    "database_ready": False,
                    "providers_configured": 0,
                    "checkpoint_store": None,
                },
                "the database may not be initialised: run `enzyme-x init`, then `enzyme-x doctor`",
            )
            approvals = safe(
                "approvals",
                lambda: production.approval_queue(session),
                {"count": 0, "items": []},
                "`enzyme-x harness doctor` shows whether the harness tables exist",
            )
            runs = safe(
                "runs",
                lambda: list(
                    service.list_runs(session_id=self.state.session_id, limit=self.state.limit)
                ),
                [],
                "the runs table could not be read; check `enzyme-x doctor` for the database URL",
            )
            focus = None
            focus_id = self.state.run_id or (runs[0].run_id if runs else None)
            if focus_id:
                focus = safe(
                    "run detail",
                    lambda: production.run_timeline(session, focus_id, limit=120),
                    {"run_id": focus_id, "error": "run detail unavailable"},
                    f"`enzyme-x harness status {focus_id}` prints the same detail as JSON",
                )

        snapshot = {
            "health": health,
            "approvals": approvals,
            "runs": runs,
            "focus": focus,
            "errors": errors,
            "generated_at": datetime.now().strftime("%H:%M:%S"),
        }
        snapshot["kpis"] = self._kpis(snapshot)
        return snapshot

    # ---------------------------------------------------------------------- kpis

    def _kpis(self, snap: dict[str, Any]) -> list[tuple[str, str, str]]:
        """Headline counters: (label, value, style). Values are read from the snapshot only."""

        runs = snap["runs"]
        steps_done = sum(
            1 for run in runs for step in run.steps if step.status is StepStatus.COMPLETED
        )
        steps_total = sum(
            len(run.steps) or (len(run.plan.steps) if run.plan else 0) for run in runs
        )
        calls = sum(run.budget_usage.tool_calls for run in runs)
        awaiting = sum(1 for run in runs if str(run.state.value) == "awaiting_approval")
        failed = sum(1 for run in runs if str(run.state.value) == "failed")
        failing_checks = sum(
            1 for check in snap["health"].get("checks", []) if check.get("status") != "ok"
        )
        return [
            ("runs", str(len(runs)), "bold"),
            ("steps", f"{steps_done}/{steps_total}" if steps_total else "0/0", "bold"),
            ("tool calls", str(calls), "bold"),
            (
                "needs approval",
                str(snap["approvals"].get("count", 0)),
                "magenta" if snap["approvals"].get("count") else "dim",
            ),
            ("awaiting", str(awaiting), "magenta" if awaiting else "dim"),
            ("failed", str(failed), "red" if failed else "dim"),
            (
                "checks",
                "all ok" if not failing_checks else f"{failing_checks} to fix",
                "green" if not failing_checks else "yellow",
            ),
        ]

    def _kpi_strip(self, snap: dict[str, Any]) -> RenderableType:
        grid = Table.grid(padding=(0, 2))
        for _ in snap["kpis"]:
            grid.add_column(justify="center")
        cells = []
        for label, value, style in snap["kpis"]:
            cells.append(Text.assemble((value, style), ("\n" + label, "dim")))
        grid.add_row(*cells)
        return grid

    def _errors(self, snap: dict[str, Any]) -> RenderableType | None:
        errors = snap.get("errors") or []
        if not errors:
            return None
        table = Table(box=None, pad_edge=False, expand=True, title="Sections that failed")
        table.add_column("Section", style="bold red")
        table.add_column("Problem", overflow="fold")
        table.add_column("What to do", overflow="fold", style="dim")
        for error in errors:
            table.add_row(error["section"], error["message"], error["hint"])
        return Panel(table, border_style="red")

    # ------------------------------------------------------------------- panels

    def _header(self, snap: dict[str, Any]) -> RenderableType:
        health = snap["health"]
        status = health["status"]
        style = {"ready": "green", "degraded": "yellow", "unavailable": "red"}.get(status, "white")
        left = Text.assemble(
            ("Enzyme-X ", "bold"),
            ("harness", "bold cyan"),
            ("  ", ""),
            (status, f"bold {style}"),
            ("   ", ""),
            ("read-only board", "dim"),
        )
        engines = ", ".join(health["engines_available"]) or "none"
        right = Text(
            f"engine {engines} · db {'ok' if health['database_ready'] else 'unreachable'} · "
            f"checkpoints {health.get('checkpoint_store') or '—'} · "
            f"providers {health.get('providers_configured', 0)} · "
            f"pending {snap['approvals']['count']} · {snap['generated_at']}",
            style="dim",
        )
        header = Panel(Group(left, right), border_style=style, padding=(0, 1))
        return Group(header, Panel(self._kpi_strip(snap), border_style="dim", padding=(0, 1)))

    def _attention(self, snap: dict[str, Any]) -> RenderableType | None:
        health = snap["health"]
        if health["status"] == "ready":
            return None
        rows = [check for check in health["checks"] if check["status"] != "ok"]
        if not rows:
            return None
        table = Table(title="Needs attention", title_style="bold", box=None, pad_edge=False)
        table.add_column("Check", style="bold")
        table.add_column("Status")
        table.add_column("Detail", overflow="fold")
        table.add_column("What to do", overflow="fold", style="dim")
        for check in rows[:8]:
            table.add_row(
                check["name"],
                Text(check["status"], style="yellow" if check["status"] == "degraded" else "red"),
                check["detail"],
                check.get("remediation") or "—",
            )
        return table

    def _runs(self, snap: dict[str, Any]) -> RenderableType:
        runs = snap["runs"]
        title = "Runs"
        if self.state.session_id:
            title = f"Runs in session {_short(self.state.session_id)}"
        if not runs:
            hint = "nothing to show yet — `enzyme-x harness demo` creates a run offline"
            if self.state.session_id:
                hint = (
                    f"no run in session {_short(self.state.session_id)} — "
                    f"`enzyme-x harness run {self.state.session_id}` starts one"
                )
            return Panel(Text(hint, style="dim"), title=title, border_style="dim")
        table = Table(box=None, pad_edge=False, expand=True)
        table.add_column("Run", style="bold")
        table.add_column("State")
        table.add_column("Session")
        table.add_column("Steps", justify="right")
        table.add_column("Calls", justify="right")
        table.add_column("Objective", overflow="fold", ratio=1)
        focus_id = (snap["focus"] or {}).get("run_id")
        for run in runs:
            done = sum(1 for step in run.steps if step.status is StepStatus.COMPLETED)
            total = len(run.steps) or (len(run.plan.steps) if run.plan else 0)
            marker = "▸ " if run.run_id == focus_id else "  "
            table.add_row(
                f"{marker}{_short(run.run_id)}",
                _state_text(run.state),
                _short(run.session_id),
                f"{done}/{total}",
                str(run.budget_usage.tool_calls),
                (run.objective or "—")[:80],
            )
        return Panel(table, title=title, border_style="dim")

    def _focus(self, snap: dict[str, Any]) -> RenderableType:
        focus = snap["focus"]
        if not focus:
            return Panel(
                Text(
                    "select a run with `--run <run-id>`; the board focuses the most recent one "
                    "by itself once a run exists",
                    style="dim",
                ),
                title="Run detail",
                border_style="dim",
            )
        if focus.get("error"):
            return Panel(
                Text(f"run {focus['run_id']} could not be read: {focus['error']}", style="red"),
                title="Run detail",
            )
        head = Text.assemble(
            ("run ", "dim"),
            (focus["run_id"], "bold"),
            ("  ", ""),
            _state_text(focus["state"]),
            ("  ", ""),
            ("session ", "dim"),
            (_short(focus["session_id"]), ""),
            ("  ", ""),
            ("checkpoints ", "dim"),
            (str(focus["checkpoint_sequence"]), ""),
            ("  ", ""),
            ("resumable ", "dim"),
            ("yes" if focus["resumable"] else "no", "green" if focus["resumable"] else "dim"),
        )
        done_steps = sum(1 for step in focus["steps"] if step["status"] in {"completed", "skipped"})
        progress = Table.grid(padding=(0, 1))
        progress.add_column(justify="right", style="dim")
        progress.add_column()
        progress.add_column(style="dim")
        progress.add_row(
            "steps",
            _bar(done_steps, len(focus["steps"])) if focus["steps"] else Text("—", style="dim"),
            f"{done_steps}/{len(focus['steps'])}",
        )
        if focus.get("updated_at"):
            progress.add_row("updated", "", _ago(focus["updated_at"]))
        panels: list[RenderableType] = [head, progress]

        steps = focus["steps"]
        if steps:
            table = Table(box=None, pad_edge=False, expand=True, title="Plan")
            table.add_column("#", justify="right", style="dim")
            table.add_column("Step", style="bold")
            table.add_column("Tool", overflow="fold")
            table.add_column("Status")
            table.add_column("Gate")
            table.add_column("Took", justify="right")
            table.add_column("Detail", overflow="fold", style="dim")
            for index, step in enumerate(steps, start=1):
                detail = step.get("error") or ""
                if not detail and step.get("requirements"):
                    detail = "needs " + ", ".join(step["requirements"])
                table.add_row(
                    str(index),
                    step["step_key"],
                    step["tool"],
                    Text(step["status"], style=STATE_STYLE.get(step["status"], "white")),
                    step.get("gate") or "—",
                    _seconds(
                        _parse(step.get("started_at")),
                        _parse(step.get("finished_at")),
                    ),
                    detail,
                )
            panels.append(table)

        calls = focus["tool_calls"]
        if calls:
            table = Table(box=None, pad_edge=False, expand=True, title="Tool calls and provenance")
            table.add_column("Tool", overflow="fold", style="bold")
            table.add_column("Status")
            table.add_column("Evidence")
            table.add_column("Took", justify="right")
            table.add_column("Checksum", style="dim")
            for call in calls[-12:]:
                table.add_row(
                    call["tool"],
                    Text(
                        str(call.get("status") or "unknown"),
                        style=STATE_STYLE.get(str(call.get("status") or ""), "white"),
                    ),
                    _evidence_text(call.get("evidence_class")),
                    f"{call.get('duration_ms') or 0} ms",
                    (call.get("output_checksum") or "—")[:12],
                )
            panels.append(table)
            panels.append(
                Text(
                    "a completed call means the tool ran and its output was recorded; "
                    "it is not a scientific result",
                    style="dim italic",
                )
            )

        events = focus["events"]
        if events:
            tail = Table(box=None, pad_edge=False, expand=True, title="Timeline")
            tail.add_column("When", style="dim")
            tail.add_column("Event")
            tail.add_column("State", style="dim")
            for event in events[-6:]:
                transition = ""
                if event.get("state_from") or event.get("state_to"):
                    transition = (
                        f"{event.get('state_from') or '—'} → {event.get('state_to') or '—'}"
                    )
                moment = _parse(event.get("at"))
                stamp = moment.strftime("%H:%M:%S") if moment else str(event.get("at") or "—")[:19]
                tail.add_row(f"{stamp}  {_ago(event.get('at'))}", event["event_type"], transition)
            panels.append(tail)

        return Panel(Group(*panels), title="Run detail", border_style="dim", padding=(0, 1))

    def _approvals(self, snap: dict[str, Any]) -> RenderableType:
        approvals = snap["approvals"]
        if not approvals["items"]:
            return Panel(
                Text(
                    "nothing is waiting: every approval-gated step has been decided",
                    style="green",
                ),
                title="Approvals",
                border_style="dim",
            )
        table = Table(box=None, pad_edge=False, expand=True)
        table.add_column("Run", style="bold")
        table.add_column("Step", style="bold")
        table.add_column("Tool", overflow="fold")
        table.add_column("Risk")
        table.add_column("Waiting since", style="dim")
        for item in approvals["items"][:8]:
            table.add_row(
                _short(item["run_id"]),
                item["step_key"],
                item.get("tool") or "—",
                Text(str(item.get("risk") or "unknown"), style="magenta"),
                (item.get("requested_at") or "—")[:19],
            )
        first = approvals["items"][0]
        hint = Text.assemble(
            ("decide: ", "dim"),
            (
                f"enzyme-x harness approve {first['run_id']} {first['step_key']} "
                f'--actor <your-name> --rationale "…"',
                "bold",
            ),
            ("   reject: ", "dim"),
            (
                f"enzyme-x harness reject {_short(first['run_id'])} {first['step_key']} "
                f"--actor <your-name>",
                "",
            ),
        )
        return Panel(
            Group(table, hint), title=f"Approvals ({approvals['count']})", border_style="magenta"
        )

    def _footer(self) -> RenderableType:
        interval = (
            "paused"
            if self.state.watch is False and self.state.interval <= 0
            else f"{self.state.interval:.1f}s"
        )
        return Group(
            Text.assemble(
                ("refresh ", "dim"),
                (interval, ""),
                ("  ·  quit ", "dim"),
                ("Ctrl-C", ""),
                ("  ·  detail ", "dim"),
                ("enzyme-x harness status <run>", ""),
                ("  ·  report ", "dim"),
                ("enzyme-x harness report <run> --out report.md", ""),
            ),
            Text.assemble(
                ("single frame ", "dim"),
                ("--once", ""),
                ("  ·  decide ", "dim"),
                ("enzyme-x harness approve <run> <step> --actor <you>", ""),
                ("  ·  dashboard ", "dim"),
                ("enzyme-x serve", "bold"),
                (" + ", "dim"),
                ("make frontend", ""),
            ),
        )

    # -------------------------------------------------------------------- frame

    def render(self, snap: dict[str, Any] | None = None) -> RenderableType:
        snap = snap or self.snapshot()
        parts: list[RenderableType] = [self._header(snap)]
        attention = self._attention(snap)
        if attention is not None:
            parts.append(attention)
        errors = self._errors(snap)
        if errors is not None:
            parts.append(errors)
        if snap["health"]["status"] == "unavailable":
            parts.append(
                Panel(
                    Text(
                        "the harness cannot run anything until the checks above are fixed; "
                        "`enzyme-x harness doctor --json` prints the same list",
                        style="red",
                    ),
                    border_style="red",
                )
            )

        runs = self._runs(snap)
        approvals = self._approvals(snap)
        if self._wide():
            # A two-cell grid (not Columns) so each panel is measured against *half* the width
            # instead of expanding to the whole screen and stacking anyway.
            pair = Table.grid(expand=True, padding=(0, 1))
            pair.add_column(ratio=3)
            pair.add_column(ratio=2)
            pair.add_row(runs, approvals)
            parts.append(pair)
        else:
            parts.extend([runs, approvals])
        parts.extend([self._focus(snap), self._footer()])
        return Group(*parts)

    def _wide(self) -> bool:
        """Two columns only when both panels still have room to stay readable."""

        if self.state.layout in {"wide", "stack"}:
            return self.state.layout == "wide"
        try:
            return shutil.get_terminal_size().columns >= 110
        except OSError:  # pragma: no cover - no terminal at all
            return False


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
