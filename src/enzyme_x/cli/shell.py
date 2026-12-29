"""``enzyme-x chat`` — an interactive shell over the orchestrator the CLI already calls.

This is a *front end*, not a new agent engine. Every action goes through the same service the
non-interactive commands use:

* planning  -> ``WorkforceService.plan``   (``enzyme-x workforce plan``)
* executing -> ``WorkforceService.run``    (``enzyme-x workforce run --approver <you>``)
* status    -> ``WorkforceService.view``   (``enzyme-x workforce status``)
* approvals -> the harness approval queue   (``enzyme-x harness approvals|approve|reject``)

Two rules shape it:

1. **Nothing executes without a named human.** A natural-language line only ever produces a plan;
   ``/run`` insists on an approver and records that name.
2. **It never dresses a plan up as a result.** Every synthesis line carries its claim class and
   confidence, and the footer repeats that a synthesis is not experimental evidence.

The shell is deliberately dependency-free beyond ``rich`` (already required) and the standard
library, and it degrades to one-shot mode (``--objective``) when stdin is not a terminal.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from enzyme_x import __version__
from enzyme_x.core.exceptions import EnzymeXError

# --------------------------------------------------------------------------- adapters


class Orchestrator(Protocol):
    """The slice of ``WorkforceService`` the shell needs (duck-typed for tests)."""

    def plan(
        self,
        objective: str,
        *,
        target_key: str | None = None,
        protein: str | None = None,
        dataset_id: str | None = None,
        workload: str | None = None,
        items: int = 10,
    ) -> Any: ...

    def run(
        self,
        objective: str,
        *,
        approval: str,
        target_key: str | None = None,
        protein: str | None = None,
        dataset_id: str | None = None,
        workload: str | None = None,
        items: int = 10,
    ) -> Any: ...

    def view(self, run_id: str) -> Any: ...


class Harness(Protocol):
    """The harness surface the shell exposes (approvals stay a human decision)."""

    def approvals(self) -> dict[str, Any]: ...

    def approve(self, run_id: str, step_key: str, *, actor: str, rationale: str = "") -> Any: ...

    def reject(self, run_id: str, step_key: str, *, actor: str, rationale: str = "") -> Any: ...

    def runs(self, limit: int = 10) -> list[Any]: ...


@dataclass(slots=True)
class Context:
    """Ids that stop a specialist from being skipped for lack of a target."""

    protein: str | None = None
    dataset: str | None = None
    workload: str | None = None
    target: str | None = None
    items: int = 10

    def as_kwargs(self) -> dict[str, Any]:
        return {
            "target_key": self.target,
            "protein": self.protein,
            "dataset_id": self.dataset,
            "workload": self.workload,
            "items": self.items,
        }

    def describe(self) -> str:
        parts = [
            f"{name}={value}"
            for name, value in (
                ("protein", self.protein),
                ("dataset", self.dataset),
                ("workload", self.workload),
                ("target", self.target),
            )
            if value
        ]
        return " · ".join(parts) if parts else "no context set (some roles will be skipped)"


# --------------------------------------------------------------------------- results


@dataclass(slots=True)
class Reply:
    """One turn's outcome: renderable(s) to print, and whether the shell should stop."""

    renderables: list[RenderableType] = field(default_factory=list)
    stop: bool = False
    needs_actor: str | None = None  # the command to re-dispatch once an actor is known
    last_run_id: str | None = None


HELP_ROWS: tuple[tuple[str, str], ...] = (
    ("<text>", "turn plain English into a plan (nothing executes)"),
    ("/plan <text>", "same, explicitly"),
    ("/run [--approver <you>]", "execute the pending plan; a named human is required"),
    ("/status [run-id]", "state, tasks, critique verdict, synthesis"),
    ("/runs", "recent harness runs"),
    ("/approvals", "harness steps waiting for a human decision"),
    ("/approve <run> <step> [--rationale <why>]", "authorise one approval-gated harness step"),
    ("/reject <run> <step> [--rationale <why>]", "refuse one approval-gated harness step"),
    ("/context [key value|clear]", "set protein / dataset / workload / target ids"),
    ("/roles", "the eight specialist roles and their output schemas"),
    ("/report [run-id]", "same as /status without the task table"),
    ("/clear", "clear the screen"),
    ("/help", "this list"),
    ("/quit", "leave (Ctrl-D also works)"),
)


class Shell:
    """Stateful REPL: one pending plan, one last run, one context."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        harness: Harness,
        console: Console,
        *,
        context: Context | None = None,
        actor: str | None = None,
        delta_console: Console | None = None,
    ) -> None:
        self._orchestrator = orchestrator
        self._harness = harness
        self._console = console
        self._delta = delta_console or console
        self.context = context or Context()
        self.actor = actor
        self.pending: Any | None = None
        self.pending_objective: str | None = None
        self.last_run_id: str | None = None

    # ------------------------------------------------------------------ rendering

    def banner(self) -> RenderableType:
        title = Text.assemble(
            ("Enzyme-X", "bold"),
            (" chat ", "bold cyan"),
            (f"v{__version__}", "dim"),
        )
        lines = Text.assemble(
            ("orchestrator: ", "dim"),
            ("workforce (8 roles) + research harness", ""),
            ("   engine: ", "dim"),
            (os.environ.get("ENZYME_X_CHAT_ENGINE", "deterministic"), ""),
        )
        hints = Text.assemble(
            ("commit ", "dim"),
            ("", ""),
            ("\n", ""),
            ("types ", "dim"),
            ("/help", "bold"),
            (" for commands · ", "dim"),
            ("Ctrl-D", "bold"),
            (" leaves · nothing executes without ", "dim"),
            ("/run", "bold"),
            (" and a named approver", "dim"),
        )
        return Panel(Group(title, lines, hints), border_style="cyan", padding=(0, 1))

    def prompt_label(self) -> str:
        run = f" run {self.last_run_id}" if self.last_run_id else ""
        actor = self.actor or "no approver yet"
        return f"❯ [{actor}{run}] "

    def _plan_panel(self, plan: Any, objective: str) -> RenderableType:
        summary = _plan_summary(plan)
        table = Table(box=None, pad_edge=False, expand=True)
        table.add_column("Task", style="bold", overflow="fold")
        table.add_column("Role", overflow="fold")
        table.add_column("Output schema", overflow="fold")
        for delegation in getattr(plan, "delegations", []):
            table.add_row(
                str(delegation.task_id),
                str(getattr(delegation.role, "value", delegation.role)),
                str(delegation.output_schema),
            )
        footer = Text()
        skipped = summary.get("skipped_roles") or []
        if skipped:
            names = "; ".join(str(item) for item in skipped)
            footer.append(f"skipped: {names}\n", style="dim")
        footer.append(
            "plan only — nothing has run. /run executes it once a named human approves.",
            style="dim",
        )
        return Panel(
            Group(Text(objective, style="bold"), table, footer),
            title=f"Plan {getattr(plan, 'run_id', '')}".strip(),
            border_style="cyan",
            padding=(0, 1),
        )

    def _status_panel(self, record: Any) -> RenderableType:
        parts: list[RenderableType] = []
        head = Text.assemble(
            (str(getattr(record, "run_id", "")), "bold"),
            ("  ", ""),
            (str(getattr(record, "state", "unknown")), "bold cyan"),
        )
        parts.append(head)
        nodes = list(getattr(record, "nodes", []) or [])
        if nodes:
            tasks = Table(box=None, pad_edge=False, expand=True, title="Tasks")
            tasks.add_column("Task", style="bold")
            tasks.add_column("Role")
            tasks.add_column("Status")
            tasks.add_column("Attempts", justify="right")
            for node in nodes:
                tasks.add_row(
                    str(getattr(node, "task_id", "")),
                    str(getattr(getattr(node, "role", ""), "value", getattr(node, "role", ""))),
                    str(getattr(getattr(node, "state", ""), "value", getattr(node, "state", ""))),
                    str(getattr(node, "attempts", 0)),
                )
            parts.append(tasks)

        critique = getattr(record, "critique", None)
        if critique is not None:
            blocking = list(getattr(critique, "blocking", []) or [])
            verdict = str(getattr(critique, "verdict", "n/a"))
            parts.append(
                Text.assemble(
                    ("critique: ", "dim"),
                    (verdict, "red" if blocking else "green"),
                    (f" · {len(blocking)} blocking" if blocking else " · nothing blocking", "dim"),
                )
            )

        synthesis = getattr(record, "synthesis", None)
        if synthesis is not None:
            payload = getattr(synthesis, "payload", synthesis)
            claims = list(getattr(payload, "claims", []) or [])
            basis = str(getattr(synthesis, "confidence_basis", ""))
            if basis:
                parts.append(
                    Text.assemble(
                        ("synthesis confidence ", "dim"),
                        (f"{float(getattr(synthesis, 'confidence', 0.0)):.2f}", ""),
                        (f" ({basis})", "dim"),
                    )
                )
            claims_table = Table(box=None, pad_edge=False, expand=True, title="Synthesis claims")
            claims_table.add_column("#", justify="right", style="dim")
            claims_table.add_column("Class", overflow="fold")
            claims_table.add_column("Conf.", justify="right")
            claims_table.add_column("Statement", overflow="fold", ratio=1)
            for index, claim in enumerate(claims, start=1):
                claims_table.add_row(
                    str(index),
                    str(getattr(claim, "claim_class", "hypothesis")),
                    f"{float(getattr(claim, 'confidence', 0.0)):.2f}",
                    str(getattr(claim, "statement", ""))[:240],
                )
            parts.append(claims_table)
            for label, key in (
                ("contradictions", "contradictions"),
                ("open questions", "open_questions"),
                ("recommended next", "recommended_actions"),
                ("not done", "not_done"),
            ):
                values = list(getattr(payload, key, []) or [])
                if values:
                    parts.append(
                        Text.assemble(
                            (label + ": ", "dim"),
                            ("; ".join(str(value) for value in values)[:600], ""),
                        )
                    )

        limitations = list(getattr(record, "limitations", []) or [])
        if limitations:
            parts.append(Text("limitations: " + "; ".join(limitations)[:600], style="dim"))
        parts.append(
            Text(
                "a synthesis is a hypothesis graded by its evidence — not an experimental result",
                style="dim",
            )
        )
        return Panel(Group(*parts), title="Run status", border_style="dim", padding=(0, 1))

    def _runs_table(self, runs: Sequence[Any]) -> RenderableType:
        if not runs:
            return Panel(
                Text(
                    "no harness runs yet — `enzyme-x harness demo` creates one offline",
                    style="dim",
                ),
                title="Harness runs",
                border_style="dim",
            )
        table = Table(box=None, pad_edge=False, expand=True)
        table.add_column("Run", style="bold")
        table.add_column("State")
        table.add_column("Session")
        table.add_column("Objective", overflow="fold", ratio=1)
        for run in runs:
            table.add_row(
                str(getattr(run, "run_id", ""))[:8],
                str(getattr(getattr(run, "state", ""), "value", getattr(run, "state", ""))),
                str(getattr(run, "session_id", ""))[:8],
                str(getattr(run, "objective", ""))[:80],
            )
        return Panel(table, title="Harness runs", border_style="dim")

    def _approvals_panel(self, queue: dict[str, Any]) -> RenderableType:
        items = list(queue.get("items") or [])
        if not items:
            return Panel(
                Text("nothing is waiting for a human decision", style="dim"),
                title="Approvals",
                border_style="dim",
            )
        table = Table(box=None, pad_edge=False, expand=True)
        table.add_column("Run", style="bold")
        table.add_column("Step")
        table.add_column("Tool", overflow="fold")
        table.add_column("Decide with")
        for item in items:
            run_id = str(item.get("run_id", ""))
            step = str(item.get("step_key", ""))
            table.add_row(
                run_id[:8],
                step,
                str(item.get("tool", "")),
                f"/approve {run_id} {step}",
            )
        return Panel(table, title=f"Approvals ({len(items)})", border_style="magenta")

    # ------------------------------------------------------------------ dispatch

    def dispatch(self, line: str) -> Reply:
        text = line.strip()
        if not text:
            return Reply()
        if not text.startswith("/"):
            try:
                return self._plan(text)
            except EnzymeXError as exc:
                payload = exc.error_payload()
                return Reply([_error(payload["message"], payload["hint"])])
            except Exception as exc:  # noqa: BLE001 - a shell must not die on one bad turn
                return Reply([_error(f"{type(exc).__name__}: {exc}", "nothing was changed")])

        command, _, rest = text.partition(" ")
        command = command.lower()
        args = _split(rest)

        handlers: dict[str, Callable[[str, list[str]], Reply]] = {
            "/help": lambda _raw, _args: Reply([self._help()]),
            "/?": lambda _raw, _args: Reply([self._help()]),
            "/plan": lambda raw, _args: self._plan(_after_command(raw)),
            "/run": lambda _raw, args: self._run(args),
            "/status": lambda _raw, args: self._status(args),
            "/report": lambda _raw, args: self._status(args, tasks=False),
            "/runs": lambda _raw, args: Reply([self._runs_table(self._harness.runs(10))]),
            "/approvals": lambda _raw, _args: Reply(
                [self._approvals_panel(self._harness.approvals())]
            ),
            "/approve": lambda _raw, args: self._decide(args, approve=True),
            "/reject": lambda _raw, args: self._decide(args, approve=False),
            "/roles": lambda _raw, _args: Reply([self._roles()]),
            "/context": lambda _raw, args: self._context(args),
            "/clear": lambda _raw, _args: Reply([Text("")]),
            "/quit": lambda _raw, _args: Reply(stop=True),
            "/exit": lambda _raw, _args: Reply(stop=True),
        }
        handler = handlers.get(command)
        if handler is None:
            return Reply(
                [
                    Text(f"unknown command {command}\n", style="bold red")
                    + Text("type /help for the list", style="dim")
                ]
            )
        try:
            return handler(text, args)
        except EnzymeXError as exc:
            payload = exc.error_payload()
            return Reply([_error(payload["message"], payload["hint"])])
        except Exception as exc:  # noqa: BLE001 - a shell must not die on one bad turn
            message = f"{type(exc).__name__}: {exc}"
            return Reply([_error(message, "type /help; nothing was changed")])

    # ------------------------------------------------------------------ actions

    def _help(self) -> RenderableType:
        table = Table(box=None, pad_edge=False, expand=True)
        table.add_column("Command", style="bold", overflow="fold")
        table.add_column("What it does", overflow="fold")
        for command, description in HELP_ROWS:
            table.add_row(command, description)
        return Panel(
            Group(
                Text("Commands", style="bold"),
                table,
                Text(
                    "plain English plans; only /run executes, and only with a named approver",
                    style="dim",
                ),
            ),
            border_style="dim",
        )

    def _plan(self, objective: str) -> Reply:
        objective = objective.strip()
        if not objective:
            return Reply(
                [_error("no objective given", "type what you want to know, e.g. /plan <text>")]
            )
        plan = self._orchestrator.plan(objective, **self.context.as_kwargs())
        self.pending = plan
        self.pending_objective = objective
        return Reply([self._plan_panel(plan, objective)])

    def _run(self, args: list[str]) -> Reply:
        approver, rationale = _flag(args, "--approver"), _flag(args, "--rationale")
        if self.pending is None or not self.pending_objective:
            return Reply(
                [_error("nothing planned yet", "type an objective first, or /plan <text>")]
            )
        if not approver:
            return Reply(needs_actor="/run")
        self.actor = approver
        plan_note = Text.assemble(
            ("approver ", "dim"),
            (approver, "bold"),
            (" · objective ", "dim"),
            (self.pending_objective[:100], ""),
        )
        if rationale:
            plan_note.append(f" · rationale {rationale[:120]}", style="dim")
        record = self._orchestrator.run(
            self.pending_objective, approval=approver, **self.context.as_kwargs()
        )
        self.last_run_id = str(getattr(record, "run_id", "")) or None
        self.pending = None
        self.pending_objective = None
        return Reply(
            [Panel(plan_note, border_style="dim"), self._status_panel(record)],
            last_run_id=self.last_run_id,
        )

    def _status(self, args: list[str], *, tasks: bool = True) -> Reply:
        run_id = args[0] if args else self.last_run_id
        if not run_id:
            return Reply(
                [_error("no run to show", "/run executes the pending plan, or /status <run-id>")]
            )
        record = self._orchestrator.view(run_id)
        panel = (
            self._status_panel(record)
            if tasks
            else Panel(Text(str(getattr(record, "state", "unknown")), style="bold"), title="Run")
        )
        return Reply([panel], last_run_id=str(getattr(record, "run_id", run_id)))

    def _decide(self, args: list[str], *, approve: bool) -> Reply:
        positional = [item for item in args if not item.startswith("--")]
        if len(positional) < 2:
            verb = "approve" if approve else "reject"
            return Reply(
                [_error(f"usage: /{verb} <run> <step>", "see /approvals for the exact pair")]
            )
        run_id, step_key = positional[0], positional[1]
        actor = _flag(args, "--actor") or self.actor
        if not actor:
            return Reply(needs_actor=f"/{('approve' if approve else 'reject')} {run_id} {step_key}")
        rationale = _flag(args, "--rationale") or ""
        action = self._harness.approve if approve else self._harness.reject
        run = action(run_id, step_key, actor=actor, rationale=rationale)
        word = "approved" if approve else "rejected"
        return Reply(
            [
                Text.assemble(
                    (word + " ", "green" if approve else "red"),
                    (f"{step_key} on {run_id}", "bold"),
                    (f" as {actor}", "dim"),
                ),
                self._status_panel(run) if hasattr(run, "nodes") else Text(""),
            ]
        )

    def _roles(self) -> RenderableType:
        roster = getattr(self._orchestrator, "roster", None)
        if roster is None:
            return Panel(Text("this orchestrator does not expose a roster", style="dim"))
        table = Table(box=None, pad_edge=False, expand=True)
        table.add_column("Role", style="bold")
        table.add_column("Responsibility", overflow="fold")
        table.add_column("Schema", overflow="fold")
        for role in roster()["roles"]:
            table.add_row(role["role"], role["responsibility"], role["output_schema"])
        return Panel(table, title="Specialist roles")

    def _context(self, args: list[str]) -> Reply:
        if not args:
            return Reply([Text.assemble(("context: ", "dim"), (self.context.describe(), ""))])
        if args[0] == "clear":
            self.context = Context(items=self.context.items)
            return Reply([Text("context cleared", style="dim")])
        if len(args) < 2 or args[0] not in {"protein", "dataset", "workload", "target"}:
            return Reply(
                [
                    _error(
                        "usage: /context protein|dataset|workload|target <value>",
                        "or /context clear",
                    )
                ]
            )
        setattr(self.context, args[0], args[1])
        return Reply([Text.assemble(("context: ", "dim"), (self.context.describe(), ""))])


# --------------------------------------------------------------------------- helpers


def _plan_summary(plan: Any) -> dict[str, Any]:
    """Best-effort summary without importing the delegation module (keeps stubs testable)."""

    try:
        from enzyme_x.workforce.delegation import plan_parallel_groups, plan_summary

        return plan_summary(plan, plan_parallel_groups(plan.delegations))
    except Exception:  # noqa: BLE001 - a stub plan has no groups; the panel still renders
        return {}


def _split(raw: str) -> list[str]:
    try:
        return shlex.split(raw)
    except ValueError:
        return raw.split()


def _after_command(line: str) -> str:
    _, _, rest = line.partition(" ")
    return rest.strip()


def _flag(args: Sequence[str], name: str) -> str | None:
    for index, item in enumerate(args):
        if item == name and index + 1 < len(args):
            return args[index + 1]
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return None


def _error(message: str, hint: str | None) -> RenderableType:
    body = Text.assemble(("Error: ", "bold red"), (message, ""))
    if hint:
        body.append("\nHint:  " + hint, style="dim")
    return Panel(body, border_style="red", padding=(0, 1))


class History:
    """A tiny line history persisted next to the data dir (never secrets, never payloads)."""

    def __init__(self, path: Path, limit: int = 500) -> None:
        self.path = path
        self.limit = limit
        self.lines: list[str] = []
        try:
            if path.exists():
                self.lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
        except OSError:
            self.lines = []

    def add(self, line: str) -> None:
        if not line.strip() or line == "/clear":
            return
        self.lines.append(line)
        self.lines = self.lines[-self.limit :]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        except OSError:
            pass  # history is a convenience, never a failure


def install_readline(history: History, commands: Sequence[str]) -> None:
    """Tab-complete slash commands and persist history, when readline is available."""

    try:
        import readline
    except ImportError:  # pragma: no cover - Windows without pyreadline
        return
    for entry in history.lines:
        readline.add_history(entry)

    def complete(text: str, state: int) -> str | None:
        matches = [name for name in commands if name.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(complete)
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")
