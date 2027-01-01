import { useCallback, useEffect, useState, type ReactNode } from "react";
import { apiGet, apiPost, fmt, qs } from "./api";
import { ErrorBox, Kv, LiveBar, Loading, StaleBanner, StatCard } from "./components";
import { useFetch } from "./useApi";
import { useLive } from "./useLive";

/*
 * Research Harness: the operator's view of a governed agent session.
 *
 * Everything is read from the harness API: the run's plan, the tool calls with their evidence
 * class, the persisted event timeline, checkpoints, artefacts and the approvals waiting for a
 * human. Two rules shape the page:
 *
 * 1. An agent statement is never rendered as a verified fact. Every row carries a provenance
 *    label (experimental evidence / literature claim / computational prediction / hypothesis /
 *    unclassified) and the legend says what the labels mean.
 * 2. A number that was never measured is written as "not metered", never as 0.
 */

type EvidenceKind =
  | "experimental"
  | "literature_assertion"
  | "computational"
  | "hypothesis"
  | "unknown"
  | string;

interface Check {
  name: string;
  status: string;
  detail: string;
  remediation: string | null;
}

interface HarnessHealth {
  status: string;
  harness_enabled: boolean;
  database_ready: boolean;
  checkpoint_store: string;
  engines_available: string[];
  engines_missing: string[];
  providers_configured: number;
  checks: Check[];
  checked_at: string;
  notes: string[];
  requirements?: { optional_packages: Record<string, boolean> };
}

interface ModelRoute {
  role: string;
  provider: string | null;
  model: string | null;
  temperature: number | null;
}

interface ModelCatalogue {
  enabled: boolean;
  engine: string | null;
  checkpoint_backend: string | null;
  providers: Array<{
    name: string;
    kind: string;
    api_key_env: string | null;
    api_key_present: boolean;
    base_url_configured: boolean;
    enabled: boolean;
    timeout_seconds?: number;
    native_package?: string | null;
  }>;
  routes: ModelRoute[];
  providers_configured: number;
  offline: boolean;
  telemetry: { mode: string; service_name: string } | null;
  notes: string[];
}

interface StepExecutionView {
  step_key: string;
  tool: string;
  status: string;
  attempts: number;
  gate: string | null;
  error: string | null;
  requirements: string[];
  started_at: string | null;
  finished_at: string | null;
}

interface ProvenanceView {
  execution_id: string;
  tool: string;
  service: string;
  evidence_class: EvidenceKind;
  duration_ms: number;
  output_checksum: string | null;
  artifacts: Array<{ name: string; sha256?: string | null; bytes?: number | null }>;
  started_at: string;
  finished_at: string;
  limitations: string[];
}

interface PlanStep {
  step_key: string;
  tool: string;
  purpose: string;
  required: boolean;
}

interface HarnessRun {
  run_id: string;
  session_id: string;
  iteration_id: string | null;
  objective: string;
  engine: string;
  state: string;
  plan: { planner: string; planner_version: string; rationale: string; steps: PlanStep[] } | null;
  budget: { max_steps: number; max_tool_calls: number; max_seconds: number };
  budget_usage: { steps: number; tool_calls: number; seconds: number; retries: number };
  steps: StepExecutionView[];
  invocations: ProvenanceView[];
  pending_step: string | null;
  pending_reason: string | null;
  error: string | null;
  summary: string | null;
  thread_id: string;
  checkpoint_sequence: number;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  limitations: string[];
}

interface Timeline {
  run_id: string;
  session_id: string;
  state: string;
  thread_id: string;
  events: Array<{
    event_type: string;
    at: string | null;
    state_from: string | null;
    state_to: string | null;
    payload: Record<string, unknown>;
  }>;
  steps: Array<{ step_key: string; tool: string; status: string; attempts: number; gate: string | null; risk: string | null; error: string | null }>;
  tool_calls: Array<{
    execution_id: string;
    tool: string;
    service: string;
    status: string;
    gate: string | null;
    evidence_class: EvidenceKind;
    duration_ms: number;
    output_checksum: string | null;
    error: string | null;
  }>;
  checkpoint_sequence: number;
  resumable: boolean;
}

interface ApprovalItem {
  run_id: string;
  session_id: string;
  objective: string;
  state: string;
  step_key: string | null;
  tool: string | null;
  risk: string | null;
  requirements: string[];
  reason: string | null;
  requested_at: string | null;
}

interface ApprovalQueue {
  count: number;
  items: ApprovalItem[];
  notes: string[];
}

interface ArtifactIndex {
  count: number;
  items: Array<{
    name: string;
    tool: string;
    sha256: string | null;
    bytes: number | null;
    description: string | null;
    downloadable: boolean;
    download_path: string;
  }>;
  root: string;
}

interface McpServer {
  name: string;
  title: string;
  description: string;
  transports: string[];
  tools: number;
  tool_names: string[];
  limitations: string[];
}

interface EgirSession {
  id: string;
  objective: string;
  status: string;
  current_iteration: number | null;
  termination_reason: string | null;
  llm_enabled: boolean;
  started_at: string | null;
}

interface HpcJob {
  job_id?: string;
  id?: string;
  status?: string;
  workload?: string;
  scheduler?: string;
  created_at?: string;
  submitted_at?: string;
}

const EVIDENCE_LABELS: Record<string, { text: string; cls: string; detail: string }> = {
  experimental: {
    text: "Experimental evidence",
    cls: "ok",
    detail: "Measured in an experiment recorded in the database.",
  },
  literature_assertion: {
    text: "Literature claim",
    cls: "info",
    detail: "Asserted by a publication; a claim, not a measurement.",
  },
  computational: {
    text: "Computational prediction",
    cls: "info",
    detail: "Produced by a model or a calculation; not an experimental measurement.",
  },
  hypothesis: {
    text: "Hypothesis",
    cls: "warn",
    detail: "A proposed explanation awaiting evidence.",
  },
  unknown: {
    text: "Unclassified",
    cls: "",
    detail: "The tool did not declare an evidence class. Treat as unverified.",
  },
};

export function EvidenceLabel({ kind }: { kind: EvidenceKind }) {
  const entry = EVIDENCE_LABELS[String(kind)] ?? EVIDENCE_LABELS.unknown;
  return (
    <span className={`badge ${entry.cls}`} title={entry.detail}>
      {entry.text}
    </span>
  );
}

function when(value: string | null | undefined): string {
  if (!value) return "—";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toISOString().replace("T", " ").replace(/\.\d+/, "");
}

function short(value: string | null | undefined, size = 10): string {
  if (!value) return "—";
  return value.length > size ? `${value.slice(0, size)}…` : value;
}

function statusTone(status: string): string {
  const s = status.toLowerCase();
  if (["ready", "ok", "completed", "allow", "available"].some((k) => s.includes(k))) return "ok";
  if (["degraded", "paused", "awaiting", "blocked", "partial"].some((k) => s.includes(k))) return "warn";
  if (["unavailable", "failed", "cancelled", "deny", "error"].some((k) => s.includes(k))) return "bad";
  return "";
}

export default function HarnessView() {
  const [sessionFilter, setSessionFilter] = useState("");
  const [selectedRun, setSelectedRun] = useState<string | null>(null);
  const [actor, setActor] = useState("operator");
  const [actionError, setActionError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  // Readiness, the approval queue and the run list are the three things that change while a run
  // executes, so they poll. The rest is read on demand.
  const health = useLive<HarnessHealth>("/api/v1/harness/health", [], { intervalMs: 5_000 });
  const models = useFetch<ModelCatalogue>("/api/v1/harness/models");
  const approvals = useLive<ApprovalQueue>("/api/v1/harness/approvals", [], { intervalMs: 5_000 });
  const mcp = useFetch<{ available: boolean; servers: McpServer[]; count: number; notes: string[] }>(
    "/api/v1/harness/mcp/servers",
  );
  const runs = useLive<HarnessRun[]>(
    `/api/v1/harness/runs${qs({ limit: 25, session_id: sessionFilter || undefined })}`,
    [sessionFilter],
    { intervalMs: 5_000 },
  );
  const hpc = useFetch<{ jobs: HpcJob[]; count: number; by_status?: Record<string, number> }>(
    "/api/v1/hpc/jobs?limit=10",
  );

  const runList = runs.data ?? [];
  const activeRunId = selectedRun ?? runList[0]?.run_id ?? null;

  const run = useFetch<HarnessRun>(activeRunId ? `/api/v1/harness/runs/${activeRunId}` : null, [activeRunId]);
  const timeline = useFetch<Timeline>(activeRunId ? `/api/v1/harness/runs/${activeRunId}/events` : null, [activeRunId]);
  const artifacts = useFetch<ArtifactIndex>(
    activeRunId ? `/api/v1/harness/runs/${activeRunId}/artifacts` : null,
    [activeRunId],
  );
  const session = useFetch<EgirSession>(
    run.data?.session_id ? `/api/v1/research/sessions/${run.data.session_id}` : null,
    [run.data?.session_id],
  );

  const refreshAll = useCallback(() => {
    health.reload();
    models.reload();
    approvals.reload();
    runs.reload();
    run.reload();
    timeline.reload();
    artifacts.reload();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [health.reload, models.reload, approvals.reload, runs.reload, run.reload, timeline.reload, artifacts.reload]);

  const decide = async (runId: string, stepKey: string | null, decision: "approve" | "reject") => {
    if (!stepKey) return;
    setBusy(`${runId}:${stepKey}`);
    setActionError(null);
    try {
      await apiPost(`/api/v1/harness/approvals/${runId}/${stepKey}`, {
        actor,
        decision,
        rationale: decision === "approve" ? "reviewed in the operations dashboard" : "refused in the dashboard",
      });
      refreshAll();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const lifecycle = async (action: "pause" | "resume" | "cancel") => {
    if (!activeRunId) return;
    setBusy(action);
    setActionError(null);
    try {
      if (action === "pause") {
        await apiPost(`/api/v1/harness/runs/${activeRunId}/pause`, { actor, reason: "paused from the dashboard" });
      } else if (action === "resume") {
        await apiPost(`/api/v1/harness/runs/${activeRunId}/resume`);
      } else {
        await apiPost(`/api/v1/harness/runs/${activeRunId}/cancel`, { reason: "cancelled from the dashboard" });
      }
      refreshAll();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <div className="ops-head">
        <div>
          <h2 className="ops-title">Research Harness</h2>
          <p className="mut">
            Governed agent sessions: what was planned, which tools ran with what provenance, what
            a human approved, and what the run claims. A tool result is evidence of a call — it is
            not a verified scientific fact.
          </p>
        </div>
        <div className="flex">
          <label className="inline-field">
            Acting as
            <input type="text" value={actor} onChange={(event) => setActor(event.target.value)} aria-label="Actor name recorded on decisions" />
          </label>
          <button type="button" className="btn secondary" onClick={refreshAll}>Refresh</button>
        </div>
      </div>

      <LiveBar
        ageSeconds={health.ageSeconds}
        loading={health.loading}
        error={health.error}
        paused={health.paused}
        intervalMs={health.intervalMs}
        onPause={health.setPaused}
        onInterval={health.setIntervalMs}
        onRefresh={refreshAll}
        label="live · harness"
      />

      {health.error && health.data ? (
        <StaleBanner ageSeconds={health.ageSeconds} error={health.error} onRetry={health.refresh} />
      ) : null}
      {health.error ? <ErrorBox message={health.error} error={health.error} onRetry={health.refresh} /> : null}
      {actionError ? <ErrorBox message={actionError} /> : null}

      <div className="panel">
        <div className="flex">
          <h2 style={{ margin: 0 }}>Deployment readiness</h2>
          {health.data ? (
            <span className={`badge ${statusTone(health.data.status)}`}>{health.data.status}</span>
          ) : null}
          <span className="spacer" />
          <span className="mut mono">{health.data ? `checked ${when(health.data.checked_at)}` : ""}</span>
        </div>
        {!health.data ? (
          health.loading ? <Loading label="Checking the harness…" /> : null
        ) : (
          <>
            <div className="grid cols-3" style={{ marginTop: 10 }}>
              <StatCard
                label="Engines available"
                value={health.data.engines_available.length}
                hint={
                  health.data.engines_missing.length
                    ? `not installed: ${health.data.engines_missing.join(", ")} (optional)`
                    : "all declared engines are installed"
                }
              />
              <StatCard
                label="Checkpoints"
                value={health.data.checkpoint_store}
                hint="A run resumes from its last checkpoint; terminal runs cannot be resumed."
              />
              <StatCard
                label="Model providers"
                value={health.data.providers_configured}
                hint={
                  health.data.providers_configured
                    ? "configured providers; env-var names only are shown below"
                    : "none configured — the deterministic engine needs no model"
                }
              />
            </div>
            <table className="data" style={{ marginTop: 12 }}>
              <thead><tr><th>Check</th><th>Status</th><th>Detail</th><th>Remediation</th></tr></thead>
              <tbody>
                {health.data.checks.map((check) => (
                  <tr key={check.name}>
                    <td className="mono">{check.name}</td>
                    <td><span className={`badge ${statusTone(check.status)}`}>{check.status}</span></td>
                    <td className="mut">{check.detail}</td>
                    <td className="mut">{check.remediation ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {health.data.notes.map((note) => <p className="mut" key={note}>{note}</p>)}
          </>
        )}
      </div>

      <ModelRoutes models={models.data} />

      <ApprovalQueuePanel
        queue={approvals.data}
        loading={approvals.loading}
        actor={actor}
        busy={busy}
        onDecide={decide}
      />

      <div className="grid cols-2">
        <section className="panel">
          <div className="flex">
            <h2 style={{ margin: 0 }}>Runs</h2>
            <span className="spacer" />
            <input
              type="search" placeholder="filter by EGIR session id" value={sessionFilter}
              onChange={(event) => setSessionFilter(event.target.value)}
              aria-label="Filter runs by EGIR session"
            />
          </div>
          {runs.error ? <ErrorBox message={runs.error} /> : null}
          {!runs.data ? <Loading label="Loading runs…" /> : runList.length === 0 ? (
            <p className="mut">
              No harness run yet. Create one with <code>enzyme-x harness run &lt;session-id&gt;</code>{" "}
              or the offline demo: <code>enzyme-x harness demo</code>.
            </p>
          ) : (
            <div className="list-scroll" style={{ maxHeight: 320 }}>
              <table className="data">
                <thead><tr><th>Run</th><th>State</th><th>Engine</th><th>Steps</th><th>Created</th></tr></thead>
                <tbody>
                  {runList.map((item) => (
                    <tr
                      key={item.run_id}
                      className={`clickable ${item.run_id === activeRunId ? "selected" : ""}`}
                      onClick={() => setSelectedRun(item.run_id)}
                      tabIndex={0}
                      onKeyDown={(event) => { if (event.key === "Enter") setSelectedRun(item.run_id); }}
                      aria-selected={item.run_id === activeRunId}
                    >
                      <td className="mono">{short(item.run_id)}</td>
                      <td><span className={`badge ${statusTone(item.state)}`}>{item.state}</span></td>
                      <td>{item.engine}</td>
                      <td>{item.steps.length}</td>
                      <td className="mut">{when(item.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="panel">
          <h2>HPC jobs</h2>
          {hpc.error ? <p className="mut">HPC endpoint unavailable: {hpc.error}</p> : !hpc.data ? (
            <Loading label="Loading HPC jobs…" />
          ) : hpc.data.count === 0 ? (
            <p className="mut">
              No job was recorded in this deployment. Jobs are written by the Slurm/local scheduler,
              never invented by the dashboard.
            </p>
          ) : (
            <>
              <Kv rows={Object.entries(hpc.data.by_status ?? {}).map(([status, count]) => [status, fmt(count)] as [string, ReactNode])} />
              <table className="data">
                <thead><tr><th>Job</th><th>Status</th><th>Workload</th><th>Submitted</th></tr></thead>
                <tbody>
                  {hpc.data.jobs.map((job, index) => (
                    <tr key={String(job.job_id ?? job.id ?? index)}>
                      <td className="mono">{short(String(job.job_id ?? job.id ?? "—"), 12)}</td>
                      <td><span className={`badge ${statusTone(String(job.status ?? ""))}`}>{job.status ?? "—"}</span></td>
                      <td>{job.workload ?? "—"}</td>
                      <td className="mut">{when(job.submitted_at ?? job.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mut">Sample basis: the {hpc.data.count} job record(s) in the local job store.</p>
            </>
          )}
        </section>
      </div>

      {run.error ? <ErrorBox message={run.error} /> : null}
      {!activeRunId ? null : !run.data ? (
        <Loading label="Loading the selected run…" />
      ) : (
        <>
          <RunHeader
            run={run.data}
            session={session.data}
            busy={busy}
            onLifecycle={lifecycle}
          />
          <div className="grid cols-2">
            <PlanPanel run={run.data} timeline={timeline.data} />
            <CheckpointPanel run={run.data} timeline={timeline.data} />
          </div>
          <TimelinePanel timeline={timeline.data} />
          <ArtefactPanel index={artifacts.data} runId={run.data.run_id} />
          <ReportPanel runId={run.data.run_id} />
        </>
      )}

      <McpPanel status={mcp.data} error={mcp.error} />
      <ProvenanceLegend />
    </div>
  );
}

/* ------------------------------ model routes ------------------------------ */

function ModelRoutes({ models }: { models: ModelCatalogue | null }) {
  if (!models) return null;
  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>Model routes</h2>
        <span className={`badge ${models.offline ? "warn" : "ok"}`}>
          {models.offline ? "offline / deterministic" : `${models.providers_configured} provider(s)`}
        </span>
        <span className="spacer" />
        {models.telemetry ? (
          <span className="mut mono">telemetry: {models.telemetry.mode} · {models.telemetry.service_name}</span>
        ) : null}
      </div>
      {models.providers.length === 0 ? (
        <p className="mut" style={{ marginTop: 6 }}>
          No provider is configured. The deterministic engine makes no network call; agent engines
          need a provider configured by environment variable (see <code>enzyme-x harness models</code>).
        </p>
      ) : (
        <table className="data">
          <thead>
            <tr><th>Provider</th><th>Kind</th><th>API key env</th><th>Key present</th><th>Base URL set</th><th>Enabled</th></tr>
          </thead>
          <tbody>
            {models.providers.map((provider) => (
              <tr key={provider.name}>
                <td>{provider.name}</td>
                <td>{provider.kind}</td>
                <td className="mono">{provider.api_key_env ?? "—"}</td>
                <td>{provider.api_key_present ? "yes" : "no"}</td>
                <td>{provider.base_url_configured ? "yes" : "no"}</td>
                <td>{provider.enabled ? "yes" : "no"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {models.routes.length ? (
        <table className="data">
          <thead><tr><th>Role</th><th>Provider</th><th>Model</th><th>Temperature</th></tr></thead>
          <tbody>
            {models.routes.map((route) => (
              <tr key={route.role}>
                <td>{route.role}</td>
                <td>{route.provider ?? "—"}</td>
                <td className="mono">{route.model ?? "—"}</td>
                <td>{route.temperature ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      <p className="mut">
        Only environment-variable <em>names</em> are displayed; a credential value never leaves the
        environment. A route names a provider — it does not promise the model is reachable.
      </p>
    </section>
  );
}

/* -------------------------------- approvals ------------------------------- */

function ApprovalQueuePanel({
  queue, loading, actor, busy, onDecide,
}: {
  queue: ApprovalQueue | null;
  loading: boolean;
  actor: string;
  busy: string | null;
  onDecide: (runId: string, stepKey: string | null, decision: "approve" | "reject") => void;
}) {
  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>Awaiting a human</h2>
        {queue ? <span className={`badge ${queue.count ? "warn" : "ok"}`}>{queue.count}</span> : null}
        <span className="spacer" />
        <span className="mut">Decisions are recorded as EGIR research decisions naming you.</span>
      </div>
      {!queue ? (
        loading ? <Loading label="Loading the approval queue…" /> : null
      ) : queue.count === 0 ? (
        <p className="mut" style={{ marginTop: 6 }}>
          Nothing is waiting. Gated tools (governance writes, expensive compute, external
          submission) stop a run here until a named human decides.
        </p>
      ) : (
        <table className="data">
          <thead>
            <tr><th>Run</th><th>Step</th><th>Tool</th><th>Risk</th><th>Requirements</th><th>Requested</th><th>Decision</th></tr>
          </thead>
          <tbody>
            {queue.items.map((item) => (
              <tr key={`${item.run_id}-${item.step_key ?? "pending"}`}>
                <td className="mono">{short(item.run_id)}</td>
                <td className="mono">{item.step_key ?? "—"}</td>
                <td>{item.tool ?? "—"}</td>
                <td>{item.risk ? <span className="badge warn">{item.risk}</span> : "—"}</td>
                <td className="mut">{item.requirements.length ? item.requirements.join(", ") : "—"}</td>
                <td className="mut">{when(item.requested_at)}</td>
                <td>
                  <div className="flex">
                    <button
                      type="button" className="btn" disabled={!item.step_key || busy === `${item.run_id}:${item.step_key}`}
                      onClick={() => onDecide(item.run_id, item.step_key, "approve")}
                      title={`Approve as ${actor}`}
                    >
                      Approve
                    </button>
                    <button
                      type="button" className="btn secondary" disabled={!item.step_key || busy === `${item.run_id}:${item.step_key}`}
                      onClick={() => onDecide(item.run_id, item.step_key, "reject")}
                      title={`Reject as ${actor}`}
                    >
                      Reject
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {queue?.notes.map((note) => <p className="mut" key={note}>{note}</p>)}
    </section>
  );
}

/* ----------------------------------- run ---------------------------------- */

function RunHeader({
  run, session, busy, onLifecycle,
}: {
  run: HarnessRun;
  session: EgirSession | null;
  busy: string | null;
  onLifecycle: (action: "pause" | "resume" | "cancel") => void;
}) {
  const terminal = ["completed", "completed_with_limitations", "failed", "cancelled"].includes(run.state);
  const paused = run.state === "paused";
  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>Run {short(run.run_id, 12)}</h2>
        <span className={`badge ${statusTone(run.state)}`}>{run.state}</span>
        <span className="spacer" />
        <button type="button" className="btn secondary" onClick={() => onLifecycle("pause")} disabled={terminal || paused || busy !== null}>
          Pause
        </button>
        <button type="button" className="btn secondary" onClick={() => onLifecycle("resume")} disabled={terminal || busy !== null}>
          Resume
        </button>
        <button type="button" className="btn danger" onClick={() => onLifecycle("cancel")} disabled={terminal || busy !== null}>
          Cancel
        </button>
      </div>
      <p style={{ margin: "8px 0" }}>{run.objective}</p>
      <div className="grid cols-2">
        <Kv rows={[
          ["EGIR session", <span className="mono">{short(run.session_id, 12)}</span>],
          ["EGIR state", session ? <span className={`badge ${statusTone(session.status)}`}>{session.status}</span> : "—"],
          ["Iteration", run.iteration_id ? short(run.iteration_id, 12) : "—"],
          ["Engine", run.engine],
          ["Planner", run.plan ? `${run.plan.planner} v${run.plan.planner_version}` : "—"],
          ["Budget used", `${run.budget_usage.steps}/${run.budget.max_steps} steps · ${run.budget_usage.tool_calls}/${run.budget.max_tool_calls} tool calls`],
        ]} />
        <Kv rows={[
          ["Started", when(run.started_at)],
          ["Finished", when(run.finished_at)],
          ["Checkpoints", fmt(run.checkpoint_sequence)],
          ["Thread", <span className="mono">{short(run.thread_id, 16)}</span>],
          ["Model route / cost", <span className="mut">not metered for the {run.engine} engine</span>],
          ["Error", run.error ?? "—"],
        ]} />
      </div>
      {run.pending_step ? (
        <div className="note warn">
          Step <code>{run.pending_step}</code> is waiting for a decision
          {run.pending_reason ? `: ${run.pending_reason}` : "."} Approve or reject it in the queue above.
        </div>
      ) : null}
      {run.limitations.length ? (
        <ul className="tight">{run.limitations.map((line) => <li key={line} className="mut">{line}</li>)}</ul>
      ) : null}
      {run.summary ? <p className="mut">{run.summary}</p> : null}
    </section>
  );
}

function PlanPanel({ run, timeline }: { run: HarnessRun; timeline: Timeline | null }) {
  const steps = run.plan?.steps ?? [];
  const executions = new Map((timeline?.steps ?? run.steps).map((step) => [step.step_key, step]));
  return (
    <section className="panel">
      <h2>Plan and assignments</h2>
      {run.plan?.rationale ? <p className="mut">{run.plan.rationale}</p> : null}
      {steps.length === 0 ? (
        <p className="mut">
          This run has no persisted plan (it was created without operator steps and the planner
          produced none before stopping).
        </p>
      ) : (
        <table className="data">
          <thead><tr><th>#</th><th>Step</th><th>Tool</th><th>Status</th><th>Attempts</th></tr></thead>
          <tbody>
            {steps.map((step, index) => {
              const execution = executions.get(step.step_key);
              const status = execution?.status ?? "not started";
              return (
                <tr key={step.step_key}>
                  <td>{index + 1}</td>
                  <td><code>{step.step_key}</code><div className="mut">{step.purpose || ""}</div></td>
                  <td className="mono">{step.tool}</td>
                  <td><span className={`badge ${statusTone(status)}`}>{status}</span></td>
                  <td>{execution?.attempts ?? 0}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      <p className="mut">
        Each step is a tool call, not an assertion about biology. A step marked “blocked” was
        refused by policy or by a human; it did not run.
      </p>
    </section>
  );
}

function CheckpointPanel({ run, timeline }: { run: HarnessRun; timeline: Timeline | null }) {
  const resumable = timeline?.resumable ?? !["completed", "completed_with_limitations", "failed", "cancelled"].includes(run.state);
  return (
    <section className="panel">
      <h2>Checkpoints and resumability</h2>
      <Kv rows={[
        ["Checkpoint sequence", fmt(run.checkpoint_sequence)],
        ["Resumable", resumable ? "yes — completed steps are skipped on resume" : "no — the run is terminal"],
        ["Thread", <span className="mono">{run.thread_id}</span>],
        ["Retries used", fmt(run.budget_usage.retries)],
      ]} />
      <p className="mut">
        A checkpoint is written after each step. Resuming replays the stored state rather than
        re-running completed tools, so a resumed run cannot silently re-apply a write.
      </p>
      {run.steps.some((step) => step.error) ? (
        <>
          <h3>Step errors</h3>
          <ul className="tight">
            {run.steps.filter((step) => step.error).map((step) => (
              <li key={step.step_key}><code>{step.step_key}</code>: {step.error}</li>
            ))}
          </ul>
        </>
      ) : null}
    </section>
  );
}

function TimelinePanel({ timeline }: { timeline: Timeline | null }) {
  if (!timeline) return <Loading label="Loading the event timeline…" />;
  return (
    <section className="panel">
      <h2>Tool calls, evidence and duration</h2>
      <p className="mut">
        Unit: one row per persisted tool call. Duration is wall-clock time inside the tool,
        measured by the harness. Evidence labels say what kind of knowledge the call produced.
      </p>
      {timeline.tool_calls.length === 0 ? (
        <p className="mut">No tool call was recorded for this run.</p>
      ) : (
        <table className="data">
          <thead>
            <tr><th>Tool</th><th>Service</th><th>Status</th><th>Gate</th><th>Evidence</th><th>Duration</th><th>Output checksum</th></tr>
          </thead>
          <tbody>
            {timeline.tool_calls.map((call) => (
              <tr key={call.execution_id}>
                <td className="mono">{call.tool}</td>
                <td className="mut mono">{short(call.service, 34)}</td>
                <td><span className={`badge ${statusTone(call.status)}`}>{call.status}</span></td>
                <td className="mut">{call.gate ?? "—"}</td>
                <td><EvidenceLabel kind={call.evidence_class} /></td>
                <td>{fmt(call.duration_ms, 0)} ms</td>
                <td className="mono">{call.output_checksum ? short(call.output_checksum, 12) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <h3>Event timeline</h3>
      {timeline.events.length === 0 ? (
        <p className="mut">No event was persisted for this run.</p>
      ) : (
        <div className="timeline">
          {timeline.events.map((event, index) => (
            <div className="event" key={`${event.event_type}-${index}`}>
              <strong>{event.event_type}</strong>{" "}
              <span className="mut mono">{when(event.at)}</span>
              {event.state_from || event.state_to ? (
                <span className="mut"> · {event.state_from ?? "—"} → {event.state_to ?? "—"}</span>
              ) : null}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function ArtefactPanel({ index, runId }: { index: ArtifactIndex | null; runId: string }) {
  return (
    <section className="panel">
      <h2>Artefacts</h2>
      {!index ? (
        <Loading label="Loading artefact metadata…" />
      ) : index.count === 0 ? (
        <p className="mut">This run produced no artefact. Artefacts are written by tools, not by the UI.</p>
      ) : (
        <>
          <table className="data">
            <thead><tr><th>Name</th><th>Tool</th><th>Bytes</th><th>SHA-256</th><th>Download</th></tr></thead>
            <tbody>
              {index.items.map((item) => (
                <tr key={`${item.name}-${item.tool}`}>
                  <td className="mono">{item.name}</td>
                  <td className="mut">{item.tool}</td>
                  <td>{item.bytes !== null ? fmt(item.bytes) : "—"}</td>
                  <td className="mono">{item.sha256 ? short(item.sha256, 16) : "—"}</td>
                  <td>
                    {item.downloadable ? (
                      <a href={item.download_path}>download</a>
                    ) : (
                      <span className="mut" title="Stored outside the data directory">metadata only</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mut">
            Only files stored under <span className="mono">{index.root}</span> are downloadable; a
            checksum is the reproducible part of an artefact.
          </p>
        </>
      )}
      <p className="mut mono">run {short(runId, 12)}</p>
    </section>
  );
}

function ReportPanel({ runId }: { runId: string }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setText(null);
    setError(null);
    fetch(`/api/v1/harness/runs/${runId}/report`, { headers: { Accept: "text/markdown" } })
      .then(async (response) => {
        if (!response.ok) throw new Error(`report -> HTTP ${response.status}`);
        const body = await response.text();
        if (!cancelled) setText(body);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      });
    return () => { cancelled = true; };
  }, [runId]);

  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>Scientific report</h2>
        <span className="spacer" />
        <a href={`/api/v1/harness/runs/${runId}/report?download=true`}>download Markdown</a>
      </div>
      <p className="mut">
        Rendered from the persisted rows: plan, steps, tool provenance, checksums, event timeline,
        limitations. It records what the tools returned; it promotes nothing to a verified fact.
      </p>
      {error ? <ErrorBox message={error} /> : text === null ? <Loading label="Rendering the report…" /> : (
        <pre className="report">{text}</pre>
      )}
    </section>
  );
}

function McpPanel({
  status, error,
}: {
  status: { available: boolean; servers: McpServer[]; count: number; notes: string[] } | null;
  error: string | null;
}) {
  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>MCP servers</h2>
        {status ? <span className={`badge ${status.available ? "ok" : "warn"}`}>{status.available ? "package installed" : "package not installed"}</span> : null}
        <span className="spacer" />
        <span className="mut">{status ? `${status.count} server(s)` : ""}</span>
      </div>
      {error ? <p className="mut">MCP status unavailable: {error}</p> : !status ? (
        <Loading label="Loading MCP servers…" />
      ) : (
        <>
          <table className="data">
            <thead><tr><th>Server</th><th>Transports</th><th>Tools</th><th>Limitations</th></tr></thead>
            <tbody>
              {status.servers.map((server) => (
                <tr key={server.name}>
                  <td>{server.name}<div className="mut">{server.title}</div></td>
                  <td className="mono">{server.transports.join(", ")}</td>
                  <td>{server.tools}</td>
                  <td className="mut">{server.limitations.length ? server.limitations.join("; ") : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {status.notes.map((note) => <p className="mut" key={note}>{note}</p>)}
        </>
      )}
    </section>
  );
}

function ProvenanceLegend() {
  return (
    <section className="panel">
      <h2>How to read this page</h2>
      <div className="grid cols-2">
        <div>
          <p className="mut">Every tool call and every evidence row carries one of these labels:</p>
          <ul className="tight">
            {Object.entries(EVIDENCE_LABELS).map(([key, entry]) => (
              <li key={key}>
                <EvidenceLabel kind={key} /> <span className="mut">— {entry.detail}</span>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <p className="mut">What the harness does and does not promise:</p>
          <ul className="tight">
            <li>A completed step means the tool ran and returned; it does not mean the answer is right.</li>
            <li>Gated tools (governance writes, expensive compute, external submission) need a named human; the API never approves for itself.</li>
            <li>Token and cost usage is shown only where the engine meters it; the deterministic engine does not.</li>
            <li>An artefact checksum makes a file reproducible; it says nothing about its scientific validity.</li>
          </ul>
        </div>
      </div>
    </section>
  );
}
