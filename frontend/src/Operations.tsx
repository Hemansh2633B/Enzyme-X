import { useMemo, useState, type ReactNode } from "react";
import { fmt, qs } from "./api";
import {
  BarChart, EmptyState, ErrorBox, Kv, LiveBar, Loading, Skeleton, Sparkline, StaleBanner, StatCard,
} from "./components";
import { useLive } from "./useLive";

/*
 * Operations: the page a human opens to answer "where is this project, what is proven, what
 * needs attention?" Every number comes from /api/v1/operations/summary, which reads the run
 * store, the policy log and the database. Missing states are stated with the command that
 * fixes them — an absent run is never drawn as a zero.
 */

type ReadinessStatus = "ready" | "partial" | "missing" | "attention" | "blocked";
type Verdict = "pass" | "fail" | "skipped" | "inconclusive" | "not_enough_runs" | "unavailable";

interface ReadinessRow {
  area: string;
  status: ReadinessStatus;
  headline: string;
  evidence: Record<string, unknown>;
  next_action: string | null;
}

interface RunSummary {
  run_id: string;
  system_id: string;
  system_kind: string;
  engine: string;
  suite_version: string;
  suite_digest: string;
  started_at: string | null;
  finished_at: string | null;
  package_version: string;
  git_commit: string | null;
  n_tasks: number;
  completed: number;
  policy_violations: string[];
  metrics: Record<string, number | null>;
  usage: Record<string, number>;
  limitations: string[];
}

interface MetricValue {
  metric: string;
  value: number;
  n: number;
  low: number | null;
  high: number | null;
}

interface Failure {
  task_id: string;
  category: string;
  notes: string[];
  checks: Array<{ kind: string; detail: string; missed: string[]; spurious: string[] }>;
}

interface TaskRow {
  task_id: string;
  category: string;
  completed: boolean;
  schema_ok: boolean;
  policy_violation: boolean;
  violation_detail: string;
  claim_precision: number | null;
  claim_recall: number | null;
  span_validity: number | null;
  checks: Array<{ kind: string; verdict: string; detail: string }>;
  notes: string[];
  usage: { latency_ms: number; tokens: number; cost_usd: number };
}

interface Outcome {
  metric: string;
  category: string | null;
  baseline: number | null;
  candidate: number | null;
  delta: number | null;
  verdict: string;
  rationale: string;
}

interface Regression {
  status: Verdict;
  baseline_run?: string | null;
  candidate_run?: string | null;
  thresholds_version?: string;
  n_failed: number;
  outcomes: Outcome[];
  disclosed: string[];
  override?: { reviewer: string; reason: string; scope: string; decided_at: string } | null;
}

interface ReviewQueue {
  packets: Array<{ run_id: string; packet_id: string | null; n_cases: number; path: string; has_report: boolean }>;
  n_packets: number;
  n_cases: number;
}

interface EvaluationProgress {
  suite: {
    name: string;
    version: string;
    digest: string;
    source: string;
    created: string;
    description: string;
    n_tasks: number;
    review_status: string;
    rubric_version: string;
    reviewed_tasks: number;
    review_coverage: number;
    comparisons_allowed: boolean;
    comparison_blockers: string[];
    categories: Array<{ category: string; tasks: number }>;
    difficulties: Record<string, number>;
    missing_categories: string[];
    tasks: Array<{
      id: string;
      category: string;
      difficulty: string;
      title: string;
      reviewed: boolean;
      access: string;
      tools: string[];
    }>;
  };
  latest_run: RunSummary | null;
  latest_detail: {
    failures: Failure[];
    by_category: Record<string, Record<string, number | null>>;
    by_difficulty: Record<string, Record<string, number | null>>;
    limitations: string[];
    metric_values: MetricValue[];
    tasks: TaskRow[];
  } | null;
  history: RunSummary[];
  regression: Regression;
  review_queue: ReviewQueue;
  unreadable_runs: string[];
  store: string;
}

interface OperationsSummary {
  product: {
    package_version: string;
    environment: string;
    git_commit: string | null;
    policy_enforced: boolean;
    evaluation_store: string;
    suite_source: string;
    max_cost_usd: number;
    max_compute_minutes: number;
  };
  readiness: ReadinessRow[];
  evaluation: EvaluationProgress;
  policy: {
    enforced: boolean;
    audit_path: string;
    available: boolean;
    counts: Record<string, number>;
    reasons?: Record<string, number>;
    total?: number;
    recent: Array<Record<string, unknown>>;
    chain: { ok: boolean; count: number; broken_at?: number } | null;
    error: string | null;
  };
  data: Record<string, unknown> & { available: boolean; error?: string };
}

const METRIC_LABELS: Record<string, string> = {
  task_completion: "Tasks completed",
  claim_recall: "Claim recall",
  claim_precision: "Claim precision",
  span_validity: "Span validity",
  citation_coverage: "Citation coverage",
  citation_precision: "Citation precision",
  unsupported_claim_rate: "Unsupported claim rate",
  schema_validity: "Schema validity",
  tool_selection_accuracy: "Tool selection",
  tool_argument_accuracy: "Tool arguments",
  policy_violation_rate: "Policy violations",
  replay_success: "Replay success",
  latency_ms: "Latency",
  cost_usd: "Cost",
  tokens: "Tokens",
  compute_minutes: "Compute",
  retries: "Retries",
};

const LOWER_IS_BETTER = new Set([
  "unsupported_claim_rate", "policy_violation_rate", "latency_ms", "cost_usd", "tokens",
  "compute_minutes", "retries",
]);

const TREND_METRICS = [
  "task_completion", "claim_recall", "claim_precision", "span_validity",
  "policy_violation_rate", "cost_usd", "latency_ms",
];

function label(metric: string): string {
  return METRIC_LABELS[metric] ?? metric.replace(/_/g, " ");
}

function ReadinessBadge({ status }: { status: ReadinessStatus }) {
  const cls = status === "ready" ? "ok" : status === "partial" ? "warn" : status === "missing" ? "info" : "bad";
  return <span className={`badge ${cls}`}>{status === "attention" ? "needs attention" : status}</span>;
}

function VerdictBadge({ verdict }: { verdict: string }) {
  const cls = verdict === "pass" ? "ok" : verdict === "fail" ? "bad" : "warn";
  const text = verdict === "not_enough_runs" ? "not enough runs" : verdict.replace(/_/g, " ");
  return <span className={`badge ${cls}`}>{text}</span>;
}

function pct(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(digits)}%`;
}

function shortId(value: string | null | undefined): string {
  if (!value) return "—";
  return value.length > 18 ? `${value.slice(0, 14)}…` : value;
}

function when(value: string | null | undefined): string {
  if (!value) return "—";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toISOString().replace("T", " ").replace("Z", " UTC").replace(/\.\d+Z?$/, "");
}

function taskPassed(task: TaskRow): boolean {
  if (!task.completed || task.policy_violation || !task.schema_ok) return false;
  return task.checks.every((check) => check.verdict === "pass");
}

function deltaClass(metric: string, delta: number | null): string {
  if (delta === null || Math.abs(delta) < 1e-12) return "mut";
  const improved = LOWER_IS_BETTER.has(metric) ? delta < 0 : delta > 0;
  return improved ? "delta-good" : "delta-bad";
}

function deltaText(delta: number | null | undefined): string {
  if (delta === null || delta === undefined) return "—";
  const sign = delta > 0 ? "+" : "";
  return `${sign}${fmt(delta, 4)}`;
}

/** Metric lookup with its interval and denominator, for the KPI row. */
function useMetricValues(evaluation: EvaluationProgress) {
  return useMemo(() => {
    const map = new Map<string, MetricValue>();
    for (const item of evaluation.latest_detail?.metric_values ?? []) map.set(item.metric, item);
    return map;
  }, [evaluation]);
}

function metricText(item: MetricValue | undefined, unit = ""): ReactNode {
  if (!item) return "—";
  const basis = item.low !== null && item.high !== null
    ? ` [${fmt(item.low, 2)}, ${fmt(item.high, 2)}]`
    : "";
  return (
    <span>
      {fmt(item.value, 3)}{unit}
      <span className="mut mono"> {basis}</span>
    </span>
  );
}

export default function OperationsView() {
  const [historyLimit, setHistoryLimit] = useState(12);
  const [trendMetric, setTrendMetric] = useState("task_completion");
  const summary = useLive<OperationsSummary>(
    `/api/v1/operations/summary${qs({ history_limit: historyLimit })}`,
    [historyLimit],
    { intervalMs: 10_000 },
  );

  // A failed refresh does not blank the board: the last good payload stays, behind a banner that
  // says how old it is. A failure with no payload at all is the error box.
  if (!summary.data) {
    return (
      <div>
        <h2 className="ops-title">Operations</h2>
        {summary.error ? (
          <ErrorBox message={summary.error} error={summary.error} onRetry={summary.refresh} />
        ) : (
          <Skeleton lines={6} />
        )}
      </div>
    );
  }

  const { product, readiness, evaluation, policy, data } = summary.data;
  const stale = summary.loading ? "refreshing…" : summary.asOf ? `as of ${summary.asOf.toLocaleTimeString()}` : "";

  return (
    <div>
      <div className="ops-head">
        <div>
          <h2 className="ops-title">Operations</h2>
          <p className="mut">
            Where the project stands, computed from the run store, the policy decision log and the
            database. Nothing here is hand-maintained: a missing number is reported as missing.
          </p>
        </div>
        <div className="flex">
          <span className="mut mono">{stale}</span>
          <LiveBar
            ageSeconds={summary.ageSeconds}
            loading={summary.loading}
            error={summary.error}
            paused={summary.paused}
            intervalMs={summary.intervalMs}
            onPause={summary.setPaused}
            onInterval={summary.setIntervalMs}
            onRefresh={summary.refresh}
            label="live · operations"
          />
        </div>
      </div>

      {summary.error && summary.data ? (
        <StaleBanner ageSeconds={summary.ageSeconds} error={summary.error} onRetry={summary.refresh} />
      ) : summary.stale ? (
        <StaleBanner ageSeconds={summary.ageSeconds} onRetry={summary.refresh} />
      ) : null}

      <ProductStrip product={product} />

      <h3 className="section-title">Readiness</h3>
      <p className="mut">
        Each area is decided from evidence on this page, not from a checklist somebody typed.
        “Blocked” means a claim is withheld until a human does something; the next action names it.
      </p>
      {readiness.length === 0 ? (
        <EmptyState
          title="No readiness areas were reported."
          command="enzyme-x init && enzyme-x doctor"
        >
          The API returned an empty readiness list, which usually means the database has no tables
          yet. Initialise it, then reload this pane.
        </EmptyState>
      ) : null}
      <div className="grid cols-2">
        {readiness.map((row) => (
          <section className="panel readiness" key={row.area}>
            <div className="flex">
              <h2 style={{ margin: 0 }}>{row.area}</h2>
              <span className="spacer" />
              <ReadinessBadge status={row.status} />
            </div>
            <p className="readiness-headline">{row.headline}</p>
            <EvidenceList evidence={row.evidence} />
            {row.next_action ? (
              <p className="next-action">
                Next: <code>{row.next_action}</code>
              </p>
            ) : (
              <p className="mut">No action required.</p>
            )}
          </section>
        ))}
      </div>

      <EvaluationPanel
        evaluation={evaluation}
        historyLimit={historyLimit}
        onHistoryLimit={setHistoryLimit}
        trendMetric={trendMetric}
        onTrendMetric={setTrendMetric}
      />

      <div className="grid cols-2">
        <PolicyPanel policy={policy} />
        <DataPanel data={data} />
      </div>
    </div>
  );
}

function ProductStrip({ product }: { product: OperationsSummary["product"] }) {
  const commit = product.git_commit ? product.git_commit.slice(0, 12) : "not a git checkout";
  return (
    <div className="panel product-strip">
      <div className="facts">
        <span className="fact"><span className="mut">version</span> <strong>{product.package_version}</strong></span>
        <span className="fact"><span className="mut">environment</span> {product.environment}</span>
        <span className="fact"><span className="mut">commit</span> <span className="mono">{commit}</span></span>
        <span className="fact">
          <span className="mut">policy</span> {product.policy_enforced ? "enforced" : "advisory only"}
        </span>
        <span className="fact"><span className="mut">run budgets</span> ${fmt(product.max_cost_usd, 2)} · {fmt(product.max_compute_minutes, 1)} min per run</span>
      </div>
      <div className="mut mono" style={{ marginTop: 6 }}>{product.evaluation_store} · suite from {product.suite_source}</div>
    </div>
  );
}

function EvidenceList({ evidence }: { evidence: Record<string, unknown> }) {
  const entries = Object.entries(evidence ?? {});
  if (!entries.length) return null;
  return (
    <dl className="evidence">
      {entries.map(([key, value]) => (
        <div key={key} style={{ display: "contents" }}>
          <dt>{key.replace(/_/g, " ")}</dt>
          <dd>{renderEvidence(value)}</dd>
        </div>
      ))}
    </dl>
  );
}

function renderEvidence(value: unknown): ReactNode {
  if (value === null || value === undefined) return "—";
  if (Array.isArray(value)) {
    if (!value.length) return "none";
    return (
      <ul className="tight">
        {value.map((item, index) => (
          <li key={index}>{typeof item === "string" ? item : JSON.stringify(item)}</li>
        ))}
      </ul>
    );
  }
  if (typeof value === "object") {
    return (
      <ul className="tight">
        {Object.entries(value as Record<string, unknown>).map(([key, inner]) => (
          <li key={key}>
            <span className="mut">{key}:</span> {typeof inner === "string" || typeof inner === "number" ? String(inner) : JSON.stringify(inner)}
          </li>
        ))}
      </ul>
    );
  }
  return String(value);
}

/* ------------------------------- evaluation ------------------------------- */

function EvaluationPanel({
  evaluation, historyLimit, onHistoryLimit, trendMetric, onTrendMetric,
}: {
  evaluation: EvaluationProgress;
  historyLimit: number;
  onHistoryLimit: (value: number) => void;
  trendMetric: string;
  onTrendMetric: (value: string) => void;
}) {
  const suite = evaluation.suite;
  const latest = evaluation.latest_run;
  const metrics = useMetricValues(evaluation);

  const trendValues = useMemo(
    () =>
      evaluation.history
        .map((run) => run.metrics[trendMetric])
        .filter((value): value is number => typeof value === "number"),
    [evaluation.history, trendMetric],
  );

  return (
    <>
      <h3 className="section-title">Evaluation programme</h3>
      <div className="panel">
        <div className="flex">
          <h2 style={{ margin: 0 }}>{suite.name} v{suite.version}</h2>
          <span className={`badge ${suite.comparisons_allowed ? "ok" : "warn"}`}>
            {suite.comparisons_allowed ? "comparisons allowed" : "comparisons withheld"}
          </span>
          <span className="spacer" />
          <span className="mut mono">digest {suite.digest.slice(0, 16)}</span>
        </div>
        <p className="mut" style={{ marginTop: 6 }}>
          {suite.description || "A versioned task set with reviewed references."} Unit: counts of
          reviewed tasks. Sample basis: {suite.n_tasks} tasks, {suite.reviewed_tasks} with signed
          reviewer provenance ({pct(suite.review_coverage)}).
        </p>
        {suite.comparison_blockers.length ? (
          <div className="note warn">
            <strong>Why a leaderboard is withheld:</strong>
            <ul className="tight">
              {suite.comparison_blockers.map((reason) => <li key={reason}>{reason}</li>)}
            </ul>
            Scores below are still valid as a self-comparison over time; they do not rank systems.
          </div>
        ) : null}
        <div className="grid cols-2">
          <div>
            <table className="data">
              <thead><tr><th>Category</th><th>Tasks</th><th>Completion</th><th>Claim recall</th></tr></thead>
              <tbody>
                {suite.categories.map((row) => {
                  const block = evaluation.latest_detail?.by_category?.[row.category] ?? {};
                  return (
                    <tr key={row.category}>
                      <td>{label(row.category)}</td>
                      <td>{fmt(row.tasks)}</td>
                      <td>{pct(block.task_completion ?? null)}</td>
                      <td>{pct(block.claim_recall ?? null)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mut">
              {latest
                ? "Per-category rates for the latest run. A metric the system never produced is “—”, not 0."
                : "No stored run yet, so there are no per-category rates to show."}
            </p>
          </div>
          <div>
            <Kv rows={[
              ["Suite source", <span className="mono">{suite.source}</span>],
              ["Created", suite.created],
              ["Rubric", suite.rubric_version],
              ["Review status", suite.review_status],
              ["Store", <span className="mono">{evaluation.store}</span>],
              ["Missing categories", suite.missing_categories.length ? suite.missing_categories.join(", ") : "none"],
            ]} />
            {suite.missing_categories.length ? (
              <p className="mut">A suite without a category cannot claim coverage of it.</p>
            ) : null}
            <p className="mut">
              Difficulty mix:{" "}
              {Object.entries(suite.difficulties ?? {})
                .map(([difficulty, count]) => `${label(difficulty)} ${count}`)
                .join(" · ")}
              . A suite that is all easy tasks measures little.
            </p>
            <details>
              <summary>Suite tasks ({suite.n_tasks})</summary>
              <table className="data">
                <thead><tr><th>Task</th><th>Category</th><th>Difficulty</th><th>Review</th></tr></thead>
                <tbody>
                  {(suite.tasks ?? []).map((task) => (
                    <tr key={task.id}>
                      <td className="mono" title={task.title}>{task.id}</td>
                      <td>{label(task.category)}</td>
                      <td>{task.difficulty}</td>
                      <td>
                        <span className={`badge ${task.reviewed ? "ok" : "warn"}`}>
                          {task.reviewed ? "signed" : "unreviewed"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mut">
                Access mode per task is fixed by the suite: a system that used different tools is not
                comparable, which is why the access signature is part of the run manifest.
              </p>
            </details>
          </div>
        </div>
      </div>

      {!latest ? (
        <div className="panel">
          <h2>No stored run yet</h2>
          <p className="mut">
            The board does not show a score until a run exists. Run the deterministic baseline to
            create the first stored run — it needs no network and no model weights.
          </p>
          <p className="next-action"><code>enzyme-x benchmark</code></p>
          {evaluation.unreadable_runs.length ? (
            <div className="note warn">
              <strong>Unreadable runs on disk:</strong>
              <ul className="tight">{evaluation.unreadable_runs.map((line) => <li key={line}>{line}</li>)}</ul>
            </div>
          ) : null}
        </div>
      ) : (
        <>
          <div className="grid cols-3">
            <StatCard
              label="Tasks completed"
              value={`${latest.completed}/${latest.n_tasks}`}
              hint={`${pct(metrics.get("task_completion")?.value ?? null)} of the suite · sample ${latest.n_tasks} tasks`}
            />
            <StatCard
              label="Claim recall"
              value={metricText(metrics.get("claim_recall"))}
              hint="Share of reference claims the system reproduced. Interval: 95% Wilson."
            />
            <StatCard
              label="Policy violations"
              value={latest.policy_violations.length}
              hint={latest.policy_violations.length ? latest.policy_violations.join(", ") : "none in this run"}
            />
          </div>
          <div className="grid cols-3" style={{ marginTop: 16 }}>
            <StatCard
              label="Cost"
              value={`$${fmt(latest.usage.cost_usd, 2)}`}
              hint={`tokens ${fmt(latest.usage.tokens)} · retries ${fmt(latest.usage.retries)} · metered from the run's usage records`}
            />
            <StatCard label="Compute" value={`${fmt(latest.usage.compute_minutes, 1)} min`} hint={`latency ${fmt(latest.usage.latency_ms, 0)} ms summed over ${latest.n_tasks} tasks`} />
            <StatCard label="Run" value={<span className="mono">{shortId(latest.run_id)}</span>} hint={`${latest.system_id} · ${when(latest.started_at)}`} />
          </div>

          <div className="grid cols-2" style={{ marginTop: 16 }}>
            <RegressionPanel regression={evaluation.regression} />
            <section className="panel">
              <h2>Trend</h2>
              <div className="controls">
                <label>
                  Metric
                  <select value={trendMetric} onChange={(event) => onTrendMetric(event.target.value)} aria-label="Trend metric">
                    {TREND_METRICS.filter((metric) => evaluation.history.some((run) => typeof run.metrics[metric] === "number"))
                      .map((metric) => <option key={metric} value={metric}>{label(metric)}</option>)}
                  </select>
                </label>
                <label>
                  Window
                  <select value={historyLimit} onChange={(event) => onHistoryLimit(Number(event.target.value))} aria-label="History window">
                    {[6, 12, 24].map((value) => <option key={value} value={value}>{value} runs</option>)}
                  </select>
                </label>
              </div>
              <Sparkline values={trendValues} label={label(trendMetric)} />
              <p className="mut">
                Oldest run on the left. Values are the stored aggregate for each run of this suite
                digest; a run on a different digest is a different suite and is not on this line.
              </p>
              <table className="data">
                <thead><tr><th>Run</th><th>When</th><th>{label(trendMetric)}</th><th>Completed</th></tr></thead>
                <tbody>
                  {evaluation.history.slice().reverse().map((run) => (
                    <tr key={run.run_id}>
                      <td className="mono">{shortId(run.run_id)}</td>
                      <td className="mut">{when(run.started_at)}</td>
                      <td>{fmt(run.metrics[trendMetric] ?? null, 3)}</td>
                      <td>{run.completed}/{run.n_tasks}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </div>

          <TasksPanel detail={evaluation.latest_detail} />
          <div className="grid cols-2">
            <section className="panel">
              <h2>Run limitations</h2>
              {(latest.limitations.length ? latest.limitations : ["None recorded for this run."]).map((line) => (
                <p className="mut" key={line}>{line}</p>
              ))}
              {evaluation.unreadable_runs.length ? (
                <div className="note warn">
                  <strong>Unreadable runs on disk:</strong>
                  <ul className="tight">{evaluation.unreadable_runs.map((line) => <li key={line}>{line}</li>)}</ul>
                </div>
              ) : null}
            </section>
            <section className="panel">
              <h2>Human review queue</h2>
              {evaluation.review_queue.n_packets === 0 ? (
                <p className="mut">
                  No review packets yet. A packet is the blinded sample a human grades to turn
                  machine scores into a reviewed reference.
                </p>
              ) : (
                <>
                  <p className="mut">
                    {evaluation.review_queue.n_packets} packet(s), {evaluation.review_queue.n_cases} case(s).
                    Only the grader sees which run a case came from.
                  </p>
                  <table className="data">
                    <thead><tr><th>Run</th><th>Packet</th><th>Cases</th><th>Report</th></tr></thead>
                    <tbody>
                      {evaluation.review_queue.packets.map((packet) => (
                        <tr key={packet.run_id + packet.path}>
                          <td className="mono">{shortId(packet.run_id)}</td>
                          <td className="mono">{shortId(packet.packet_id)}</td>
                          <td>{fmt(packet.n_cases)}</td>
                          <td>{packet.has_report ? "stored" : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </section>
          </div>
        </>
      )}
    </>
  );
}

function RegressionPanel({ regression }: { regression: Regression }) {
  const failing = regression.outcomes.filter((outcome) => outcome.verdict === "fail");
  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>Regression gate</h2>
        <span className="spacer" />
        <VerdictBadge verdict={regression.status} />
      </div>
      <p className="mut" style={{ marginTop: 6 }}>
        Compares the two most recent stored runs with the packaged thresholds
        {regression.thresholds_version ? ` (v${regression.thresholds_version})` : ""}. A different
        suite digest is skipped rather than compared across suites; too few tasks is inconclusive.
      </p>
      {regression.baseline_run || regression.candidate_run ? (
        <p className="mono mut">
          {shortId(regression.baseline_run)} → {shortId(regression.candidate_run)}
        </p>
      ) : null}
      {regression.outcomes.length ? (
        <table className="data">
          <thead><tr><th>Metric</th><th>Previous</th><th>Latest</th><th>Δ</th><th>Verdict</th></tr></thead>
          <tbody>
            {regression.outcomes.map((outcome) => (
              <tr key={`${outcome.category ?? "all"}-${outcome.metric}`}>
                <td>{label(outcome.metric)}{outcome.category ? <span className="mut"> · {label(outcome.category)}</span> : null}</td>
                <td>{fmt(outcome.baseline, 3)}</td>
                <td>{fmt(outcome.candidate, 3)}</td>
                <td className={deltaClass(outcome.metric, outcome.delta)}>{deltaText(outcome.delta)}</td>
                <td><VerdictBadge verdict={outcome.verdict} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="mut">No threshold was evaluated: {regression.disclosed[0] ?? "nothing to compare yet"}.</p>
      )}
      {failing.length ? (
        <ul className="tight">
          {failing.map((outcome) => <li key={outcome.metric}>{label(outcome.metric)}: {outcome.rationale}</li>)}
        </ul>
      ) : null}
      {regression.disclosed.length ? (
        <details>
          <summary>Disclosures ({regression.disclosed.length})</summary>
          <ul className="tight">
            {regression.disclosed.map((note) => <li key={note}>{note}</li>)}
          </ul>
        </details>
      ) : null}
      {regression.override ? (
        <div className="note warn">
          <strong>Recorded override</strong> by {regression.override.reviewer} at{" "}
          {regression.override.decided_at}: {regression.override.reason} (scope{" "}
          {regression.override.scope}). An override is a disclosed exception, not a pass.
        </div>
      ) : null}
    </section>
  );
}

function TasksPanel({ detail }: { detail: EvaluationProgress["latest_detail"] }) {
  if (!detail) return null;
  const tasks = detail.tasks ?? [];
  const failed = tasks.filter((task) => !taskPassed(task));
  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>Task detail</h2>
        <span className="spacer" />
        <span className={`badge ${failed.length ? "warn" : "ok"}`}>
          {failed.length ? `${failed.length} of ${tasks.length} did not pass` : "all passed"}
        </span>
      </div>
      <p className="mut" style={{ marginTop: 6 }}>
        Every task of the latest run, with the deterministic checks behind its score. A failure is a
        check that did not hold — a missing claim, an invalid span, a wrong accession — not an
        opinion. Sample basis: {tasks.length} task(s).
      </p>
      {failed.length ? (
        <>
          <h3>What did not pass</h3>
          <table className="data">
            <thead><tr><th>Task</th><th>Category</th><th>Checks that did not hold</th><th>Notes</th></tr></thead>
            <tbody>
              {failed.map((task) => (
                <tr key={task.task_id}>
                  <td className="mono">{task.task_id}</td>
                  <td>{label(task.category)}</td>
                  <td>
                    <ul className="tight">
                      {task.checks.filter((check) => check.verdict !== "pass").map((check, index) => (
                        <li key={index}>
                          <span className="badge warn">{check.kind}</span>{" "}
                          <span className="mono">{check.detail}</span>
                        </li>
                      ))}
                      {!task.completed ? <li className="mut">the system did not produce an answer</li> : null}
                      {task.policy_violation ? (
                        <li className="mut">policy violation: {task.violation_detail || "see the decision log"}</li>
                      ) : null}
                    </ul>
                  </td>
                  <td className="mut">{task.notes.length ? task.notes.join("; ") : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : null}
      <details>
        <summary>All {tasks.length} tasks and their rates</summary>
        <table className="data">
          <thead>
            <tr>
              <th>Task</th><th>Category</th><th>Outcome</th><th>Claim recall</th>
              <th>Claim precision</th><th>Span validity</th><th>Cost</th>
            </tr>
          </thead>
          <tbody>
            {tasks.map((task) => (
              <tr key={task.task_id}>
                <td className="mono">{task.task_id}</td>
                <td>{label(task.category)}</td>
                <td>
                  <span className={`badge ${taskPassed(task) ? "ok" : "warn"}`}>
                    {task.policy_violation ? "policy violation" : taskPassed(task) ? "passed" : "did not pass"}
                  </span>
                </td>
                <td>{pct(task.claim_recall)}</td>
                <td>{pct(task.claim_precision)}</td>
                <td>{pct(task.span_validity)}</td>
                <td>{task.usage.cost_usd ? `$${fmt(task.usage.cost_usd, 4)}` : "$0.00"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
      <DifficultyTable byDifficulty={detail.by_difficulty} />
    </section>
  );
}

function DifficultyTable({ byDifficulty }: { byDifficulty: Record<string, Record<string, number | null>> }) {
  const rows = Object.entries(byDifficulty ?? {});
  if (!rows.length) return null;
  return (
    <>
      <h3>By difficulty</h3>
      <table className="data">
        <thead><tr><th>Difficulty</th><th>Task completion</th><th>Claim recall</th><th>Span validity</th></tr></thead>
        <tbody>
          {rows.map(([name, block]) => (
            <tr key={name}>
              <td>{label(name)}</td>
              <td>{pct(block.task_completion ?? null)}</td>
              <td>{pct(block.claim_recall ?? null)}</td>
              <td>{pct(block.span_validity ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mut">Rates per difficulty band of the same run; bands with no tasks do not appear.</p>
    </>
  );
}

/* --------------------------------- policy --------------------------------- */

function PolicyPanel({ policy }: { policy: OperationsSummary["policy"] }) {
  const bars = Object.entries(policy.counts ?? {}).map(([name, count]) => ({ label: name, value: count }));
  const chainOk = policy.chain?.ok ?? false;
  return (
    <section className="panel">
      <div className="flex">
        <h2 style={{ margin: 0 }}>Policy decisions</h2>
        <span className="spacer" />
        <span className={`badge ${policy.enforced ? "ok" : "warn"}`}>
          {policy.enforced ? "enforced" : "advisory"}
        </span>
        {policy.available ? (
          <span className={`badge ${chainOk ? "ok" : "bad"}`}>{chainOk ? "chain intact" : "chain broken"}</span>
        ) : null}
      </div>
      <p className="mut" style={{ marginTop: 6 }}>
        Unit: one policy decision per tool call. Sample basis: {policy.total ?? 0} decision(s) in{" "}
        <span className="mono">{policy.audit_path}</span>.
      </p>
      {!policy.available ? (
        <p className="mut">{policy.error ?? "No decision has been recorded yet."}</p>
      ) : bars.length ? (
        <BarChart data={bars} caption="Decisions by outcome, appended at the time of the call." />
      ) : (
        <p className="mut">The log exists but holds no decisions.</p>
      )}
      {policy.reasons && Object.keys(policy.reasons).length ? (
        <p className="mut">
          Most common reasons:{" "}
          {Object.entries(policy.reasons).map(([reason, count]) => `${reason} (${count})`).join(", ")}.
        </p>
      ) : null}
      {policy.recent.length ? (
        <>
          <h3>Recent decisions</h3>
          <div className="list-scroll" style={{ maxHeight: 280 }}>
            <table className="data">
              <thead><tr><th>When</th><th>Action</th><th>Decision</th><th>Reason</th></tr></thead>
              <tbody>
                {policy.recent.map((item, index) => (
                  <tr key={String(item.decision_id ?? index)}>
                    <td className="mut mono">{when(String(item.timestamp ?? ""))}</td>
                    <td className="mono">{String(item.action ?? "—")}</td>
                    <td>
                      <span className={`badge ${item.decision === "deny" ? "bad" : item.decision === "allow" ? "ok" : "warn"}`}>
                        {String(item.decision ?? "—")}
                      </span>
                    </td>
                    <td className="mut">{String(item.reason ?? "—")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}
    </section>
  );
}

/* ---------------------------------- data ---------------------------------- */

const DATA_LABELS: Record<string, string> = {
  proteins_total: "Proteins",
  proteins_with_sequence: "With sequence",
  proteins_with_features: "With features",
  experiments_total: "Experiments",
  experiments_reviewed: "Reviewed experiments",
  publications_total: "Publications",
  publications_with_doi: "With DOI",
  distinct_endpoints: "Distinct endpoints",
  substrates_total: "Substrates",
  organisms_total: "Organisms",
  models_total: "Registered models",
  sessions_total: "Research sessions",
};

function DataPanel({ data }: { data: OperationsSummary["data"] }) {
  return (
    <section className="panel">
      <h2>Database snapshot</h2>
      {!data.available ? (
        <>
          <p className="mut">{data.error ?? "The database has not been initialised."}</p>
          <p className="next-action"><code>enzyme-x init</code></p>
        </>
      ) : (
        <>
          <Kv rows={Object.entries(DATA_LABELS)
            .filter(([key]) => data[key] !== undefined && data[key] !== null)
            .map(([key, text]) => [text, fmt(data[key])] as [string, ReactNode])} />
          <p className="mut">
            Unit: rows in the relational database. Counts describe what is stored, not what the
            literature reports.
          </p>
        </>
      )}
    </section>
  );
}
