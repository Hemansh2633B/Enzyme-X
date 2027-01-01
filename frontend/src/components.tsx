import type { ReactNode } from "react";
import { ApiError, errorKind, fmt } from "./api";

const NETWORK_HINT =
  "The dashboard reads everything from the Enzyme-X API. Start it with `enzyme-x serve`, then " +
  "reload. If it is already running, check that /api is reachable from this origin.";

/**
 * A failure the operator can act on: what broke, the server's own remediation hint when there is
 * one, and a retry that does not reload the page. Never prints a stack trace — the server keeps
 * that in its log and links it with the request id.
 */
export function ErrorBox({
  message,
  error,
  hint,
  onRetry,
  compact = false,
}: {
  message: string;
  error?: unknown;
  hint?: string | null;
  onRetry?: () => void;
  compact?: boolean;
}) {
  const kind = errorKind(error);
  const advice =
    hint ??
    (error instanceof ApiError ? error.hint : null) ??
    (kind === "Network" || kind === "Server error" ? NETWORK_HINT : null);
  const requestId = error instanceof ApiError ? error.requestId : null;
  return (
    <div className={compact ? "error-box compact" : "error-box"} role="alert">
      <div className="error-head">
        <span className="badge bad">{kind}</span>
        <strong>Request failed.</strong>
        {onRetry ? (
          <button type="button" className="btn secondary small" onClick={onRetry}>
            Retry
          </button>
        ) : null}
      </div>
      <div className="mono error-message">{message}</div>
      {advice ? <div className="error-hint">{advice}</div> : null}
      {requestId ? <div className="mut mono">request {requestId}</div> : null}
    </div>
  );
}

/** Says the payload on screen is older than the poll interval — without hiding it. */
export function StaleBanner({
  ageSeconds,
  error,
  onRetry,
}: {
  ageSeconds: number;
  error?: string | null;
  onRetry?: () => void;
}) {
  const minutes = Math.floor(ageSeconds / 60);
  const age = minutes >= 1 ? `${minutes}m ${ageSeconds % 60}s` : `${ageSeconds}s`;
  return (
    <div className="stale-banner" role="status">
      <span className="dot warn" aria-hidden="true" />
      <span>
        Showing data from {age} ago{error ? " — the last refresh failed" : ""}. Numbers below are
        real, just not current.
      </span>
      {onRetry ? (
        <button type="button" className="btn secondary small" onClick={onRetry}>
          Refresh now
        </button>
      ) : null}
    </div>
  );
}

const INTERVALS = [
  { ms: 2_000, label: "2 s" },
  { ms: 5_000, label: "5 s" },
  { ms: 10_000, label: "10 s" },
  { ms: 30_000, label: "30 s" },
  { ms: 0, label: "off" },
];

/**
 * The header of a live board: freshness, a manual refresh, a pause, and the poll interval.
 * Pausing is deliberate — an operator comparing two frames should be able to freeze one.
 */
export function LiveBar({
  ageSeconds,
  loading,
  error,
  paused,
  intervalMs,
  onPause,
  onInterval,
  onRefresh,
  label = "live",
}: {
  ageSeconds: number;
  loading?: boolean;
  error?: string | null;
  paused: boolean;
  intervalMs: number;
  onPause: (paused: boolean) => void;
  onInterval: (intervalMs: number) => void;
  onRefresh: () => void;
  label?: string;
}) {
  const tone = error ? "bad" : paused || intervalMs <= 0 ? "idle" : ageSeconds * 1000 > intervalMs * 2 ? "warn" : "ok";
  const age = ageSeconds < 1 ? "just now" : ageSeconds < 60 ? `${ageSeconds}s ago` : `${Math.floor(ageSeconds / 60)}m ago`;
  return (
    <div className="live-bar" role="group" aria-label="Auto-refresh controls">
      <span className={`dot ${tone}`} aria-hidden="true" />
      <span className="live-label">
        {paused || intervalMs <= 0 ? "paused" : label}
        <span className="mut"> · updated {age}</span>
      </span>
      {loading ? <span className="mut small">refreshing…</span> : null}
      <span className="spacer" />
      <button type="button" className="btn secondary small" onClick={onRefresh} disabled={loading}>
        {loading ? "Refreshing…" : "Refresh"}
      </button>
      <button
        type="button"
        className="btn secondary small"
        onClick={() => onPause(!(paused || intervalMs <= 0))}
        aria-pressed={paused || intervalMs <= 0}
      >
        {paused || intervalMs <= 0 ? "Resume" : "Pause"}
      </button>
      <label className="inline-field small">
        every
        <select
          value={intervalMs}
          onChange={(event) => {
            const next = Number(event.target.value);
            onInterval(next);
            if (next > 0) onPause(false);
          }}
          aria-label="Refresh interval"
        >
          {INTERVALS.map((option) => (
            <option key={option.ms} value={option.ms}>
              {option.label}
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}

/** An empty panel that names the command which fills it, instead of a bare "no data". */
export function EmptyState({
  title,
  children,
  command,
}: {
  title: string;
  children?: ReactNode;
  command?: string;
}) {
  return (
    <div className="empty-state">
      <div className="empty-title">{title}</div>
      {children ? <div className="mut">{children}</div> : null}
      {command ? <code className="empty-command">{command}</code> : null}
    </div>
  );
}

/** A placeholder that shows the layout while the first payload is in flight. */
export function Skeleton({ lines = 3 }: { lines?: number }) {
  return (
    <div className="skeleton" aria-hidden="true">
      {Array.from({ length: lines }, (_, index) => (
        <span key={index} className="skeleton-line" style={{ width: `${90 - index * 12}%` }} />
      ))}
    </div>
  );
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return <p className="mut" aria-live="polite">{label}</p>;
}

export function StatCard({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="panel stat-card">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {hint ? <div className="hint">{hint}</div> : null}
    </div>
  );
}

interface BarDatum { label: string; value: number }

/** Horizontal bar chart drawn from real API values. Callers must state units/filters/sample count. */
export function BarChart({
  data, unit = "", caption,
}: { data: BarDatum[]; unit?: string; caption?: string }) {
  const max = Math.max(1, ...data.map((d) => d.value));
  if (!data.length) return <p className="mut">No data available for the current filters.</p>;
  return (
    <div>
      {data.map((d) => (
        <div className="bar-row" key={d.label}>
          <span title={d.label}>{d.label}</span>
          <span className="bar-track" role="img" aria-label={`${d.label}: ${fmt(d.value)}${unit}`}>
            <span className="bar-fill" style={{ width: `${Math.max(1.5, (d.value / max) * 100)}%`, display: "block" }} />
          </span>
          <span className="mono">{fmt(d.value)}{unit}</span>
        </div>
      ))}
      {caption ? <p className="mut" style={{ marginTop: 8 }}>{caption}</p> : null}
    </div>
  );
}

export function ComponentBars({ components }: { components: Record<string, number> }) {
  const labels: Record<string, string> = {
    uncertainty: "Calibrated uncertainty",
    disagreement: "Ensemble disagreement",
    novelty: "Sequence novelty",
    scarcity: "Data scarcity",
    gap_relevance: "Knowledge-gap relevance",
    expected_improvement: "Expected improvement",
    gap_relevance_v2: "Gap relevance (v2)",
  };
  return (
    <div aria-label="Transparent acquisition components">
      {Object.entries(labels).map(([key, label]) => {
        const value = typeof components[key] === "number" ? components[key] : 0;
        return (
          <div className="comp-row" key={key}>
            <span>{label}</span>
            <span className="bar-track" role="img" aria-label={`${label}: ${fmt(value)}`}>
              <span className="bar-fill" style={{ width: `${Math.round(value * 100)}%`, display: "block" }} />
            </span>
            <span className="mono">{fmt(value, 2)}</span>
          </div>
        );
      })}
    </div>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const s = String(status ?? "").toLowerCase();
  let cls = "";
  if (["completed", "accepted", "approved", "active", "ready", "eligible"].some((k) => s.includes(k))) cls = "ok";
  else if (["pending", "deferred", "incomplete", "warning", "inconclusive", "investigated"].some((k) => s.includes(k))) cls = "warn";
  else if (["rejected", "failed", "error", "invalid"].some((k) => s.includes(k))) cls = "bad";
  return <span className={`badge ${cls}`}>{status}</span>;
}

export function ComputationalBadge() {
  return <span className="badge comp" title="Computed by a Phase 3 regression model. Not an experimental measurement.">Computational prediction</span>;
}

export function Pager({
  offset, limit, total, onPrev, onNext,
}: { offset: number; limit: number; total: number | null; onPrev: () => void; onNext: () => void }) {
  const shown = total === null ? "…" : `${Math.min(offset + limit, total)} of ${total}`;
  return (
    <div className="pager">
      <button type="button" className="btn secondary" onClick={onPrev} disabled={offset <= 0}>‹ Previous</button>
      <span aria-live="polite">Showing {shown}</span>
      <button type="button" className="btn secondary" onClick={onNext} disabled={total !== null && offset + limit >= total}>Next ›</button>
    </div>
  );
}

/**
 * A trend line over stored runs. Two points are the minimum a line can honestly show, so
 * anything shorter says so instead of drawing a flat lie.
 */
export function Sparkline({
  values, width = 260, height = 56, label, digits = 3, unit = "",
}: { values: number[]; width?: number; height?: number; label: string; digits?: number; unit?: string }) {
  const clean = values.filter((value) => Number.isFinite(value));
  if (clean.length < 2) {
    return <p className="mut">Needs at least two stored runs to plot a trend ({clean.length} available).</p>;
  }
  const min = Math.min(...clean);
  const max = Math.max(...clean);
  const span = max - min || 1;
  const step = (width - 10) / (clean.length - 1);
  const points = clean.map((value, index) => {
    const x = 5 + index * step;
    const y = height - 6 - ((value - min) / span) * (height - 14);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const last = clean[clean.length - 1];
  const first = clean[0];
  return (
    <div className="spark">
      <svg
        width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
        aria-label={`${label}: ${clean.length} runs, from ${fmt(first, digits)}${unit} to ${fmt(last, digits)}${unit}`}
      >
        <line x1="4" y1={height - 5} x2={width - 4} y2={height - 5} stroke="currentColor" strokeOpacity="0.25" />
        <polyline
          points={points.join(" ")} fill="none" stroke="var(--accent)" strokeWidth="2"
          strokeLinejoin="round" strokeLinecap="round"
        />
        {points.map((point, index) => {
          const [x, y] = point.split(",");
          return <circle key={index} cx={x} cy={y} r={index === points.length - 1 ? 3.5 : 2.2} fill="var(--accent)" />;
        })}
      </svg>
      <div className="mut mono">
        {fmt(min, digits)}{unit} … {fmt(max, digits)}{unit} over {clean.length} runs
      </div>
    </div>
  );
}

export function Kv({ rows }: { rows: Array<[string, ReactNode]> }) {
  return (
    <dl className="kv">
      {rows.map(([key, value]) => (
        <div key={key} style={{ display: "contents" }}>
          <dt>{key}</dt>
          <dd>{value ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}
