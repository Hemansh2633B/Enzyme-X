import type { ReactNode } from "react";
import { fmt } from "./api";

export function ErrorBox({ message }: { message: string }) {
  return (
    <div className="error-box" role="alert">
      <strong>Request failed.</strong> {message}
      <div className="mut" style={{ marginTop: 4 }}>
        The dashboard reads everything from the Enzyme-X API. Make sure the backend is running
        (uvicorn enzyme_x.api.main:app) and reachable at /api.
      </div>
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
