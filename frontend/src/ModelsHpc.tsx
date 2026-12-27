import { useEffect, useState } from "react";
import { apiGet, fmt } from "./api";
import { BarChart, ErrorBox, Kv, Loading, StatCard, StatusBadge } from "./components";

type AnyRec = Record<string, any>;

function useApi<T>(path: string) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    apiGet<T>(path)
      .then((d) => { if (alive) setData(d); })
      .catch((e) => { if (alive) setError(e instanceof Error ? e.message : String(e)); });
    return () => { alive = false; };
  }, [path]);
  return { data, error };
}

function availabilityList(mapping: AnyRec | undefined) {
  return Object.entries(mapping ?? {}).map(([k, v]) => `${k}: ${v ? "available" : "not found"}`);
}

/**
 * Models & HPC research-operations view (Phase 9).
 * Everything shown is a live local probe or a stored computational record:
 * model availability is probed on this host, executions are computational
 * provenance, and the dataset audit counts stored EXPERIMENTAL records.
 * Nothing here presents a prediction as a measurement.
 */
export default function ModelsHpcView() {
  const registry = useApi<AnyRec>("/api/v1/models/registry");
  const hardware = useApi<AnyRec>("/api/v1/hpc/hardware");
  const plan = useApi<AnyRec>("/api/v1/hpc/plan");
  const executions = useApi<AnyRec>("/api/v1/model-executions?limit=50&offset=0");
  const audit = useApi<AnyRec>("/api/v1/datasets/audit");

  const models: AnyRec[] = Array.isArray(registry.data?.models) ? registry.data.models : [];
  const execRows: AnyRec[] = Array.isArray(executions.data?.executions) ? executions.data.executions : [];
  const byStatus = new Map<string, number>();
  for (const row of execRows) {
    const key = String(row.status ?? "unknown");
    byStatus.set(key, (byStatus.get(key) ?? 0) + 1);
  }

  return (
    <div>
      <section className="panel">
        <h2>Model registry <span className="badge comp">local probe</span></h2>
        <p className="mut">
          Cards come from the unified model zoo. “Implemented-gated” means an adapter exists but
          its package/weights/GPU/licence are unavailable on this host — availability is probed
          live below; nothing is downloaded by viewing this page.
        </p>
        {registry.error ? <ErrorBox message={registry.error} /> : !registry.data ? <Loading /> : (
          <table className="data">
            <thead><tr><th>Key</th><th>Family</th><th>Status</th><th>Verified here</th><th>Weights licence</th><th>Ready</th></tr></thead>
            <tbody>
              {models.map((m) => (
                <tr key={String(m.key)}>
                  <td className="mono">{String(m.key)}</td>
                  <td>{String(m.family ?? "—")}</td>
                  <td><StatusBadge status={String(m.status ?? "")} /></td>
                  <td>{m.verified_here ? "yes" : "no"}</td>
                  <td>{String(m.licence_status ?? "—")}</td>
                  <td>{m.ready ? "yes" : "no"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <section className="panel">
          <h2>HPC hardware (discovered)</h2>
          {hardware.error ? <ErrorBox message={hardware.error} /> : !hardware.data ? <Loading /> : (
            <Kv rows={[
              ["CPUs (logical)", fmt(hardware.data.cpu_count, 0)],
              ["RAM (bytes)", hardware.data.ram_bytes ? fmt(Number(hardware.data.ram_bytes) / 1e9, 1) + " GB" : "unknown"],
              ["GPUs detected", Array.isArray(hardware.data.gpus) && hardware.data.gpus.length
                ? hardware.data.gpus.map((g: AnyRec) => `${g.name ?? "GPU"} (${g.memory_mib ?? "?"} MiB)`).join(", ")
                : "none detected on this host"],
              ["Schedulers", availabilityList(hardware.data.schedulers_available).join(" · ") || "—"],
              ["Containers", availabilityList(hardware.data.containers_available).join(" · ") || "—"],
              ["Scientific tools", availabilityList(hardware.data.tools_available).join(" · ") || "—"],
            ]} />
          )}
        </section>

        <section className="panel">
          <h2>Resource plan for this host</h2>
          {plan.error ? <ErrorBox message={plan.error} /> : !plan.data ? <Loading /> : (
            <Kv rows={Object.entries(plan.data.workloads ?? {}).map(([k, v]: [string, any]) => [
              k, `${v?.preferred ?? "?"}${v?.fallback ? ` (fallback: ${v.fallback})` : ""}`,
            ])} />
          )}
        </section>
      </div>

      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <section className="panel">
          <h2>Model executions (computational records)</h2>
          <p className="mut">Latest 50 executions from the database, grouped by status. These are computational provenance records, not experimental results.</p>
          {executions.error ? <ErrorBox message={executions.error} /> : !executions.data ? <Loading /> : (
            <BarChart
              data={[...byStatus.entries()].map(([label, value]) => ({ label, value }))}
              unit="" caption="Executions in the latest-50 sample, by status."
            />
          )}
        </section>

        <section className="panel">
          <h2>Dataset audit (experimental records)</h2>
          {audit.error ? <ErrorBox message={audit.error} /> : !audit.data ? <Loading /> : (
            <div>
              <div className="grid cols-3">
                <StatCard label="Experiments stored" value={fmt(audit.data.total_experiments, 0)} hint="EXPERIMENTAL class only" />
                <StatCard label="Distinct proteins" value={fmt(audit.data.distinct_proteins, 0)} />
                <StatCard label="Distinct publications" value={fmt(audit.data.distinct_publications, 0)} />
              </div>
              <Kv rows={Object.entries(audit.data.polymer_target_eligible ?? {}).map(([k, v]) => [
                `${k} (polymer-eligible)`, fmt(v, 0),
              ])} />
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
