import { Suspense, lazy, useMemo, useState, type ReactNode } from "react";
import { apiGet, apiPost, asItems, asTotal, fileToBase64, fmt, qs } from "./api";
import {
  BarChart, ComponentBars, ComputationalBadge, ErrorBox, Kv, Loading, Pager, StatCard, StatusBadge,
} from "./components";
import { ErrorBoundary } from "./ErrorBoundary";
import { useFetch } from "./useApi";

const GraphExplorer = lazy(() => import("./GraphExplorer"));
const OperationsView = lazy(() => import("./Operations"));
const HarnessView = lazy(() => import("./Harness"));
const ModelsHpcView = lazy(() => import("./ModelsHpc"));

type AnyRec = Record<string, any>;

const TABS = [
  ["operations", "Operations"],
  ["overview", "Overview"],
  ["harness", "Research Harness"],
  ["proteins", "Protein Explorer"],
  ["graph", "Knowledge Graph"],
  ["publications", "Publications"],
  ["evidence", "Experimental Evidence"],
  ["predictions", "Predictions"],
  ["research", "Research Sessions"],
  ["active-learning", "Active Learning"],
  ["imports", "Evidence Imports"],
  ["models-hpc", "Models & HPC"],
] as const;

type TabId = (typeof TABS)[number][0];

export default function App() {
  const [tab, setTab] = useState<TabId>("operations");
  const [theme, setTheme] = useState<string>(document.documentElement.dataset.theme ?? "light");

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("enzyme-x-theme", next);
    setTheme(next);
  };

  return (
    <div>
      <header className="topbar">
        <div className="brand">
          <h1>Enzyme-X</h1>
          <span className="tagline">Research Intelligence Dashboard · PET-degrading enzymes</span>
        </div>
        <button type="button" className="theme-toggle" onClick={toggleTheme} aria-label="Toggle light or dark theme">
          {theme === "dark" ? "☀ Light" : "🌙 Dark"}
        </button>
      </header>
      <nav className="tabs" role="tablist" aria-label="Dashboard sections">
        {TABS.map(([id, label]) => (
          <button
            key={id} type="button" role="tab" id={`tab-${id}`}
            aria-selected={tab === id} aria-controls={`panel-${id}`}
            className="tab" onClick={() => setTab(id)}
            onKeyDown={(e) => {
              const idx = TABS.findIndex(([t]) => t === id);
              if (e.key === "ArrowRight") setTab(TABS[(idx + 1) % TABS.length][0]);
              if (e.key === "ArrowLeft") setTab(TABS[(idx - 1 + TABS.length) % TABS.length][0]);
            }}
          >
            {label}
          </button>
        ))}
      </nav>
      <main role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`}>
        <ErrorBoundary pane={`The ${TABS.find(([id]) => id === tab)?.[1] ?? tab} pane`} key={tab}>
        {tab === "operations" && (
          <Suspense fallback={<Loading label="Loading the operations board…" />}>
            <OperationsView />
          </Suspense>
        )}
        {tab === "overview" && <OverviewView />}
        {tab === "harness" && (
          <Suspense fallback={<Loading label="Loading the research harness…" />}>
            <HarnessView />
          </Suspense>
        )}
        {tab === "proteins" && <ProteinsView />}
        {tab === "graph" && (
          <Suspense fallback={<Loading label="Loading graph explorer…" />}>
            <GraphExplorer />
          </Suspense>
        )}
        {tab === "publications" && <PublicationsView />}
        {tab === "evidence" && <EvidenceView />}
        {tab === "predictions" && <PredictionsView />}
        {tab === "research" && <ResearchView />}
        {tab === "active-learning" && <ActiveLearningView />}
        {tab === "imports" && <ImportsView />}
        {tab === "models-hpc" && (
          <Suspense fallback={<Loading label="Loading models & HPC… " />}>
            <ModelsHpcView />
          </Suspense>
        )}
        </ErrorBoundary>
      </main>
      <footer style={{ padding: "0 20px 24px 20px" }} className="mut">
        Enzyme-X dashboard · Press <kbd>←</kbd>/<kbd>→</kbd> to move between panes. All statistics
        are computed live from the relational database.
        Predictions are computational estimates, never experimental measurements. Graph centrality
        reflects research attention, not biological importance.
      </footer>
    </div>
  );
}

/* ------------------------------- Overview ------------------------------- */

function OverviewView() {
  const overview = useFetch<AnyRec>("/api/v1/dashboard/overview");
  const coverage = useFetch<AnyRec>("/api/v1/dashboard/dataset-coverage");
  const graph = useFetch<AnyRec>("/api/v1/graph/overview");
  const quality = useFetch<AnyRec>("/api/v1/graph/quality");
  const stats = useFetch<AnyRec>("/api/v1/graph/statistics");
  const err = overview.error ?? coverage.error ?? graph.error ?? quality.error ?? stats.error;

  const endpointBars = useMemo(() => {
    const raw = (coverage.data?.experiments_by_endpoint ?? {}) as Record<string, number>;
    return Object.entries(raw).map(([label, value]) => ({ label, value: Number(value) }));
  }, [coverage.data]);

  const familyBars = useMemo(() => {
    const families = (overview.data?.proteins_by_family ?? {}) as AnyRec;
    if (Array.isArray(families)) {
      return families.map((f: AnyRec) => ({ label: String(f.family ?? "(unclassified)"), value: Number(f.count ?? 0) }));
    }
    return Object.entries(families).map(([label, value]) => ({ label, value: Number(value) }));
  }, [overview.data]);

  return (
    <div>
      <div className="note">
        Everything on this page is computed from live database values. Charts state their unit,
        filters and sample basis. <ComputationalBadge /> marks model outputs; they are never
        experimental measurements.
      </div>
      {err ? <ErrorBox message={err} /> : null}
      {overview.loading || !overview.data ? <Loading label="Loading dashboard overview…" /> : (
        <>
          <div className="grid cols-3">
            <StatCard label="Proteins" value={fmt(overview.data.proteins_total)} hint={`${fmt(overview.data.proteins_with_sequence)} with sequence · ${fmt(overview.data.proteins_with_features)} with features`} />
            <StatCard label="Experiments" value={fmt(overview.data.experiments_total)} hint={`${fmt(overview.data.experiments_reviewed)} reviewed · ${fmt(overview.data.distinct_endpoints)} distinct endpoints`} />
            <StatCard label="Publications" value={fmt(overview.data.publications_total)} hint={`${fmt(overview.data.publications_with_doi)} with DOI`} />
          </div>
          <div className="grid cols-3" style={{ marginTop: 16 }}>
            <StatCard label="Substrates" value={fmt(overview.data.substrates_total)} />
            <StatCard label="Organisms" value={fmt(overview.data.organisms_total)} />
            <StatCard
              label="Graph nodes / edges"
              value={`${fmt(graph.data?.nodes ?? "—")} / ${fmt(graph.data?.edges ?? "—")}`}
              hint={graph.data?.graph_version ? `projection version ${graph.data.graph_version}` : "run `enzyme-x graph sync` to build"}
            />
          </div>
        </>
      )}

      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <section className="panel">
          <h2>Experiments by endpoint</h2>
          <p className="mut">Unit: count of experiment records (all units pooled for counting only — values are never averaged across units). Source: /dashboard/dataset-coverage.</p>
          {coverage.loading ? <Loading /> : <BarChart data={endpointBars} caption={`Sample basis: ${fmt(coverage.data?.experiments_total ?? 0)} experiment records in database.`} />}
        </section>
        <section className="panel">
          <h2>Proteins by family</h2>
          <p className="mut">Unit: count of stored proteins. Source: /dashboard/overview.</p>
          <BarChart data={familyBars} caption={`Sample basis: ${fmt(overview.data?.proteins_total ?? 0)} proteins.`} />
        </section>
      </div>

      <div className="grid cols-2" style={{ marginTop: 0 }}>
        <section className="panel">
          <h2>Graph quality</h2>
          {!quality.data ? <Loading label="Loading graph quality…" /> : (
            <Kv rows={[
              ["Nodes", fmt(quality.data.total_nodes)],
              ["Edges", fmt(quality.data.total_edges)],
              ["Orphan nodes", fmt(quality.data.orphan_count ?? (quality.data.orphan_nodes ?? []).length)],
              ["Invalid edges", fmt((quality.data.invalid_edges ?? []).length)],
              ["Duplicate edges", fmt(quality.data.duplicate_edges)],
              ["Graph version", fmt(quality.data.graph_version)],
              ["Last synchronization", quality.data.last_synchronization ? `${quality.data.last_synchronization.status} · ${quality.data.last_synchronization.finished_at ?? ""}` : "never"],
            ]} />
          )}
        </section>
        <section className="panel">
          <h2>Most-connected nodes (research attention)</h2>
          {!stats.data ? <Loading label="Loading graph statistics…" /> : (
            <table className="data">
              <thead><tr><th>Node</th><th>Degree</th><th>Interpretation</th></tr></thead>
              <tbody>
                {(stats.data.most_connected ?? []).slice(0, 8).map((m: AnyRec) => (
                  <tr key={m.node_key}>
                    <td className="mono">{m.node_key}</td>
                    <td>{fmt(m.degree)}</td>
                    <td className="mut">{m.interpretation ?? "High degree = heavily studied in this database."}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <p className="mut">Degree counts stored relationships only. It is a measure of research attention, not biological importance.</p>
        </section>
      </div>
    </div>
  );
}

/* ------------------------------- Proteins ------------------------------- */

function ProteinsView() {
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 25;
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const list = useFetch<any>(`/api/v1/proteins${qs({ search: search || undefined, limit, offset })}`, [search, offset]);
  const detail = useFetch<AnyRec>(selectedId ? `/api/v1/proteins/${selectedId}` : null, [selectedId]);
  const features = useFetch<any>(selectedId ? `/api/v1/proteins/${selectedId}/features` : null, [selectedId]);
  const intelligence = useFetch<AnyRec>(selectedId ? `/api/v1/proteins/${selectedId}/intelligence` : null, [selectedId]);
  const embeddings = useFetch<any>(selectedId ? `/api/v1/proteins/${selectedId}/embeddings` : null, [selectedId]);
  const items = asItems<AnyRec>(list.data);
  const total = asTotal(list.data, items.length);
  const embeddingRows = asItems<AnyRec>(embeddings.data);

  return (
    <div>
      {list.error && <ErrorBox message={list.error} />}
      <div className="controls">
        <label>Search proteins (name / accession / family)
          <input type="search" value={search} onChange={(e) => { setSearch(e.target.value); setOffset(0); }} placeholder="e.g. PETase, P12345" aria-label="Search proteins" />
        </label>
        <span className="mut">{list.loading ? "Loading…" : `${total} protein(s)`}</span>
      </div>
      <div className="split">
        <section className="panel">
          <h2>Proteins</h2>
          <div className="list-scroll">
            <table className="data">
              <thead><tr><th>Accession / name</th><th>Family</th><th>Length</th></tr></thead>
              <tbody>
                {items.map((p) => (
                  <tr key={p.id} className={`clickable ${selectedId === p.id ? "selected" : ""}`} onClick={() => setSelectedId(p.id)} tabIndex={0}
                    onKeyDown={(e) => { if (e.key === "Enter") setSelectedId(p.id); }} aria-selected={selectedId === p.id}>
                    <td><strong>{p.uniprot_accession ?? p.external_accession ?? "—"}</strong><br /><span className="mut">{p.name}</span></td>
                    <td>{p.protein_family ?? "—"}</td>
                    <td>{fmt(p.sequence_length)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pager offset={offset} limit={limit} total={total} onPrev={() => setOffset(Math.max(0, offset - limit))} onNext={() => setOffset(offset + limit)} />
        </section>
        <section className="panel" aria-label="Protein detail">
          <h2>Protein detail</h2>
          {!selectedId ? <p className="mut">Select a protein to inspect sequence, features, embedding metadata (never raw vectors), structure links, assays and research history.</p> : null}
          {detail.error && <ErrorBox message={detail.error} />}
          {selectedId && !detail.data && <Loading />}
          {detail.data ? (
            <>
              <h3>{detail.data.name} <span className="mut">({detail.data.uniprot_accession ?? detail.data.external_accession ?? detail.data.id})</span></h3>
              <Kv rows={[
                ["Family", detail.data.protein_family],
                ["Organism", detail.data.organism?.name],
                ["Sequence length", detail.data.sequence_length ? `${detail.data.sequence_length} aa` : undefined],
                ["Source", detail.data.source],
                ["Publications linked", fmt((detail.data.publication_ids ?? []).length)],
              ]} />
              {detail.data.sequence ? (
                <>
                  <h3>Sequence</h3>
                  <p className="seq">{String(detail.data.sequence).slice(0, 600)}{String(detail.data.sequence).length > 600 ? "…" : ""}</p>
                </>
              ) : <p className="mut" style={{ marginTop: 8 }}>No sequence stored for this protein.</p>}
            </>
          ) : null}
          {selectedId ? (
            <>
              <h3>Features</h3>
              {features.error ? <p className="mut">Feature endpoint unavailable: {features.error}</p>
                : !features.data ? <Loading label="Loading features…" />
                : <Kv rows={Object.entries((features.data ?? {}) as AnyRec).slice(0, 14).map(([k, v]) => [k, fmt(v)] as [string, ReactNode])} />}
              <h3>Protein intelligence summary</h3>
              {intelligence.error ? <p className="mut">Not available: {intelligence.error}</p>
                : !intelligence.data ? <Loading label="Loading intelligence…" />
                : <Kv rows={Object.entries((intelligence.data ?? {}) as AnyRec).slice(0, 12).map(([k, v]) => [k, fmt(v)] as [string, ReactNode])} />}
              <h3>Embedding metadata (vectors are never rendered)</h3>
              {embeddings.error ? <p className="mut">Not available: {embeddings.error}</p>
                : embeddingRows.length === 0 ? <p className="mut">No cached embedding metadata for this protein.</p>
                : (
                  <table className="data">
                    <thead><tr><th>Model</th><th>Dimension</th><th>Sequence match</th><th>Generated</th></tr></thead>
                    <tbody>
                      {embeddingRows.map((e, i) => (
                        <tr key={e.id ?? i}>
                          <td className="mono">{e.model_name ?? e.model_id ?? "—"}</td>
                          <td>{fmt(e.dimension)}</td>
                          <td>{e.sequence_match ?? e.matches_current_sequence ?? "—"}</td>
                          <td className="mut">{e.created_at ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
            </>
          ) : null}
        </section>
      </div>
    </div>
  );
}

/* ----------------------------- Publications ----------------------------- */

function PublicationsView() {
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 25;
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const list = useFetch<any>(`/api/v1/publications${qs({ search: search || undefined, limit, offset })}`, [search, offset]);
  const detail = useFetch<AnyRec>(selectedId ? `/api/v1/publications/${selectedId}` : null, [selectedId]);
  const items = asItems<AnyRec>(list.data);
  const total = asTotal(list.data, items.length);
  return (
    <div>
      {list.error && <ErrorBox message={list.error} />}
      <div className="controls">
        <label>Search publications (title / DOI / journal)
          <input type="search" value={search} onChange={(e) => { setSearch(e.target.value); setOffset(0); }} aria-label="Search publications" />
        </label>
      </div>
      <div className="split">
        <section className="panel">
          <h2>Publications ({total})</h2>
          <div className="list-scroll">
            <table className="data">
              <thead><tr><th>Title</th><th>Year</th><th>DOI</th></tr></thead>
              <tbody>
                {items.map((p) => (
                  <tr key={p.id} className={`clickable ${selectedId === p.id ? "selected" : ""}`} onClick={() => setSelectedId(p.id)} tabIndex={0}
                    onKeyDown={(e) => { if (e.key === "Enter") setSelectedId(p.id); }}>
                    <td>{p.title ?? "(untitled)"}<br /><span className="mut">{p.journal ?? ""}</span></td>
                    <td>{fmt(p.publication_year)}</td>
                    <td className="mono">{p.doi ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pager offset={offset} limit={limit} total={total} onPrev={() => setOffset(Math.max(0, offset - limit))} onNext={() => setOffset(offset + limit)} />
        </section>
        <section className="panel">
          <h2>Publication detail</h2>
          {!selectedId ? <p className="mut">Select a publication.</p> : null}
          {detail.error && <ErrorBox message={detail.error} />}
          {detail.data ? (
            <Kv rows={[
              ["Title", detail.data.title],
              ["Authors", (detail.data.authors ?? []).join(", ")],
              ["Journal", detail.data.journal],
              ["Year", fmt(detail.data.publication_year)],
              ["DOI", detail.data.doi],
              ["PMID", detail.data.pmid],
              ["Source", detail.data.source],
              ["Abstract", detail.data.abstract ? String(detail.data.abstract).slice(0, 800) : undefined],
            ]} />
          ) : selectedId ? <Loading /> : null}
        </section>
      </div>
    </div>
  );
}

/* ------------------------------- Evidence ------------------------------- */

function EvidenceView() {
  const [endpoint, setEndpoint] = useState("");
  const [unit, setUnit] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 25;
  const list = useFetch<any>(`/api/v1/experiments${qs({ endpoint: endpoint || undefined, limit, offset })}`, [endpoint, offset]);
  const items = asItems<AnyRec>(list.data);
  const total = asTotal(list.data, items.length);
  const units = useMemo(() => Array.from(new Set(items.map((i) => i.unit).filter(Boolean))).sort(), [items]);
  const visible = unit ? items.filter((i) => i.unit === unit) : items;

  return (
    <div>
      <div className="note warn">
        Experimental values are shown exactly as reported, with their original units. Rows with
        incompatible units are never combined into a single average — filter by endpoint <em>and</em> unit
        before comparing numbers. Normalized values (Phase 1 converter) are shown in their own column.
      </div>
      {list.error && <ErrorBox message={list.error} />}
      <div className="controls">
        <label>Endpoint filter
          <input type="text" value={endpoint} onChange={(e) => { setEndpoint(e.target.value); setOffset(0); setUnit(""); }} placeholder="e.g. TPA_concentration" className="mono" aria-label="Filter by endpoint" />
        </label>
        <label>Unit filter (current page)
          <select value={unit} onChange={(e) => setUnit(e.target.value)} aria-label="Filter by unit">
            <option value="">All units on this page</option>
            {units.map((u) => <option key={u} value={u}>{u}</option>)}
          </select>
        </label>
        <span className="mut">{list.loading ? "Loading…" : `${visible.length} row(s) shown · ${total} total`}</span>
      </div>
      <section className="panel" style={{ overflowX: "auto" }}>
        <table className="data">
          <thead>
            <tr><th>Endpoint</th><th>Value</th><th>Unit</th><th>Normalized</th><th>°C</th><th>pH</th><th>Products</th><th>Evidence</th></tr>
          </thead>
          <tbody>
            {visible.map((e) => (
              <tr key={e.id}>
                <td className="mono">{e.endpoint}</td>
                <td>{fmt(e.value)}</td>
                <td><span className="badge info">{e.unit ?? "—"}</span></td>
                <td className="mono">{e.normalized_value !== null && e.normalized_value !== undefined ? `${fmt(e.normalized_value)} ${e.normalized_unit ?? ""}` : "—"}</td>
                <td>{fmt(e.temperature_c, 1)}</td>
                <td>{fmt(e.ph, 1)}</td>
                <td className="mut">{(e.degradation_products ?? []).join(", ")}</td>
                <td><StatusBadge status={e.evidence_status ?? e.evidence_type ?? "—"} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        <Pager offset={offset} limit={limit} total={total} onPrev={() => setOffset(Math.max(0, offset - limit))} onNext={() => setOffset(offset + limit)} />
      </section>
    </div>
  );
}

/* ------------------------------ Predictions ----------------------------- */

function PredictionsView() {
  const stats = useFetch<AnyRec>("/api/v1/dashboard/prediction-statistics");
  const models = useFetch<any>("/api/v1/prediction/models");
  const champion = useFetch<any>("/api/v1/prediction/models/champion");
  const targets = useFetch<any>("/api/v1/prediction/targets");
  const err = stats.error ?? models.error ?? targets.error;
  const modelRows = asItems<AnyRec>(models.data);

  return (
    <div>
      <div className="note">
        Every value on this page is a <strong>computational prediction</strong> from a registered
        Phase 3 regression model — not an experimental measurement. Predictions carry calibrated
        uncertainty (conformal 90% intervals); high uncertainty means “the model does not know”,
        never “the enzyme is highly active”. <ComputationalBadge />
      </div>
      {err ? <ErrorBox message={err} /> : null}
      {stats.data ? (
        <div className="grid cols-3">
          <StatCard label="Registered models" value={fmt(stats.data.models_total)} />
          <StatCard label="Predictions stored" value={fmt(stats.data.predictions_total)} hint="Computational estimates only" />
          <StatCard label="Datasets" value={fmt(stats.data.datasets_total)} hint={`${fmt(stats.data.champion_models)} champion model(s)`} />
        </div>
      ) : <Loading label="Loading prediction statistics…" />}

      <section className="panel" style={{ marginTop: 16 }}>
        <h2>Model versions</h2>
        {champion.data && !champion.error ? (
          <p><span className="badge ok">Champion</span> <span className="mono">{champion.data.id ?? champion.data.model_id ?? ""}</span> {champion.data.target_key ? `· target ${champion.data.target_key}` : ""} {champion.data.version ? `· version ${champion.data.version}` : ""}</p>
        ) : <p className="mut">No champion model selected yet (training requires eligible dataset coverage).</p>}
        {models.loading ? <Loading /> : (
          <table className="data">
            <thead><tr><th>Model</th><th>Target</th><th>Version</th><th>Status</th><th>Kind</th></tr></thead>
            <tbody>
              {modelRows.map((m) => (
                <tr key={m.id}>
                  <td className="mono">{m.id}</td>
                  <td className="mono">{m.target_key ?? "—"}</td>
                  <td>{fmt(m.version)}</td>
                  <td><StatusBadge status={m.status ?? "—"} /> <ComputationalBadge /></td>
                  <td className="mut">{m.algorithm ?? m.model_type ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {modelRows.length === 0 && !models.loading ? <p className="mut">No registered models yet. Use the CLI/API (enzyme-x predict train) once a dataset is eligible.</p> : null}
      </section>

      <section className="panel">
        <h2>Prediction targets</h2>
        {targets.loading ? <Loading /> : (
          <table className="data">
            <thead><tr><th>Target key</th><th>Endpoint</th><th>Unit</th><th>Status</th></tr></thead>
            <tbody>
              {asItems<AnyRec>(targets.data).map((t) => (
                <tr key={t.key ?? t.target_key ?? t.id}>
                  <td className="mono">{t.key ?? t.target_key}</td>
                  <td className="mono">{t.endpoint ?? "—"}</td>
                  <td>{t.unit ?? "—"}</td>
                  <td><StatusBadge status={t.status ?? "registered"} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
}

/* ------------------------------- Research ------------------------------- */

function ResearchView() {
  const stats = useFetch<AnyRec>("/api/v1/dashboard/research-statistics");
  const sessions = useFetch<any>("/api/v1/research/sessions?limit=50");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const session = useFetch<AnyRec>(selectedId ? `/api/v1/research/sessions/${selectedId}` : null, [selectedId]);
  const iterations = useFetch<any>(selectedId ? `/api/v1/research/sessions/${selectedId}/iterations` : null, [selectedId]);
  const events = useFetch<any>(selectedId ? `/api/v1/research/sessions/${selectedId}/events` : null, [selectedId]);
  const err = stats.error ?? sessions.error;
  const rows = asItems<AnyRec>(sessions.data);

  return (
    <div>
      {err ? <ErrorBox message={err} /> : null}
      {stats.data ? (
        <div className="grid cols-3">
          <StatCard label="Research sessions" value={fmt(stats.data.sessions_total)} />
          <StatCard label="Hypotheses" value={fmt(stats.data.hypotheses_total)} hint={`${fmt(stats.data.hypotheses_supported)} supported · ${fmt(stats.data.hypotheses_contradicted)} contradicted`} />
          <StatCard label="Claims (retrieved)" value={fmt(stats.data.claims_total)} hint={`${fmt(stats.data.gaps_total)} knowledge gaps tracked`} />
        </div>
      ) : <Loading label="Loading research statistics…" />}

      <div className="split" style={{ marginTop: 16 }}>
        <section className="panel">
          <h2>Sessions</h2>
          <table className="data">
            <thead><tr><th>Question / ID</th><th>Status</th><th>Iteration</th></tr></thead>
            <tbody>
              {rows.map((s) => (
                <tr key={s.id} className={`clickable ${selectedId === s.id ? "selected" : ""}`} onClick={() => setSelectedId(s.id)} tabIndex={0}
                  onKeyDown={(e) => { if (e.key === "Enter") setSelectedId(s.id); }}>
                  <td>{s.question ?? s.title ?? <span className="mono">{s.id}</span>}</td>
                  <td><StatusBadge status={s.status ?? "—"} /></td>
                  <td>{fmt(s.current_iteration)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!rows.length && !sessions.loading ? <p className="mut">No research sessions yet. Start one with `enzyme-x research run`.</p> : null}
        </section>
        <section className="panel">
          <h2>Session timeline</h2>
          {!selectedId ? <p className="mut">Select a session to view its iteration timeline and events.</p> : null}
          {session.error && <ErrorBox message={session.error} />}
          {session.data ? (
            <Kv rows={[
              ["Session", session.data.id],
              ["Status", session.data.status],
              ["Question", session.data.question ?? session.data.title],
              ["Iteration", fmt(session.data.current_iteration)],
              ["Started", session.data.created_at],
            ]} />
          ) : null}
          {selectedId ? (
            <>
              <h3>Iterations</h3>
              {iterations.loading ? <Loading /> : (
                <div className="timeline">
                  {asItems<AnyRec>(iterations.data).map((it, i) => (
                    <div className="event" key={it.id ?? i}>
                      <strong>Iteration {fmt(it.iteration ?? it.number ?? i + 1)}</strong> <StatusBadge status={it.status ?? "—"} />
                      <div className="mut">{it.summary ?? it.outcome ?? ""}</div>
                    </div>
                  ))}
                  {asItems(iterations.data).length === 0 ? <p className="mut">No iterations recorded.</p> : null}
                </div>
              )}
              <h3>Events</h3>
              {events.loading ? <Loading /> : (
                <div className="timeline">
                  {asItems<AnyRec>(events.data).slice(0, 30).map((ev, i) => (
                    <div className="event" key={ev.id ?? i}>
                      <span className="mono">{ev.event_type ?? ev.kind ?? "event"}</span>{" "}
                      <span className="mut">{ev.created_at ?? ""}</span>
                      <div>{ev.message ?? ev.summary ?? ""}</div>
                    </div>
                  ))}
                  {asItems(events.data).length === 0 ? <p className="mut">No events recorded.</p> : null}
                </div>
              )}
            </>
          ) : null}
        </section>
      </div>

      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <section className="panel">
          <h2>Autonomous Research Centre — knowledge gaps</h2>
          <ResearchGapsTable />
        </section>
        <section className="panel">
          <h2>Research iteration comparisons</h2>
          <p className="mut">Confound-flagged: deltas caused by dataset-version changes are labelled, never read as improvement.</p>
          <ResearchComparisonsTable />
        </section>
      </div>
      <section className="panel" style={{ marginTop: 16 }}>
        <h2>Approval centre</h2>
        <p className="mut">
          Evidence promotion, dataset-version changes and model champions require human review.
          Unverified LLM outputs are never validated research findings; contradictions are retained.
          Review claims from the CLI/API (<span className="mono">enzyme-x research claims review</span>),
          and inspect this session&apos;s hypotheses in the timeline above.
        </p>
      </section>
    </div>
  );
}

function ResearchGapsTable() {
  const gaps = useFetch<any>("/api/v1/research/gaps?limit=10");
  const rows = asItems<AnyRec>(gaps.data);
  if (gaps.loading) return <Loading />;
  if (gaps.error) return <p className="mut">Gaps endpoint unavailable: {gaps.error}</p>;
  if (!rows.length) return <p className="mut">No knowledge gaps recorded.</p>;
  return (
    <table className="data">
      <thead><tr><th>Gap</th><th>Category</th><th>Priority</th><th>Status</th></tr></thead>
      <tbody>
        {rows.map((g) => (
          <tr key={g.id}>
            <td>{g.title ?? g.gap_key}</td><td>{g.category}</td><td>{fmt(g.priority_score, 2)}</td>
            <td><StatusBadge status={g.status ?? "—"} /></td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ResearchComparisonsTable() {
  const comparisons = useFetch<any>("/api/v1/research/comparisons?limit=10");
  const rows = asItems<AnyRec>(comparisons.data);
  if (comparisons.loading) return <Loading />;
  if (comparisons.error) return <p className="mut">Comparisons endpoint unavailable: {comparisons.error}</p>;
  if (!rows.length) return <p className="mut">No iteration comparisons recorded yet.</p>;
  return (
    <table className="data">
      <thead><tr><th>Comparison</th><th>Confounded</th><th>Created</th></tr></thead>
      <tbody>
        {rows.map((c) => (
          <tr key={c.id}>
            <td className="mono">{String(c.id).slice(0, 8)}…</td>
            <td>{c.confounded ? "yes — see flags" : "no"}</td>
            <td>{c.created_at ?? ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/* ---------------------------- Active learning --------------------------- */

function BenchmarksTable() {
  const benchmarks = useFetch<any>("/api/v1/active-learning/benchmarks?limit=50");
  const rows = asItems<AnyRec>(benchmarks.data);
  if (benchmarks.loading) return <Loading />;
  if (benchmarks.error) return <p className="mut">Benchmark endpoint unavailable: {benchmarks.error}</p>;
  if (!rows.length) return <p className="mut">No retrospective benchmarks persisted yet — small datasets report <em>inconclusive</em> rather than fabricated curves.</p>;
  return (
    <table className="data">
      <thead><tr><th>Strategy</th><th>Seed</th><th>Target</th><th>Final MAE (eval set)</th><th>Curve points</th></tr></thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.id}>
            <td>{r.strategy}</td><td>{fmt(r.seed)}</td><td className="mono">{r.target_key}</td>
            <td>{fmt(r.final_mae, 4)}</td><td>{fmt(r.curve_points)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ActiveLearningView() {
  const [target, setTarget] = useState("tpa_release");
  const [strategy, setStrategy] = useState("combined");
  const [batchSize, setBatchSize] = useState(5);
  const [usePredictions, setUsePredictions] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<Record<string, string>>({});
  const pool = useFetch<any>(`/api/v1/active-learning/candidates${qs({ target_key: target })}`, [target]);
  const runs = useFetch<any>("/api/v1/active-learning/recommendations?limit=20");
  const simulations = useFetch<any>("/api/v1/active-learning/simulations");
  const [runDetail, setRunDetail] = useState<AnyRec | null>(null);

  const poolRows = asItems<AnyRec>(pool.data);
  const runRows = asItems<AnyRec>(runs.data);

  const runRecommend = async () => {
    setBusy(true); setError(null);
    try {
      const created = await apiPost<AnyRec>("/api/v1/active-learning/recommend", {
        target_key: target, strategy, batch_size: batchSize, use_predictions: usePredictions,
      });
      await runs.reload();
      const detail = await apiGet<AnyRec>(`/api/v1/active-learning/recommendations/${created.run_id ?? created.id}`);
      setRunDetail(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  };

  const review = async (candidateId: string, action: string) => {
    if (!runDetail) return;
    setBusy(true); setError(null);
    try {
      await apiPost(`/api/v1/active-learning/recommendations/${runDetail.id ?? runDetail.run_id}/candidates/${candidateId}/review`, {
        action, reviewer: "dashboard-user", note: note[candidateId] ?? "",
      });
      const detail = await apiGet<AnyRec>(`/api/v1/active-learning/recommendations/${runDetail.id ?? runDetail.run_id}`);
      setRunDetail(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  };

  const candidates = useMemo(() => {
    if (!runDetail) return [] as AnyRec[];
    return (runDetail.candidates ?? []) as AnyRec[];
  }, [runDetail]);

  return (
    <div>
      <div className="note">
        Recommendations prioritize <strong>stored</strong> proteins that lack measurements for the
        chosen target. Scores are transparent: calibrated model uncertainty, ensemble disagreement,
        sequence novelty, data scarcity and knowledge-gap relevance are shown separately — there is
        no black-box aggregate. A recommendation is a suggestion for experimental follow-up, not
        experimental validation, and high uncertainty never implies high activity.
      </div>
      {error ? <ErrorBox message={error} /> : null}
      <section className="panel">
        <h2>Run an acquisition strategy</h2>
        <div className="controls">
          <label>Target
            <select value={target} onChange={(e) => setTarget(e.target.value)} aria-label="Prediction target">
              <option value="tpa_release">tpa_release</option>
              <option value="pet_mass_loss">pet_mass_loss</option>
              <option value="mhet_release">mhet_release</option>
            </select>
          </label>
          <label>Strategy
            <select value={strategy} onChange={(e) => setStrategy(e.target.value)} aria-label="Acquisition strategy">
              <option value="combined">combined (multi-objective)</option>
              <option value="uncertainty">uncertainty sampling</option>
              <option value="committee">query-by-committee</option>
              <option value="diversity">diversity (MMR)</option>
              <option value="cluster">cluster-based</option>
              <option value="gap_driven">gap-driven</option>
              <option value="expected_improvement">expected improvement (per-endpoint)</option>
              <option value="cost_aware">cost-aware</option>
              <option value="pareto">Pareto multi-objective</option>
            </select>
          </label>
          <label>Batch size
            <input type="number" min={1} max={50} value={batchSize} onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value) || 1))} aria-label="Batch size" />
          </label>
          <label className="flex" style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
            <input type="checkbox" checked={usePredictions} onChange={(e) => setUsePredictions(e.target.checked)} />
            Use champion-model uncertainty <ComputationalBadge />
          </label>
          <button type="button" className="btn" onClick={() => void runRecommend()} disabled={busy}>
            {busy ? "Running…" : "Recommend batch"}
          </button>
        </div>
        <p className="mut">
          Candidate pool for <span className="mono">{target}</span>: {pool.loading ? "…" : `${poolRows.length} stored protein(s)`} lacking a measurement for this target.
          {poolRows.length ? ` Reasons seen: ${Array.from(new Set(poolRows.flatMap((c) => (c.reasons ?? []) as string[]))).slice(0, 4).join(", ")}.` : ""}
        </p>
      </section>

      {runDetail ? (
        <section className="panel">
          <h2>Run {runDetail.id ?? runDetail.run_id} — {runDetail.strategy ?? strategy} / {runDetail.target_key ?? target}</h2>
          <p className="mut">
            {fmt(runDetail.candidate_count)} candidates scored · {fmt(runDetail.selected_count)} selected ·
            checksum <span className="mono">{String(runDetail.result_checksum ?? "").slice(0, 16)}…</span> (reproducible for identical pool + config)
          </p>
          {candidates.map((c) => (
            <article key={c.id} style={{ borderTop: "1px solid var(--line)", padding: "12px 0" }}>
              <div className="flex">
                <strong>{c.accession ?? c.protein_id}</strong>
                {c.selected ? <span className="badge ok">Selected</span> : <span className="badge">Not selected</span>}
                <StatusBadge status={c.evidence_status ?? c.status ?? "—"} />
                {c.prediction ? <ComputationalBadge /> : null}
                <span className="mut">combined score {fmt(c.combined_score, 3)}</span>
              </div>
              <div className="mut">{c.rationale ?? ""}</div>
              {(c.components as AnyRec)?.cost_units != null ? (
                <div className="mut">Next-step cost: {fmt((c.components as AnyRec).cost_units)} units · committee families: {((c.components as AnyRec).committee_families as string[] | undefined)?.join(", ") ?? "—"}</div>
              ) : null}
              {c.family ? <div className="mut">Family: {c.family}</div> : null}
              <div style={{ maxWidth: 520, marginTop: 6 }}>
                <ComponentBars components={(c.components ?? {}) as Record<string, number>} />
              </div>
              <p className="mut">Weights: uncertainty 0.30 · disagreement 0.15 · novelty 0.20 · scarcity 0.20 · gap 0.15 (out-of-domain uncertainty is discounted — limited model support ≠ low activity).</p>
              {c.prediction ? (
                <p className="mut">
                  Champion estimate (computational): {fmt(c.prediction.value)} {c.prediction.unit ?? ""} ·
                  90% interval [{fmt(c.prediction.interval_low)}, {fmt(c.prediction.interval_high)}] · in-domain: {String(c.prediction.in_domain ?? "—")}
                </p>
              ) : null}
              <div className="controls" style={{ marginTop: 8 }}>
                <input type="text" placeholder="Review note (optional)" value={note[c.id] ?? ""}
                  onChange={(e) => setNote({ ...note, [c.id]: e.target.value })} aria-label={`Note for candidate ${c.accession ?? c.id}`} />
                <button type="button" className="btn secondary" disabled={busy} onClick={() => void review(c.id, "approved")}>Approve</button>
                <button type="button" className="btn secondary" disabled={busy} onClick={() => void review(c.id, "rejected")}>Reject</button>
                <button type="button" className="btn secondary" disabled={busy} onClick={() => void review(c.id, "deferred")}>Defer</button>
                <button type="button" className="btn secondary" disabled={busy} onClick={() => void review(c.id, "investigated")}>Mark investigated</button>
                {c.latest_review ? <span className="mut">Last review: {c.latest_review.action} by {c.latest_review.reviewer}</span> : null}
              </div>
            </article>
          ))}
        </section>
      ) : null}

      <div className="grid cols-2">
        <section className="panel">
          <h2>Acquisition history</h2>
          {runs.loading ? <Loading /> : (
            <table className="data">
              <thead><tr><th>Run</th><th>Target</th><th>Strategy</th><th>Selected</th><th></th></tr></thead>
              <tbody>
                {runRows.map((r) => (
                  <tr key={r.id}>
                    <td className="mono">{String(r.id).slice(0, 8)}…</td>
                    <td className="mono">{r.target_key}</td>
                    <td>{r.strategy}</td>
                    <td>{fmt(r.selected_count)} / {fmt(r.candidate_count)}</td>
                    <td><button type="button" className="btn secondary" onClick={async () => {
                      try { setRunDetail(await apiGet<AnyRec>(`/api/v1/active-learning/recommendations/${r.id}`)); }
                      catch (e) { setError(e instanceof Error ? e.message : String(e)); }
                    }}>Open</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {!runRows.length && !runs.loading ? <p className="mut">No acquisition runs yet.</p> : null}
        </section>
        <section className="panel">
          <h2>Learning-curve explorer (retrospective benchmarks)</h2>
          <p className="mut">
            Persisted multi-seed simulations on historical measurements with an independent,
            group-disjoint evaluation set. Hidden labels never reach acquisition.
            Run: <span className="mono">enzyme-x active-learning benchmark</span>
          </p>
          <BenchmarksTable />
        </section>
        <section className="panel">
          <h2>Offline simulations</h2>
          <p className="mut">True-label-reveal simulations (predictions are never substituted for labels). Small datasets report <em>inconclusive</em> rather than fabricated rankings.</p>
          {simulations.loading ? <Loading /> : simulations.error ? <p className="mut">Simulation endpoint unavailable: {simulations.error}</p> : (
            <Kv rows={[
              ["Status", (simulations.data as AnyRec)?.status],
              ["Reason", (simulations.data as AnyRec)?.reason],
              ["Strategies compared", Object.keys(((simulations.data as AnyRec)?.strategies ?? {}) as AnyRec).join(", ") || "—"],
            ]} />
          )}
          <p className="mut">Run one with: enzyme-x active-learning simulate --target tpa_release</p>
        </section>
      </div>
    </div>
  );
}

/* --------------------------- Evidence imports --------------------------- */

function ImportsView() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sourceName, setSourceName] = useState("manual_upload");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const importsList = useFetch<any>("/api/v1/evidence/imports?limit=50");
  const versions = useFetch<any>("/api/v1/datasets/versions?limit=50");
  const detail = useFetch<AnyRec>(selectedId ? `/api/v1/evidence/imports/${selectedId}` : null, [selectedId]);

  const importRows = asItems<AnyRec>(importsList.data);
  const records = asItems<AnyRec>(detail.data?.records);
  const versionData = (versions.data ?? {}) as AnyRec;

  const upload = async (file: File) => {
    setBusy(true); setError(null);
    try {
      const content = await fileToBase64(file);
      const created = await apiPost<AnyRec>("/api/v1/evidence/imports", {
        source_name: sourceName, filename: file.name, content_base64: content,
      });
      setSelectedId(created.id);
      await importsList.reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  };

  const act = async (path: string, body?: unknown) => {
    setBusy(true); setError(null);
    try {
      await apiPost(path, body);
      await detail.reload();
      await importsList.reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  };

  return (
    <div>
      <div className="note">
        Imported files are preserved verbatim with SHA-256 checksums. Column mapping is explicit —
        units are never inferred from numeric ranges. Nothing reaches trusted experiments until a
        human accepts each record and promotes the import; dataset versions stay immutable and the
        champion model is preserved until a candidate passes Phase 3 evaluation.
      </div>
      {error ? <ErrorBox message={error} /> : null}
      <section className="panel">
        <h2>Import a CSV / TSV / JSON evidence file</h2>
        <div className="controls">
          <label>Source name
            <input type="text" value={sourceName} onChange={(e) => setSourceName(e.target.value)} aria-label="Import source name" />
          </label>
          <label>File
            <input type="file" accept=".csv,.tsv,.txt,.json" disabled={busy}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) void upload(f); }} aria-label="Choose evidence file" />
          </label>
          {busy ? <span className="mut">Working…</span> : null}
        </div>
        <p className="mut">Expected columns include accession, substrate, endpoint, value and unit (aliases are proposed automatically and shown in the preview; ambiguous mappings need confirmation via the API/CLI).</p>
      </section>

      <div className="split">
        <section className="panel">
          <h2>Imports</h2>
          {importsList.loading ? <Loading /> : (
            <table className="data">
              <thead><tr><th>File</th><th>Status</th><th>Records</th></tr></thead>
              <tbody>
                {importRows.map((r) => (
                  <tr key={r.id} className={`clickable ${selectedId === r.id ? "selected" : ""}`} onClick={() => setSelectedId(r.id)} tabIndex={0}
                    onKeyDown={(e) => { if (e.key === "Enter") setSelectedId(r.id); }}>
                    <td><span className="mono">{r.filename ?? r.id}</span><br /><span className="mut">{r.source_name ?? ""} · {r.format ?? ""}</span></td>
                    <td><StatusBadge status={r.status ?? "—"} /></td>
                    <td>{fmt(r.record_count)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {!importRows.length && !importsList.loading ? <p className="mut">No imports yet.</p> : null}
        </section>

        <section className="panel">
          <h2>Import detail</h2>
          {!selectedId ? <p className="mut">Select an import to preview its schema mapping, validation issues and records.</p> : null}
          {detail.error && <ErrorBox message={detail.error} />}
          {detail.data ? (
            <>
              <Kv rows={[
                ["Status", detail.data.status],
                ["Checksum (SHA-256)", <span className="mono">{String(detail.data.file_checksum ?? "").slice(0, 24)}…</span>],
                ["Detected fields", (detail.data.detected_fields ?? []).join(", ")],
                ["Mapping", <pre className="mono" style={{ margin: 0, whiteSpace: "pre-wrap" }}>{JSON.stringify(detail.data.schema_mapping ?? {}, null, 1)}</pre>],
                ["Report", <pre className="mono" style={{ margin: 0, whiteSpace: "pre-wrap" }}>{JSON.stringify(detail.data.report ?? {}, null, 1)}</pre>],
              ]} />
              <div className="controls" style={{ marginTop: 12 }}>
                <button type="button" className="btn secondary" disabled={busy} onClick={() => void act(`/api/v1/evidence/imports/${selectedId}/validate`, {})}>Validate</button>
                <button type="button" className="btn" disabled={busy} onClick={() => void act(`/api/v1/evidence/imports/${selectedId}/promote`, { actor: "dashboard-user", rebuild: false })}>Promote accepted records</button>
              </div>
              <h3>Records ({records.length})</h3>
              <div style={{ overflowX: "auto" }}>
                <table className="data">
                  <thead><tr><th>#</th><th>Status</th><th>Mapped evidence</th><th>Issues</th><th>Review</th></tr></thead>
                  <tbody>
                    {records.map((r) => (
                      <tr key={r.id}>
                        <td>{fmt(r.row_number)}</td>
                        <td><StatusBadge status={r.status} /></td>
                        <td className="mono" style={{ maxWidth: 380 }}>{JSON.stringify(r.mapped ?? {})}</td>
                        <td className="mut" style={{ maxWidth: 320 }}>{(r.issues ?? []).join("; ")}</td>
                        <td>
                          <div className="flex">
                            <button type="button" className="btn secondary" disabled={busy}
                              onClick={() => void act(`/api/v1/evidence/imports/${selectedId}/records/${r.id}/review`, { action: "accept", reviewer: "dashboard-user" })}>Accept</button>
                            <button type="button" className="btn secondary" disabled={busy}
                              onClick={() => void act(`/api/v1/evidence/imports/${selectedId}/records/${r.id}/review`, { action: "reject", reviewer: "dashboard-user" })}>Reject</button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : selectedId ? <Loading /> : null}
        </section>
      </div>

      <section className="panel">
        <h2>Dataset versions &amp; evidence-driven changes</h2>
        {versions.error ? <ErrorBox message={versions.error} /> : versions.loading ? <Loading /> : (
          <>
            <p className="mut">Phase 3 datasets: {asItems(versionData.datasets).length} · evidence version-change records: {asItems(versionData.changes).length}</p>
            <table className="data">
              <thead><tr><th>Change</th><th>Target</th><th>Added experiments</th><th>Approval</th></tr></thead>
              <tbody>
                {asItems<AnyRec>(versionData.changes).slice(0, 20).map((c) => (
                  <tr key={c.id}>
                    <td className="mono">{String(c.id).slice(0, 8)}…</td>
                    <td className="mono">{c.target_key}</td>
                    <td>{fmt((c.added_experiment_ids ?? []).length)}</td>
                    <td><StatusBadge status={c.approval_status ?? "recorded"} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </section>
    </div>
  );
}
