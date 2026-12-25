import { useCallback, useEffect, useRef, useState } from "react";
import cytoscape, { type Core, type ElementDefinition } from "cytoscape";
import { apiGet, fmt, qs } from "./api";
import { ErrorBox, Kv, Loading } from "./components";

interface GraphNode {
  id?: string;
  node_key: string;
  entity_type: string;
  display_name: string;
  metadata?: Record<string, unknown>;
}

interface GraphEdge {
  id: string;
  source_node_key: string;
  target_node_key: string;
  relationship_type: string;
  evidence_status?: string;
  source_database?: string;
  source_record_id?: string;
  confidence?: number | null;
}

interface SubgraphResponse { nodes: GraphNode[]; edges: GraphEdge[]; depth: number; truncated?: boolean }
interface NodeDetail { node: GraphNode; outgoing: GraphEdge[]; incoming: GraphEdge[] }

const TYPE_COLORS: Record<string, string> = {
  protein: "#0f766e",
  protein_sequence: "#14b8a6",
  enzyme: "#0d9488",
  enzyme_family: "#2dd4bf",
  organism: "#65a30d",
  taxon: "#84cc16",
  substrate: "#d97706",
  polymer: "#f59e0b",
  degradation_product: "#f97316",
  publication: "#2563eb",
  scientific_claim: "#7c3aed",
  experimental_assay: "#db2777",
  experimental_measurement: "#e11d48",
  experimental_condition: "#f43f5e",
  prediction: "#0284c7",
  regression_model: "#0369a1",
  knowledge_gap: "#b45309",
  research_hypothesis: "#9333ea",
  research_question: "#a855f7",
  evidence_record: "#64748b",
  data_source: "#475569",
  protein_embedding: "#0891b2",
  supplementary_dataset: "#6d28d9",
};

const EDGE_STYLES: Record<string, { color: string; style: string }> = {
  experimental: { color: "#15803d", style: "solid" },
  literature: { color: "#2563eb", style: "dashed" },
  computational: { color: "#0284c7", style: "dotted" },
  hypothesis_derived: { color: "#9333ea", style: "dashed" },
  inferred: { color: "#94a3b8", style: "dotted" },
};

function toElements(sub: SubgraphResponse, hiddenTypes: Set<string>): ElementDefinition[] {
  const visible = new Set(sub.nodes.filter((n) => !hiddenTypes.has(n.entity_type)).map((n) => n.node_key));
  const nodes: ElementDefinition[] = sub.nodes
    .filter((n) => visible.has(n.node_key))
    .map((n) => ({
      data: {
        id: n.node_key,
        label: n.display_name || n.node_key,
        entity_type: n.entity_type,
        color: TYPE_COLORS[n.entity_type] ?? "#64748b",
      },
    }));
  const edges: ElementDefinition[] = sub.edges
    .filter((e) => visible.has(e.source_node_key) && visible.has(e.target_node_key))
    .map((e) => {
      const rank = String(e.evidence_status ?? "").toLowerCase();
      const style = EDGE_STYLES[rank] ?? EDGE_STYLES.inferred;
      return {
        data: {
          id: e.id,
          source: e.source_node_key,
          target: e.target_node_key,
          label: e.relationship_type,
          edge_color: style.color,
          line_style: style.style,
        },
      };
    });
  return [...nodes, ...edges];
}

export default function GraphExplorer() {
  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);
  const [subgraph, setSubgraph] = useState<SubgraphResponse | null>(null);
  const [detail, setDetail] = useState<NodeDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [search, setSearch] = useState("");
  const [searchResults, setSearchResults] = useState<GraphNode[]>([]);
  const [centerKey, setCenterKey] = useState<string>("");
  const [depth, setDepth] = useState(2);
  const [hiddenTypes, setHiddenTypes] = useState<Set<string>>(new Set());
  const [pathFrom, setPathFrom] = useState("");
  const [pathTo, setPathTo] = useState("");
  const [pathResult, setPathResult] = useState<Record<string, unknown> | null>(null);
  const [pathError, setPathError] = useState<string | null>(null);

  const loadSubgraph = useCallback(async (nodeKey?: string, d = depth) => {
    setLoading(true);
    setError(null);
    try {
      const path = nodeKey
        ? `/api/v1/graph/subgraph${qs({ node: nodeKey, depth: d, limit: 400 })}`
        : `/api/v1/graph/subgraph${qs({ depth: d, limit: 400 })}`;
      const data = await apiGet<SubgraphResponse>(path);
      setSubgraph(data);
      if (nodeKey) setCenterKey(nodeKey);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [depth]);

  useEffect(() => {
    void loadSubgraph();
  }, []); // initial overview subgraph

  // Render / refresh Cytoscape whenever data or filters change.
  useEffect(() => {
    if (!containerRef.current || !subgraph) return;
    const elements = toElements(subgraph, hiddenTypes);
    if (cyRef.current) {
      cyRef.current.elements().remove();
      if (elements.length) cyRef.current.add(elements);
      cyRef.current.layout({ name: "cose", animate: false, padding: 30 }).run();
      return;
    }
    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: "node",
          style: {
            label: "data(label)",
            "background-color": "data(color)",
            color: "#14202e",
            "font-size": 10,
            "text-valign": "bottom",
            "text-margin-y": 3,
            width: 22,
            height: 22,
            "border-width": 1,
            "border-color": "#ffffff",
          },
        },
        {
          selector: "node:selected",
          style: { "border-width": 3, "border-color": "#f59e0b" },
        },
        {
          selector: "edge",
          style: {
            label: "data(label)",
            "line-color": "data(edge_color)",
            "target-arrow-color": "data(edge_color)",
            "target-arrow-shape": "triangle",
            "line-style": "data(line_style)" as never,
            width: 1.6,
            "font-size": 8,
            color: "#52616f",
            "curve-style": "bezier",
          },
        },
      ],
      layout: { name: "cose", animate: false, padding: 30 },
      wheelSensitivity: 0.2,
    });
    cy.on("tap", "node", (evt) => {
      const key = String(evt.target.id());
      setCenterKey(key);
      void loadDetail(key);
    });
    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [subgraph, hiddenTypes]);

  const loadDetail = async (key: string) => {
    try {
      const data = await apiGet<NodeDetail>(`/api/v1/graph/nodes/${encodeURIComponent(key)}`);
      setDetail(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const doSearch = async () => {
    setError(null);
    try {
      const data = await apiGet<{ items: GraphNode[] }>(
        `/api/v1/graph/nodes${qs({ search, limit: 25 })}`,
      );
      setSearchResults(data.items ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const findPath = async () => {
    setPathError(null);
    setPathResult(null);
    try {
      const data = await apiGet<Record<string, unknown>>(
        `/api/v1/graph/paths${qs({ from: pathFrom, to: pathTo })}`,
      );
      setPathResult(data);
    } catch (err) {
      setPathError(err instanceof Error ? err.message : String(err));
    }
  };

  const exportJson = () => {
    if (!subgraph) return;
    const blob = new Blob([JSON.stringify(subgraph, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "enzyme_x_graph_subgraph.json";
    link.click();
    URL.revokeObjectURL(url);
  };

  const presentTypes = Array.from(new Set((subgraph?.nodes ?? []).map((n) => n.entity_type))).sort();

  return (
    <div>
      <div className="note">
        The relational database is the source of truth; this view renders a bounded projection of it.
        Traversal depth and node count are capped server-side. Edge style encodes evidence kind:
        solid green = experimental, dashed blue = literature, dotted sky = computational/inferred.
        Node degree reflects research attention, not biological importance.
      </div>
      {error ? <ErrorBox message={error} /> : null}
      <div className="controls" role="search">
        <label>
          Search nodes
          <input
            type="search" value={search} placeholder="accession, name, title…"
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") void doSearch(); }}
            aria-label="Search graph nodes"
          />
        </label>
        <button type="button" className="btn secondary" onClick={() => void doSearch()}>Search</button>
        <label>
          Depth (max 4)
          <input type="number" min={1} max={4} value={depth} onChange={(e) => setDepth(Math.min(4, Math.max(1, Number(e.target.value) || 1)))} aria-label="Traversal depth" />
        </label>
        <button type="button" className="btn" onClick={() => void loadSubgraph(centerKey || undefined)}>Reload subgraph</button>
        <button type="button" className="btn secondary" onClick={exportJson} disabled={!subgraph}>Export JSON</button>
        {loading ? <Loading label="Querying graph…" /> : null}
      </div>

      {searchResults.length > 0 ? (
        <div className="panel">
          <h3>Search results ({searchResults.length})</h3>
          <div className="flex">
            {searchResults.map((n) => (
              <button
                key={n.node_key} type="button" className="btn secondary"
                onClick={() => { void loadSubgraph(n.node_key); void loadDetail(n.node_key); }}
              >
                {n.display_name} <span className="mut">({n.entity_type})</span>
              </button>
            ))}
          </div>
        </div>
      ) : null}

      <div className="graph-wrap">
        <div>
          <div ref={containerRef} className="graph-canvas" aria-label="Interactive knowledge graph. Scroll to zoom, drag to pan, click a node for provenance." role="application" tabIndex={0} />
          <p className="mut" style={{ marginTop: 8 }}>
            {subgraph
              ? `${subgraph.nodes.length} nodes · ${subgraph.edges.length} edges · depth ${subgraph.depth}${subgraph.truncated ? " · truncated at server limit" : ""}`
              : "No graph data loaded yet."}
            {" "}Zoom: mouse wheel · Pan: drag · Select: click node · Keyboard: Tab to canvas, arrow keys pan when focused.
          </p>
          <div className="panel">
            <h3>Filter by entity type</h3>
            <div className="flex">
              {presentTypes.map((t) => (
                <label key={t} className="flex" style={{ gap: 4 }}>
                  <input
                    type="checkbox"
                    checked={!hiddenTypes.has(t)}
                    onChange={(e) => {
                      setHiddenTypes((prev) => {
                        const next = new Set(prev);
                        if (e.target.checked) next.delete(t); else next.add(t);
                        return next;
                      });
                    }}
                  />
                  <span className="badge" style={{ background: TYPE_COLORS[t] ?? "#64748b", color: "#fff" }}>{t}</span>
                </label>
              ))}
            </div>
          </div>
          <div className="panel">
            <h3>Shortest path explanation</h3>
            <div className="controls">
              <label>From node key
                <input type="text" value={pathFrom} onChange={(e) => setPathFrom(e.target.value)} placeholder="protein:<id>" className="mono" />
              </label>
              <label>To node key
                <input type="text" value={pathTo} onChange={(e) => setPathTo(e.target.value)} placeholder="publication:<id>" className="mono" />
              </label>
              <button type="button" className="btn secondary" onClick={() => void findPath()} disabled={!pathFrom || !pathTo}>Find path</button>
            </div>
            {pathError ? <ErrorBox message={pathError} /> : null}
            {pathResult ? (
              <p aria-live="polite">
                {pathResult.found === false
                  ? "No path found within the bounded search."
                  : String(pathResult.explanation ?? "Path found — inspect the highlighted evidence in the node panel.")}
              </p>
            ) : null}
          </div>
        </div>

        <aside className="panel" aria-label="Node details and edge provenance">
          <h2>Node details</h2>
          {!detail ? (
            <p className="mut">Click a node in the graph (or search above) to inspect its typed relationships and provenance.</p>
          ) : (
            <>
              <h3>{detail.node.display_name}</h3>
              <Kv rows={[
                ["Node key", <span className="mono">{detail.node.node_key}</span>],
                ["Entity type", detail.node.entity_type],
                ...Object.entries(detail.node.metadata ?? {}).slice(0, 10).map(([k, v]) => [k, fmt(v as never)] as [string, string]),
              ]} />
              <h3>Outgoing edges ({detail.outgoing.length})</h3>
              <EdgeList edges={detail.outgoing} direction="→" />
              <h3>Incoming edges ({detail.incoming.length})</h3>
              <EdgeList edges={detail.incoming} direction="←" />
              <button
                type="button" className="btn secondary" style={{ marginTop: 10 }}
                onClick={() => void loadSubgraph(detail.node.node_key)}
              >
                Recenter subgraph here
              </button>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}

function EdgeList({ edges, direction }: { edges: GraphEdge[]; direction: string }) {
  if (!edges.length) return <p className="mut">None.</p>;
  return (
    <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13 }}>
      {edges.map((e) => (
        <li key={e.id}>
          <span className="mono">{e.relationship_type}</span> {direction}{" "}
          <span className="mono">{direction === "→" ? e.target_node_key : e.source_node_key}</span>
          <div className="mut">
            evidence: {e.evidence_status ?? "—"} · source DB: {e.source_database ?? "—"} · record:{" "}
            <span className="mono">{e.source_record_id ?? "—"}</span>
            {typeof e.confidence === "number" ? ` · confidence ${fmt(e.confidence, 2)}` : ""}
          </div>
        </li>
      ))}
    </ul>
  );
}
