import { useEffect, useId, useRef } from "react";
import {
  Boxes,
  ChevronRight,
  GitCompareArrows,
  Layers,
  Mountain,
  Network,
  Sparkles,
  X,
} from "lucide-react";
import {
  formatBytes,
  formatParams,
  getDriftColor,
  getFamilyLabel,
} from "../api";
import type {
  CheckpointDiffResponse,
  NeuronGraphResponse,
  StageInspect3DMode,
  TensorSpec,
  TensorStatsResponse,
  VisualModelGraph,
  VisualNode,
} from "../types";
import { WeightVisualizer } from "./WeightVisualizer";

interface Props {
  graph: VisualModelGraph;
  diffData: CheckpointDiffResponse | null;
  selectedNode: VisualNode | null;
  selectedSubblockId: string | null;
  onSelectSubblock: (id: string | null) => void;
  onSelectStageId: (id: string) => void;
  onClearSelection: () => void;
  inspect3DMode: StageInspect3DMode;
  onChangeInspect3DMode: (mode: StageInspect3DMode) => void;
  selectedTensorName: string | null;
  onSelectTensor: (tensorName: string) => void;
  tensorStats: TensorStatsResponse | null;
  tensorStatsLoading: boolean;
  tensorStatsError: string | null;
  neuronGraph: NeuronGraphResponse | null;
  neuronLoading: boolean;
  synapseTopK: number;
  onChangeSynapseTopK: (k: number) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
}

export function InspectorPanel({
  graph,
  diffData,
  selectedNode,
  selectedSubblockId,
  onSelectSubblock,
  onSelectStageId,
  onClearSelection,
  inspect3DMode,
  onChangeInspect3DMode,
  selectedTensorName,
  onSelectTensor,
  tensorStats,
  tensorStatsLoading,
  tensorStatsError,
  neuronGraph,
  neuronLoading,
  synapseTopK,
  onChangeSynapseTopK,
  collapsed,
  onToggleCollapse,
}: Props) {
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const sliderId = useId();

  useEffect(() => {
    bodyRef.current?.scrollTo({ top: 0 });
  }, [graph.summary.file_path, selectedNode?.id]);

  const activeSubblock = selectedNode?.subblocks.find((s) => s.id === selectedSubblockId) ?? null;
  const rawTensors: TensorSpec[] = activeSubblock
    ? activeSubblock.tensors
    : selectedNode?.tensors ?? [];

  // In Diff mode, sort tensor table by biggest weight shift first so hotspots surface immediately
  const visibleTensors = diffData
    ? [...rawTensors].sort((a, b) => {
        const da = diffData.tensor_diffs[a.name]?.rel_l2_diff ?? -1;
        const db = diffData.tensor_diffs[b.name]?.rel_l2_diff ?? -1;
        return db - da;
      })
    : rawTensors;

  const selectedStageDiff = selectedNode && diffData ? diffData.stage_diffs[selectedNode.id] ?? null : null;

  const meta = graph.summary.metadata || {};
  const modelConfig =
    meta.model_config && typeof meta.model_config === "object"
      ? (meta.model_config as Record<string, unknown>)
      : null;
  const valMetrics =
    meta.val_metrics && typeof meta.val_metrics === "object"
      ? (meta.val_metrics as Record<string, unknown>)
      : null;

  const extraMetaEntries = Object.entries(meta).filter(
    ([k, v]) =>
      k !== "model_config" &&
      k !== "val_metrics" &&
      k !== "val_loss" &&
      k !== "calibrated_thresholds" &&
      v !== null &&
      typeof v !== "object"
  );

  // Top shifted stages for Diff Overview leaderboard
  const topShiftedStages = diffData
    ? graph.nodes
        .map((n) => ({ node: n, diff: diffData.stage_diffs[n.id] }))
        .filter((x) => x.diff && x.node.tensor_count > 0)
        .sort((a, b) => b.diff.rel_l2_diff - a.diff.rel_l2_diff)
        .slice(0, 8)
    : [];

  return (
    <aside
      aria-label="Stage and tensor inspector"
      className={`inspector-panel glass-panel ${collapsed ? "collapsed" : ""}`}
    >
      <div className="rail-header">
        <div style={{ display: "flex", alignItems: "center", gap: 8, minInlineSize: 0 }}>
          <h2 className="rail-heading truncate">
            {selectedNode ? selectedNode.label : diffData ? "Checkpoint Diff X-Ray" : "Model Overview"}
          </h2>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          {selectedNode && (
            <button
              type="button"
              className="btn btn-icon"
              onClick={onClearSelection}
              aria-label="Back to model overview"
              title="Back to model overview"
            >
              <X size={15} aria-hidden="true" />
            </button>
          )}
          <button
            type="button"
            className="btn btn-icon"
            onClick={onToggleCollapse}
            aria-label="Collapse inspector panel"
          >
            <ChevronRight size={16} aria-hidden="true" />
          </button>
        </div>
      </div>

      <div ref={bodyRef} className="inspector-body scroller">
        {!selectedNode ? (
          <>
            {/* Diff X-Ray Summary Banner when Diff Mode is active */}
            {diffData && (
              <section
                className="inspector-section"
                style={{ borderColor: "rgba(244, 63, 94, 0.35)", background: "rgba(42, 14, 34, 0.45)" }}
              >
                <span className="role-badge" style={{ color: "#fb7185" }}>
                  <GitCompareArrows size={12} aria-hidden="true" />
                  Training Shift X-Ray · {diffData.summary.compute_time_ms.toFixed(0)} ms
                </span>
                <div className="stat-grid">
                  <div className="stat-card">
                    <span className="stat-card-label">Global ΔL2 Shift</span>
                    <span className="stat-card-val mono" style={{ color: "#fb7185" }}>
                      {(diffData.summary.global_rel_l2_diff * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-card-label">Global Cosine Sim</span>
                    <span className="stat-card-val mono">
                      {diffData.summary.global_cosine_sim.toFixed(4)}
                    </span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-card-label">Matched Tensors</span>
                    <span className="stat-card-val mono">
                      {diffData.summary.matched_tensors}
                    </span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-card-label">Added / Removed</span>
                    <span className="stat-card-val mono">
                      +{diffData.summary.added_tensors} / −{diffData.summary.removed_tensors}
                    </span>
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 2 }}>
                  <span style={{ fontSize: "0.66rem", color: "#94a3b8" }}>Frozen</span>
                  <div className="legend-gradient drift" style={{ flex: 1 }} />
                  <span style={{ fontSize: "0.66rem", color: "#fb7185" }}>Hot Shift</span>
                </div>

                <h3>Biggest Layer Shifts (Click to Focus)</h3>
                <ul className="diff-rank-list" role="list">
                  {topShiftedStages.map(({ node, diff }) => (
                    <li key={node.id}>
                      <button
                        type="button"
                        className="diff-rank-btn"
                        onClick={() => onSelectStageId(node.id)}
                      >
                        <span style={{ display: "flex", alignItems: "center", gap: 6, minInlineSize: 0 }}>
                          <span
                            className="stage-dot"
                            style={{ backgroundColor: getDriftColor(diff.drift_score) }}
                            aria-hidden="true"
                          />
                          <span className="truncate">{node.label}</span>
                        </span>
                        <span className="mono" style={{ color: "#fda4af", flexShrink: 0 }}>
                          Δ{(diff.rel_l2_diff * 100).toFixed(1)}% · cos {diff.cosine_sim.toFixed(2)}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            <section className="inspector-section">
              <span className="role-badge" style={{ color: "#38bdf8" }}>
                <Sparkles size={12} aria-hidden="true" />
                {graph.summary.format.toUpperCase()} · {getFamilyLabel(graph.summary.architecture_family)}
              </span>
              <div className="stat-grid">
                <div className="stat-card">
                  <span className="stat-card-label">Parameters</span>
                  <span className="stat-card-val mono">
                    {formatParams(graph.summary.total_params)}
                  </span>
                </div>
                <div className="stat-card">
                  <span className="stat-card-label">Tensor Memory</span>
                  <span className="stat-card-val mono">
                    {formatBytes(graph.summary.total_tensor_bytes)}
                  </span>
                </div>
                <div className="stat-card">
                  <span className="stat-card-label">Tensors / Stages</span>
                  <span className="stat-card-val mono">
                    {graph.summary.total_tensors} / {graph.summary.stage_count}
                  </span>
                </div>
                <div className="stat-card">
                  <span className="stat-card-label">Header Parse</span>
                  <span className="stat-card-val mono">
                    {graph.summary.parse_time_ms.toFixed(1)} ms
                  </span>
                </div>
              </div>
              <p style={{ margin: "2px 0 0", fontSize: "0.76rem", color: "#94a3b8", lineHeight: 1.45 }}>
                Click any 3D stage to switch between <strong>Explode</strong>, <strong>3D Weight Terrain</strong>, and <strong>3D Neuron Lattice</strong> views—or open <strong>Diff</strong> in the top bar to X-Ray weight shifts across training runs.
              </p>
            </section>

            <section className="inspector-section">
              <h3>Precision &amp; Quantization</h3>
              <dl className="meta-list">
                {graph.summary.dtypes.map((d) => (
                  <div className="meta-row" key={d.dtype}>
                    <dt className="mono">{d.dtype}</dt>
                    <dd className="mono">
                      {d.tensor_count} tensors · {formatBytes(d.byte_size)}
                    </dd>
                  </div>
                ))}
              </dl>
            </section>

            {modelConfig && (
              <section className="inspector-section">
                <h3>Embedded Model Config</h3>
                <dl className="meta-list">
                  {Object.entries(modelConfig).map(([k, v]) => (
                    <div className="meta-row" key={k}>
                      <dt className="mono">{k}</dt>
                      <dd className="mono meta-wrap">{String(v)}</dd>
                    </div>
                  ))}
                </dl>
              </section>
            )}

            {valMetrics && (
              <section className="inspector-section">
                <h3>Checkpoint Validation Metrics</h3>
                <dl className="meta-list">
                  {Object.entries(valMetrics).map(([k, v]) => (
                    <div className="meta-row" key={k}>
                      <dt className="mono">{k}</dt>
                      <dd className="mono">
                        {typeof v === "number" ? v.toFixed(4) : String(v)}
                      </dd>
                    </div>
                  ))}
                </dl>
              </section>
            )}

            {extraMetaEntries.length > 0 && (
              <section className="inspector-section">
                <h3>File Metadata</h3>
                <dl className="meta-list">
                  {extraMetaEntries.slice(0, 14).map(([k, v]) => (
                    <div className="meta-row" key={k}>
                      <dt className="mono meta-wrap">{k}</dt>
                      <dd className="mono meta-wrap">{String(v)}</dd>
                    </div>
                  ))}
                </dl>
              </section>
            )}
          </>
        ) : (
          <>
            {/* Selected Stage Overview & 3D Inspection Mode Switcher */}
            <section className="inspector-section">
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <span className="role-badge" style={{ color: selectedNode.color }}>
                  <Layers size={12} aria-hidden="true" />
                  {selectedNode.role}
                </span>
                {selectedStageDiff && (
                  <span
                    className="role-badge mono"
                    style={{ color: getDriftColor(selectedStageDiff.drift_score) }}
                  >
                    Δ{(selectedStageDiff.rel_l2_diff * 100).toFixed(1)}%
                  </span>
                )}
              </div>

              {selectedNode.description && (
                <p style={{ margin: 0, fontSize: "0.78rem", color: "#cbd5e1", lineHeight: 1.45 }}>
                  {selectedNode.description}
                </p>
              )}

              {/* v2 3D Projection Mode Bar */}
              {selectedNode.tensor_count > 0 && (
                <div className="mode-seg-grid" role="group" aria-label="3D stage projection mode">
                  <button
                    type="button"
                    className={`mode-seg-btn ${inspect3DMode === "solid" ? "active" : ""}`}
                    onClick={() => onChangeInspect3DMode("solid")}
                    aria-pressed={inspect3DMode === "solid"}
                  >
                    <Layers size={13} aria-hidden="true" />
                    Solid
                  </button>
                  {selectedNode.subblocks.length > 1 && (
                    <button
                      type="button"
                      className={`mode-seg-btn ${inspect3DMode === "explode" ? "active" : ""}`}
                      onClick={() => onChangeInspect3DMode("explode")}
                      aria-pressed={inspect3DMode === "explode"}
                    >
                      <Boxes size={13} aria-hidden="true" />
                      Explode
                    </button>
                  )}
                  <button
                    type="button"
                    className={`mode-seg-btn ${inspect3DMode === "terrain" ? "active" : ""}`}
                    onClick={() => onChangeInspect3DMode("terrain")}
                    aria-pressed={inspect3DMode === "terrain"}
                  >
                    <Mountain size={13} aria-hidden="true" />
                    Terrain
                  </button>
                  <button
                    type="button"
                    className={`mode-seg-btn ${inspect3DMode === "neurons" ? "active" : ""}`}
                    onClick={() => onChangeInspect3DMode("neurons")}
                    aria-pressed={inspect3DMode === "neurons"}
                  >
                    <Network size={13} aria-hidden="true" />
                    Neurons
                  </button>
                </div>
              )}

              {/* Synapse Density Control when 3D Neurons mode is active */}
              {inspect3DMode === "neurons" && selectedNode.tensor_count > 0 && (
                <div className="slider-card">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "0.74rem" }}>
                    <label htmlFor={sliderId} style={{ color: "#cbd5e1", fontWeight: 500 }}>
                      Top-K 3D Synapses
                    </label>
                    <span className="mono" style={{ color: "#7dd3fc", fontWeight: 600 }}>
                      {synapseTopK}
                    </span>
                  </div>
                  <input
                    id={sliderId}
                    type="range"
                    className="styled-range"
                    min={20}
                    max={260}
                    step={20}
                    value={synapseTopK}
                    aria-valuetext={`${synapseTopK} strongest synaptic connections`}
                    style={
                      {
                        "--attr-min": 20,
                        "--attr-max": 260,
                        "--control-value": synapseTopK,
                      } as React.CSSProperties
                    }
                    onChange={(e) => onChangeSynapseTopK(Number(e.target.value))}
                  />
                  {neuronLoading ? (
                    <span style={{ fontSize: "0.71rem", color: "#94a3b8" }}>
                      Extracting neural connectivity from physical weights…
                    </span>
                  ) : neuronGraph ? (
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.71rem", color: "#94a3b8" }}>
                      <span className="mono">
                        {neuronGraph.orig_in} → {neuronGraph.orig_out} ({neuronGraph.coupling_kind})
                      </span>
                      <span className="mono">
                        <span style={{ color: "#f59e0b" }}>+{neuronGraph.stats.excitatory_count}</span> /{" "}
                        <span style={{ color: "#38bdf8" }}>−{neuronGraph.stats.inhibitory_count}</span>
                      </span>
                    </div>
                  ) : null}
                </div>
              )}

              {/* Stage Diff Breakdown when Diff Mode is active */}
              {selectedStageDiff && (
                <div className="stat-grid">
                  <div className="stat-card">
                    <span className="stat-card-label">Stage ΔL2 Shift</span>
                    <span className="stat-card-val mono" style={{ color: "#fb7185" }}>
                      {(selectedStageDiff.rel_l2_diff * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-card-label">Cosine Sim</span>
                    <span className="stat-card-val mono">
                      {selectedStageDiff.cosine_sim.toFixed(4)}
                    </span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-card-label">Mean |ΔW|</span>
                    <span className="stat-card-val mono" style={{ fontSize: "0.78rem" }}>
                      {selectedStageDiff.mean_abs_diff.toFixed(5)}
                    </span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-card-label">Max |ΔW|</span>
                    <span className="stat-card-val mono" style={{ fontSize: "0.78rem" }}>
                      {selectedStageDiff.max_abs_diff.toFixed(4)}
                    </span>
                  </div>
                </div>
              )}

              <div className="stat-grid">
                <div className="stat-card">
                  <span className="stat-card-label">Parameters</span>
                  <span className="stat-card-val mono">
                    {formatParams(selectedNode.param_count)}
                  </span>
                </div>
                <div className="stat-card">
                  <span className="stat-card-label">Share of Model</span>
                  <span className="stat-card-val mono">
                    {(selectedNode.param_share * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="stat-card">
                  <span className="stat-card-label">Memory</span>
                  <span className="stat-card-val mono">
                    {formatBytes(selectedNode.byte_size)}
                  </span>
                </div>
                <div className="stat-card">
                  <span className="stat-card-label">Tensors / Dtype</span>
                  <span className="stat-card-val mono" style={{ fontSize: "0.76rem" }}>
                    {selectedNode.tensor_count} · {selectedNode.primary_dtype}
                  </span>
                </div>
              </div>
            </section>

            {/* Sub-blocks Filter */}
            {selectedNode.subblocks.length > 1 && (
              <section className="inspector-section">
                <h3>Internal Sub-Blocks ({selectedNode.subblocks.length})</h3>
                <div className="subblock-chips">
                  <button
                    type="button"
                    className={`subblock-chip ${selectedSubblockId === null ? "active" : ""}`}
                    onClick={() => onSelectSubblock(null)}
                  >
                    All ({selectedNode.tensor_count})
                  </button>
                  {selectedNode.subblocks.map((sb) => (
                    <button
                      type="button"
                      key={sb.id}
                      className={`subblock-chip mono ${selectedSubblockId === sb.id ? "active" : ""}`}
                      onClick={() =>
                        onSelectSubblock(selectedSubblockId === sb.id ? null : sb.id)
                      }
                    >
                      {sb.label}
                    </button>
                  ))}
                </div>
              </section>
            )}

            {/* On-Demand Live Weight / ΔW Heatmap & Distribution */}
            {(selectedTensorName || tensorStatsLoading || tensorStatsError) && (
              <section className="inspector-section">
                <h3>{diffData ? "Physical ΔW Shift Inspection" : "Physical Weight Inspection"}</h3>
                <WeightVisualizer
                  data={tensorStats}
                  loading={tensorStatsLoading}
                  error={tensorStatsError}
                />
              </section>
            )}

            {/* Tensor Table */}
            <section className="inspector-section">
              <h3>
                Tensors {activeSubblock ? `(${activeSubblock.label})` : `(${visibleTensors.length})`}
              </h3>
              {visibleTensors.length === 0 ? (
                <p style={{ margin: 0, fontSize: "0.76rem", color: "#94a3b8" }}>
                  Virtual input node (no stored weight tensors).
                </p>
              ) : (
                <table className="tensor-table">
                  <caption>
                    Click any tensor to drive the 2D heatmap, 3D Weight Terrain, and 3D Neuron Lattice.
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col" style={{ width: diffData ? "52%" : "54%" }}>
                        Tensor
                      </th>
                      <th scope="col" style={{ width: "26%" }}>
                        Shape
                      </th>
                      <th scope="col" style={{ width: diffData ? "22%" : "20%" }}>
                        {diffData ? "ΔL2%" : "Params"}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleTensors.slice(0, 120).map((t) => {
                      const isActive = selectedTensorName === t.name;
                      const tdiff = diffData?.tensor_diffs[t.name];
                      return (
                        <tr
                          key={t.name}
                          className={`tensor-row ${isActive ? "active-tensor" : ""}`}
                        >
                          <td>
                            <button
                              type="button"
                              className="tensor-row-btn mono truncate"
                              onClick={() => onSelectTensor(t.name)}
                              aria-pressed={isActive}
                            >
                              {t.name}
                            </button>
                          </td>
                          <td className="mono truncate" style={{ color: "#94a3b8", fontSize: "0.7rem" }}>
                            [{t.shape.join("×")}]
                          </td>
                          <td
                            className="mono"
                            style={{
                              color: tdiff && tdiff.rel_l2_diff > 0.3 ? "#fb7185" : "#cbd5e1",
                              fontSize: "0.7rem",
                            }}
                          >
                            {tdiff
                              ? tdiff.status === "matched"
                                ? `${(tdiff.rel_l2_diff * 100).toFixed(1)}%`
                                : tdiff.status
                              : formatParams(t.numel)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
              {visibleTensors.length > 120 && (
                <p style={{ margin: "4px 0 0", fontSize: "0.72rem", color: "#64748b" }}>
                  Showing first 120 of {visibleTensors.length} tensors. Use Sub-Blocks above to filter.
                </p>
              )}
            </section>
          </>
        )}
      </div>
    </aside>
  );
}
