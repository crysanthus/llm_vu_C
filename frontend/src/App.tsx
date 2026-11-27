import { useCallback, useEffect, useId, useMemo, useState } from "react";
import {
  Activity,
  Boxes,
  ChevronLeft,
  Cpu,
  FolderOpen,
  GitCompareArrows,
  Mountain,
  Network,
  PanelLeftOpen,
  PanelRightOpen,
  RotateCcw,
  Tag,
  X,
} from "lucide-react";
import {
  fetchCheckpointDiff,
  fetchLoadedModel,
  fetchModelList,
  fetchNeuronGraph,
  fetchTensorDiffStats,
  fetchTensorStats,
  formatBytes,
  formatParams,
  getDriftColor,
  pickDefaultWeightTensor,
  splitFilename,
  uploadModelFile,
} from "./api";
import { FileLoaderDialog } from "./components/FileLoaderDialog";
import { InspectorPanel } from "./components/InspectorPanel";
import { Scene3D } from "./components/Scene3D";
import type {
  CameraPreset,
  CheckpointDiffResponse,
  ColorMode,
  ModelListItem,
  NeuronGraphResponse,
  ScaleMode,
  StageInspect3DMode,
  TensorStatsResponse,
  VisualModelGraph,
} from "./types";

export default function App() {
  const [models, setModels] = useState<ModelListItem[]>([]);
  const [sampleDir, setSampleDir] = useState("");
  const [activePath, setActivePath] = useState<string>("");
  const [graph, setGraph] = useState<VisualModelGraph | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Stage & Tensor inspection state (lifted to App so Scene3D & Inspector share 3D Terrain + Neurons seamlessly!)
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedSubblockId, setSelectedSubblockId] = useState<string | null>(null);
  const [stageSearch, setStageSearch] = useState("");
  const [inspect3DMode, setInspect3DMode] = useState<StageInspect3DMode>("solid");

  const [selectedTensorName, setSelectedTensorName] = useState<string | null>(null);
  const [tensorStats, setTensorStats] = useState<TensorStatsResponse | null>(null);
  const [tensorStatsLoading, setTensorStatsLoading] = useState(false);
  const [tensorStatsError, setTensorStatsError] = useState<string | null>(null);

  const [neuronGraph, setNeuronGraph] = useState<NeuronGraphResponse | null>(null);
  const [neuronLoading, setNeuronLoading] = useState(false);
  const [synapseTopK, setSynapseTopK] = useState(120);

  // v2 Checkpoint Diff X-Ray state
  const [diffOpen, setDiffOpen] = useState(false);
  const [diffBasePath, setDiffBasePath] = useState<string>("");
  const [diffData, setDiffData] = useState<CheckpointDiffResponse | null>(null);
  const [diffLoading, setDiffLoading] = useState(false);

  // Visual studio settings
  const [colorMode, setColorMode] = useState<ColorMode>("role");
  const [scaleMode, setScaleMode] = useState<ScaleMode>("balanced");
  const [showLabels, setShowLabels] = useState(true);
  const [showPulses, setShowPulses] = useState(true);

  const [leftCollapsed, setLeftCollapsed] = useState(false);
  const [rightCollapsed, setRightCollapsed] = useState(false);
  const [loaderOpen, setLoaderOpen] = useState(false);

  const [cameraPresetReq, setCameraPresetReq] = useState<{ preset: CameraPreset; seq: number }>({
    preset: "overview",
    seq: 0,
  });
  const [focusNodeReq, setFocusNodeReq] = useState<{
    nodeId: string;
    seq: number;
    elevated?: boolean;
  } | null>(null);
  const [announcement, setAnnouncement] = useState("");

  const selectId = useId();
  const diffSelectId = useId();
  const searchId = useId();

  const selectedNode = useMemo(
    () => graph?.nodes.find((n) => n.id === selectedNodeId) ?? null,
    [graph, selectedNodeId]
  );

  const clearInspection = useCallback(() => {
    setSelectedNodeId(null);
    setSelectedSubblockId(null);
    setInspect3DMode("solid");
    setSelectedTensorName(null);
    setTensorStats(null);
    setTensorStatsError(null);
    setNeuronGraph(null);
  }, []);

  const loadByPath = useCallback(
    async (path: string, preserveDiff = false) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchLoadedModel(path);
        setGraph(data);
        setActivePath(data.summary.file_path);
        clearInspection();
        if (!preserveDiff) {
          setDiffOpen(false);
          setDiffData(null);
          setDiffBasePath("");
          setScaleMode((prev) => (prev === "drift" ? "balanced" : prev));
        }
        document.title = `${data.summary.file_name} | NeuroMap 3D`;
        setAnnouncement(
          `Loaded ${data.summary.file_name} with ${data.summary.stage_count} stages and ${formatParams(
            data.summary.total_params
          )} parameters.`
        );
        const list = await fetchModelList();
        setModels(list.models);
        setSampleDir(list.sample_dir);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Failed to load model";
        setError(msg);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [clearInspection]
  );

  const runCheckpointDiff = useCallback(
    async (basePath: string, targetPath: string) => {
      if (!basePath || !targetPath || basePath === targetPath) return;
      setDiffLoading(true);
      setError(null);
      try {
        const res = await fetchCheckpointDiff(basePath, targetPath);
        setDiffBasePath(basePath);
        setDiffData(res);
        setDiffOpen(true);
        // Reset cached tensor stats so clicking/viewing refreshes in ΔW mode
        setTensorStats(null);
        setAnnouncement(
          `Diff complete: ${res.summary.matched_tensors} matched tensors, global shift ${(
            res.summary.global_rel_l2_diff * 100
          ).toFixed(1)}%.`
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : "Checkpoint diff failed");
      } finally {
        setDiffLoading(false);
      }
    },
    []
  );

  const handleToggleDiffPanel = async () => {
    if (diffOpen) {
      setDiffOpen(false);
      setDiffData(null);
      setDiffBasePath("");
      setTensorStats(null);
      if (scaleMode === "drift") setScaleMode("balanced");
      return;
    }
    setDiffOpen(true);
    // Smart auto-pairing when a diffable sample checkpoint is active
    const activeName = graph?.summary.file_name.toLowerCase() ?? "";
    const findByName = (target: string) =>
      models.find((m) => m.name.toLowerCase() === target && m.path !== activePath);

    let suggested: ModelListItem | undefined;
    if (activeName === "sample_3.pt") {
      suggested = findByName("sample_2.pt") || findByName("sample_5.pt");
    } else if (activeName === "sample_2.pt" || activeName === "sample_5.pt") {
      suggested = findByName("sample_3.pt");
    }
    if (suggested && activePath) {
      await runCheckpointDiff(suggested.path, activePath);
    }
  };

  // One-click preset: compare sample_2.pt -> sample_3.pt from anywhere!
  const handleQuickSampleDiff = async () => {
    const base = models.find((m) => m.name.toLowerCase() === "sample_2.pt");
    const target = models.find((m) => m.name.toLowerCase() === "sample_3.pt");
    if (!base || !target) return;
    if (activePath !== target.path) {
      await loadByPath(target.path, true);
    }
    await runCheckpointDiff(base.path, target.path);
  };

  const handleUpload = useCallback(
    async (file: File) => {
      setLoading(true);
      setError(null);
      try {
        const data = await uploadModelFile(file);
        setGraph(data);
        setActivePath(data.summary.file_path);
        clearInspection();
        setDiffOpen(false);
        setDiffData(null);
        document.title = `${data.summary.file_name} | NeuroMap 3D`;
        const list = await fetchModelList();
        setModels(list.models);
        setSampleDir(list.sample_dir);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Upload failed";
        setError(msg);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [clearInspection]
  );

  // Initial load
  useEffect(() => {
    (async () => {
      try {
        const list = await fetchModelList();
        setModels(list.models);
        setSampleDir(list.sample_dir);
        if (list.models.length > 0) {
          await loadByPath(list.models[0].path);
        } else {
          setLoading(false);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Backend API unreachable");
        setLoading(false);
      }
    })();
  }, [loadByPath]);

  // Fetch tensor heatmap stats (normal weight or ΔW diff) whenever selectedTensorName or diff mode changes
  useEffect(() => {
    if (!graph || !selectedTensorName) {
      setTensorStats(null);
      setTensorStatsError(null);
      return;
    }
    let cancelled = false;
    setTensorStatsLoading(true);
    setTensorStatsError(null);

    const promise =
      diffData && diffBasePath && diffData.tensor_diffs[selectedTensorName]?.status === "matched"
        ? fetchTensorDiffStats(diffBasePath, graph.summary.file_path, selectedTensorName, 36)
        : fetchTensorStats(graph.summary.file_path, selectedTensorName, 36);

    promise
      .then((res) => {
        if (!cancelled) setTensorStats(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setTensorStatsError(err instanceof Error ? err.message : "Could not sample tensor");
          setTensorStats(null);
        }
      })
      .finally(() => {
        if (!cancelled) setTensorStatsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [graph, selectedTensorName, diffData, diffBasePath]);

  // Fetch 3D Neuron/Synapse Lattice whenever inspect3DMode === 'neurons' and a tensor is active
  useEffect(() => {
    if (!graph || inspect3DMode !== "neurons" || !selectedTensorName) {
      if (inspect3DMode !== "neurons") setNeuronGraph(null);
      return;
    }
    let cancelled = false;
    setNeuronLoading(true);
    fetchNeuronGraph(graph.summary.file_path, selectedTensorName, 18, 18, synapseTopK)
      .then((res) => {
        if (!cancelled) setNeuronGraph(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Neuron graph error");
      })
      .finally(() => {
        if (!cancelled) setNeuronLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [graph, inspect3DMode, selectedTensorName, synapseTopK]);

  // When switching to Terrain or Neurons mode without a tensor chosen yet, auto-select the stage's dominant matrix weight!
  const handleChangeInspect3DMode = useCallback(
    (mode: StageInspect3DMode) => {
      setInspect3DMode(mode);
      if ((mode === "terrain" || mode === "neurons") && selectedNode) {
        if (!selectedTensorName || !selectedNode.tensors.some((t) => t.name === selectedTensorName)) {
          const best =
            diffData && diffData.stage_diffs[selectedNode.id]?.top_tensors[0]?.name
              ? diffData.stage_diffs[selectedNode.id].top_tensors[0].name
              : pickDefaultWeightTensor(selectedNode);
          if (best) setSelectedTensorName(best);
        }
        setFocusNodeReq((prev) => ({
          nodeId: selectedNode.id,
          seq: (prev?.seq ?? 0) + 1,
          elevated: true,
        }));
      }
    },
    [selectedNode, selectedTensorName, diffData]
  );

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "Escape") {
        clearInspection();
      } else if (e.key.toLowerCase() === "r") {
        setCameraPresetReq((prev) => ({ preset: "overview", seq: prev.seq + 1 }));
      } else if (e.key.toLowerCase() === "e" && selectedNode) {
        handleChangeInspect3DMode(inspect3DMode === "explode" ? "solid" : "explode");
      } else if (e.key.toLowerCase() === "t" && selectedNode) {
        handleChangeInspect3DMode(inspect3DMode === "terrain" ? "solid" : "terrain");
      } else if (e.key.toLowerCase() === "n" && selectedNode) {
        handleChangeInspect3DMode(inspect3DMode === "neurons" ? "solid" : "neurons");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [clearInspection, selectedNode, inspect3DMode, handleChangeInspect3DMode]);

  const filteredNodes = useMemo(() => {
    if (!graph) return [];
    const q = stageSearch.trim().toLowerCase();
    if (!q) return graph.nodes;
    return graph.nodes.filter(
      (n) =>
        n.label.toLowerCase().includes(q) ||
        n.sublabel.toLowerCase().includes(q) ||
        n.role.toLowerCase().includes(q) ||
        n.tensors.some((t) => t.name.toLowerCase().includes(q))
    );
  }, [graph, stageSearch]);

  const selectStageCommon = (id: string | null, flyTo: boolean) => {
    setSelectedNodeId(id);
    setSelectedSubblockId(null);
    setTensorStats(null);
    setNeuronGraph(null);
    if (!id) {
      setInspect3DMode("solid");
      setSelectedTensorName(null);
      return;
    }
    const targetNode = graph?.nodes.find((n) => n.id === id) ?? null;
    if (targetNode && (inspect3DMode === "terrain" || inspect3DMode === "neurons")) {
      const best =
        diffData && diffData.stage_diffs[id]?.top_tensors[0]?.name
          ? diffData.stage_diffs[id].top_tensors[0].name
          : pickDefaultWeightTensor(targetNode);
      setSelectedTensorName(best);
    } else {
      setSelectedTensorName(null);
      setInspect3DMode("solid");
    }
    if (flyTo) {
      setFocusNodeReq((prev) => ({
        nodeId: id,
        seq: (prev?.seq ?? 0) + 1,
        elevated: inspect3DMode === "terrain" || inspect3DMode === "neurons",
      }));
    }
    if (rightCollapsed) setRightCollapsed(false);
  };

  const handleCycleInspectMode = () => {
    if (!selectedNode || selectedNode.tensor_count === 0) return;
    const order: StageInspect3DMode[] =
      selectedNode.subblocks.length > 1
        ? ["solid", "explode", "terrain", "neurons"]
        : ["solid", "terrain", "neurons"];
    const next = order[(order.indexOf(inspect3DMode) + 1) % order.length];
    handleChangeInspect3DMode(next);
  };

  const triggerPreset = (preset: CameraPreset) => {
    setCameraPresetReq((prev) => ({ preset, seq: prev.seq + 1 }));
  };

  const hasSampleDiffPair =
    models.some((m) => m.name.toLowerCase() === "sample_2.pt") &&
    models.some((m) => m.name.toLowerCase() === "sample_3.pt");

  return (
    <div className={`app-shell ${diffOpen ? "diff-open" : ""}`}>
      <div className="visually-hidden" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>

      {/* 3D Main Viewport */}
      <main className="canvas-stage" aria-label="3D neural network visualization canvas">
        {graph ? (
          <Scene3D
            graph={graph}
            diffData={diffData}
            selectedNodeId={selectedNodeId}
            selectedSubblockId={selectedSubblockId}
            onSelectNode={(id) => selectStageCommon(id, false)}
            onSelectSubblock={setSelectedSubblockId}
            onCycleInspectMode={handleCycleInspectMode}
            colorMode={colorMode}
            scaleMode={scaleMode}
            showLabels={showLabels}
            showPulses={showPulses}
            inspect3DMode={inspect3DMode}
            activeTensorStats={tensorStats}
            activeNeuronGraph={neuronGraph}
            cameraPresetReq={cameraPresetReq}
            focusNodeReq={focusNodeReq}
          />
        ) : (
          <div
            style={{
              height: "100%",
              display: "grid",
              placeItems: "center",
              color: "#94a3b8",
              fontSize: "0.95rem",
            }}
          >
            {loading
              ? "Parsing model file into 3D scene…"
              : "Open a .pt, .gguf, or .safetensors file to begin."}
          </div>
        )}
      </main>

      {/* Top Glass Header (with optional embedded Diff X-Ray Bar) */}
      <header className="top-bar glass-panel">
        <div className="top-bar-row">
          <div className="brand-group">
            <div className="brand-mark" aria-hidden="true">
              <Cpu size={19} strokeWidth={2.3} />
            </div>
            <div>
              <h1 className="brand-title">NeuroMap 3D</h1>
              <div className="brand-sub">Physical AI Model Architecture Studio</div>
            </div>
          </div>

          <div className="model-selector-bar">
            <label htmlFor={selectId} className="visually-hidden">
              Active model file
            </label>
            <select
              id={selectId}
              className="model-select mono"
              value={activePath}
              onChange={(e) => {
                if (e.target.value) {
                  loadByPath(e.target.value).catch(() => {});
                }
              }}
            >
              {models.map((m) => (
                <option key={m.path} value={m.path}>
                  {m.is_uploaded ? `[uploaded] ${m.name}` : m.name} ({formatBytes(m.size_bytes)})
                </option>
              ))}
              {activePath && !models.some((m) => m.path === activePath) && (
                <option value={activePath}>{graph?.summary.file_name || activePath}</option>
              )}
            </select>

            <button
              type="button"
              className={`btn ${diffOpen ? "btn-diff-active" : ""}`}
              onClick={handleToggleDiffPanel}
              aria-pressed={diffOpen}
              title="Compare against a base checkpoint in 3D X-Ray Diff mode"
            >
              <GitCompareArrows size={15} aria-hidden="true" />
              Diff
            </button>

            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setLoaderOpen(true)}
            >
              <FolderOpen size={15} aria-hidden="true" />
              Open File
            </button>
          </div>

          {graph && (
            <div className="kpi-strip" aria-label="Model summary metrics">
              <div className="kpi-pill">
                <span className="kpi-label">Params</span>
                <span className="kpi-value mono">{formatParams(graph.summary.total_params)}</span>
              </div>
              <div className="kpi-pill">
                <span className="kpi-label">Layers</span>
                <span className="kpi-value mono">{graph.summary.layer_count}</span>
              </div>
              <div className="kpi-pill">
                <span className="kpi-label">Tensors</span>
                <span className="kpi-value mono">{graph.summary.total_tensors}</span>
              </div>
              <div className="kpi-pill">
                <span className="kpi-label">Size</span>
                <span className="kpi-value mono">{formatBytes(graph.summary.file_size)}</span>
              </div>
              <div className="kpi-pill">
                <span className="kpi-label">Parse</span>
                <span className="kpi-value mono">{graph.summary.parse_time_ms.toFixed(1)}ms</span>
              </div>
            </div>
          )}
        </div>

        {/* Collapsible Checkpoint Diff X-Ray Bar */}
        {diffOpen && (
          <div className="diff-bar">
            <span className="diff-tag">
              <GitCompareArrows size={13} aria-hidden="true" />
              Base (Before)
            </span>
            <label htmlFor={diffSelectId} className="visually-hidden">
              Base checkpoint for diff comparison
            </label>
            <select
              id={diffSelectId}
              className="model-select mono"
              style={{ maxWidth: 440, minBlockSize: 32, maxBlockSize: 32, padding: "4px 10px", fontSize: "0.78rem" }}
              value={diffBasePath}
              onChange={(e) => {
                const bp = e.target.value;
                setDiffBasePath(bp);
                if (bp && activePath) runCheckpointDiff(bp, activePath);
              }}
            >
              <option value="">Select base checkpoint to compare against…</option>
              {models
                .filter((m) => m.path !== activePath)
                .map((m) => (
                  <option key={m.path} value={m.path}>
                    {m.is_uploaded ? `[uploaded] ${m.name}` : m.name} ({formatBytes(m.size_bytes)})
                  </option>
                ))}
            </select>

            {diffLoading && (
              <span style={{ fontSize: "0.76rem", color: "#fda4af" }}>Computing tensor ΔW…</span>
            )}

            {diffData && !diffLoading && (
              <span className="mono" style={{ fontSize: "0.74rem", color: "#fda4af" }}>
                {diffData.summary.matched_tensors} matched · ΔL2{" "}
                {(diffData.summary.global_rel_l2_diff * 100).toFixed(1)}% · cos{" "}
                {diffData.summary.global_cosine_sim.toFixed(3)}
              </span>
            )}

            {hasSampleDiffPair && (!diffData || diffData.summary.matched_tensors === 0) && (
              <button
                type="button"
                className="btn"
                style={{ minBlockSize: 28, padding: "3px 10px", fontSize: "0.74rem" }}
                onClick={handleQuickSampleDiff}
              >
                Try Sample 2 → Sample 3 Diff
              </button>
            )}

            <button
              type="button"
              className="btn btn-icon"
              style={{ marginLeft: "auto", minBlockSize: 26, minInlineSize: 26 }}
              onClick={handleToggleDiffPanel}
              aria-label="Exit checkpoint diff mode"
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
        )}
      </header>

      {/* Error Banner */}
      {error && (
        <div role="alert" className="status-banner glass-panel error">
          <span>{error}</span>
          <button
            type="button"
            className="btn btn-icon"
            style={{ minBlockSize: 24, minInlineSize: 24 }}
            onClick={() => setError(null)}
            aria-label="Dismiss error"
          >
            ×
          </button>
        </div>
      )}

      {/* Left Stage Navigation Rail */}
      {leftCollapsed && (
        <button
          type="button"
          className="btn glass-panel rail-reopen left"
          onClick={() => setLeftCollapsed(false)}
          aria-label="Show stage hierarchy panel"
        >
          <PanelLeftOpen size={16} aria-hidden="true" />
          Stages
        </button>
      )}

      <nav
        aria-label="Model stages"
        className={`left-rail glass-panel ${leftCollapsed ? "collapsed" : ""}`}
      >
        <div className="rail-header">
          <h2 className="rail-heading">Stages ({graph?.summary.stage_count ?? 0})</h2>
          <button
            type="button"
            className="btn btn-icon"
            onClick={() => setLeftCollapsed(true)}
            aria-label="Collapse stage hierarchy panel"
          >
            <ChevronLeft size={16} aria-hidden="true" />
          </button>
        </div>

        <div className="search-wrap">
          <label htmlFor={searchId} className="visually-hidden">
            Filter stages or tensor names
          </label>
          <input
            id={searchId}
            type="search"
            className="search-input"
            value={stageSearch}
            onChange={(e) => setStageSearch(e.target.value)}
            placeholder="Filter stages or tensors…"
          />
        </div>

        <ul className="stage-list scroller" role="list">
          {filteredNodes.map((n) => {
            const isSel = selectedNodeId === n.id;
            const sdiff = diffData?.stage_diffs[n.id];
            const barColor = sdiff ? getDriftColor(sdiff.drift_score) : n.color;
            const barPct = sdiff
              ? Math.max(4, Math.round(sdiff.drift_score * 100))
              : Math.max(n.param_count > 0 ? 3 : 0, Math.round(n.param_share * 100));
            return (
              <li key={n.id}>
                <button
                  type="button"
                  className={`stage-item-btn ${isSel ? "selected" : ""}`}
                  onClick={() => selectStageCommon(n.id, true)}
                  aria-current={isSel ? "true" : undefined}
                >
                  <div className="stage-item-top">
                    <span className="stage-item-name">
                      <span
                        className="stage-dot"
                        style={{ backgroundColor: barColor, boxShadow: `0 0 8px ${barColor}` }}
                        aria-hidden="true"
                      />
                      <span className="truncate">{n.label}</span>
                    </span>
                    <span
                      className="stage-item-params mono"
                      style={sdiff && sdiff.drift_score > 0.55 ? { color: "#fda4af" } : undefined}
                    >
                      {sdiff
                        ? `Δ${(sdiff.rel_l2_diff * 100).toFixed(0)}%`
                        : n.param_count > 0
                        ? formatParams(n.param_count)
                        : "in"}
                    </span>
                  </div>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: "0.7rem",
                      color: "#64748b",
                      width: "100%",
                    }}
                  >
                    <span className="truncate">
                      {sdiff ? `cos ${sdiff.cosine_sim.toFixed(3)}` : n.sublabel}
                    </span>
                    <span className="mono">{n.tensor_count}t</span>
                  </div>
                  <div className="stage-bar-track" aria-hidden="true">
                    <div
                      className="stage-bar-fill"
                      style={{ width: `${barPct}%`, backgroundColor: barColor }}
                    />
                  </div>
                </button>
              </li>
            );
          })}
        </ul>

        {graph && (
          <div
            style={{
              padding: "8px 12px",
              borderTop: "1px solid var(--border-subtle)",
              fontSize: "0.7rem",
              color: "#64748b",
            }}
          >
            {(() => {
              const { stem, ext } = splitFilename(graph.summary.file_name);
              return (
                <div className="filename-keep-ext mono">
                  <span>{stem}</span>
                  {ext}
                </div>
              );
            })()}
          </div>
        )}
      </nav>

      {/* Right Inspector Drawer */}
      {rightCollapsed && (
        <button
          type="button"
          className="btn glass-panel rail-reopen right"
          onClick={() => setRightCollapsed(false)}
          aria-label="Show inspector panel"
        >
          <PanelRightOpen size={16} aria-hidden="true" />
          Inspector
        </button>
      )}

      {graph && (
        <InspectorPanel
          graph={graph}
          diffData={diffData}
          selectedNode={selectedNode}
          selectedSubblockId={selectedSubblockId}
          onSelectSubblock={setSelectedSubblockId}
          onSelectStageId={(id) => selectStageCommon(id, true)}
          onClearSelection={clearInspection}
          inspect3DMode={inspect3DMode}
          onChangeInspect3DMode={handleChangeInspect3DMode}
          selectedTensorName={selectedTensorName}
          onSelectTensor={(tname) => setSelectedTensorName(tname)}
          tensorStats={tensorStats}
          tensorStatsLoading={tensorStatsLoading}
          tensorStatsError={tensorStatsError}
          neuronGraph={neuronGraph}
          neuronLoading={neuronLoading}
          synapseTopK={synapseTopK}
          onChangeSynapseTopK={setSynapseTopK}
          collapsed={rightCollapsed}
          onToggleCollapse={() => setRightCollapsed(true)}
        />
      )}

      {/* Bottom Floating Visual Controls Dock */}
      <div className="bottom-dock glass-panel" role="toolbar" aria-label="3D visualization controls">
        {!diffData && (
          <>
            <div className="dock-group">
              <span className="dock-label">Color</span>
              {(["role", "heat", "dtype"] as ColorMode[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`dock-pill ${colorMode === m ? "active" : ""}`}
                  onClick={() => setColorMode(m)}
                  aria-pressed={colorMode === m}
                >
                  {m === "role" ? "Role" : m === "heat" ? "Heat" : "Dtype"}
                </button>
              ))}
            </div>
            <div className="dock-divider" aria-hidden="true" />
          </>
        )}

        <div className="dock-group">
          <span className="dock-label">Height</span>
          {(diffData
            ? (["balanced", "drift", "params"] as ScaleMode[])
            : (["balanced", "params", "bytes"] as ScaleMode[])
          ).map((s) => (
            <button
              key={s}
              type="button"
              className={`dock-pill ${scaleMode === s ? "active" : ""}`}
              onClick={() => setScaleMode(s)}
              aria-pressed={scaleMode === s}
            >
              {s === "balanced" ? "Balanced" : s === "params" ? "Params" : s === "bytes" ? "Bytes" : "Δ Drift"}
            </button>
          ))}
        </div>

        <div className="dock-divider" aria-hidden="true" />

        <div className="dock-group">
          <span className="dock-label">View</span>
          {(["overview", "top", "front", "side"] as CameraPreset[]).map((p) => (
            <button key={p} type="button" className="dock-pill" onClick={() => triggerPreset(p)}>
              {p === "overview" ? (
                <>
                  <RotateCcw size={12} aria-hidden="true" />
                  3D
                </>
              ) : p === "top" ? (
                "Top"
              ) : p === "front" ? (
                "Front"
              ) : (
                "Side"
              )}
            </button>
          ))}
        </div>

        <div className="dock-divider" aria-hidden="true" />

        <div className="dock-group">
          <button
            type="button"
            className={`dock-pill ${showLabels ? "active" : ""}`}
            onClick={() => setShowLabels((v) => !v)}
            aria-pressed={showLabels}
          >
            <Tag size={12} aria-hidden="true" />
            Labels
          </button>
          <button
            type="button"
            className={`dock-pill ${showPulses ? "active" : ""}`}
            onClick={() => setShowPulses((v) => !v)}
            aria-pressed={showPulses}
          >
            <Activity size={12} aria-hidden="true" />
            Flow
          </button>

          {selectedNode && selectedNode.tensor_count > 0 && (
            <>
              <div className="dock-divider" aria-hidden="true" />
              {selectedNode.subblocks.length > 1 && (
                <button
                  type="button"
                  className={`dock-pill ${inspect3DMode === "explode" ? "active" : ""}`}
                  onClick={() =>
                    handleChangeInspect3DMode(inspect3DMode === "explode" ? "solid" : "explode")
                  }
                  aria-pressed={inspect3DMode === "explode"}
                >
                  <Boxes size={12} aria-hidden="true" />
                  Explode
                </button>
              )}
              <button
                type="button"
                className={`dock-pill ${inspect3DMode === "terrain" ? "active" : ""}`}
                onClick={() =>
                  handleChangeInspect3DMode(inspect3DMode === "terrain" ? "solid" : "terrain")
                }
                aria-pressed={inspect3DMode === "terrain"}
              >
                <Mountain size={12} aria-hidden="true" />
                Terrain
              </button>
              <button
                type="button"
                className={`dock-pill ${inspect3DMode === "neurons" ? "active" : ""}`}
                onClick={() =>
                  handleChangeInspect3DMode(inspect3DMode === "neurons" ? "solid" : "neurons")
                }
                aria-pressed={inspect3DMode === "neurons"}
              >
                <Network size={12} aria-hidden="true" />
                Neurons
              </button>
            </>
          )}
        </div>
      </div>

      {/* Native Modal Dialog for Loading Physical Files */}
      <FileLoaderDialog
        open={loaderOpen}
        onClose={() => setLoaderOpen(false)}
        onLoadPath={(p) => loadByPath(p)}
        onUploadFile={handleUpload}
        busy={loading}
        sampleDir={sampleDir}
      />
    </div>
  );
}
