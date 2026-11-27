import type {
  CheckpointDiffResponse,
  ColorMode,
  ModelListItem,
  NeuronGraphResponse,
  ScaleMode,
  StageDiffEntry,
  TensorStatsResponse,
  VisualModelGraph,
  VisualNode,
} from "./types";

const API_BASE = "/api";

export async function fetchModelList(): Promise<{ models: ModelListItem[]; sample_dir: string }> {
  const res = await fetch(`${API_BASE}/models`);
  if (!res.ok) throw new Error(`Failed to list models (${res.status})`);
  return res.json();
}

export async function fetchLoadedModel(path: string): Promise<VisualModelGraph> {
  const res = await fetch(`${API_BASE}/model/load?path=${encodeURIComponent(path)}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Failed to load model (${res.status})`);
  }
  return res.json();
}

export async function uploadModelFile(file: File): Promise<VisualModelGraph> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/model/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Failed to upload file (${res.status})`);
  }
  return res.json();
}

export async function fetchTensorStats(
  path: string,
  tensorName: string,
  gridSize = 36
): Promise<TensorStatsResponse> {
  const url = `${API_BASE}/model/tensor-stats?path=${encodeURIComponent(path)}&tensor=${encodeURIComponent(tensorName)}&grid_size=${gridSize}`;
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Failed to sample tensor (${res.status})`);
  }
  return res.json();
}

export async function fetchCheckpointDiff(
  basePath: string,
  targetPath: string
): Promise<CheckpointDiffResponse> {
  const url = `${API_BASE}/model/diff?base=${encodeURIComponent(basePath)}&target=${encodeURIComponent(targetPath)}`;
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Failed to diff checkpoints (${res.status})`);
  }
  return res.json();
}

export async function fetchTensorDiffStats(
  basePath: string,
  targetPath: string,
  tensorName: string,
  gridSize = 36
): Promise<TensorStatsResponse> {
  const url = `${API_BASE}/model/diff-tensor?base=${encodeURIComponent(basePath)}&target=${encodeURIComponent(targetPath)}&tensor=${encodeURIComponent(tensorName)}&grid_size=${gridSize}`;
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Failed to sample ΔW tensor (${res.status})`);
  }
  return res.json();
}

export async function fetchNeuronGraph(
  path: string,
  tensorName: string,
  maxIn = 18,
  maxOut = 18,
  topK = 120
): Promise<NeuronGraphResponse> {
  const url = `${API_BASE}/model/neuron-graph?path=${encodeURIComponent(path)}&tensor=${encodeURIComponent(tensorName)}&max_in=${maxIn}&max_out=${maxOut}&top_k=${topK}`;
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Failed to extract neuron graph (${res.status})`);
  }
  return res.json();
}

export function formatParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function splitFilename(name: string): { stem: string; ext: string } {
  const idx = name.lastIndexOf(".");
  if (idx <= 0) return { stem: name, ext: "" };
  return { stem: name.slice(0, idx), ext: name.slice(idx) };
}

export function pickDefaultWeightTensor(node: VisualNode): string | null {
  if (!node.tensors || node.tensors.length === 0) return null;
  // Prefer a 2D or 4D weight tensor (highest param count among matrix/conv weights)
  const matrixWeights = node.tensors.filter(
    (t) => t.shape.length >= 2 && (t.name.includes("weight") || !t.name.includes("bias"))
  );
  if (matrixWeights.length > 0) {
    return matrixWeights.reduce((best, cur) => (cur.numel > best.numel ? cur : best), matrixWeights[0]).name;
  }
  return node.tensors[0].name;
}

const DTYPE_PALETTE: Record<string, string> = {
  float32: "#38bdf8",
  f32: "#38bdf8",
  float16: "#34d399",
  f16: "#34d399",
  bfloat16: "#2dd4bf",
  bf16: "#2dd4bf",
  q8_0: "#a78bfa",
  q8_k: "#c084fc",
  q6_k: "#e879f9",
  q5_k: "#f472b6",
  q4_k: "#fb7185",
  q4_0: "#fb923c",
  q3_k: "#f59e0b",
  q2_k: "#ef4444",
  virtual: "#64748b",
};

function lerpHex(a: string, b: string, t: number): string {
  const c1 = parseInt(a.slice(1), 16);
  const c2 = parseInt(b.slice(1), 16);
  const r1 = (c1 >> 16) & 255;
  const g1 = (c1 >> 8) & 255;
  const b1 = c1 & 255;
  const r2 = (c2 >> 16) & 255;
  const g2 = (c2 >> 8) & 255;
  const b2 = c2 & 255;
  const r = Math.round(r1 + (r2 - r1) * t);
  const g = Math.round(g1 + (g2 - g1) * t);
  const bl = Math.round(b1 + (b2 - b1) * t);
  return `#${((1 << 24) | (r << 16) | (g << 8) | bl).toString(16).slice(1)}`;
}

export function getHeatColor(ratio: number): string {
  const t = Math.max(0, Math.min(1, ratio));
  if (t < 0.33) return lerpHex("#1e3a5f", "#06b6d4", t / 0.33);
  if (t < 0.66) return lerpHex("#06b6d4", "#a855f7", (t - 0.33) / 0.33);
  return lerpHex("#a855f7", "#f59e0b", (t - 0.66) / 0.34);
}

/** Thermal X-Ray plasma ramp for Checkpoint Diff mode: frozen dark slate -> teal -> violet -> hot amber -> coral red */
export function getDriftColor(score: number): string {
  const t = Math.max(0, Math.min(1, score));
  if (t < 0.25) return lerpHex("#1e293b", "#0e7490", t / 0.25);
  if (t < 0.55) return lerpHex("#0e7490", "#8b5cf6", (t - 0.25) / 0.3);
  if (t < 0.82) return lerpHex("#8b5cf6", "#f59e0b", (t - 0.55) / 0.27);
  return lerpHex("#f59e0b", "#f43f5e", (t - 0.82) / 0.18);
}

export function getNodeDisplayColor(
  node: VisualNode,
  colorMode: ColorMode,
  maxParams: number,
  stageDiff?: StageDiffEntry | null
): string {
  if (stageDiff) {
    return getDriftColor(stageDiff.drift_score);
  }
  if (colorMode === "role") return node.color;
  if (colorMode === "dtype") {
    return DTYPE_PALETTE[node.primary_dtype.toLowerCase()] || "#818cf8";
  }
  const ratio =
    maxParams > 0 && node.param_count > 0
      ? Math.log10(node.param_count + 10) / Math.max(Math.log10(maxParams + 10), 1)
      : 0;
  return getHeatColor(ratio);
}

export function getNodeTargetHeight(
  node: VisualNode,
  scaleMode: ScaleMode,
  maxParams: number,
  maxBytes: number,
  stageDiff?: StageDiffEntry | null
): number {
  if (scaleMode === "drift" && stageDiff) {
    return 0.75 + stageDiff.drift_score * 5.0;
  }
  if (scaleMode === "balanced" || scaleMode === "drift") return node.size[1];
  const val = scaleMode === "params" ? node.param_count : node.byte_size;
  const maxVal = scaleMode === "params" ? maxParams : maxBytes;
  if (val <= 0 || maxVal <= 0) return 0.7;
  const lin = val / maxVal;
  const curved = Math.pow(lin, 0.45);
  return 0.8 + curved * 5.2;
}

export function getFamilyLabel(family: string): string {
  switch (family) {
    case "struct_vision_graph_v2":
      return "ConvNeXt + FPN + Multi-Head CAD";
    case "struct_graph_net_hgt":
      return "Heterogeneous Graph Transformer (HGT)";
    case "transformer_llm":
      return "Transformer LLM Spine";
    case "lora_adapter":
      return "Low-Rank Adapter (LoRA)";
    default:
      return "Neural Network Graph";
  }
}
