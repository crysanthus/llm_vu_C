export interface ModelListItem {
  id: string;
  name: string;
  path: string;
  format: string;
  size_bytes: number;
  is_uploaded: boolean;
  architecture_family?: string;
  total_params?: number;
  total_tensors?: number;
  layer_count?: number;
}

export interface TensorSpec {
  name: string;
  shape: number[];
  dtype: string;
  numel: number;
  nbytes: number;
  quant_type: string | null;
}

export interface SubBlockSpec {
  id: string;
  label: string;
  param_count: number;
  byte_size: number;
  tensor_count: number;
  primary_dtype: string;
  shape_summary: string;
  tensors: TensorSpec[];
}

export interface VisualNode {
  id: string;
  label: string;
  sublabel: string;
  role: string;
  color: string;
  description: string;
  position: [number, number, number];
  size: [number, number, number];
  param_count: number;
  byte_size: number;
  tensor_count: number;
  param_share: number;
  primary_dtype: string;
  shape_summary: string;
  subblocks: SubBlockSpec[];
  tensors: TensorSpec[];
}

export interface VisualEdge {
  id: string;
  source: string;
  target: string;
  kind: "primary" | "skip" | "conditioning" | "refinement" | "residual";
  label: string;
}

export interface DtypeBreakdown {
  dtype: string;
  tensor_count: number;
  byte_size: number;
}

export interface ModelSummary {
  file_name: string;
  file_path: string;
  file_size: number;
  format: string;
  architecture: string;
  architecture_family: string;
  total_params: number;
  total_tensor_bytes: number;
  total_tensors: number;
  stage_count: number;
  layer_count: number;
  parse_time_ms: number;
  dtypes: DtypeBreakdown[];
  metadata: Record<string, unknown>;
  warnings: string[];
}

export interface VisualModelGraph {
  summary: ModelSummary;
  camera_hint: {
    center: [number, number, number];
    distance: number;
  };
  nodes: VisualNode[];
  edges: VisualEdge[];
}

export interface TensorStatsResponse {
  tensor: TensorSpec;
  diff_metrics?: {
    rel_l2_diff: number;
    cosine_sim: number;
    base_std: number;
    target_std: number;
    l2_diff: number;
  };
  stats: {
    min: number;
    max: number;
    mean: number;
    std: number;
    l2_norm: number;
    abs_mean: number;
    sparsity_1e3: number;
    p01?: number;
    p99?: number;
    note?: string;
    histogram: {
      edges: number[];
      counts: number[];
    };
    heatmap: {
      rows: number;
      cols: number;
      scale?: number;
      values: number[][];
    };
  };
}

export interface TensorDiffEntry {
  name: string;
  status: "matched" | "added" | "shape_changed";
  shape: number[];
  base_shape?: number[];
  numel: number;
  rel_l2_diff: number;
  cosine_sim: number;
  mean_abs_diff: number;
  max_abs_diff: number;
  l2_diff: number;
  l2_base: number;
}

export interface StageDiffEntry {
  stage_id: string;
  matched_count: number;
  added_count: number;
  shape_changed_count: number;
  rel_l2_diff: number;
  cosine_sim: number;
  mean_abs_diff: number;
  max_abs_diff: number;
  drift_score: number;
  top_tensors: TensorDiffEntry[];
}

export interface CheckpointDiffResponse {
  summary: {
    base_file: string;
    base_path: string;
    target_file: string;
    target_path: string;
    matched_tensors: number;
    added_tensors: number;
    removed_tensors: number;
    shape_changed_tensors: number;
    global_rel_l2_diff: number;
    global_cosine_sim: number;
    max_stage_drift: number;
    most_shifted_stage: string;
    compute_time_ms: number;
  };
  stage_diffs: Record<string, StageDiffEntry>;
  tensor_diffs: Record<string, TensorDiffEntry>;
  removed_tensor_names: string[];
}

export interface NeuronNode {
  idx: number;
  orig_idx: number;
  norm: number;
  strength: number;
}

export interface SynapseEdge {
  src: number;
  dst: number;
  weight: number;
  strength: number;
  sign: 1 | -1;
}

export interface NeuronGraphResponse {
  tensor: TensorSpec;
  coupling_kind: string;
  orig_in: number;
  orig_out: number;
  sampled_in: boolean;
  sampled_out: boolean;
  in_neurons: NeuronNode[];
  out_neurons: NeuronNode[];
  synapses: SynapseEdge[];
  stats: {
    total_possible_synapses: number;
    shown_synapses: number;
    excitatory_count: number;
    inhibitory_count: number;
    max_abs_weight: number;
  };
}

export type ColorMode = "role" | "heat" | "dtype";
export type ScaleMode = "balanced" | "params" | "bytes" | "drift";
export type CameraPreset = "overview" | "top" | "front" | "side";
export type StageInspect3DMode = "solid" | "explode" | "terrain" | "neurons";
