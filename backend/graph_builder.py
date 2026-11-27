from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from parsers.types import ParsedModel, TensorInfo


ROLE_COLORS: dict[str, str] = {
    "input": "#38bdf8",         # Sky cyan
    "embedding": "#22d3ee",     # Cyan
    "conditioning": "#f59e0b",  # Amber gold
    "backbone": "#6366f1",      # Indigo
    "attention": "#a855f7",     # Violet
    "graph": "#8b5cf6",         # Purple
    "neck": "#14b8a6",          # Teal
    "mlp": "#3b82f6",           # Blue
    "adapter": "#ec4899",       # Rose magenta
    "norm": "#64748b",          # Slate
    "head": "#10b981",          # Emerald
    "output": "#f97316",        # Warm orange
}


def _primary_dtype(tensors: list[TensorInfo]) -> str:
    if not tensors:
        return "virtual"
    counts = Counter(t.quant_type or t.dtype for t in tensors)
    return counts.most_common(1)[0][0]


def _scale_dim(value: int, max_val: int, min_s: float, max_s: float) -> float:
    if value <= 0 or max_val <= 0:
        return min_s
    # Log-scaled so a 32M stage clearly looks grander than a 200K stage without dwarfing everything
    ratio = math.log10(value + 10.0) / max(math.log10(max_val + 10.0), 1.0)
    return round(min_s + (max_s - min_s) * max(0.0, min(1.0, ratio)), 3)


def _summarize_shapes(tensors: list[TensorInfo]) -> str:
    if not tensors:
        return "virtual input"
    weight_shapes = [t.shape for t in tensors if t.name.endswith(".weight") or len(t.shape) >= 2]
    if not weight_shapes:
        weight_shapes = [t.shape for t in tensors]
    first = "×".join(str(d) for d in weight_shapes[0])
    if len(weight_shapes) == 1:
        return f"[{first}]"
    last = "×".join(str(d) for d in weight_shapes[-1])
    if first == last:
        return f"{len(tensors)} tensors · [{first}]"
    return f"[{first}] → [{last}]"


def _group_subblocks(tensors: list[TensorInfo], depth: int = 2) -> list[dict[str, Any]]:
    """Group a stage's tensors into clean expandable sub-blocks."""
    if not tensors:
        return []
    buckets: dict[str, list[TensorInfo]] = {}
    for t in tensors:
        parts = t.name.split(".")
        # Detect indexed sub-blocks like backbone.stages_2.blocks.14.*
        m_blk = re.search(r"(blocks|layers|h|convs)\.(\d+)", t.name)
        if m_blk:
            key = f"{m_blk.group(1)}.{m_blk.group(2)}"
        elif len(parts) > depth:
            key = ".".join(parts[:depth])
        elif len(parts) >= 2:
            key = ".".join(parts[:-1])
        else:
            key = t.name
        buckets.setdefault(key, []).append(t)

    subblocks: list[dict[str, Any]] = []
    for idx, (bkey, btensors) in enumerate(buckets.items()):
        p_cnt = sum(x.numel for x in btensors)
        b_sz = sum(x.nbytes for x in btensors)
        subblocks.append(
            {
                "id": f"sub_{idx}_{bkey}",
                "label": bkey,
                "param_count": p_cnt,
                "byte_size": b_sz,
                "tensor_count": len(btensors),
                "primary_dtype": _primary_dtype(btensors),
                "shape_summary": _summarize_shapes(btensors),
                "tensors": [x.to_dict() for x in btensors],
            }
        )
    return subblocks


def _make_node(
    node_id: str,
    label: str,
    sublabel: str,
    role: str,
    position: tuple[float, float, float],
    size: tuple[float, float, float],
    tensors: list[TensorInfo],
    total_params: int,
    description: str = "",
    subblocks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    p_cnt = sum(t.numel for t in tensors)
    b_sz = sum(t.nbytes for t in tensors)
    share = (p_cnt / total_params) if total_params > 0 else 0.0
    children = subblocks if subblocks is not None else _group_subblocks(tensors)
    return {
        "id": node_id,
        "label": label,
        "sublabel": sublabel,
        "role": role,
        "color": ROLE_COLORS.get(role, "#6366f1"),
        "description": description,
        "position": [round(position[0], 3), round(position[1], 3), round(position[2], 3)],
        "size": [round(size[0], 3), round(size[1], 3), round(size[2], 3)],
        "param_count": p_cnt,
        "byte_size": b_sz,
        "tensor_count": len(tensors),
        "param_share": round(share, 5),
        "primary_dtype": _primary_dtype(tensors),
        "shape_summary": _summarize_shapes(tensors),
        "subblocks": children,
        "tensors": [t.to_dict() for t in tensors],
    }


def _detect_family(model: ParsedModel) -> str:
    names = [t.name for t in model.tensors]
    arch = model.architecture.lower()
    if arch == "struct_vision_graph_v2" or (
        any(n.startswith("backbone.stages_0") for n in names)
        and any(n.startswith("lat5.") for n in names)
        and any(n.startswith("grid_head.") for n in names)
    ):
        return "struct_vision_graph_v2"

    if (
        arch == "struct_graph_net_hgt"
        or (any(n.startswith("convs.0.") for n in names) and any(n.startswith("proj_dict.") for n in names))
    ):
        return "struct_graph_net_hgt"

    lora_hits = sum(1 for n in names if "lora_a" in n.lower() or "lora_b" in n.lower())
    if lora_hits >= max(4, len(names) // 2):
        return "lora_adapter"

    if model.format == "gguf" or any(
        re.match(r"^(blk|model\.layers|layers|transformer\.h|h)\.(\d+)\.", n) for n in names
    ):
        return "transformer_llm"

    return "generic_network"


def _build_vision_graph_v2(model: ParsedModel) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """3D U-Pyramid + FiLM Conditioning + Multi-Task Head Canopy for StructVisionGraphNet v2."""
    buckets: dict[str, list[TensorInfo]] = defaultdict(list)

    def assign(t: TensorInfo) -> str:
        n = t.name
        if n.startswith("backbone.stem"):
            return "stem"
        if n.startswith("backbone.stages_0"):
            return "stage_0"
        if n.startswith("backbone.stages_1"):
            return "stage_1"
        if n.startswith("backbone.stages_2"):
            return "stage_2"
        if n.startswith("backbone.stages_3"):
            return "stage_3"
        if n.startswith(("framing_emb", "layout_emb")):
            return "cond_emb"
        if n.startswith("lat5"):
            return "fpn_p5"
        if n.startswith(("lat4", "smooth4")):
            return "fpn_p4"
        if n.startswith(("lat3", "smooth3", "film_p3")):
            return "fpn_p3"
        if n.startswith(("lat2", "smooth2", "fuse_p23", "film_p2")):
            return "fpn_p2"
        if n.startswith("grid_head"):
            return "grid_head"
        if n.startswith(("col_tower", "col_hm_head", "col_reg_head")):
            return "col_head"
        if n.startswith(("fnd_tower", "fnd_hm_head", "fnd_reg_head")):
            return "fnd_head"
        if n.startswith(("beam_tower", "beam_seg_head", "beam_size_head")):
            return "beam_head"
        if n.startswith(("zone_tower", "zone_seg_head", "slab_thick_head")):
            return "zone_head"
        if n.startswith("beam_refiner"):
            return "beam_refiner"
        return "other"

    for t in model.tensors:
        buckets[assign(t)].append(t)

    max_p = max((sum(x.numel for x in ts) for ts in buckets.values()), default=1)
    img_sz = model.metadata.get("img_size", 768)
    in_ch = (model.metadata.get("model_config") or {}).get("in_chans", 8)

    def h_for(key: str, lo: float = 0.9, hi: float = 4.0) -> float:
        return _scale_dim(sum(x.numel for x in buckets.get(key, [])), max_p, lo, hi)

    nodes: list[dict[str, Any]] = [
        _make_node(
            "input_bev",
            "BEV Input",
            f"{in_ch}ch · {img_sz}×{img_sz}",
            "input",
            (-12.2, 0.0, -4.0),
            (1.6, 2.2, 2.2),
            [],
            model.total_params,
            "8-channel metric CAD Bird's-Eye View raster tensor entering the ConvNeXt stem.",
        ),
        _make_node(
            "stem",
            "ConvNeXt Stem",
            "Stride 4 · 96ch",
            "input",
            (-8.8, 0.0, -4.0),
            (1.5, h_for("stem", 1.1, 2.2), 2.1),
            buckets["stem"],
            model.total_params,
            "4×4 patchify convolution adapting 8 CAD channels into 96 feature channels.",
        ),
        _make_node(
            "stage_0",
            "Stage 0 · C2",
            "3 blocks · 96ch · s4",
            "backbone",
            (-5.0, 0.0, -4.0),
            (2.0, h_for("stage_0", 1.3, 3.0), 2.2),
            buckets["stage_0"],
            model.total_params,
            "High-resolution ConvNeXt Stage 0 (stride 4, 192×192 spatial grid).",
        ),
        _make_node(
            "stage_1",
            "Stage 1 · C3",
            "3 blocks · 192ch · s8",
            "backbone",
            (-1.0, 0.0, -4.0),
            (2.2, h_for("stage_1", 1.5, 3.2), 2.1),
            buckets["stage_1"],
            model.total_params,
            "Mid-scale ConvNeXt Stage 1 (stride 8, 96×96 spatial grid).",
        ),
        _make_node(
            "stage_2",
            "Stage 2 · C4",
            "27 blocks · 384ch · s16",
            "backbone",
            (3.6, 0.0, -4.0),
            (3.4, h_for("stage_2", 2.2, 4.4), 2.5),
            buckets["stage_2"],
            model.total_params,
            "Core semantic encoder: 27 stacked ConvNeXt blocks accounting for ~60% of total parameters.",
        ),
        _make_node(
            "stage_3",
            "Stage 3 · C5",
            "3 blocks · 768ch · s32",
            "backbone",
            (9.0, 0.0, -4.0),
            (2.5, h_for("stage_3", 2.0, 3.8), 2.3),
            buckets["stage_3"],
            model.total_params,
            "Deep global context stage (stride 32, 768 channels).",
        ),
        # Conditioning Rail
        _make_node(
            "cond_emb",
            "FiLM Conditioning",
            "framing + layout · 64d",
            "conditioning",
            (-8.8, 4.3, 1.8),
            (2.5, 1.0, 1.3),
            buckets["cond_emb"],
            model.total_params,
            "Learned embeddings for structural framing (RC/Steel) and layout mode (GA/Foundation/Rebar) modulating FPN P3 & P2 via FiLM.",
        ),
        # FPN Top-Down Return Spine
        _make_node(
            "fpn_p5",
            "FPN · P5",
            "lat5 · 192ch",
            "neck",
            (9.0, 0.0, 1.5),
            (1.7, h_for("fpn_p5", 1.0, 2.0), 1.7),
            buckets["fpn_p5"],
            model.total_params,
            "1×1 lateral projection compressing C5 (768ch) into the 192ch FPN pyramid.",
        ),
        _make_node(
            "fpn_p4",
            "FPN · P4",
            "lat4 + smooth4",
            "neck",
            (3.6, 0.0, 1.5),
            (1.9, h_for("fpn_p4", 1.2, 2.3), 1.8),
            buckets["fpn_p4"],
            model.total_params,
            "Top-down upsample from P5 fused with C4 lateral projection + Conv-GN-GELU smoothing.",
        ),
        _make_node(
            "fpn_p3",
            "FPN · P3 + FiLM",
            "lat3 + smooth3 + FiLM",
            "neck",
            (-1.0, 0.0, 1.5),
            (2.0, h_for("fpn_p3", 1.2, 2.4), 1.9),
            buckets["fpn_p3"],
            model.total_params,
            "Stride-8 pyramid level modulated by FiLM framing/layout conditioning.",
        ),
        _make_node(
            "fpn_p2",
            "FPN · P2 Fused",
            "fuse_p23 + FiLM · s4",
            "neck",
            (-5.4, 0.0, 1.5),
            (2.4, h_for("fpn_p2", 1.5, 2.7), 2.1),
            buckets["fpn_p2"],
            model.total_params,
            "Primary high-resolution hub fusing P2 + upsampled P3 + FiLM modulation; feeds all 6 downstream task heads.",
        ),
        # Multi-Task Heads Canopy
        _make_node(
            "grid_head",
            "Axial Grid Head",
            "1D Transformers X/Y",
            "attention",
            (-10.2, 0.0, 7.2),
            (2.2, h_for("grid_head", 1.4, 2.7), 1.8),
            buckets["grid_head"],
            model.total_params,
            "Vertical & horizontal axial pooling followed by dual 2-layer 1D Transformer encoders predicting X/Y structural gridlines.",
        ),
        _make_node(
            "col_head",
            "Column Head",
            "CenterNet hm + reg",
            "head",
            (-5.6, 0.0, 7.2),
            (2.0, h_for("col_head", 1.3, 2.5), 1.8),
            buckets["col_head"],
            model.total_params,
            "Predicts RC Column, Steel UC, and Shear Wall End keypoints + sub-pixel offsets, dimensions, and orientation.",
        ),
        _make_node(
            "fnd_head",
            "Foundation Head",
            "Pad · Strip · PileCap",
            "head",
            (-1.2, 0.0, 7.2),
            (1.9, h_for("fnd_head", 1.2, 2.2), 1.8),
            buckets["fnd_head"],
            model.total_params,
            "CenterNet foundation keypoint classifier (Pad, Strip/Combined, PileCap) and footprint size regression.",
        ),
        _make_node(
            "beam_head",
            "Beam Seg Head",
            "Primary / Secondary",
            "head",
            (3.2, 0.0, 7.2),
            (2.0, h_for("beam_head", 1.3, 2.5), 1.8),
            buckets["beam_head"],
            model.total_params,
            "Dense structural beam segmentation (Bg / Primary / Secondary) + width/depth regression.",
        ),
        _make_node(
            "zone_head",
            "Zone & Slab Head",
            "8 Zones + Thickness",
            "head",
            (7.6, 0.0, 7.2),
            (2.0, h_for("zone_head", 1.3, 2.5), 1.8),
            buckets["zone_head"],
            model.total_params,
            "8-class structural zone segmentation (slabs, stairs, shear walls, voids) + slab thickness regression.",
        ),
        _make_node(
            "beam_refiner",
            "Vector Beam Refiner",
            "RoI Span Sampler · MLP",
            "output",
            (3.2, 0.0, 11.6),
            (2.6, h_for("beam_refiner", 1.2, 2.2), 1.8),
            buckets["beam_refiner"],
            model.total_params,
            "Bilinearly samples FPN P2 features & beam probabilities along candidate column-to-column spans for crisp vector beam refinement.",
        ),
    ]

    if buckets.get("other"):
        nodes.append(
            _make_node(
                "other",
                "Additional Modules",
                f"{len(buckets['other'])} tensors",
                "norm",
                (11.5, 0.0, 7.2),
                (1.6, 1.2, 1.6),
                buckets["other"],
                model.total_params,
            )
        )

    edges = [
        # Encoder spine
        {"id": "e_in_stem", "source": "input_bev", "target": "stem", "kind": "primary", "label": "8ch BEV"},
        {"id": "e_stem_s0", "source": "stem", "target": "stage_0", "kind": "primary", "label": "96ch"},
        {"id": "e_s0_s1", "source": "stage_0", "target": "stage_1", "kind": "primary", "label": "C2 → C3"},
        {"id": "e_s1_s2", "source": "stage_1", "target": "stage_2", "kind": "primary", "label": "C3 → C4"},
        {"id": "e_s2_s3", "source": "stage_2", "target": "stage_3", "kind": "primary", "label": "C4 → C5"},
        # Lateral bridges into FPN
        {"id": "e_lat5", "source": "stage_3", "target": "fpn_p5", "kind": "skip", "label": "lat5"},
        {"id": "e_lat4", "source": "stage_2", "target": "fpn_p4", "kind": "skip", "label": "lat4"},
        {"id": "e_lat3", "source": "stage_1", "target": "fpn_p3", "kind": "skip", "label": "lat3"},
        {"id": "e_lat2", "source": "stage_0", "target": "fpn_p2", "kind": "skip", "label": "lat2"},
        # FPN top-down
        {"id": "e_p5_p4", "source": "fpn_p5", "target": "fpn_p4", "kind": "primary", "label": "2× up"},
        {"id": "e_p4_p3", "source": "fpn_p4", "target": "fpn_p3", "kind": "primary", "label": "2× up"},
        {"id": "e_p3_p2", "source": "fpn_p3", "target": "fpn_p2", "kind": "primary", "label": "fuse_p23"},
        # Conditioning FiLM
        {"id": "e_cond_p3", "source": "cond_emb", "target": "fpn_p3", "kind": "conditioning", "label": "FiLM P3"},
        {"id": "e_cond_p2", "source": "cond_emb", "target": "fpn_p2", "kind": "conditioning", "label": "FiLM P2"},
        {"id": "e_cond_ref", "source": "cond_emb", "target": "beam_refiner", "kind": "conditioning", "label": "cond"},
        # Heads fan-out
        {"id": "e_p2_grid", "source": "fpn_p2", "target": "grid_head", "kind": "primary", "label": "P2"},
        {"id": "e_p2_col", "source": "fpn_p2", "target": "col_head", "kind": "primary", "label": "P2"},
        {"id": "e_p2_fnd", "source": "fpn_p2", "target": "fnd_head", "kind": "primary", "label": "P2"},
        {"id": "e_p2_beam", "source": "fpn_p2", "target": "beam_head", "kind": "primary", "label": "P2"},
        {"id": "e_p2_zone", "source": "fpn_p2", "target": "zone_head", "kind": "primary", "label": "P2"},
        # RoI refinement
        {"id": "e_p2_ref", "source": "fpn_p2", "target": "beam_refiner", "kind": "refinement", "label": "RoI sample"},
        {"id": "e_beam_ref", "source": "beam_head", "target": "beam_refiner", "kind": "refinement", "label": "beam probs"},
    ]
    return nodes, edges, 42  # 3+3+27+3 ConvNeXt blocks + 4 FPN + 2 axial transformers


def _build_hgt_graph_net(model: ParsedModel) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """4-Lane Heterogeneous Graph Highway for StructGraphNet (PyG HGT)."""
    buckets: dict[str, list[TensorInfo]] = defaultdict(list)
    conv_indices: set[int] = set()

    for t in model.tensors:
        n = t.name
        m_proj = re.match(r"^(?:proj_dict|in_norm_dict)\.([^.]+)\.", n)
        if m_proj:
            buckets[f"in_{m_proj.group(1)}"].append(t)
            continue
        if n.startswith("framing_emb"):
            buckets["framing_emb"].append(t)
            continue
        m_conv = re.match(r"^(?:convs|layer_norms)\.(\d+)\.", n)
        if m_conv:
            idx = int(m_conv.group(1))
            conv_indices.add(idx)
            buckets[f"hgt_{idx}"].append(t)
            continue
        if n.startswith("col_classifier"):
            buckets["col_classifier"].append(t)
        elif n.startswith("col_regressor"):
            buckets["col_regressor"].append(t)
        elif n.startswith(("beam_link_pred", "beam_classifier")):
            buckets["beam_head"].append(t)
        elif n.startswith(("slab_thickness_head", "slab_span_head")):
            buckets["slab_head"].append(t)
        else:
            buckets["other"].append(t)

    max_p = max((sum(x.numel for x in ts) for ts in buckets.values()), default=1)
    hidden = (model.metadata.get("model_config") or {}).get("hidden_channels", 128)
    heads = (model.metadata.get("model_config") or {}).get("num_heads", 8)

    node_types = [k[3:] for k in buckets.keys() if k.startswith("in_")]
    preferred_order = ["wall", "opening", "space", "junction"]
    node_types.sort(key=lambda s: preferred_order.index(s) if s in preferred_order else 99)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    # 4 Parallel input lanes
    n_lanes = max(len(node_types), 1)
    lane_spacing = 3.0
    z_start = -0.5 * (n_lanes - 1) * lane_spacing
    for i, ntype in enumerate(node_types):
        ts = buckets[f"in_{ntype}"]
        in_dim = ts[0].shape[1] if ts and len(ts[0].shape) >= 2 else "?"
        nid = f"in_{ntype}"
        nodes.append(
            _make_node(
                nid,
                f"{ntype.title()} Input",
                f"{in_dim}d → {hidden}d + Norm",
                "input",
                (-11.0, 0.0, z_start + i * lane_spacing),
                (1.9, 1.3, 1.8),
                ts,
                model.total_params,
                f"Linear feature projection + LayerNorm for CAD '{ntype}' heterogeneous graph nodes.",
            )
        )

    if buckets.get("framing_emb"):
        nodes.append(
            _make_node(
                "framing_emb",
                "Framing Emb",
                f"RC / Steel · {hidden}d",
                "conditioning",
                (-11.0, 4.0, 0.0),
                (2.2, 1.0, 1.4),
                buckets["framing_emb"],
                model.total_params,
                "Global structural framing conditioning added to all heterogeneous node embeddings.",
            )
        )

    # Stacked HGTConv blocks
    sorted_convs = sorted(conv_indices)
    conv_xs: list[float] = []
    for i, cidx in enumerate(sorted_convs):
        x = -5.4 + i * (10.8 / max(len(sorted_convs) - 1, 1)) if len(sorted_convs) > 1 else 0.0
        conv_xs.append(x)
        ts = buckets[f"hgt_{cidx}"]
        h_size = _scale_dim(sum(t.numel for t in ts), max_p, 1.8, 3.6)
        nodes.append(
            _make_node(
                f"hgt_{cidx}",
                f"HGT Layer {cidx}",
                f"{heads} heads · {hidden}d · {len(ts)}t",
                "graph",
                (x, 0.0, 0.0),
                (2.2, h_size, 5.4),
                ts,
                model.total_params,
                f"Heterogeneous Graph Transformer message-passing layer {cidx} with per-relation Q/K/V/A projections and residual LayerNorms.",
            )
        )

    first_hgt = f"hgt_{sorted_convs[0]}" if sorted_convs else None
    last_hgt = f"hgt_{sorted_convs[-1]}" if sorted_convs else None

    if first_hgt:
        for ntype in node_types:
            edges.append({"id": f"e_in_{ntype}", "source": f"in_{ntype}", "target": first_hgt, "kind": "primary", "label": ntype})
            if buckets.get("framing_emb"):
                edges.append({"id": f"e_cond_{ntype}", "source": "framing_emb", "target": f"in_{ntype}", "kind": "conditioning", "label": "+cond"})

    for i in range(len(sorted_convs) - 1):
        src = f"hgt_{sorted_convs[i]}"
        dst = f"hgt_{sorted_convs[i + 1]}"
        edges.append({"id": f"e_hgt_{i}", "source": src, "target": dst, "kind": "primary", "label": "msg pass"})
        edges.append({"id": f"e_res_{i}", "source": src, "target": dst, "kind": "residual", "label": "residual"})

    # Output heads
    head_specs = [
        ("col_classifier", "Column Classifier", "None · RC · Steel", "head", -4.5, "Classifies junction nodes as None, RC Column, or Steel UC."),
        ("col_regressor", "Column Regressor", "dx, dy, w, h, θ", "head", -1.5, "Regresses sub-node column offset, width, depth, and rotation angle."),
        ("beam_head", "Beam Link & Class", "Bilinear + MLP", "output", 1.5, "Order-invariant pairwise junction beam scorer predicting None / Primary / Secondary beams."),
        ("slab_head", "Slab Heads", "Thickness + 4-Way Span", "head", 4.5, "Predicts slab thickness and spanning behavior (Void / 1-Way X / 1-Way Y / 2-Way) on space nodes."),
    ]
    for hid, lbl, sub, role, zpos, desc in head_specs:
        if buckets.get(hid):
            ts = buckets[hid]
            nodes.append(
                _make_node(
                    hid,
                    lbl,
                    sub,
                    role,
                    (11.0, 0.0, zpos),
                    (2.1, _scale_dim(sum(t.numel for t in ts), max_p, 1.2, 2.4), 1.9),
                    ts,
                    model.total_params,
                    desc,
                )
            )
            if last_hgt:
                edges.append({"id": f"e_out_{hid}", "source": last_hgt, "target": hid, "kind": "primary", "label": hid.split("_")[0]})

    if buckets.get("other"):
        nodes.append(
            _make_node(
                "other",
                "Other Modules",
                f"{len(buckets['other'])} tensors",
                "norm",
                (11.0, 3.6, 0.0),
                (1.8, 1.1, 1.8),
                buckets["other"],
                model.total_params,
            )
        )

    return nodes, edges, len(sorted_convs)


def _build_transformer_llm(model: ParsedModel) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """3D Transformer Spine (or curved/multi-row gallery for deep LLMs) for GGUF / Transformer checkpoints."""
    emb_tensors: list[TensorInfo] = []
    norm_tensors: list[TensorInfo] = []
    head_tensors: list[TensorInfo] = []
    layer_buckets: dict[int, list[TensorInfo]] = defaultdict(list)
    other_tensors: list[TensorInfo] = []

    layer_re = re.compile(r"(?:^|\.)(?:blk|layers|h|block|blocks)\.(\d+)\.")

    for t in model.tensors:
        n = t.name
        m = layer_re.search(n)
        if m:
            layer_buckets[int(m.group(1))].append(t)
        elif any(k in n.lower() for k in ("token_embd", "embed_tokens", "wte", "wpe", "word_embeddings")):
            emb_tensors.append(t)
        elif any(k in n.lower() for k in ("output_norm", "final_layer_norm", "ln_f", "model.norm")):
            norm_tensors.append(t)
        elif any(k in n.lower() for k in ("output.weight", "lm_head", "head.weight")):
            head_tensors.append(t)
        else:
            other_tensors.append(t)

    sorted_layers = sorted(layer_buckets.keys())
    all_groups = [emb_tensors, norm_tensors, head_tensors] + [layer_buckets[i] for i in sorted_layers]
    max_p = max((sum(x.numel for x in g) for g in all_groups if g), default=1)

    # Decide linear spine vs sleek serpentine for deep (>16 layer) models
    n_layers = len(sorted_layers)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def layer_subblocks(ts: list[TensorInfo]) -> list[dict[str, Any]]:
        sub: dict[str, list[TensorInfo]] = defaultdict(list)
        for t in ts:
            nl = t.name.lower()
            if any(k in nl for k in ("attn", "self_attn", "q_proj", "k_proj", "v_proj", "o_proj", "c_attn")):
                sub["Attention (Q/K/V/O)"].append(t)
            elif any(k in nl for k in ("ffn", "mlp", "gate", "up_proj", "down_proj", "fc1", "fc2", "w1", "w2", "w3")):
                sub["FFN / MLP"].append(t)
            elif "norm" in nl or "ln_" in nl:
                sub["Normalization"].append(t)
            else:
                sub["Other"].append(t)
        out = []
        for idx, (k, v) in enumerate(sub.items()):
            out.append(
                {
                    "id": f"sub_{idx}_{k}",
                    "label": k,
                    "param_count": sum(x.numel for x in v),
                    "byte_size": sum(x.nbytes for x in v),
                    "tensor_count": len(v),
                    "primary_dtype": _primary_dtype(v),
                    "shape_summary": _summarize_shapes(v),
                    "tensors": [x.to_dict() for x in v],
                }
            )
        return out

    # Position calculator: straight line up to 16 layers, smooth gentle arc above 16
    total_slots = n_layers + (1 if emb_tensors else 0) + (1 if norm_tensors else 0) + (1 if head_tensors else 0)
    spacing = 2.6 if total_slots <= 14 else max(1.65, 28.0 / max(total_slots, 1))

    def slot_pos(idx: int) -> tuple[float, float, float]:
        if total_slots <= 18:
            x0 = -0.5 * (total_slots - 1) * spacing
            return (x0 + idx * spacing, 0.0, 0.0)
        # Elegant semicircular gallery arc so 32-80 layer LLMs stay compact and dramatic
        t = idx / max(total_slots - 1, 1)
        angle = -math.pi * 0.65 + t * (math.pi * 1.3)
        radius = max(12.0, total_slots * 0.42)
        return (math.sin(angle) * radius, 0.0, -math.cos(angle) * radius + radius * 0.35)

    slot = 0
    prev_id: str | None = None

    if emb_tensors:
        pos = slot_pos(slot)
        slot += 1
        nodes.append(
            _make_node(
                "token_embd",
                "Token Embedding",
                _summarize_shapes(emb_tensors),
                "embedding",
                pos,
                (1.6, _scale_dim(sum(t.numel for t in emb_tensors), max_p, 1.8, 3.8), 3.2),
                emb_tensors,
                model.total_params,
                "Input vocabulary lookup embedding table mapping token IDs into model hidden space.",
            )
        )
        prev_id = "token_embd"

    for lidx in sorted_layers:
        ts = layer_buckets[lidx]
        pos = slot_pos(slot)
        slot += 1
        nid = f"blk_{lidx}"
        h = _scale_dim(sum(t.numel for t in ts), max_p, 1.8, 3.6)
        nodes.append(
            _make_node(
                nid,
                f"Block {lidx}",
                f"{len(ts)} tensors · {_primary_dtype(ts)}",
                "attention" if lidx % 2 == 0 else "backbone",
                pos,
                (1.35 if total_slots <= 18 else 1.15, h, 3.0),
                ts,
                model.total_params,
                f"Transformer decoder block {lidx} (Self-Attention + SwiGLU/MLP + Normalization).",
                subblocks=layer_subblocks(ts),
            )
        )
        if prev_id:
            edges.append({"id": f"e_{prev_id}_{nid}", "source": prev_id, "target": nid, "kind": "primary", "label": ""})
            if prev_id.startswith("blk_"):
                edges.append({"id": f"e_res_{prev_id}_{nid}", "source": prev_id, "target": nid, "kind": "residual", "label": "residual"})
        prev_id = nid

    if norm_tensors:
        pos = slot_pos(slot)
        slot += 1
        nodes.append(
            _make_node(
                "output_norm",
                "Final Norm",
                _primary_dtype(norm_tensors),
                "norm",
                pos,
                (1.0, 1.5, 2.6),
                norm_tensors,
                model.total_params,
                "Final RMSNorm / LayerNorm before projecting hidden states to vocabulary logits.",
            )
        )
        if prev_id:
            edges.append({"id": f"e_{prev_id}_norm", "source": prev_id, "target": "output_norm", "kind": "primary", "label": ""})
        prev_id = "output_norm"

    if head_tensors:
        pos = slot_pos(slot)
        slot += 1
        nodes.append(
            _make_node(
                "output_head",
                "LM Output Head",
                _summarize_shapes(head_tensors),
                "output",
                pos,
                (1.6, _scale_dim(sum(t.numel for t in head_tensors), max_p, 1.8, 3.8), 3.2),
                head_tensors,
                model.total_params,
                "Linear unembedding projection producing next-token logits over vocabulary.",
            )
        )
        if prev_id:
            edges.append({"id": f"e_{prev_id}_head", "source": prev_id, "target": "output_head", "kind": "primary", "label": "logits"})

    if other_tensors:
        nodes.append(
            _make_node(
                "other",
                "Auxiliary Tensors",
                f"{len(other_tensors)} tensors",
                "norm",
                (0.0, 4.2, -3.5),
                (2.0, 1.1, 1.6),
                other_tensors,
                model.total_params,
            )
        )

    return nodes, edges, n_layers


def _build_lora_adapter(model: ParsedModel) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """3D Low-Rank Adapter Gallery for .safetensors LoRA checkpoints."""
    layer_buckets: dict[int, list[TensorInfo]] = defaultdict(list)
    other_tensors: list[TensorInfo] = []
    ranks: set[int] = set()
    layer_re = re.compile(r"\.(?:layers|h|blocks|blk)\.(\d+)\.")

    for t in model.tensors:
        if len(t.shape) == 2:
            ranks.add(min(t.shape))
        m = layer_re.search(t.name)
        if m:
            layer_buckets[int(m.group(1))].append(t)
        else:
            other_tensors.append(t)

    rank_str = f"r={min(ranks)}" if ranks else "LoRA"
    sorted_layers = sorted(layer_buckets.keys())
    max_p = max((sum(x.numel for x in ts) for ts in layer_buckets.values()), default=1)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    cols = min(8, max(1, len(sorted_layers)))
    rows = int(math.ceil(len(sorted_layers) / cols)) if sorted_layers else 1
    x_step, z_step = 3.2, 3.6

    prev_id: str | None = None
    for idx, lidx in enumerate(sorted_layers):
        ts = layer_buckets[lidx]
        r = idx // cols
        c = idx % cols
        # Serpentine row order so flow arrows read naturally left->right then right->left
        if r % 2 == 1:
            c = (cols - 1) - c
        x = (c - (cols - 1) / 2.0) * x_step
        z = (r - (rows - 1) / 2.0) * z_step
        nid = f"lora_layer_{lidx}"

        # Sub-group by target projection (q_proj, v_proj, etc.)
        proj_groups: dict[str, list[TensorInfo]] = defaultdict(list)
        for t in ts:
            m_proj = re.search(r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|c_attn|c_proj)", t.name)
            key = m_proj.group(1) if m_proj else t.name.split(".")[-3] if len(t.name.split(".")) >= 3 else t.name
            proj_groups[key].append(t)
        subs = [
            {
                "id": f"sub_{nid}_{k}",
                "label": f"{k} (A+B)",
                "param_count": sum(x.numel for x in v),
                "byte_size": sum(x.nbytes for x in v),
                "tensor_count": len(v),
                "primary_dtype": _primary_dtype(v),
                "shape_summary": _summarize_shapes(v),
                "tensors": [x.to_dict() for x in v],
            }
            for k, v in proj_groups.items()
        ]

        nodes.append(
            _make_node(
                nid,
                f"Layer {lidx} LoRA",
                f"{rank_str} · {len(proj_groups)} targets",
                "adapter",
                (x, 0.0, z),
                (2.0, _scale_dim(sum(t.numel for t in ts), max_p, 1.4, 2.8), 2.0),
                ts,
                model.total_params,
                f"Low-rank adapter weights (A/B matrices, {rank_str}) injected into Transformer Layer {lidx}.",
                subblocks=subs,
            )
        )
        if prev_id:
            edges.append({"id": f"e_{prev_id}_{nid}", "source": prev_id, "target": nid, "kind": "residual", "label": ""})
        prev_id = nid

    if other_tensors:
        nodes.append(
            _make_node(
                "lora_other",
                "Additional Adapters",
                f"{len(other_tensors)} tensors",
                "conditioning",
                (0.0, 3.6, 0.0),
                (2.4, 1.2, 1.8),
                other_tensors,
                model.total_params,
            )
        )

    return nodes, edges, len(sorted_layers)


def _build_generic_network(model: ParsedModel) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Automatic hierarchical 3D spine for any arbitrary .pt / .safetensors / .gguf file."""
    groups: dict[str, list[TensorInfo]] = {}
    for t in model.tensors:
        parts = t.name.split(".")
        if len(parts) >= 3 and parts[1].isdigit():
            key = f"{parts[0]}.{parts[1]}"
        elif len(parts) >= 2:
            key = parts[0]
        else:
            key = t.name
        groups.setdefault(key, []).append(t)

    max_p = max((sum(x.numel for x in ts) for ts in groups.values()), default=1)
    n_groups = len(groups)
    cols = min(10, max(1, n_groups))
    rows = int(math.ceil(n_groups / cols)) if n_groups else 1

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    prev_id: str | None = None

    for idx, (gname, ts) in enumerate(groups.items()):
        r = idx // cols
        c = idx % cols
        if r % 2 == 1:
            c = (cols - 1) - c
        x = (c - (cols - 1) / 2.0) * 3.0
        z = (r - (rows - 1) / 2.0) * 3.6

        gl = gname.lower()
        if idx == 0 or "emb" in gl or "stem" in gl or "in_" in gl:
            role = "input"
        elif idx == n_groups - 1 or "head" in gl or "out" in gl or "classifier" in gl or "fc" in gl:
            role = "head"
        elif "attn" in gl or "transformer" in gl:
            role = "attention"
        elif "norm" in gl or "bn" in gl:
            role = "norm"
        else:
            role = "backbone"

        nid = f"mod_{idx}"
        nodes.append(
            _make_node(
                nid,
                gname,
                f"{len(ts)} tensors · {_primary_dtype(ts)}",
                role,
                (x, 0.0, z),
                (2.0, _scale_dim(sum(t.numel for t in ts), max_p, 1.2, 3.4), 2.0),
                ts,
                model.total_params,
            )
        )
        if prev_id:
            edges.append({"id": f"e_{prev_id}_{nid}", "source": prev_id, "target": nid, "kind": "primary", "label": ""})
        prev_id = nid

    return nodes, edges, n_groups


def build_visual_graph(model: ParsedModel) -> dict[str, Any]:
    family = _detect_family(model)

    if family == "struct_vision_graph_v2":
        nodes, edges, layer_count = _build_vision_graph_v2(model)
    elif family == "struct_graph_net_hgt":
        nodes, edges, layer_count = _build_hgt_graph_net(model)
    elif family == "lora_adapter":
        nodes, edges, layer_count = _build_lora_adapter(model)
    elif family == "transformer_llm":
        nodes, edges, layer_count = _build_transformer_llm(model)
    else:
        nodes, edges, layer_count = _build_generic_network(model)

    dtype_counter = Counter(t.quant_type or t.dtype for t in model.tensors)
    dtype_bytes: dict[str, int] = defaultdict(int)
    for t in model.tensors:
        dtype_bytes[t.quant_type or t.dtype] += t.nbytes

    # Compute scene bounding box so the 3D camera frames any model smoothly
    if nodes:
        xs = [n["position"][0] for n in nodes]
        ys = [n["position"][1] for n in nodes]
        zs = [n["position"][2] for n in nodes]
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        cz = (min(zs) + max(zs)) * 0.5
        span = max(max(xs) - min(xs) + 6.0, max(zs) - min(zs) + 6.0, 14.0)
    else:
        cx, cy, cz, span = 0.0, 0.0, 0.0, 14.0

    return {
        "summary": {
            "file_name": model.file_name,
            "file_path": model.file_path,
            "file_size": model.file_size,
            "format": model.format,
            "architecture": model.architecture,
            "architecture_family": family,
            "total_params": model.total_params,
            "total_tensor_bytes": model.total_tensor_bytes,
            "total_tensors": len(model.tensors),
            "stage_count": len(nodes),
            "layer_count": layer_count,
            "parse_time_ms": model.parse_time_ms,
            "dtypes": [
                {"dtype": dt, "tensor_count": cnt, "byte_size": dtype_bytes[dt]}
                for dt, cnt in dtype_counter.most_common()
            ],
            "metadata": model.metadata,
            "warnings": model.warnings,
        },
        "camera_hint": {
            "center": [round(cx, 2), round(cy, 2), round(cz, 2)],
            "distance": round(span * 0.95, 2),
        },
        "nodes": nodes,
        "edges": edges,
    }
