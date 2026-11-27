from __future__ import annotations

import contextlib
import math
import time
import zipfile
from typing import Any

import numpy as np

from parsers import ParsedModel, TensorInfo, read_tensor_array, summarize_weight_array


@contextlib.contextmanager
def _open_model_reader(model: ParsedModel):
    if model.format == "pytorch":
        with zipfile.ZipFile(model.file_path, "r") as zf:
            yield zf, None
    else:
        with open(model.file_path, "rb") as fh:
            yield None, fh


def compute_checkpoint_diff(
    base_model: ParsedModel,
    target_model: ParsedModel,
    target_graph: dict[str, Any],
) -> dict[str, Any]:
    """Compare two physical checkpoints tensor-by-tensor and aggregate drift per 3D stage."""
    t0 = time.perf_counter()

    base_map: dict[str, TensorInfo] = {t.name: t for t in base_model.tensors}
    target_map: dict[str, TensorInfo] = {t.name: t for t in target_model.tensors}

    tensor_diffs: dict[str, dict[str, Any]] = {}
    matched_count = 0
    added_count = 0
    shape_changed_count = 0

    global_diff_sq = 0.0
    global_base_sq = 0.0
    global_dot = 0.0
    global_target_sq = 0.0

    with _open_model_reader(base_model) as (base_zf, base_fh), _open_model_reader(target_model) as (
        tgt_zf,
        tgt_fh,
    ):
        for t in target_model.tensors:
            bt = base_map.get(t.name)
            if bt is None:
                added_count += 1
                tensor_diffs[t.name] = {
                    "name": t.name,
                    "status": "added",
                    "shape": t.shape,
                    "numel": t.numel,
                    "rel_l2_diff": 1.0,
                    "cosine_sim": 0.0,
                    "mean_abs_diff": 0.0,
                    "max_abs_diff": 0.0,
                    "l2_diff": 0.0,
                    "l2_base": 0.0,
                }
                continue

            if bt.shape != t.shape:
                shape_changed_count += 1
                tensor_diffs[t.name] = {
                    "name": t.name,
                    "status": "shape_changed",
                    "shape": t.shape,
                    "base_shape": bt.shape,
                    "numel": t.numel,
                    "rel_l2_diff": 1.0,
                    "cosine_sim": 0.0,
                    "mean_abs_diff": 0.0,
                    "max_abs_diff": 0.0,
                    "l2_diff": 0.0,
                    "l2_base": 0.0,
                }
                continue

            matched_count += 1
            a = read_tensor_array(base_model, bt, zip_handle=base_zf, file_handle=base_fh)
            b = read_tensor_array(target_model, t, zip_handle=tgt_zf, file_handle=tgt_fh)
            n = min(a.size, b.size)
            if n == 0:
                tensor_diffs[t.name] = {
                    "name": t.name,
                    "status": "matched",
                    "shape": t.shape,
                    "numel": t.numel,
                    "rel_l2_diff": 0.0,
                    "cosine_sim": 1.0,
                    "mean_abs_diff": 0.0,
                    "max_abs_diff": 0.0,
                    "l2_diff": 0.0,
                    "l2_base": 0.0,
                }
                continue

            if a.size != n:
                a = a[:n]
            if b.size != n:
                b = b[:n]

            # Subsample smoothly for massive >2M-element single tensors
            if n > 2_000_000:
                step = max(1, n // 2_000_000)
                a = a[::step]
                b = b[::step]

            diff = b - a
            diff_sq = float(np.dot(diff, diff))
            base_sq = float(np.dot(a, a))
            tgt_sq = float(np.dot(b, b))
            dot_ab = float(np.dot(a, b))

            l2_diff = math.sqrt(max(diff_sq, 0.0))
            l2_base = math.sqrt(max(base_sq, 0.0))
            l2_tgt = math.sqrt(max(tgt_sq, 0.0))

            rel_l2 = l2_diff / (l2_base + 1e-8) if l2_base > 1e-12 else (0.0 if l2_diff < 1e-12 else 1.0)
            cos = (
                dot_ab / (l2_base * l2_tgt + 1e-8)
                if (l2_base > 1e-12 and l2_tgt > 1e-12)
                else (1.0 if l2_diff < 1e-12 else 0.0)
            )
            cos = max(-1.0, min(1.0, cos))
            abs_d = np.abs(diff)
            mad = float(np.mean(abs_d))
            max_ad = float(np.max(abs_d))

            global_diff_sq += diff_sq
            global_base_sq += base_sq
            global_target_sq += tgt_sq
            global_dot += dot_ab

            tensor_diffs[t.name] = {
                "name": t.name,
                "status": "matched",
                "shape": t.shape,
                "numel": t.numel,
                "rel_l2_diff": round(rel_l2, 6),
                "cosine_sim": round(cos, 6),
                "mean_abs_diff": round(mad, 6),
                "max_abs_diff": round(max_ad, 6),
                "l2_diff": round(l2_diff, 5),
                "l2_base": round(l2_base, 5),
            }

    removed_tensors = [name for name in base_map.keys() if name not in target_map]

    # Aggregate stage-level drift onto every 3D VisualNode in target_graph
    stage_diffs: dict[str, dict[str, Any]] = {}
    raw_drifts: list[float] = []

    for node in target_graph["nodes"]:
        nid = node["id"]
        tnames = [t["name"] for t in node["tensors"]]
        if not tnames:
            stage_diffs[nid] = {
                "stage_id": nid,
                "matched_count": 0,
                "added_count": 0,
                "shape_changed_count": 0,
                "rel_l2_diff": 0.0,
                "cosine_sim": 1.0,
                "mean_abs_diff": 0.0,
                "max_abs_diff": 0.0,
                "drift_score": 0.0,
                "top_tensors": [],
            }
            continue

        s_diff_sq = 0.0
        s_base_sq = 0.0
        s_cos_num = 0.0
        s_cos_den = 0.0
        s_mad_num = 0.0
        s_mad_den = 0
        s_max_ad = 0.0
        s_matched = 0
        s_added = 0
        s_changed = 0
        per_t: list[dict[str, Any]] = []

        for tn in tnames:
            td = tensor_diffs.get(tn)
            if not td:
                continue
            per_t.append(td)
            if td["status"] == "added":
                s_added += 1
            elif td["status"] == "shape_changed":
                s_changed += 1
            else:
                s_matched += 1
                s_diff_sq += td["l2_diff"] ** 2
                s_base_sq += td["l2_base"] ** 2
                w = max(td["numel"], 1)
                s_cos_num += td["cosine_sim"] * w
                s_cos_den += w
                s_mad_num += td["mean_abs_diff"] * w
                s_mad_den += w
                if td["max_abs_diff"] > s_max_ad:
                    s_max_ad = td["max_abs_diff"]

        if s_matched > 0:
            s_rel = math.sqrt(s_diff_sq) / (math.sqrt(s_base_sq) + 1e-8) if s_base_sq > 1e-12 else 0.0
            s_cos = s_cos_num / max(s_cos_den, 1)
            s_mad = s_mad_num / max(s_mad_den, 1)
        elif s_added > 0 or s_changed > 0:
            s_rel = 1.0
            s_cos = 0.0
            s_mad = 0.0
        else:
            s_rel = 0.0
            s_cos = 1.0
            s_mad = 0.0

        raw_drifts.append(s_rel)
        per_t.sort(key=lambda x: x["rel_l2_diff"], reverse=True)
        stage_diffs[nid] = {
            "stage_id": nid,
            "matched_count": s_matched,
            "added_count": s_added,
            "shape_changed_count": s_changed,
            "rel_l2_diff": round(s_rel, 6),
            "cosine_sim": round(s_cos, 6),
            "mean_abs_diff": round(s_mad, 6),
            "max_abs_diff": round(s_max_ad, 6),
            "drift_score": 0.0,
            "top_tensors": per_t[:12],
        }

    # Normalize drift_score in [0, 1] using max stage drift (with soft cap so tiny diffs don't scream red)
    max_stage_drift = max(raw_drifts, default=0.0)
    norm_denom = max(max_stage_drift, 0.05)
    most_shifted_id = ""
    best_drift = -1.0
    for nid, sd in stage_diffs.items():
        score = min(1.0, sd["rel_l2_diff"] / norm_denom) if max_stage_drift > 1e-9 else 0.0
        # Gentle power curve so intermediate shifts remain clearly distinguishable
        sd["drift_score"] = round(math.pow(max(0.0, score), 0.72), 4)
        if sd["rel_l2_diff"] > best_drift and (sd["matched_count"] + sd["added_count"] + sd["shape_changed_count"]) > 0:
            best_drift = sd["rel_l2_diff"]
            most_shifted_id = nid

    global_rel_l2 = (
        math.sqrt(global_diff_sq) / (math.sqrt(global_base_sq) + 1e-8)
        if global_base_sq > 1e-12
        else 0.0
    )
    global_cos = (
        global_dot / (math.sqrt(global_base_sq) * math.sqrt(global_target_sq) + 1e-8)
        if (global_base_sq > 1e-12 and global_target_sq > 1e-12)
        else 1.0
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "summary": {
            "base_file": base_model.file_name,
            "base_path": base_model.file_path,
            "target_file": target_model.file_name,
            "target_path": target_model.file_path,
            "matched_tensors": matched_count,
            "added_tensors": added_count,
            "removed_tensors": len(removed_tensors),
            "shape_changed_tensors": shape_changed_count,
            "global_rel_l2_diff": round(global_rel_l2, 6),
            "global_cosine_sim": round(max(-1.0, min(1.0, global_cos)), 6),
            "max_stage_drift": round(max_stage_drift, 6),
            "most_shifted_stage": most_shifted_id,
            "compute_time_ms": round(elapsed_ms, 2),
        },
        "stage_diffs": stage_diffs,
        "tensor_diffs": tensor_diffs,
        "removed_tensor_names": removed_tensors[:60],
    }


def sample_tensor_diff_stats(
    base_model: ParsedModel,
    target_model: ParsedModel,
    tensor_name: str,
    grid_size: int = 36,
) -> dict[str, Any]:
    """Compute live ΔW = W_target - W_base 2D heatmap, histogram, and drift metrics for one tensor."""
    bt = next((t for t in base_model.tensors if t.name == tensor_name), None)
    tt = next((t for t in target_model.tensors if t.name == tensor_name), None)
    if tt is None:
        raise KeyError(f"Tensor '{tensor_name}' not found in target checkpoint")
    if bt is None:
        raise ValueError(f"Tensor '{tensor_name}' is newly added (not in base checkpoint)")
    if bt.shape != tt.shape:
        raise ValueError(f"Tensor shape changed from {bt.shape} to {tt.shape}")

    a = read_tensor_array(base_model, bt)
    b = read_tensor_array(target_model, tt)
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    delta = b - a

    l2_a = float(np.linalg.norm(a))
    l2_b = float(np.linalg.norm(b))
    l2_d = float(np.linalg.norm(delta))
    rel_l2 = l2_d / (l2_a + 1e-8) if l2_a > 1e-12 else 0.0
    cos = float(np.dot(a, b) / (l2_a * l2_b + 1e-8)) if (l2_a > 1e-12 and l2_b > 1e-12) else 1.0

    eff_shape = tt.shape if delta.size == tt.numel else [delta.size]
    stats = summarize_weight_array(delta, eff_shape, grid_size=grid_size)
    stats["note"] = f"Showing ΔW = {target_model.file_name} − {base_model.file_name}"

    return {
        "tensor": tt.to_dict(),
        "diff_metrics": {
            "rel_l2_diff": round(rel_l2, 6),
            "cosine_sim": round(max(-1.0, min(1.0, cos)), 6),
            "base_std": round(float(np.std(a)), 6),
            "target_std": round(float(np.std(b)), 6),
            "l2_diff": round(l2_d, 5),
        },
        "stats": stats,
    }
