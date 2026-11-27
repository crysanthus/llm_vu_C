from __future__ import annotations

import math
from typing import Any

import numpy as np

from parsers import ParsedModel, TensorInfo, read_tensor_array


def _to_coupling_matrix(arr: np.ndarray, shape: list[int]) -> tuple[np.ndarray, str]:
    """Collapse an arbitrary weight tensor into a meaningful 2D [out_n, in_n] neuron/channel coupling matrix."""
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.float32), "empty"

    if len(shape) == 2 and arr.size == shape[0] * shape[1]:
        return arr.reshape(shape[0], shape[1]), "linear"

    if len(shape) == 4 and arr.size == math.prod(shape):
        # Conv2d: [out_ch, in_ch, kh, kw]
        out_ch, in_ch, kh, kw = shape
        t4 = arr.reshape(out_ch, in_ch, kh * kw)
        if in_ch == 1:
            # Depthwise conv: show [out_ch, kh*kw] spatial filter taps!
            return t4[:, 0, :], f"depthwise_conv_{kh}x{kw}"
        # Channel coupling: signed energy = sign(mean) * L2 norm of kernel
        k_l2 = np.linalg.norm(t4, axis=2)
        k_sign = np.where(np.mean(t4, axis=2) >= 0.0, 1.0, -1.0)
        return (k_sign * k_l2).astype(np.float32), f"conv2d_{kh}x{kw}"

    if len(shape) == 3 and arr.size == math.prod(shape):
        d0, d1, d2 = shape
        t3 = arr.reshape(d0, d1, d2)
        k_l2 = np.linalg.norm(t3, axis=2)
        k_sign = np.where(np.mean(t3, axis=2) >= 0.0, 1.0, -1.0)
        return (k_sign * k_l2).astype(np.float32), "tensor_3d"

    if len(shape) == 1:
        # 1D gain/bias vector -> diagonal pass-through neurons
        n = min(arr.size, 32)
        idx = np.linspace(0, arr.size - 1, n, dtype=np.int64)
        diag = np.diag(arr[idx])
        return diag.astype(np.float32), "vector_1d"

    # Fallback: reshape first dim vs remaining
    if len(shape) >= 2 and shape[0] > 0 and arr.size % shape[0] == 0:
        return arr.reshape(shape[0], -1), "flattened"
    side = max(1, int(math.sqrt(arr.size)))
    return arr[: side * side].reshape(side, side), "reshaped"


def extract_neuron_graph(
    model: ParsedModel,
    tensor_name: str,
    max_in: int = 20,
    max_out: int = 20,
    top_k: int = 120,
) -> dict[str, Any]:
    """Extract a 3D-ready bipartite neuron & top-K synapse graph from a physical weight tensor."""
    target: TensorInfo | None = next((t for t in model.tensors if t.name == tensor_name), None)
    if target is None:
        raise KeyError(f"Tensor '{tensor_name}' not found in {model.file_name}")

    arr = read_tensor_array(model, target)
    mat, coupling_kind = _to_coupling_matrix(arr, target.shape)
    orig_out, orig_in = mat.shape

    # Select representative top-energy neurons if layer exceeds display budget
    sampled_in = orig_in > max_in
    sampled_out = orig_out > max_out

    if sampled_out:
        row_energy = np.linalg.norm(mat, axis=1)
        out_indices = np.sort(np.argsort(row_energy)[-max_out:])
    else:
        out_indices = np.arange(orig_out, dtype=np.int64)

    if sampled_in:
        col_energy = np.linalg.norm(mat, axis=0)
        in_indices = np.sort(np.argsort(col_energy)[-max_in:])
    else:
        in_indices = np.arange(orig_in, dtype=np.int64)

    sub = mat[np.ix_(out_indices, in_indices)]
    n_out, n_in = sub.shape

    in_norms_raw = np.linalg.norm(sub, axis=0)
    out_norms_raw = np.linalg.norm(sub, axis=1)
    max_in_n = float(np.max(in_norms_raw)) if in_norms_raw.size > 0 else 1.0
    max_out_n = float(np.max(out_norms_raw)) if out_norms_raw.size > 0 else 1.0
    max_in_n = max(max_in_n, 1e-8)
    max_out_n = max(max_out_n, 1e-8)

    in_neurons = [
        {
            "idx": int(i),
            "orig_idx": int(in_indices[i]),
            "norm": round(float(in_norms_raw[i]), 5),
            "strength": round(float(in_norms_raw[i] / max_in_n), 4),
        }
        for i in range(n_in)
    ]
    out_neurons = [
        {
            "idx": int(j),
            "orig_idx": int(out_indices[j]),
            "norm": round(float(out_norms_raw[j]), 5),
            "strength": round(float(out_norms_raw[j] / max_out_n), 4),
        }
        for j in range(n_out)
    ]

    # Top-K strongest synapses by absolute weight magnitude
    flat_abs = np.abs(sub).reshape(-1)
    k = min(max(1, top_k), flat_abs.size)
    if k < flat_abs.size:
        top_flat_idx = np.argpartition(flat_abs, -k)[-k:]
        top_flat_idx = top_flat_idx[np.argsort(flat_abs[top_flat_idx])[::-1]]
    else:
        top_flat_idx = np.argsort(flat_abs)[::-1]

    max_w = float(flat_abs[top_flat_idx[0]]) if top_flat_idx.size > 0 else 1.0
    max_w = max(max_w, 1e-8)

    synapses: list[dict[str, Any]] = []
    pos_count = 0
    neg_count = 0
    for fidx in top_flat_idx:
        out_i = int(fidx // n_in)
        in_i = int(fidx % n_in)
        w = float(sub[out_i, in_i])
        if abs(w) < 1e-9:
            continue
        if w >= 0:
            pos_count += 1
        else:
            neg_count += 1
        synapses.append(
            {
                "src": in_i,
                "dst": out_i,
                "weight": round(w, 5),
                "strength": round(abs(w) / max_w, 4),
                "sign": 1 if w >= 0 else -1,
            }
        )

    return {
        "tensor": target.to_dict(),
        "coupling_kind": coupling_kind,
        "orig_in": int(orig_in),
        "orig_out": int(orig_out),
        "sampled_in": sampled_in,
        "sampled_out": sampled_out,
        "in_neurons": in_neurons,
        "out_neurons": out_neurons,
        "synapses": synapses,
        "stats": {
            "total_possible_synapses": int(orig_in * orig_out),
            "shown_synapses": len(synapses),
            "excitatory_count": pos_count,
            "inhibitory_count": neg_count,
            "max_abs_weight": round(max_w, 6),
        },
    }
