#!/usr/bin/env python3
"""Generate a spec-compliant GGUF v3 tiny Transformer fixture for testing & demoing .gguf visualization."""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_str(v)


def _kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _pack_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    flat = arr.astype(np.float32).reshape(-1)
    pad = (-flat.size) % 32
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, 32)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float16)
    qs = np.clip(np.round(blocks / scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    out = bytearray()
    for s, q in zip(scales, qs):
        out.extend(struct.pack("<e", float(s)))
        out.extend(q.tobytes())
    return bytes(out)


def build_demo_gguf(out_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_layers = 8
    d_model = 128
    d_ff = 352
    n_heads = 4
    n_kv_heads = 2
    vocab = 512
    alignment = 32

    kvs = [
        _kv_str("general.architecture", "llama"),
        _kv_str("general.name", "Demo-TinyLlama-8L-Q8"),
        _kv_u32("general.alignment", alignment),
        _kv_u32("llama.context_length", 2048),
        _kv_u32("llama.embedding_length", d_model),
        _kv_u32("llama.block_count", n_layers),
        _kv_u32("llama.feed_forward_length", d_ff),
        _kv_u32("llama.attention.head_count", n_heads),
        _kv_u32("llama.attention.head_count_kv", n_kv_heads),
        _kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        _kv_u32("llama.vocab_size", vocab),
    ]

    # Define realistic Llama tensor set: (name, row_major_shape, ggml_type)
    specs: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (vocab, d_model), GGML_TYPE_F16),
    ]
    for i in range(n_layers):
        kv_dim = d_model // (n_heads // n_kv_heads)
        specs.extend(
            [
                (f"blk.{i}.attn_norm.weight", (d_model,), GGML_TYPE_F32),
                (f"blk.{i}.attn_q.weight", (d_model, d_model), GGML_TYPE_Q8_0),
                (f"blk.{i}.attn_k.weight", (kv_dim, d_model), GGML_TYPE_Q8_0),
                (f"blk.{i}.attn_v.weight", (kv_dim, d_model), GGML_TYPE_Q8_0),
                (f"blk.{i}.attn_output.weight", (d_model, d_model), GGML_TYPE_Q8_0),
                (f"blk.{i}.ffn_norm.weight", (d_model,), GGML_TYPE_F32),
                (f"blk.{i}.ffn_gate.weight", (d_ff, d_model), GGML_TYPE_Q8_0),
                (f"blk.{i}.ffn_up.weight", (d_ff, d_model), GGML_TYPE_Q8_0),
                (f"blk.{i}.ffn_down.weight", (d_model, d_ff), GGML_TYPE_Q8_0),
            ]
        )
    specs.extend(
        [
            ("output_norm.weight", (d_model,), GGML_TYPE_F32),
            ("output.weight", (vocab, d_model), GGML_TYPE_F16),
        ]
    )

    tensor_blobs: list[bytes] = []
    tensor_infos: list[bytes] = []
    rel_offset = 0

    for name, shape, gtype in specs:
        if "norm" in name:
            arr = rng.normal(1.0, 0.08, size=shape).astype(np.float32)
        else:
            # Structured + slightly heavy-tailed weights so weight heatmaps look realistic
            arr = rng.normal(0.0, 0.06, size=shape).astype(np.float32)
            if len(shape) == 2:
                # Subtle low-rank band pattern like trained attention/FFN heads
                u = rng.normal(0.0, 0.25, size=(shape[0], 4)).astype(np.float32)
                v = rng.normal(0.0, 0.25, size=(4, shape[1])).astype(np.float32)
                arr += (u @ v) * 0.2

        if gtype == GGML_TYPE_F32:
            raw = arr.astype("<f4").tobytes()
        elif gtype == GGML_TYPE_F16:
            raw = arr.astype("<f2").tobytes()
        elif gtype == GGML_TYPE_Q8_0:
            raw = _quantize_q8_0(arr)
        else:
            raise ValueError(gtype)

        # Pad each tensor blob to 32-byte alignment
        pad = (-len(raw)) % alignment
        raw_padded = raw + b"\x00" * pad

        # GGUF dims order is reversed from row-major
        gguf_dims = list(reversed(shape)) if len(shape) > 1 else list(shape)
        info = (
            _pack_str(name)
            + struct.pack("<I", len(gguf_dims))
            + struct.pack(f"<{len(gguf_dims)}Q", *gguf_dims)
            + struct.pack("<IQ", gtype, rel_offset)
        )
        tensor_infos.append(info)
        tensor_blobs.append(raw_padded)
        rel_offset += len(raw_padded)

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(specs), len(kvs)))
    for kv in kvs:
        header.extend(kv)
    for ti in tensor_infos:
        header.extend(ti)

    header_pad = (-len(header)) % alignment
    header.extend(b"\x00" * header_pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for blob in tensor_blobs:
            f.write(blob)


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "sample_models" / "sample_1.gguf"
    build_demo_gguf(target)
    print(f"Generated {target} ({target.stat().st_size / 1024:.1f} KB)")
