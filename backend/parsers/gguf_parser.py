from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .pt_parser import _bytes_to_float32_array, summarize_weight_array
from .types import ParsedModel, TensorInfo


# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FMT: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML tensor type id -> (name, block_elements, bytes_per_block)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) < n:
        raise ValueError(f"Unexpected EOF while reading GGUF ({len(data)}/{n} bytes)")
    return data


def _read_string(f: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(f, 8))[0]
    raw = _read_exact(f, length)
    return raw.decode("utf-8", errors="replace")


def _skip_or_read_value(f: BinaryIO, vtype: int, keep_large_array: bool = False) -> Any:
    if vtype in SCALAR_FMT:
        fmt, size = SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, size))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in SCALAR_FMT and not keep_large_array and count > 32:
            _, size = SCALAR_FMT[elem_type]
            f.seek(count * size, 1)
            return f"<array[{count}]>"
        if elem_type == GGUF_TYPE_STRING and not keep_large_array and count > 32:
            for _ in range(count):
                slen = struct.unpack("<Q", _read_exact(f, 8))[0]
                f.seek(slen, 1)
            return f"<string_array[{count}]>"
        return [_skip_or_read_value(f, elem_type, keep_large_array=False) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type id: {vtype}")


def parse_gguf_file(path: str | Path) -> ParsedModel:
    t0 = time.perf_counter()
    p = Path(path)
    file_size = p.stat().st_size

    with open(p, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))

        metadata: dict[str, Any] = {"gguf_version": version, "declared_tensor_count": tensor_count}
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            val = _skip_or_read_value(f, vtype, keep_large_array=False)
            # Keep non-tokenizer metadata & summarize huge tokenizer arrays
            if not key.startswith("tokenizer.ggml.tokens") and not key.startswith("tokenizer.ggml.merges") and not key.startswith("tokenizer.ggml.scores"):
                metadata[key] = val
            else:
                metadata[key] = val if isinstance(val, str) else f"<{len(val)} items>"

        raw_tensors: list[tuple[str, list[int], int, int]] = []
        for _ in range(tensor_count):
            tname = _read_string(f)
            n_dims = struct.unpack("<I", _read_exact(f, 4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            ggml_type, rel_offset = struct.unpack("<IQ", _read_exact(f, 12))
            raw_tensors.append((tname, dims, ggml_type, rel_offset))

        alignment = int(metadata.get("general.alignment", 32))
        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment

    tensors: list[TensorInfo] = []
    total_params = 0
    total_bytes = 0

    for tname, dims, ggml_type, rel_offset in raw_tensors:
        qname, blk_elems, blk_bytes = GGML_TYPES.get(ggml_type, (f"TYPE_{ggml_type}", 1, 2))
        # GGUF stores innermost dim first; reverse to conventional row-major [out, in]
        shape = list(reversed([int(d) for d in dims])) if len(dims) > 1 else [int(d) for d in dims]
        numel = int(math.prod(shape)) if shape else 1
        n_blocks = (numel + blk_elems - 1) // blk_elems
        nbytes = n_blocks * blk_bytes
        total_params += numel
        total_bytes += nbytes
        tensors.append(
            TensorInfo(
                name=tname,
                shape=shape,
                dtype=qname.lower(),
                numel=numel,
                nbytes=nbytes,
                byte_offset=data_offset + rel_offset,
                quant_type=qname,
            )
        )

    arch = str(metadata.get("general.architecture", "gguf_transformer"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ParsedModel(
        file_path=str(p.resolve()),
        file_name=p.name,
        file_size=file_size,
        format="gguf",
        architecture=arch,
        metadata=metadata,
        tensors=tensors,
        total_params=total_params,
        total_tensor_bytes=total_bytes,
        parse_time_ms=round(elapsed_ms, 2),
    )


def _dequantize_q8_0(raw: bytes, numel: int) -> np.ndarray:
    n_blocks = min(len(raw) // 34, (numel + 31) // 32)
    if n_blocks == 0:
        return np.zeros(0, dtype=np.float32)
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    blocks = np.frombuffer(raw[: n_blocks * 34], dtype=dt)
    out = blocks["d"].astype(np.float32)[:, None] * blocks["qs"].astype(np.float32)
    return out.reshape(-1)[:numel]


def _dequantize_q4_0(raw: bytes, numel: int) -> np.ndarray:
    n_blocks = min(len(raw) // 18, (numel + 31) // 32)
    if n_blocks == 0:
        return np.zeros(0, dtype=np.float32)
    dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
    blocks = np.frombuffer(raw[: n_blocks * 18], dtype=dt)
    qs = blocks["qs"]
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
    out = blocks["d"].astype(np.float32)[:, None] * vals
    return out.reshape(-1)[:numel]


def sample_gguf_tensor_stats(
    file_path: str | Path, tensor: TensorInfo, grid_size: int = 40
) -> dict[str, Any]:
    q = (tensor.quant_type or tensor.dtype).upper()
    with open(file_path, "rb") as f:
        f.seek(tensor.byte_offset)
        # Cap direct read at 32 MB for huge embedding tables
        read_bytes = min(tensor.nbytes, 32 * 1024 * 1024)
        raw = f.read(read_bytes)

    if q in ("F32", "FLOAT32"):
        arr = _bytes_to_float32_array(raw, "float32", min(tensor.numel, len(raw) // 4))
    elif q in ("F16", "FLOAT16"):
        arr = _bytes_to_float32_array(raw, "float16", min(tensor.numel, len(raw) // 2))
    elif q in ("BF16", "BFLOAT16"):
        arr = _bytes_to_float32_array(raw, "bfloat16", min(tensor.numel, len(raw) // 2))
    elif q == "Q8_0":
        arr = _dequantize_q8_0(raw, tensor.numel)
    elif q == "Q4_0":
        arr = _dequantize_q4_0(raw, tensor.numel)
    else:
        # For K-quants, show normalized raw byte entropy/pattern preview safely
        arr = (np.frombuffer(raw[: min(len(raw), 262144)], dtype="u1").astype(np.float32) - 128.0) / 128.0
        res = summarize_weight_array(arr, [arr.size], grid_size=grid_size)
        res["note"] = f"Showing packed {q} block-byte proxy preview (exact dequantization supported for F32/F16/BF16/Q8_0/Q4_0)."
        return res

    eff_shape = tensor.shape if arr.size == tensor.numel else [arr.size]
    return summarize_weight_array(arr, eff_shape, grid_size=grid_size)
