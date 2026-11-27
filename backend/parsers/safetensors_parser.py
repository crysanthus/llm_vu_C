from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Any

from .pt_parser import _bytes_to_float32_array, summarize_weight_array
from .types import ParsedModel, TensorInfo


SAFETENSORS_DTYPE_MAP: dict[str, tuple[str, int]] = {
    "F64": ("float64", 8),
    "F32": ("float32", 4),
    "F16": ("float16", 2),
    "BF16": ("bfloat16", 2),
    "I64": ("int64", 8),
    "I32": ("int32", 4),
    "I16": ("int16", 2),
    "I8": ("int8", 1),
    "U8": ("uint8", 1),
    "BOOL": ("bool", 1),
    "F8_E4M3": ("float8_e4m3", 1),
    "F8_E5M2": ("float8_e5m2", 1),
}


def parse_safetensors_file(path: str | Path) -> ParsedModel:
    t0 = time.perf_counter()
    p = Path(path)
    file_size = p.stat().st_size

    with open(p, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError("Invalid safetensors file: too short")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len > 256 * 1024 * 1024:
            raise ValueError(f"Safetensors header unexpectedly large: {header_len} bytes")
        header = json.loads(f.read(header_len).decode("utf-8"))

    data_base_offset = 8 + header_len
    raw_meta = header.pop("__metadata__", {})
    metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}

    tensors: list[TensorInfo] = []
    total_params = 0
    total_bytes = 0

    for name, info in header.items():
        if not isinstance(info, dict) or "shape" not in info:
            continue
        shape = [int(d) for d in info["shape"]]
        raw_dt = str(info.get("dtype", "F32"))
        dtype, itemsize = SAFETENSORS_DTYPE_MAP.get(raw_dt, (raw_dt.lower(), 4))
        offsets = info.get("data_offsets", [0, 0])
        start_off, end_off = int(offsets[0]), int(offsets[1])
        numel = int(math.prod(shape)) if shape else 1
        nbytes = max(end_off - start_off, numel * itemsize)
        total_params += numel
        total_bytes += nbytes
        tensors.append(
            TensorInfo(
                name=name,
                shape=shape,
                dtype=dtype,
                numel=numel,
                nbytes=nbytes,
                byte_offset=data_base_offset + start_off,
            )
        )

    is_lora = any("lora_A" in t.name or "lora_B" in t.name or "lora_a" in t.name for t in tensors)
    arch = "lora_adapter" if is_lora else str(metadata.get("architecture", "safetensors_model"))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ParsedModel(
        file_path=str(p.resolve()),
        file_name=p.name,
        file_size=file_size,
        format="safetensors",
        architecture=arch,
        metadata=metadata,
        tensors=tensors,
        total_params=total_params,
        total_tensor_bytes=total_bytes,
        parse_time_ms=round(elapsed_ms, 2),
    )


def sample_safetensors_tensor_stats(
    file_path: str | Path, tensor: TensorInfo, grid_size: int = 40
) -> dict[str, Any]:
    with open(file_path, "rb") as f:
        f.seek(tensor.byte_offset)
        raw = f.read(tensor.nbytes)
    arr = _bytes_to_float32_array(raw, tensor.dtype, tensor.numel)
    return summarize_weight_array(arr, tensor.shape, grid_size=grid_size)
