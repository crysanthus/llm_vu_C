from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .gguf_parser import (
    _dequantize_q4_0,
    _dequantize_q8_0,
    parse_gguf_file,
    sample_gguf_tensor_stats,
)
from .pt_parser import (
    _bytes_to_float32_array,
    parse_pt_file,
    sample_pt_tensor_stats,
    summarize_weight_array,
)
from .safetensors_parser import parse_safetensors_file, sample_safetensors_tensor_stats
from .types import ParsedModel, TensorInfo

SUPPORTED_EXTENSIONS = {".pt", ".pth", ".gguf", ".safetensors"}


def parse_model_file(path: str | Path) -> ParsedModel:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")

    ext = p.suffix.lower()
    if ext in (".pt", ".pth"):
        return parse_pt_file(p)
    if ext == ".gguf":
        return parse_gguf_file(p)
    if ext == ".safetensors":
        return parse_safetensors_file(p)

    # Magic-byte sniffing fallback
    with open(p, "rb") as f:
        head = f.read(4)
    if head == b"GGUF":
        return parse_gguf_file(p)
    if head[:2] == b"PK":
        return parse_pt_file(p)

    raise ValueError(
        f"Unsupported model file extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def read_tensor_array(
    model: ParsedModel,
    tensor: TensorInfo,
    zip_handle: Optional[zipfile.ZipFile] = None,
    file_handle: Optional[Any] = None,
    max_bytes: int = 32 * 1024 * 1024,
) -> np.ndarray:
    """Fast unified float32 tensor reader across .pt, .safetensors, and .gguf."""
    if model.format == "pytorch":
        if not tensor.storage_key:
            return np.zeros(0, dtype=np.float32)
        itemsize = max(tensor.nbytes // max(tensor.numel, 1), 1)
        read_len = min(tensor.nbytes, max_bytes)
        elem_count = min(tensor.numel, read_len // itemsize)
        byte_start = tensor.storage_offset * itemsize
        if zip_handle is not None:
            with zip_handle.open(tensor.storage_key, "r") as member:
                if byte_start > 0:
                    member.read(byte_start)
                raw = member.read(read_len)
        else:
            with zipfile.ZipFile(model.file_path, "r") as zf:
                with zf.open(tensor.storage_key, "r") as member:
                    if byte_start > 0:
                        member.read(byte_start)
                    raw = member.read(read_len)
        return _bytes_to_float32_array(raw, tensor.dtype, elem_count)

    if model.format == "safetensors":
        read_len = min(tensor.nbytes, max_bytes)
        itemsize = max(tensor.nbytes // max(tensor.numel, 1), 1)
        elem_count = min(tensor.numel, read_len // itemsize)
        if file_handle is not None:
            file_handle.seek(tensor.byte_offset)
            raw = file_handle.read(read_len)
        else:
            with open(model.file_path, "rb") as f:
                f.seek(tensor.byte_offset)
                raw = f.read(read_len)
        return _bytes_to_float32_array(raw, tensor.dtype, elem_count)

    if model.format == "gguf":
        q = (tensor.quant_type or tensor.dtype).upper()
        read_len = min(tensor.nbytes, max_bytes)
        if file_handle is not None:
            file_handle.seek(tensor.byte_offset)
            raw = file_handle.read(read_len)
        else:
            with open(model.file_path, "rb") as f:
                f.seek(tensor.byte_offset)
                raw = f.read(read_len)
        if q in ("F32", "FLOAT32"):
            return _bytes_to_float32_array(raw, "float32", min(tensor.numel, len(raw) // 4))
        if q in ("F16", "FLOAT16"):
            return _bytes_to_float32_array(raw, "float16", min(tensor.numel, len(raw) // 2))
        if q in ("BF16", "BFLOAT16"):
            return _bytes_to_float32_array(raw, "bfloat16", min(tensor.numel, len(raw) // 2))
        if q == "Q8_0":
            return _dequantize_q8_0(raw, tensor.numel)
        if q == "Q4_0":
            return _dequantize_q4_0(raw, tensor.numel)
        return (np.frombuffer(raw[: min(len(raw), 262144)], dtype="u1").astype(np.float32) - 128.0) / 128.0

    raise ValueError(f"Unsupported format: {model.format}")


def sample_tensor_stats(model: ParsedModel, tensor_name: str, grid_size: int = 40) -> dict[str, Any]:
    target: TensorInfo | None = None
    for t in model.tensors:
        if t.name == tensor_name:
            target = t
            break
    if target is None:
        raise KeyError(f"Tensor '{tensor_name}' not found in {model.file_name}")

    if model.format == "pytorch":
        stats = sample_pt_tensor_stats(model.file_path, target, grid_size=grid_size)
    elif model.format == "safetensors":
        stats = sample_safetensors_tensor_stats(model.file_path, target, grid_size=grid_size)
    elif model.format == "gguf":
        stats = sample_gguf_tensor_stats(model.file_path, target, grid_size=grid_size)
    else:
        raise ValueError(f"Unsupported format for tensor sampling: {model.format}")

    return {
        "tensor": target.to_dict(),
        "stats": stats,
    }


__all__ = [
    "ParsedModel",
    "TensorInfo",
    "SUPPORTED_EXTENSIONS",
    "parse_model_file",
    "read_tensor_array",
    "sample_tensor_stats",
    "summarize_weight_array",
]
