from __future__ import annotations

import codecs
import collections
import io
import math
import pickle
import struct
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .types import ParsedModel, TensorInfo


STORAGE_DTYPE_MAP: dict[str, tuple[str, int]] = {
    "FloatStorage": ("float32", 4),
    "DoubleStorage": ("float64", 8),
    "HalfStorage": ("float16", 2),
    "BFloat16Storage": ("bfloat16", 2),
    "IntStorage": ("int32", 4),
    "LongStorage": ("int64", 8),
    "ShortStorage": ("int16", 2),
    "CharStorage": ("int8", 1),
    "ByteStorage": ("uint8", 1),
    "BoolStorage": ("bool", 1),
    "ComplexFloatStorage": ("complex64", 8),
    "ComplexDoubleStorage": ("complex128", 16),
    "QUInt8Storage": ("quint8", 1),
    "QInt8Storage": ("qint8", 1),
    "QInt32Storage": ("qint32", 4),
    "UntypedStorage": ("uint8", 1),
}

TORCH_DTYPE_NAME_MAP: dict[str, tuple[str, int]] = {
    "float32": ("float32", 4),
    "float": ("float32", 4),
    "float64": ("float64", 8),
    "double": ("float64", 8),
    "float16": ("float16", 2),
    "half": ("float16", 2),
    "bfloat16": ("bfloat16", 2),
    "int64": ("int64", 8),
    "long": ("int64", 8),
    "int32": ("int32", 4),
    "int": ("int32", 4),
    "int16": ("int16", 2),
    "short": ("int16", 2),
    "int8": ("int8", 1),
    "uint8": ("uint8", 1),
    "bool": ("bool", 1),
}


@dataclass
class _StorageTypeStub:
    name: str
    dtype: str
    itemsize: int


@dataclass
class _StorageRef:
    dtype: str
    itemsize: int
    key: str
    location: str
    numel: int


@dataclass
class _TensorRef:
    storage: _StorageRef
    storage_offset: int
    shape: list[int]
    stride: list[int]
    dtype: str
    itemsize: int


class _OpaqueObject:
    def __init__(self, qualname: str, args: tuple[Any, ...] = ()) -> None:
        self.qualname = qualname
        self.args = args

    def __setstate__(self, state: Any) -> None:
        self.state = state

    def __repr__(self) -> str:
        return f"<{self.qualname}>"


def _rebuild_tensor_v2(
    storage: Any,
    storage_offset: int,
    size: Any,
    stride: Any,
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
) -> _TensorRef:
    shape = [int(d) for d in size]
    strides = [int(s) for s in stride]
    if isinstance(storage, _StorageRef):
        return _TensorRef(
            storage=storage,
            storage_offset=int(storage_offset),
            shape=shape,
            stride=strides,
            dtype=storage.dtype,
            itemsize=storage.itemsize,
        )
    return _TensorRef(
        storage=_StorageRef("float32", 4, "", "cpu", int(math.prod(shape) if shape else 1)),
        storage_offset=int(storage_offset),
        shape=shape,
        stride=strides,
        dtype="float32",
        itemsize=4,
    )


def _rebuild_tensor(storage: Any, storage_offset: int, size: Any, stride: Any) -> _TensorRef:
    return _rebuild_tensor_v2(storage, storage_offset, size, stride)


def _rebuild_parameter(data: Any, requires_grad: bool = False, backward_hooks: Any = None) -> Any:
    return data


def _rebuild_parameter_with_state(
    data: Any, requires_grad: bool = False, backward_hooks: Any = None, state: Any = None
) -> Any:
    return data


def _rebuild_typed_storage(storage: Any, dtype: Any) -> _StorageRef:
    dname = getattr(dtype, "dtype", str(dtype))
    norm_dtype, itemsize = TORCH_DTYPE_NAME_MAP.get(dname, ("float32", 4))
    if isinstance(storage, _StorageRef):
        return _StorageRef(
            dtype=norm_dtype,
            itemsize=itemsize,
            key=storage.key,
            location=storage.location,
            numel=storage.numel // max(itemsize, 1) if storage.dtype == "uint8" else storage.numel,
        )
    return _StorageRef(norm_dtype, itemsize, "", "cpu", 0)


def _numpy_dtype_stub(dtype_str: str, align: bool = False, copy: bool = False) -> np.dtype:
    try:
        return np.dtype(dtype_str)
    except Exception:
        return np.dtype("float32")


def _numpy_scalar_stub(dtype: Any, raw_bytes: bytes) -> Any:
    try:
        dt = dtype if isinstance(dtype, np.dtype) else np.dtype("float64")
        val = np.frombuffer(raw_bytes, dtype=dt, count=1)[0].item()
        return val
    except Exception:
        return None


def _numpy_reconstruct(subtype: Any, shape: Any, dtype: Any) -> _OpaqueObject:
    return _OpaqueObject("numpy.ndarray", (shape, dtype))


class _SafeTorchUnpickler(pickle.Unpickler):
    """Restricted unpickler that reads PyTorch checkpoint metadata & tensor descriptors
    without importing PyTorch or executing arbitrary code.
    """

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "builtins":
            if name in ("dict", "list", "tuple", "set", "frozenset", "slice", "complex", "bytearray", "bytes", "int", "float", "str", "bool"):
                return getattr(__builtins__ if isinstance(__builtins__, dict) else __builtins__, name, None) or __builtins__[name]  # type: ignore[index]
        if module == "codecs" and name == "encode":
            return codecs.encode
        if module == "torch._utils":
            if name in ("_rebuild_tensor_v2", "_rebuild_tensor_v3"):
                return _rebuild_tensor_v2
            if name == "_rebuild_tensor":
                return _rebuild_tensor
            if name == "_rebuild_parameter":
                return _rebuild_parameter
            if name == "_rebuild_parameter_with_state":
                return _rebuild_parameter_with_state
            if name == "_rebuild_qtensor":
                return lambda storage, storage_offset, size, stride, *rest: _rebuild_tensor_v2(
                    storage, storage_offset, size, stride
                )
        if module in ("torch.storage", "torch"):
            if name == "_load_from_bytes":
                return lambda b: _OpaqueObject("torch.storage._load_from_bytes")
            if name in STORAGE_DTYPE_MAP:
                dtype, itemsize = STORAGE_DTYPE_MAP[name]
                return _StorageTypeStub(name, dtype, itemsize)
            if name == "TypedStorage":
                return _rebuild_typed_storage
            if name == "Size":
                return tuple
            if name in TORCH_DTYPE_NAME_MAP:
                dtype, itemsize = TORCH_DTYPE_NAME_MAP[name]
                return _StorageTypeStub(name, dtype, itemsize)
        if module in ("numpy", "numpy.core.multiarray", "numpy._core.multiarray"):
            if name == "scalar":
                return _numpy_scalar_stub
            if name == "_reconstruct":
                return _numpy_reconstruct
            if name == "dtype":
                return _numpy_dtype_stub
        if module == "pathlib" and name in ("PosixPath", "WindowsPath", "Path"):
            return lambda *parts: "/".join(str(p) for p in parts)

        # Safe fallback: never execute unknown classes
        return lambda *args, **kwargs: _OpaqueObject(f"{module}.{name}", args)

    def persistent_load(self, pid: Any) -> Any:
        # Standard PyTorch persistent_id: ('storage', StorageType, key, location, size)
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            storage_type, key, location, numel = pid[1], str(pid[2]), str(pid[3]), int(pid[4])
            if isinstance(storage_type, _StorageTypeStub):
                dtype, itemsize = storage_type.dtype, storage_type.itemsize
            else:
                dtype, itemsize = ("float32", 4)
            return _StorageRef(
                dtype=dtype,
                itemsize=itemsize,
                key=key,
                location=location,
                numel=numel,
            )
        return _OpaqueObject("persistent_id", (pid,))


def _sanitize_meta(obj: Any, depth: int = 0) -> Any:
    if depth > 4:
        return str(obj)[:120]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        return obj
    if isinstance(obj, (_TensorRef, _StorageRef)):
        return f"<Tensor {getattr(obj, 'shape', '')} {getattr(obj, 'dtype', '')}>"
    if isinstance(obj, _OpaqueObject):
        return repr(obj)
    if isinstance(obj, (list, tuple)):
        if len(obj) > 32:
            return [_sanitize_meta(x, depth + 1) for x in obj[:16]] + [f"... ({len(obj)} items)"]
        return [_sanitize_meta(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        # Skip huge tensor dicts inside metadata
        if len(obj) > 64 and any(isinstance(v, _TensorRef) for v in list(obj.values())[:5]):
            return f"<state_dict: {len(obj)} entries>"
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(obj.items()):
            if idx >= 48:
                out["..."] = f"{len(obj) - 48} more keys"
                break
            if isinstance(v, _TensorRef):
                continue
            out[str(k)] = _sanitize_meta(v, depth + 1)
        return out
    return str(obj)[:160]


def _extract_state_dict(root: Any) -> tuple[dict[str, _TensorRef], str, dict[str, Any]]:
    """Locate the primary tensor dictionary and clean checkpoint metadata."""
    metadata: dict[str, Any] = {}
    if isinstance(root, dict):
        # Check if root itself is directly a state_dict
        direct_tensors = {k: v for k, v in root.items() if isinstance(v, _TensorRef)}
        preferred_keys = [
            "model_state_dict",
            "state_dict",
            "model",
            "net",
            "network",
            "weights",
            "backbone_state_dict",
            "encoder_state_dict",
        ]
        chosen_key = ""
        chosen_sd: dict[str, _TensorRef] = {}
        for cand in preferred_keys:
            val = root.get(cand)
            if isinstance(val, dict):
                tdict = {str(k): v for k, v in val.items() if isinstance(v, _TensorRef)}
                if len(tdict) > len(chosen_sd):
                    chosen_sd = tdict
                    chosen_key = cand

        if not chosen_sd and direct_tensors:
            chosen_sd = {str(k): v for k, v in direct_tensors.items()}
            chosen_key = "<root>"

        if not chosen_sd:
            # Recursive search for largest dict of TensorRefs
            best_key = ""
            best_dict: dict[str, _TensorRef] = {}
            for k, v in root.items():
                if isinstance(v, dict):
                    tdict = {str(tk): tv for tk, tv in v.items() if isinstance(tv, _TensorRef)}
                    if len(tdict) > len(best_dict):
                        best_dict = tdict
                        best_key = str(k)
            chosen_sd = best_dict
            chosen_key = best_key

        for k, v in root.items():
            if str(k) == chosen_key:
                continue
            if isinstance(v, dict) and any(isinstance(x, _TensorRef) for x in list(v.values())[:3]):
                metadata[f"{k}_tensor_count"] = sum(1 for x in v.values() if isinstance(x, _TensorRef))
                continue
            if isinstance(v, _TensorRef):
                continue
            metadata[str(k)] = _sanitize_meta(v)

        return chosen_sd, chosen_key, metadata

    return {}, "", {}


def _find_zip_data_pkl(zf: zipfile.ZipFile) -> tuple[str, str]:
    """Return (pkl_member_name, archive_prefix)."""
    names = zf.namelist()
    for n in names:
        if n.endswith("/data.pkl") or n == "data.pkl":
            prefix = n[: -len("data.pkl")]
            return n, prefix
    for n in names:
        if n.endswith(".pkl"):
            prefix = n.rsplit("/", 1)[0] + "/" if "/" in n else ""
            return n, prefix
    raise ValueError("No data.pkl found inside PyTorch ZIP archive")


def parse_pt_file(path: str | Path) -> ParsedModel:
    t0 = time.perf_counter()
    p = Path(path)
    file_size = p.stat().st_size
    warnings: list[str] = []

    if not zipfile.is_zipfile(p):
        raise ValueError(
            f"{p.name} is not a modern ZIP-based PyTorch checkpoint (legacy tar/raw pickle formats are not yet supported)."
        )

    with zipfile.ZipFile(p, "r") as zf:
        pkl_member, prefix = _find_zip_data_pkl(zf)
        pkl_bytes = zf.read(pkl_member)

    unpickler = _SafeTorchUnpickler(io.BytesIO(pkl_bytes))
    root = unpickler.load()
    sd, state_dict_key, metadata = _extract_state_dict(root)

    if not sd:
        warnings.append("No tensor state_dict found in checkpoint (file may be cached input data or optimizer state).")

    tensors: list[TensorInfo] = []
    total_params = 0
    total_bytes = 0

    for name, tref in sd.items():
        numel = int(math.prod(tref.shape)) if tref.shape else 1
        nbytes = numel * tref.itemsize
        total_params += numel
        total_bytes += nbytes
        tensors.append(
            TensorInfo(
                name=name,
                shape=tref.shape,
                dtype=tref.dtype,
                numel=numel,
                nbytes=nbytes,
                storage_key=f"{prefix}data/{tref.storage.key}" if tref.storage.key else None,
                storage_offset=tref.storage_offset,
            )
        )

    arch = str(metadata.get("model_arch") or "")
    if not arch:
        mc = metadata.get("model_config")
        if isinstance(mc, dict) and mc.get("model_arch"):
            arch = str(mc["model_arch"])
        elif any(t.name.startswith("convs.0.") for t in tensors) and any(
            t.name.startswith("proj_dict.") for t in tensors
        ):
            arch = "struct_graph_net_hgt"
        else:
            arch = "pytorch_checkpoint"

    if state_dict_key:
        metadata["state_dict_key"] = state_dict_key

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ParsedModel(
        file_path=str(p.resolve()),
        file_name=p.name,
        file_size=file_size,
        format="pytorch",
        architecture=arch,
        metadata=metadata,
        tensors=tensors,
        total_params=total_params,
        total_tensor_bytes=total_bytes,
        parse_time_ms=round(elapsed_ms, 2),
        warnings=warnings,
    )


def _bytes_to_float32_array(raw: bytes, dtype: str, count: int) -> np.ndarray:
    if dtype == "float32":
        return np.frombuffer(raw, dtype="<f4", count=count).astype(np.float32)
    if dtype == "float16":
        return np.frombuffer(raw, dtype="<f2", count=count).astype(np.float32)
    if dtype == "float64":
        return np.frombuffer(raw, dtype="<f8", count=count).astype(np.float32)
    if dtype == "bfloat16":
        u16 = np.frombuffer(raw, dtype="<u2", count=count)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    if dtype == "int64":
        return np.frombuffer(raw, dtype="<i8", count=count).astype(np.float32)
    if dtype == "int32":
        return np.frombuffer(raw, dtype="<i4", count=count).astype(np.float32)
    if dtype == "int16":
        return np.frombuffer(raw, dtype="<i2", count=count).astype(np.float32)
    if dtype == "int8":
        return np.frombuffer(raw, dtype="i1", count=count).astype(np.float32)
    if dtype == "uint8":
        return np.frombuffer(raw, dtype="u1", count=count).astype(np.float32)
    if dtype == "bool":
        return np.frombuffer(raw, dtype="?", count=count).astype(np.float32)
    return np.frombuffer(raw, dtype="<f4", count=min(count, len(raw) // 4)).astype(np.float32)


def sample_pt_tensor_stats(
    file_path: str | Path, tensor: TensorInfo, grid_size: int = 40
) -> dict[str, Any]:
    """Read ONLY the single tensor's storage blob from the ZIP archive and return stats + 2D preview."""
    if not tensor.storage_key:
        raise ValueError("Tensor has no storage key")

    itemsize = max(tensor.nbytes // max(tensor.numel, 1), 1)
    with zipfile.ZipFile(file_path, "r") as zf:
        with zf.open(tensor.storage_key, "r") as member:
            byte_start = tensor.storage_offset * itemsize
            if byte_start > 0:
                member.read(byte_start)
            raw = member.read(tensor.nbytes)

    arr = _bytes_to_float32_array(raw, tensor.dtype, tensor.numel)
    return summarize_weight_array(arr, tensor.shape, grid_size=grid_size)


def summarize_weight_array(arr: np.ndarray, shape: list[int], grid_size: int = 40) -> dict[str, Any]:
    """Compute weight statistics, histogram, and a downsampled 2D grid for visualization."""
    if arr.size == 0:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "l2_norm": 0.0,
            "abs_mean": 0.0,
            "sparsity_1e3": 0.0,
            "histogram": {"bins": [], "counts": []},
            "heatmap": {"rows": 0, "cols": 0, "values": []},
        }

    # Subsample cleanly if massive (> 2M values) so stats remain sub-20ms
    if arr.size > 2_000_000:
        step = max(1, arr.size // 2_000_000)
        stats_arr = arr[::step]
    else:
        stats_arr = arr

    finite = stats_arr[np.isfinite(stats_arr)]
    if finite.size == 0:
        finite = np.zeros(1, dtype=np.float32)

    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    mean = float(np.mean(finite))
    std = float(np.std(finite))
    abs_mean = float(np.mean(np.abs(finite)))
    l2 = float(np.linalg.norm(finite))
    sparsity = float(np.mean(np.abs(finite) < 1e-3))

    # Histogram (28 bins clipped to 1st..99th percentile so outliers don't squash distribution)
    p1, p99 = float(np.percentile(finite, 1)), float(np.percentile(finite, 99))
    if abs(p99 - p1) < 1e-9:
        p1, p99 = vmin - 0.5, vmax + 0.5
    counts, edges = np.histogram(finite, bins=28, range=(p1, p99))

    # Build a clean 2D matrix view of the tensor
    if len(shape) == 0 or arr.size == 1:
        mat = arr.reshape(1, 1)
    elif len(shape) == 1:
        n = shape[0]
        side = max(1, int(math.ceil(math.sqrt(n))))
        pad = side * side - n
        padded = np.pad(arr, (0, pad), mode="constant", constant_values=0.0) if pad > 0 else arr
        mat = padded.reshape(side, side)
    elif len(shape) == 2:
        mat = arr.reshape(shape[0], shape[1])
    else:
        # Flatten leading vs trailing dimensions (e.g., Conv2d [out, in, kh, kw] -> [out, in*kh*kw])
        mat = arr.reshape(shape[0], -1)

    rows, cols = mat.shape
    r_idx = np.linspace(0, rows - 1, min(rows, grid_size), dtype=np.int64)
    c_idx = np.linspace(0, cols - 1, min(cols, grid_size), dtype=np.int64)
    sampled = mat[np.ix_(r_idx, c_idx)]

    # Normalize sampled values to [-1, 1] using symmetric robust scale (98th percentile of |x|)
    scale = float(np.percentile(np.abs(sampled), 98)) if sampled.size > 0 else 1.0
    if scale < 1e-9:
        scale = 1.0
    normed = np.clip(sampled / scale, -1.0, 1.0)

    return {
        "min": round(vmin, 6),
        "max": round(vmax, 6),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "l2_norm": round(l2, 4),
        "abs_mean": round(abs_mean, 6),
        "sparsity_1e3": round(sparsity, 4),
        "p01": round(p1, 6),
        "p99": round(p99, 6),
        "histogram": {
            "edges": [round(float(x), 5) for x in edges.tolist()],
            "counts": [int(c) for c in counts.tolist()],
        },
        "heatmap": {
            "rows": int(normed.shape[0]),
            "cols": int(normed.shape[1]),
            "scale": round(scale, 6),
            "values": [[round(float(v), 3) for v in row] for row in normed.tolist()],
        },
    }
