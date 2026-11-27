from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TensorInfo:
    name: str
    shape: list[int]
    dtype: str
    numel: int
    nbytes: int
    storage_key: Optional[str] = None
    storage_offset: int = 0
    byte_offset: int = 0
    quant_type: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": self.shape,
            "dtype": self.dtype,
            "numel": self.numel,
            "nbytes": self.nbytes,
            "quant_type": self.quant_type,
        }


@dataclass
class ParsedModel:
    file_path: str
    file_name: str
    file_size: int
    format: str  # "pytorch" | "gguf" | "safetensors"
    architecture: str
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    total_params: int = 0
    total_tensor_bytes: int = 0
    parse_time_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
