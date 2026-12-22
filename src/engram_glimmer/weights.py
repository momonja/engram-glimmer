"""Load the few dense weights the graft needs as float32 numpy arrays."""

from __future__ import annotations

import numpy as np

from .gguf_meta import read_header
from .safetensors_io import load_tensor_bytes


def bf16_to_f32(raw: bytes, shape) -> np.ndarray:
    """bfloat16 is the top 16 bits of a float32."""
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)


def load_bf16(path: str, name: str) -> np.ndarray:
    raw, dtype, shape = load_tensor_bytes(path, name)
    if dtype != "BF16":
        raise ValueError(f"{name}: expected BF16, got {dtype}")
    return bf16_to_f32(raw, shape)


def load_gguf_matrix(path: str, name: str, chunk_rows: int = 16384) -> np.ndarray:
    """A 2-D GGUF tensor stored as Q8_0, F16 or F32, as float32 [rows, cols].

    GGUF lists dims innermost first, so a [cols, rows] tensor is rows x cols in memory.
    """
    info = read_header(path, skip_arrays_over=1024).tensors[name]
    cols, rows = info.dims[0], info.dims[1]
    out = np.empty((rows, cols), dtype=np.float32)
    with open(path, "rb") as f:
        f.seek(info.offset)
        if info.ggml_type == 8:  # Q8_0: per 32 values, a float16 scale then 32 int8
            row_bytes = cols // 32 * 34
            for r in range(0, rows, chunk_rows):
                n = min(chunk_rows, rows - r)
                blocks = np.frombuffer(f.read(n * row_bytes), dtype=np.uint8).reshape(-1, 34)
                scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
                out[r : r + n] = (blocks[:, 2:].view(np.int8).astype(np.float32) * scale).reshape(n, cols)
        elif info.ggml_type in (0, 1):
            dtype = "<f4" if info.ggml_type == 0 else "<f2"
            out[:] = np.frombuffer(f.read(rows * cols * np.dtype(dtype).itemsize), dtype=dtype).reshape(rows, cols)
        else:
            raise ValueError(f"{name}: unsupported GGUF type {info.type_name}")
    return out
