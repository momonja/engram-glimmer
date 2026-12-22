"""Minimal GGUF header reader (standard library only).

Reads the key/value metadata and the tensor directory. Tensor data is never loaded here;
callers get absolute file offsets and read what they need.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, BinaryIO

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9

GGML_TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 20: "IQ4_NL", 30: "BF16"}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int  # absolute offset in the file

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type, f"type{self.ggml_type}")


@dataclass(frozen=True)
class GGUFHeader:
    version: int
    kv: dict[str, Any]
    tensors: dict[str, TensorInfo]
    data_offset: int


def _read(f: BinaryIO, fmt: str):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))[0]


def _read_str(f: BinaryIO) -> str:
    return f.read(_read(f, "Q")).decode("utf-8", "replace")


def _read_value(f: BinaryIO, vtype: int, skip_arrays_over: int | None):
    if vtype in _SCALAR:
        return _read(f, _SCALAR[vtype])
    if vtype == _STRING:
        return _read_str(f)
    if vtype == _ARRAY:
        etype, count = _read(f, "I"), _read(f, "Q")
        if etype in _SCALAR:
            fmt = _SCALAR[etype]
            size = struct.calcsize(fmt)
            if skip_arrays_over is not None and count > skip_arrays_over:
                f.seek(count * size, 1)
                return None
            return list(struct.unpack(f"<{count}{fmt}", f.read(count * size)))
        values = [_read_value(f, etype, skip_arrays_over) for _ in range(count)]
        if skip_arrays_over is not None and count > skip_arrays_over:
            return None
        return values
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_header(path: str, skip_arrays_over: int | None = None) -> GGUFHeader:
    """Parse a GGUF header.

    skip_arrays_over: arrays longer than this come back as None (saves memory for token lists).
    """
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version = _read(f, "I")
        n_tensors, n_kv = _read(f, "Q"), _read(f, "Q")
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            kv[key] = _read_value(f, _read(f, "I"), skip_arrays_over)
        raw = []
        for _ in range(n_tensors):
            name = _read_str(f)
            dims = tuple(_read(f, "Q") for _ in range(_read(f, "I")))
            raw.append((name, dims, _read(f, "I"), _read(f, "Q")))
        align = int(kv.get("general.alignment", 32))
        data_offset = (f.tell() + align - 1) // align * align
    tensors = {n: TensorInfo(n, d, t, data_offset + off) for n, d, t, off in raw}
    return GGUFHeader(version, kv, tensors, data_offset)
