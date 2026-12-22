"""Row reader for the Engram table file, straight from SSD.

The table is one tensor, `per_layer_token_embd.weight` [head_dim, rows], stored row after row.
Both IQ4_NL and Q8_0 quantize in 32-value blocks, and head_dim (256) is a multiple of 32, so every
row is a fixed-size, self-contained byte range that can be read and dequantized alone.

Reads use O_DIRECT, so the kernel page cache is never filled with table pages; the only memory this
keeps is an optional bounded cache of recently used rows.
"""

from __future__ import annotations

import mmap
import os
import struct
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sequence

from .gguf_meta import read_header

TENSOR_NAME = "per_layer_token_embd.weight"
_BLOCK = 4096  # O_DIRECT alignment
_QK = 32  # values per quantization block

# ggml type id -> (name, bytes per 32-value block)
_FORMATS = {20: ("IQ4_NL", 2 + 16), 8: ("Q8_0", 2 + 32)}

# non-linear 4-bit codebook of IQ4_NL (ggml: kvalues_iq4nl)
_KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def dequantize_row(raw: bytes, ggml_type: int) -> list[float]:
    """Pure-Python dequantization of one row (reference; use dequantize_rows_np for speed)."""
    out: list[float] = []
    if ggml_type == 20:
        for b in range(0, len(raw), 18):
            d = struct.unpack_from("<e", raw, b)[0]
            qs = raw[b + 2 : b + 18]
            out += [d * _KVALUES_IQ4NL[q & 15] for q in qs]
            out += [d * _KVALUES_IQ4NL[q >> 4] for q in qs]
    elif ggml_type == 8:
        for b in range(0, len(raw), 34):
            d = struct.unpack_from("<e", raw, b)[0]
            out += [d * q for q in struct.unpack_from("<32b", raw, b + 2)]
    else:
        raise ValueError(f"unsupported table type {ggml_type}")
    return out


def dequantize_rows_np(raw: bytes, n_rows: int, ggml_type: int):
    """Vectorized dequantization. raw = n_rows rows back to back. Returns float32 [n_rows, head_dim]."""
    import numpy as np

    block_bytes = _FORMATS[ggml_type][1]
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
    scale = blocks[:, :2].copy().view("<f2").astype(np.float32)  # [n_blocks, 1]
    if ggml_type == 20:
        codebook = np.asarray(_KVALUES_IQ4NL, dtype=np.float32)
        qs = blocks[:, 2:]
        values = np.concatenate([codebook[qs & 15], codebook[qs >> 4]], axis=1)
    else:
        values = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (values * scale).reshape(n_rows, -1)


class EngramTable:
    """Random access to table rows with O_DIRECT reads and a bounded hot-row cache."""

    def __init__(self, path: str, cache_rows: int = 0, io_threads: int = 32):
        header = read_header(path)
        info = header.tensors[TENSOR_NAME]
        if info.ggml_type not in _FORMATS:
            raise ValueError(f"{path}: table type {info.type_name} is not supported")
        self.path = path
        self.ggml_type = info.ggml_type
        self.type_name, block_bytes = _FORMATS[info.ggml_type]
        self.head_dim, self.n_rows = info.dims
        if self.head_dim % _QK:
            raise ValueError("head_dim must be a multiple of 32 for rows to be self-contained")
        self.row_bytes = self.head_dim // _QK * block_bytes
        self.data_offset = info.offset
        size = os.path.getsize(path)
        if self.data_offset + self.n_rows * self.row_bytes != size:
            raise ValueError(f"{path}: size {size} does not match {self.n_rows} rows of {self.row_bytes} bytes")
        self._fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        self._local = threading.local()
        self._pool = ThreadPoolExecutor(io_threads) if io_threads > 1 else None
        self._cache_rows = cache_rows
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._lock = threading.Lock()
        self.stats = {"reads": 0, "cache_hits": 0}

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown()
        os.close(self._fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def cache_bytes(self) -> int:
        return len(self._cache) * self.row_bytes

    def _read_one(self, row: int) -> bytes:
        if not 0 <= row < self.n_rows:
            raise IndexError(row)
        buf = getattr(self._local, "buf", None)
        if buf is None:
            buf = self._local.buf = mmap.mmap(-1, 2 * _BLOCK)  # page-aligned, as O_DIRECT requires
        start = self.data_offset + row * self.row_bytes
        aligned = start // _BLOCK * _BLOCK
        need = start - aligned + self.row_bytes
        length = _BLOCK if need <= _BLOCK else 2 * _BLOCK
        got = os.preadv(self._fd, [memoryview(buf)[:length]], aligned)
        if got < need:  # only the tail of the file may come back short
            raise IOError(f"short read for row {row}: {got} < {need}")
        return bytes(buf[start - aligned : need])

    def read_raw(self, rows: Sequence[int]) -> list[bytes]:
        """Quantized bytes of each row, in order. Duplicates and cached rows cost no I/O."""
        result: dict[int, bytes] = {}
        missing: list[int] = []
        with self._lock:
            for r in dict.fromkeys(rows):
                hit = self._cache.get(r)
                if hit is None:
                    missing.append(r)
                else:
                    self._cache.move_to_end(r)
                    result[r] = hit
                    self.stats["cache_hits"] += 1
        if missing:
            fetched: Iterable[bytes]
            if self._pool and len(missing) > 1:
                fetched = self._pool.map(self._read_one, missing, chunksize=max(1, len(missing) // 256))
            else:
                fetched = map(self._read_one, missing)
            with self._lock:
                for r, data in zip(missing, fetched):
                    result[r] = data
                    self.stats["reads"] += 1
                    if self._cache_rows:
                        self._cache[r] = data
                        if len(self._cache) > self._cache_rows:
                            self._cache.popitem(last=False)
        return [result[r] for r in rows]

    def read(self, rows: Sequence[int]):
        """Dequantized rows as float32 [len(rows), head_dim] (needs numpy)."""
        raw = self.read_raw(rows)
        return dequantize_rows_np(b"".join(raw), len(raw), self.ggml_type)
