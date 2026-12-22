"""Read safetensors headers and tensors from local files or over HTTP range requests.

Only the tensors that are asked for are transferred, so a few small weights can be pulled out of
shards that are tens of gigabytes large. Standard library only.
"""

from __future__ import annotations

import json
import struct
import urllib.request
from typing import BinaryIO

_UA = {"User-Agent": "engram-glimmer"}


def _http_range(url: str, start: int, end: int) -> bytes:
    """Bytes [start, end) of url."""
    req = urllib.request.Request(url, headers={**_UA, "Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 206:
            raise IOError(f"server ignored the range request (status {resp.status})")
        data = resp.read()
    if len(data) != end - start:
        raise IOError(f"got {len(data)} bytes, wanted {end - start}")
    return data


def remote_header(url: str) -> tuple[dict, int]:
    """(header dict, absolute offset of the data section)."""
    (n,) = struct.unpack("<Q", _http_range(url, 0, 8))
    return json.loads(_http_range(url, 8, 8 + n)), 8 + n


def local_header(f: BinaryIO) -> tuple[dict, int]:
    f.seek(0)
    (n,) = struct.unpack("<Q", f.read(8))
    return json.loads(f.read(n)), 8 + n


def fetch_tensors(url: str, names: list[str], out_path: str, chunk: int = 64 << 20) -> dict:
    """Copy the named tensors from a remote safetensors file into a new local one."""
    header, base = remote_header(url)
    missing = [n for n in names if n not in header]
    if missing:
        raise KeyError(f"not in {url}: {missing}")
    new_header, offset = {}, 0
    for name in names:
        info = header[name]
        size = info["data_offsets"][1] - info["data_offsets"][0]
        new_header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(new_header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for name in names:
            start, end = (base + o for o in header[name]["data_offsets"])
            for pos in range(start, end, chunk):
                f.write(_http_range(url, pos, min(pos + chunk, end)))
    return new_header


def load_tensor_bytes(path: str, name: str) -> tuple[bytes, str, list[int]]:
    """(raw bytes, dtype string, shape) of one tensor in a local safetensors file."""
    with open(path, "rb") as f:
        header, base = local_header(f)
        info = header[name]
        start, end = info["data_offsets"]
        f.seek(base + start)
        return f.read(end - start), info["dtype"], info["shape"]
