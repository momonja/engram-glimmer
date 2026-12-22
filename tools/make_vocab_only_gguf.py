#!/usr/bin/env python3
"""Turn shard 1 of a split GGUF (metadata only, no tensors) into a stand-alone vocab-only file.

llama.cpp refuses to open shard 1 without the other shards, even for tokenizing. The copy gets its
split header set to "file 1 of 1, no tensors"; nothing else changes.
"""

import argparse
import shutil
import struct

from engram_glimmer.gguf_meta import read_header


def patch(data: bytearray, key: bytes, type_id: int, fmt: str, value: int) -> None:
    needle = struct.pack("<Q", len(key)) + key + struct.pack("<I", type_id)
    pos = data.index(needle)
    assert data.find(needle, pos + 1) == -1, key
    struct.pack_into("<" + fmt, data, pos + len(needle), value)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shard1")
    ap.add_argument("out")
    args = ap.parse_args()
    header = read_header(args.shard1, skip_arrays_over=16)
    if header.tensors:
        raise SystemExit("shard 1 holds tensors; this tool is for metadata-only shards")
    shutil.copyfile(args.shard1, args.out)
    with open(args.out, "r+b") as f:
        data = bytearray(f.read())
        patch(data, b"split.no", 2, "H", 0)
        patch(data, b"split.count", 2, "H", 1)
        patch(data, b"split.tensors.count", 5, "i", 0)
        f.seek(0)
        f.write(data)
    kv = read_header(args.out, skip_arrays_over=16).kv
    print("wrote", args.out, {k: kv[k] for k in ("split.no", "split.count", "split.tensors.count")})


if __name__ == "__main__":
    main()
