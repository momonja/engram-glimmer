#!/usr/bin/env python3
"""Compare rows of the local GGUF table with the same rows of the official FP8 checkpoint.

Confirms the row order (layer-1 table first, then layer-14) and the dequantization. Fetches only
the sampled rows by HTTP range request.
"""

import argparse
import random

import numpy as np

from engram_glimmer.engram_table import EngramTable
from engram_glimmer.fp8 import decode_fp8_rows
from engram_glimmer.safetensors_io import _http_range, remote_header

REPO = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/"
SHARDS = ((1, "model-00047-of-00048"), (14, "model-00048-of-00048"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table")
    ap.add_argument("--samples", type=int, default=40)
    args = ap.parse_args()
    rnd = random.Random(0)
    base_row = 0
    with EngramTable(args.table) as table:
        for layer, shard in SHARDS:
            url = REPO + shard + ".safetensors"
            header, data = remote_header(url)
            w, s = header[f"layers.{layer}.engram.embed.weight"], header[f"layers.{layer}.engram.embed.scale"]
            n_rows, dim = w["shape"]
            errs = []
            for local in [0, n_rows - 1] + [rnd.randrange(n_rows) for _ in range(args.samples)]:
                wb = _http_range(url, data + w["data_offsets"][0] + local * dim, data + w["data_offsets"][0] + (local + 1) * dim)
                sb = _http_range(url, data + s["data_offsets"][0] + local * 8, data + s["data_offsets"][0] + (local + 1) * 8)
                ref = decode_fp8_rows(wb, sb, 1)[0]
                got = table.read([base_row + local])[0]
                errs.append(float(np.sqrt(((got - ref) ** 2).mean()) / np.sqrt((ref**2).mean())))
            print(f"layer {layer}: {n_rows:,} rows from global row {base_row:,}; relative RMSE vs official "
                  f"median {np.median(errs):.4f}, max {max(errs):.4f} over {len(errs)} rows")
            base_row += n_rows
        assert base_row == table.n_rows


if __name__ == "__main__":
    main()
