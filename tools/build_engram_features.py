#!/usr/bin/env python3
"""Precompute the Engram rows for a token file, chunked exactly like llama-engram-dump.

Every chunk is its own sequence (the dump puts a BOS in front, which resets the bridge).
Writes <name>.rows.npy (int64 [tokens, tables, cols], -1 = no look-up) and, per table,
<name>.e<layer>.f16 (float16 [tokens, cols * head_dim], zeros where there is no look-up).
"""

import argparse
import os
import time

import numpy as np

from engram_glimmer.bridge import DonorTokenizer, TokenBridge, recipient_token_bytes
from engram_glimmer.engram_table import EngramTable
from engram_glimmer.ngram_hash import EngramHashSpec
from engram_glimmer.pipeline import EngramLookup, fetch_vectors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--donor-gguf", required=True, help="vocab-only donor GGUF")
    ap.add_argument("--donor-tokenizer", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--read-batch", type=int, default=2048)
    ap.add_argument("tokens", nargs="+", help=".i32 token files")
    args = ap.parse_args()

    spec = EngramHashSpec.from_gguf(args.donor_gguf)
    lookup = EngramLookup(
        spec, TokenBridge(recipient_token_bytes(args.recipient), DonorTokenizer(args.donor_tokenizer, args.donor_gguf))
    )
    width = spec.cols_per_layer * spec.head_dim
    with EngramTable(args.table, io_threads=64) as table:
        for path in args.tokens:
            name = os.path.splitext(os.path.basename(path))[0]
            ids = np.fromfile(path, dtype="<i4")
            t0 = time.time()
            rows = np.concatenate([lookup.row_ids(ids[i : i + args.chunk].tolist()) for i in range(0, len(ids), args.chunk)])
            np.save(os.path.join(args.out_dir, f"{name}.rows.npy"), rows)
            outs = [
                np.lib.format.open_memmap(os.path.join(args.out_dir, f"{name}.e{layer}.f16.npy"), mode="w+",
                                          dtype=np.float16, shape=(len(ids), width))
                for layer in spec.layers
            ]
            for start in range(0, len(ids), args.read_batch):
                vecs = fetch_vectors(table, rows[start : start + args.read_batch])  # [n, tables, cols, dim]
                for li, out in enumerate(outs):
                    out[start : start + len(vecs)] = vecs[:, li].reshape(len(vecs), width)
            for out in outs:
                out.flush()
            live = int((rows[:, 0, 0] >= 0).sum())
            print(f"{name}: {len(ids)} tokens, {live} with look-up, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
