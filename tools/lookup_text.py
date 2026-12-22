#!/usr/bin/env python3
"""End to end on real text: recipient tokens -> donor n-grams -> row ids -> rows from SSD.

Reports where the time goes and how much a bounded hot-row cache saves on real n-gram traffic.
"""

import argparse
import json
import time

from engram_glimmer.bridge import DonorTokenizer, TokenBridge, recipient_token_bytes
from engram_glimmer.engram_table import EngramTable
from engram_glimmer.llama_tools import tokenize_file
from engram_glimmer.ngram_hash import EngramHashSpec
from engram_glimmer.pipeline import NO_ROW, EngramLookup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--donor-gguf", required=True, help="vocab-only donor GGUF")
    ap.add_argument("--donor-tokenizer", required=True)
    ap.add_argument("--llama-tokenize", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1], help="0 = layer-1 table, 1 = layer-14 table")
    ap.add_argument("--cache-mib", type=float, nargs="+", default=[0, 64])
    ap.add_argument("--batch", type=int, default=512, help="tokens per read batch (prefill micro-batch)")
    args = ap.parse_args()

    spec = EngramHashSpec.from_gguf(args.donor_gguf)
    ids = tokenize_file(args.llama_tokenize, args.recipient, args.text)[: args.tokens]
    lookup = EngramLookup(
        spec, TokenBridge(recipient_token_bytes(args.recipient), DonorTokenizer(args.donor_tokenizer, args.donor_gguf)),
        args.layers,
    )
    t = time.perf_counter()
    rows = lookup.row_ids(ids)
    bridge_s = time.perf_counter() - t
    live = (rows[:, 0, 0] != NO_ROW).sum()
    flat_all = rows[rows != NO_ROW]
    report = {
        "tokens": len(ids),
        "positions_with_lookup": int(live),
        "rows_per_token": rows.shape[1] * rows.shape[2],
        "bridge_and_hash_us_per_token": round(bridge_s / len(ids) * 1e6, 1),
        "distinct_rows_pct": round(100 * len(set(flat_all.tolist())) / flat_all.size, 1),
        "runs": [],
    }
    for mib in args.cache_mib:
        with EngramTable(args.table, io_threads=64) as probe:
            cache_rows = int(mib * (1 << 20) / probe.row_bytes)
        with EngramTable(args.table, cache_rows=cache_rows, io_threads=64) as table:
            t = time.perf_counter()
            for start in range(0, len(ids), args.batch):
                batch = rows[start : start + args.batch]
                table.read(batch[batch != NO_ROW].tolist())
            prefill_s = time.perf_counter() - t
            total = table.stats["reads"] + table.stats["cache_hits"]
            report["runs"].append({
                "cache_mib": mib,
                "ssd_reads": table.stats["reads"],
                "served_without_ssd_pct": round(100 * (1 - table.stats["reads"] / flat_all.size), 1),
                "prefill_tokens_per_sec": round(len(ids) / prefill_s),
                "read_ms_per_token": round(prefill_s / len(ids) * 1e3, 3),
            })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
