#!/usr/bin/env python3
"""Check the Engram table file and time on-demand row reads from SSD (O_DIRECT, no page cache)."""

import argparse
import random
import time

from engram_glimmer.engram_table import EngramTable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", help="engram .gguf_file")
    ap.add_argument("--rows-per-token", type=int, default=24)
    ap.add_argument("--tokens", type=int, default=2000)
    args = ap.parse_args()

    rnd = random.Random(1)
    with EngramTable(args.table, cache_rows=0, io_threads=64) as table:
        print(f"{table.type_name}: {table.n_rows:,} rows x {table.head_dim} dims, {table.row_bytes} bytes/row")
        sample = table.read([0, table.n_rows // 2, table.n_rows - 1])
        print("row std:", [round(float(r.std()), 4) for r in sample])

        lat = []
        for _ in range(2000):
            t = time.perf_counter()
            table.read_raw([rnd.randrange(table.n_rows)])
            lat.append((time.perf_counter() - t) * 1e6)
        lat.sort()
        print(f"single row: median {lat[len(lat) // 2]:.0f} us, p99 {lat[int(len(lat) * 0.99)]:.0f} us")

        k = args.rows_per_token
        per_tok = []
        for _ in range(300):
            ids = [rnd.randrange(table.n_rows) for _ in range(k)]
            t = time.perf_counter()
            table.read(ids)
            per_tok.append((time.perf_counter() - t) * 1e6)
        per_tok.sort()
        print(f"decode step ({k} rows + dequant): median {per_tok[150]:.0f} us, p95 {per_tok[285]:.0f} us")

        ids = [rnd.randrange(table.n_rows) for _ in range(k * args.tokens)]
        t = time.perf_counter()
        table.read(ids)
        dt = time.perf_counter() - t
        print(f"prefill batch ({args.tokens} tokens): {args.tokens / dt:,.0f} tok/s")


if __name__ == "__main__":
    main()
