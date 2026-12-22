#!/usr/bin/env python3
"""Check the llama.cpp runtime against this repository's reference implementation.

Run llama-engram-dump on the first tokens of a corpus with the graft enabled
(LLAMA_ENGRAM_TABLE, LLAMA_ENGRAM_DONOR, LLAMA_ENGRAM_TRACE, --shard adapter.gguf, --out-check),
then give the two files it wrote to this tool:

* --trace: the row ids the runtime looked up, against data/engram/<name>.rows.npy;
* --check: the runtime's logits, against the adapter applied in PyTorch to the cached hidden states.
"""

import argparse
import json
import os

import numpy as np
import torch

from engram_glimmer.adapter import RecipientHead, load_adapter
from engram_glimmer.gguf_meta import read_header
from engram_glimmer.weights import load_gguf_matrix


def read_trace(path: str, cols: int) -> list[tuple[int, int, np.ndarray | None]]:
    """Records of (seq, pos, row ids or None), as the runtime wrote them."""
    raw = np.fromfile(path, dtype=np.uint8)
    out, at = [], 0
    while at < len(raw):
        seq, pos, n = np.frombuffer(raw, dtype="<i4", count=3, offset=at)
        at += 12
        rows = None
        if n:
            assert n % cols == 0
            rows = np.frombuffer(raw, dtype="<i8", count=n, offset=at)
            at += 8 * n
        out.append((int(seq), int(pos), rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--name", required=True, help="corpus name")
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 14], help="tables of the adapter, in order")
    ap.add_argument("--trace")
    ap.add_argument("--check")
    ap.add_argument("--adapter", help=".pt of the adapter the runtime used (omit for the unmodified model)")
    ap.add_argument("--recipient")
    args = ap.parse_args()
    report = {}

    rows_ref = np.load(os.path.join(args.data_dir, "engram", f"{args.name}.rows.npy"), mmap_mode="r")
    table_index = {1: 0, 14: 1}
    cols = rows_ref.shape[2]

    if args.trace:
        records = [r for r in read_trace(args.trace, cols) if r[1] > 0]  # position 0 is the BOS
        n = len(records)
        same = lookups = 0
        first_bad = None
        for k, (_, _, rows) in enumerate(records):
            ref = np.concatenate([rows_ref[k, table_index[layer]] for layer in args.layers])
            want = None if ref[0] < 0 else ref
            ok = (rows is None and want is None) or (rows is not None and want is not None and np.array_equal(rows, want))
            same += ok
            lookups += rows is not None
            if not ok and first_bad is None:
                first_bad = k
        report["trace"] = {"positions": n, "with_lookup": lookups, "identical": same, "first_mismatch": first_bad}

    if args.check:
        rec = np.fromfile(args.check, dtype=np.dtype([("argmax", "<i4"), ("top", "<f4"), ("next", "<f4")]))
        n = len(rec)
        device = torch.device("cuda")
        kv = read_header(args.recipient, skip_arrays_over=64).kv
        head = RecipientHead(torch.from_numpy(load_gguf_matrix(args.recipient, "output.weight")).to(device, torch.bfloat16),
                             kv["muse-glimmer.logit_scale"], kv.get("muse-glimmer.final_logit_softcapping", 0.0))
        tokens = np.fromfile(os.path.join(args.data_dir, "tokens", f"{args.name}.i32"), dtype="<i4")[: n + 1]
        hidden = np.memmap(os.path.join(args.data_dir, "hidden", f"{args.name}.final.f16"), dtype=np.float16, mode="r")
        x = torch.from_numpy(np.ascontiguousarray(hidden.reshape(-1, head.weight.shape[1])[:n])).to(device).float()
        base = x
        if args.adapter:
            adapter, _ = load_adapter(args.adapter)
            adapter = adapter.to(device)
            e = {}
            for layer in args.layers:
                arr = np.load(os.path.join(args.data_dir, "engram", f"{args.name}.e{layer}.f16.npy"), mmap_mode="r")
                e[str(layer)] = torch.from_numpy(np.ascontiguousarray(arr[:n])).to(device).float()
            keep = torch.from_numpy(np.asarray(rows_ref[:n, 0, 0] >= 0)).to(device).float()
            with torch.no_grad():
                x = adapter(x, e, keep)
        with torch.no_grad():
            logits = torch.cat([head(x[i : i + 512]) for i in range(0, n, 512)])
            logits_base = torch.cat([head(base[i : i + 512]) for i in range(0, n, 512)])
        top = logits.max(-1)
        nxt = torch.from_numpy(tokens[1:].astype(np.int64)).to(device)
        valid = torch.from_numpy(rec["next"] != 0.0).to(device)[: len(nxt)]  # the last token of a chunk has no target
        got_next = torch.from_numpy(rec["next"].copy()).to(device)[: len(nxt)]
        ref_next = logits[: len(nxt)].gather(1, nxt[:, None])[:, 0]
        base_next = logits_base[: len(nxt)].gather(1, nxt[:, None])[:, 0]
        report["check"] = {
            "positions": n,
            "argmax_agreement": float((top.indices.cpu().numpy() == rec["argmax"]).mean()),
            "max_abs_diff_top_logit": float(np.abs(top.values.cpu().numpy() - rec["top"]).max()),
            "max_abs_diff_next_logit": float((got_next - ref_next)[valid].abs().max()),
            # how far the adapter moves the logits, to put the differences above in proportion
            "mean_abs_shift_by_adapter": float((ref_next - base_next)[valid].abs().mean()),
            "max_abs_diff_to_unmodified": float((got_next - base_next)[valid].abs().max()),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
