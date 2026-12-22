#!/usr/bin/env python3
"""End-to-end check of hash -> SSD rows -> donor wkv, without running the donor model.

For real text, compares rows picked by the true n-gram hash with rows picked at random from the
same buckets (shuffled control). The donor's own gate is evaluated with the token embedding as a
stand-in for the layer-1 residual stream; the value vector is read out through the donor LM head.
If the hash were wrong, true and shuffled rows would be indistinguishable.
"""

import argparse
import json
import random

import numpy as np
from tokenizers import Tokenizer

from engram_glimmer.donor_engram import DonorEngram
from engram_glimmer.engram_table import EngramTable
from engram_glimmer.ngram_hash import EngramHashSpec, NgramHashState
from engram_glimmer.weights import load_bf16


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", required=True)
    ap.add_argument("--donor-gguf", required=True)
    ap.add_argument("--donor-tokenizer", required=True)
    ap.add_argument("--donor-dir", required=True, help="directory with the partial safetensors files")
    ap.add_argument("--text", nargs="+", required=True, help="text files")
    ap.add_argument("--max-tokens", type=int, default=4000)
    args = ap.parse_args()

    spec = EngramHashSpec.from_gguf(args.donor_gguf)
    tok = Tokenizer.from_file(args.donor_tokenizer).compile()
    ids: list[int] = []
    for path in args.text:
        ids += tok.encode(open(path, encoding="utf-8").read(), add_special_tokens=False).ids
    ids = ids[: args.max_tokens]
    embed = load_bf16(f"{args.donor_dir}/embed.safetensors", "embed.weight")
    head = load_bf16(f"{args.donor_dir}/head.safetensors", "head.weight")
    norm_w = load_bf16(f"{args.donor_dir}/head.safetensors", "norm.weight")
    h = embed[ids]
    nxt = np.array(ids[1:] + ids[:1])
    rnd = random.Random(0)
    report = {"tokens": len(ids)}

    with EngramTable(args.table, io_threads=64) as table:
        for li, layer in enumerate(spec.layers):
            state = NgramHashState(spec, layer_indices=[li])
            true_rows = [state.push(t)[0] for t in ids]
            shuffled = [[rnd.randrange(p) + o for p, o in zip(spec.primes[li], spec.offsets[li])] for _ in ids]
            engram = DonorEngram(f"{args.donor_dir}/engram_layer{layer}.safetensors", layer)
            out = {}
            for name, rows in (("true", true_rows), ("shuffled", shuffled)):
                flat = [r for pos in rows for r in pos]
                vecs = table.read(flat).reshape(len(ids), spec.cols_per_layer, spec.head_dim)
                key, value = engram.key_value(vecs)
                gate, dot = engram.gate(np.repeat(h[:, None, :], engram.hc_mult, axis=1), key)
                # read the value out through the LM head: how does it rank the token that follows?
                v = value / np.sqrt((value**2).mean(-1, keepdims=True) + 1e-20) * norm_w
                logits = v @ head.T
                rank = (logits > logits[np.arange(len(ids)), nxt][:, None]).sum(1)
                own = (logits > logits[np.arange(len(ids)), ids][:, None]).sum(1)
                out[name] = {
                    "gate_mean": round(float(gate.mean()), 4),
                    "gate_per_copy": [round(float(g), 4) for g in gate.mean(0)],
                    "dot_mean": round(float(dot.mean()), 4),
                    "dot_abs_mean": round(float(np.abs(dot).mean()), 4),
                    "value_rms": round(float(np.sqrt((value**2).mean())), 4),
                    "next_token_median_rank": int(np.median(rank)),
                    "next_token_top100_pct": round(100 * float((rank < 100).mean()), 2),
                    "current_token_median_rank": int(np.median(own)),
                    "current_token_top10_pct": round(100 * float((own < 10).mean()), 2),
                }
            report[f"layer{layer}"] = out
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
