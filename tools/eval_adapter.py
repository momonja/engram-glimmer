#!/usr/bin/env python3
"""Evaluate a saved adapter on cached hidden states, one corpus at a time.

For every corpus (and the chosen part of it) prints the next-token loss of the unmodified model,
of the adapter with the true rows and of the adapter with rows from other positions, the paired
differences with a standard error over chunks, and how often the most likely token changes.
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from engram_glimmer.adapter import RecipientHead, load_adapter
from engram_glimmer.gguf_meta import read_header
from engram_glimmer.weights import load_gguf_matrix
from train_adapter import Corpus


def paired(diff: torch.Tensor, valid: torch.Tensor, chunk: int) -> dict:
    diff = diff.double()
    _, inverse = torch.unique(valid // chunk, return_inverse=True)
    n = int(inverse.max()) + 1
    sums = torch.zeros(n, dtype=torch.float64).index_add_(0, inverse, diff)
    counts = torch.zeros(n, dtype=torch.float64).index_add_(0, inverse, torch.ones_like(diff))
    mean = float(sums.sum() / counts.sum())
    se = float(torch.sqrt(n / (n - 1) * ((sums - mean * counts) ** 2).sum()) / counts.sum())
    return {"mean": round(mean, 5), "se": round(se, 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapter")
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--engram-dir", default="engram")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--part", choices=["all", "first", "second"], default="second")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2048)
    args = ap.parse_args()

    device = torch.device("cuda")
    kv = read_header(args.recipient, skip_arrays_over=64).kv
    head = RecipientHead(torch.from_numpy(load_gguf_matrix(args.recipient, "output.weight")).to(device, torch.bfloat16),
                         kv["muse-glimmer.logit_scale"], kv.get("muse-glimmer.final_logit_softcapping", 0.0))
    adapter, saved = load_adapter(args.adapter)
    adapter = adapter.to(device)
    layers = saved["layers"]

    report = {}
    for name in args.names:
        corpus = Corpus(args.data_dir, [name], layers, args.chunk, args.part, args.engram_dir)
        gen = torch.Generator().manual_seed(0)
        losses = {"base": [], "true": [], "mismatched": []}
        top_same, top_right = [], {"base": [], "true": []}
        with torch.no_grad():
            for i in range(0, len(corpus.valid), args.batch):
                idx = corpus.valid[i : i + args.batch]
                other = corpus.valid[torch.randint(len(corpus.valid), (len(idx),), generator=gen)]
                x, e, keep, target = corpus.batch(idx, device)
                _, e_other, keep_other, _ = corpus.batch(idx, device, other)
                logits_base = head(x)
                logits_true = head(adapter(x, e, keep))
                logits_mism = head(adapter(x, e_other, keep_other))
                losses["base"].append(F.cross_entropy(logits_base, target, reduction="none").cpu())
                losses["true"].append(F.cross_entropy(logits_true, target, reduction="none").cpu())
                losses["mismatched"].append(F.cross_entropy(logits_mism, target, reduction="none").cpu())
                top_same.append((logits_base.argmax(-1) == logits_true.argmax(-1)).cpu())
                top_right["base"].append((logits_base.argmax(-1) == target).cpu())
                top_right["true"].append((logits_true.argmax(-1) == target).cpu())
        loss = {k: torch.cat(v) for k, v in losses.items()}
        report[name] = {
            "positions": len(corpus.valid),
            "base_nll": round(float(loss["base"].mean()), 5),
            "true_rows_nll": round(float(loss["true"].mean()), 5),
            "mismatched_rows_nll": round(float(loss["mismatched"].mean()), 5),
            "true_minus_base": paired(loss["true"] - loss["base"], corpus.valid, args.chunk),
            "mismatched_minus_base": paired(loss["mismatched"] - loss["base"], corpus.valid, args.chunk),
            "base_ppl": round(float(np.exp(loss["base"].mean())), 4),
            "true_rows_ppl": round(float(np.exp(loss["true"].mean())), 4),
            "top1_accuracy_base": round(float(torch.cat(top_right["base"]).float().mean()), 5),
            "top1_accuracy_true_rows": round(float(torch.cat(top_right["true"]).float().mean()), 5),
            "top1_unchanged": round(float(torch.cat(top_same).float().mean()), 5),
        }
        del corpus
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
