#!/usr/bin/env python3
"""How much of the donor's Engram carries over with no training on text at all.

x' = x + alpha * Qn rms_norm(W_value e): W_value is the donor's own value projection and Qn is the
least-squares readout map fitted on the embeddings of the shared tokens. Nothing has seen any text.
alpha is the only free number: it is picked on the first half of the held-out text and the result
is reported on the second half, for the true rows and for rows taken from other positions.
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from engram_glimmer.adapter import RecipientHead, readout_map
from engram_glimmer.donor_engram import DonorEngram
from engram_glimmer.gguf_meta import read_header
from engram_glimmer.vocab import Vocab, shared_tokens
from engram_glimmer.weights import load_bf16, load_gguf_matrix
from eval_adapter import paired
from train_adapter import Corpus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--donor-gguf", required=True)
    ap.add_argument("--donor-dir", required=True)
    ap.add_argument("--heldout", nargs="+", default=["eval_wiki_ja", "eval_wiki_en"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.2])
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2048)
    args = ap.parse_args()

    device = torch.device("cuda")
    kv = read_header(args.recipient, skip_arrays_over=64).kv
    out_weight = load_gguf_matrix(args.recipient, "output.weight")
    head = RecipientHead(torch.from_numpy(out_weight).to(device, torch.bfloat16), kv["muse-glimmer.logit_scale"],
                         kv.get("muse-glimmer.final_logit_softcapping", 0.0))
    pairs = np.array([(r, d) for r, d, _ in shared_tokens(Vocab.from_gguf(args.recipient), Vocab.from_gguf(args.donor_gguf))])
    donor_head = load_bf16(f"{args.donor_dir}/head.safetensors", "head.weight")
    donor_norm = load_bf16(f"{args.donor_dir}/head.safetensors", "norm.weight")
    q = torch.from_numpy(readout_map(out_weight, donor_head, pairs) * donor_norm[None, :]).to(device)
    w_value = {}
    for layer in (1, 14):
        donor = DonorEngram(f"{args.donor_dir}/engram_layer{layer}.safetensors", layer)
        w_value[layer] = torch.from_numpy(donor.wkv[donor.hc_mult * donor.dim :].copy()).to(device)

    def losses(corpus: Corpus, layers: tuple[int, ...], alpha: float, mismatched: bool) -> torch.Tensor:
        gen = torch.Generator().manual_seed(0)
        out = []
        with torch.no_grad():
            for i in range(0, len(corpus.valid), args.batch):
                idx = corpus.valid[i : i + args.batch]
                src = corpus.valid[torch.randint(len(corpus.valid), (len(idx),), generator=gen)] if mismatched else idx
                x = corpus.hidden[idx].to(device).float()
                keep = corpus.keep[src].to(device).float()
                for layer in layers:
                    if alpha == 0.0:
                        break
                    val = corpus.engram[layer][src].to(device).float() @ w_value[layer].T
                    u = val * torch.rsqrt(val.square().mean(-1, keepdim=True) + 1e-6)
                    x = x + alpha * keep[:, None] * (u @ q.T)
                out.append(F.cross_entropy(head(x), corpus.tokens[idx + 1].to(device), reduction="none").cpu())
        return torch.cat(out)

    dev = Corpus(args.data_dir, args.heldout, [1, 14], args.chunk, "first")
    test = Corpus(args.data_dir, args.heldout, [1, 14], args.chunk, "second")
    base_dev, base_test = losses(dev, (), 0.0, False), losses(test, (), 0.0, False)
    report = {"dev_base_nll": round(float(base_dev.mean()), 5), "test_base_nll": round(float(base_test.mean()), 5)}
    for layers in ((14,), (1,), (1, 14)):
        scan = {alpha: float(losses(dev, layers, alpha, False).mean() - base_dev.mean()) for alpha in args.alphas}
        best = min(scan, key=scan.get)
        report["tables " + "+".join(map(str, layers))] = {
            "dev_true_minus_base_by_alpha": {str(a): round(v, 5) for a, v in scan.items()},
            "alpha": best,
            "test_true_minus_base": paired(losses(test, layers, best, False) - base_test, test.valid, args.chunk),
            "test_mismatched_minus_base": paired(losses(test, layers, best, True) - base_test, test.valid, args.chunk),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
