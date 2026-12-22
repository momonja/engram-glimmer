#!/usr/bin/env python3
"""Train and evaluate the graft adapter on cached hidden states (no backbone in the loop).

Data per corpus name, all row-aligned and chunked the same way (see llama-engram-dump):
  tokens/<name>.i32, hidden/<name>.final.f16, engram/<name>.e<layer>.f16.npy, engram/<name>.rows.npy

Reports next-token NLL on held-out text for: the unmodified model, the adapter with the true
Engram rows, and the same adapter fed rows from other positions (mismatched control).
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from engram_glimmer.adapter import GraftAdapter, RecipientHead, TableModule, readout_map
from engram_glimmer.donor_engram import DonorEngram
from engram_glimmer.gguf_meta import read_header
from engram_glimmer.vocab import Vocab, shared_tokens
from engram_glimmer.weights import load_bf16, load_gguf_matrix


class Corpus:
    """Row-aligned arrays of one or more corpora, concatenated."""

    def __init__(self, data_dir: str, names: list[str], layers: list[int], chunk: int, part: str = "all",
                 engram_dir: str = "engram"):
        hidden, tokens, keep, engram = [], [], [], {layer: [] for layer in layers}
        for name in names:
            tok = np.fromfile(os.path.join(data_dir, "tokens", f"{name}.i32"), dtype="<i4")
            n = len(tok)
            lo, hi = {"all": (0, n), "first": (0, n // 2 // chunk * chunk), "second": (n // 2 // chunk * chunk, n)}[part]
            h = np.memmap(os.path.join(data_dir, "hidden", f"{name}.final.f16"), dtype=np.float16, mode="r").reshape(n, -1)
            rows = np.load(os.path.join(data_dir, engram_dir, f"{name}.rows.npy"), mmap_mode="r")
            hidden.append(torch.from_numpy(np.ascontiguousarray(h[lo:hi])))
            tokens.append(torch.from_numpy(tok[lo:hi].astype(np.int64)))
            keep.append(torch.from_numpy(np.asarray(rows[lo:hi, 0, 0] >= 0)))
            for layer in layers:
                e = np.load(os.path.join(data_dir, engram_dir, f"{name}.e{layer}.f16.npy"), mmap_mode="r")
                engram[layer].append(torch.from_numpy(np.ascontiguousarray(e[lo:hi])))
            # a position predicts the next token of its own chunk; the last one of a chunk has none
            assert lo % chunk == 0
        self.hidden = torch.cat(hidden)
        self.tokens = torch.cat(tokens)
        self.keep = torch.cat(keep)
        self.engram = {layer: torch.cat(parts) for layer, parts in engram.items()}
        idx = torch.arange(len(self.tokens))
        sizes = torch.tensor([len(t) for t in tokens])
        starts = torch.cumsum(sizes, 0) - sizes
        local = idx - torch.repeat_interleave(starts, sizes)
        ends = torch.repeat_interleave(sizes, sizes)
        self.valid = idx[((local % chunk) != chunk - 1) & (local != ends - 1)]

    def batch(self, idx: torch.Tensor, device, mismatch: torch.Tensor | None = None):
        src = idx if mismatch is None else mismatch
        x = self.hidden[idx].to(device).float()
        e = {str(layer): arr[src].to(device).float() for layer, arr in self.engram.items()}
        keep = self.keep[src].to(device).float()
        return x, e, keep, self.tokens[idx + 1].to(device)


@torch.no_grad()
def evaluate(adapter, head, corpus: Corpus, device, batch: int, mode: str, seed: int = 0) -> dict:
    total, count, gate_sum, gate_n, losses = 0.0, 0, {}, 0, []
    gen = torch.Generator().manual_seed(seed)
    for i in range(0, len(corpus.valid), batch):
        idx = corpus.valid[i : i + batch]
        mismatch = None
        if mode == "mismatched":
            mismatch = corpus.valid[torch.randint(len(corpus.valid), (len(idx),), generator=gen)]
        x, e, keep, target = corpus.batch(idx, device, mismatch)
        if mode == "zero":  # the adapter with all look-ups masked out: must equal the base model
            keep = torch.zeros_like(keep)
        if mode != "base":
            for name, module in adapter.tables.items():
                gate_sum[name] = gate_sum.get(name, 0.0) + float((module.gate(x, e[name]) * keep).sum())
            gate_n += len(idx)
            x = adapter(x, e, keep)
        loss = F.cross_entropy(head(x), target, reduction="none")
        losses.append(loss.cpu())
        total += float(loss.sum())
        count += len(idx)
    out = {"nll": total / count, "tokens": count, "losses": torch.cat(losses)}
    if gate_n:
        out["mean_gate"] = {k: round(v / gate_n, 4) for k, v in gate_sum.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--engram-dir", default="engram", help="subdirectory of the data dir with the row features")
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--donor-gguf", required=True)
    ap.add_argument("--donor-dir", required=True, help="directory with the partial donor safetensors")
    ap.add_argument("--train", nargs="+", default=["wiki_ja", "wiki_en", "code"])
    ap.add_argument("--heldout", nargs="+", default=["eval_wiki_ja", "eval_wiki_en"])
    ap.add_argument("--layers", type=int, nargs="+", default=[14], help="donor tables to use (1 and/or 14)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--train-value", choices=["none", "q", "all"], default="q")
    ap.add_argument("--train-rows", choices=["true", "mismatched"], default="true")
    ap.add_argument("--center", action="store_true",
                    help="subtract the average value vector, so the adapter cannot add the same vector everywhere")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-value", type=float, default=1e-5)
    ap.add_argument("--lr-gate", type=float, help="for the gate projections P_h and P_e (default: --lr)")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-train-tokens", type=int, default=0)
    ap.add_argument("--out", help="save the best adapter (by dev NLL) here")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    kv = read_header(args.recipient, skip_arrays_over=64).kv
    out_weight = load_gguf_matrix(args.recipient, "output.weight")
    head = RecipientHead(torch.from_numpy(out_weight).to(device, torch.bfloat16), kv["muse-glimmer.logit_scale"],
                         kv.get("muse-glimmer.final_logit_softcapping", 0.0))

    # readout-preserving map from the donor's LM-head input space to the recipient's
    pairs = np.array([(r, d) for r, d, _ in shared_tokens(Vocab.from_gguf(args.recipient), Vocab.from_gguf(args.donor_gguf))])
    donor_head = load_bf16(f"{args.donor_dir}/head.safetensors", "head.weight")
    donor_norm = load_bf16(f"{args.donor_dir}/head.safetensors", "norm.weight")
    q = readout_map(out_weight, donor_head, pairs) * donor_norm[None, :]
    del out_weight, donor_head
    modules = {}
    for layer in args.layers:
        donor = DonorEngram(f"{args.donor_dir}/engram_layer{layer}.safetensors", layer)
        w_value = donor.wkv[donor.hc_mult * donor.dim :]
        modules[str(layer)] = TableModule(torch.from_numpy(w_value.copy()), torch.from_numpy(q), args.rank, args.train_value)
    adapter = GraftAdapter(modules).to(device)

    train = Corpus(args.data_dir, args.train, args.layers, args.chunk, engram_dir=args.engram_dir)
    dev = Corpus(args.data_dir, args.heldout, args.layers, args.chunk, "first", args.engram_dir)
    test = Corpus(args.data_dir, args.heldout, args.layers, args.chunk, "second", args.engram_dir)
    if args.max_train_tokens:
        train.valid = train.valid[: args.max_train_tokens]
    if args.center:
        sample = train.valid[torch.randperm(len(train.valid), generator=torch.Generator().manual_seed(1))[:200_000]]
        sample = sample[train.keep[sample]]
        with torch.no_grad():
            for layer, module in adapter.tables.items():
                total = torch.zeros_like(module.u_mean, dtype=torch.float64)
                for i in range(0, len(sample), 4096):
                    e = train.engram[int(layer)][sample[i : i + 4096]].to(device).float()
                    total += module.unit_value(e).double().sum(0)
                module.u_mean.copy_((total / len(sample)).float())
    print(json.dumps({"train_positions": len(train.valid), "dev_positions": len(dev.valid), "test_positions": len(test.valid),
                      "trainable_params": sum(p.numel() for p in adapter.parameters() if p.requires_grad)}), flush=True)

    named = [(n.rsplit(".", 1)[-1], p) for n, p in adapter.named_parameters() if p.requires_grad]
    value_params = [p for n, p in named if n in ("qn", "w_value")]
    gate_params = [p for n, p in named if n in ("p_h", "p_e")]
    other_params = [p for n, p in named if n in ("alpha", "s", "b")]
    assert len(value_params) + len(gate_params) + len(other_params) == len(named)
    groups = [{"params": other_params, "lr": args.lr}, {"params": gate_params, "lr": args.lr_gate or args.lr}]
    if value_params:
        groups.append({"params": value_params, "lr": args.lr_value})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    steps = int(args.epochs * len(train.valid) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)

    base_dev = evaluate(adapter, head, dev, device, args.batch, "base")["nll"]
    print(json.dumps({"step": 0, "dev_base_nll": round(base_dev, 5)}), flush=True)
    best, best_state, t0 = float("inf"), None, time.time()
    gen = torch.Generator().manual_seed(args.seed)
    perm = train.valid[torch.randperm(len(train.valid), generator=gen)]
    for step in range(1, steps + 1):
        lo = (step - 1) * args.batch % len(perm)
        idx = perm[lo : lo + args.batch]
        mismatch = None
        if args.train_rows == "mismatched":
            mismatch = train.valid[torch.randint(len(train.valid), (len(idx),), generator=gen)]
        x, e, keep, target = train.batch(idx, device, mismatch)
        loss = F.cross_entropy(head(adapter(x, e, keep)), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == steps:
            d = evaluate(adapter, head, dev, device, args.batch, "true")
            if d["nll"] < best:
                best = d["nll"]
                best_state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
            print(json.dumps({"step": step, "train_loss": round(float(loss), 4), "dev_nll": round(d["nll"], 5),
                              "dev_delta": round(d["nll"] - base_dev, 5), "mean_gate": d.get("mean_gate"),
                              "alpha": {k: round(float(m.alpha), 4) for k, m in adapter.tables.items()},
                              "min": round((time.time() - t0) / 60, 1)}), flush=True)

    def paired(a: torch.Tensor, b: torch.Tensor, corpus: Corpus) -> dict:
        """Mean of a - b per token, with a standard error over chunks (tokens of a chunk are not independent)."""
        diff = (a - b).double()
        chunk_id = corpus.valid // args.chunk
        _, inverse = torch.unique(chunk_id, return_inverse=True)
        n_chunks = int(inverse.max()) + 1
        sums = torch.zeros(n_chunks, dtype=torch.float64).index_add_(0, inverse, diff)
        counts = torch.zeros(n_chunks, dtype=torch.float64).index_add_(0, inverse, torch.ones_like(diff))
        # ratio estimator: mean = sum(sums) / sum(counts); linearized standard error over chunks
        mean = float(sums.sum() / counts.sum())
        resid = sums - mean * counts
        se = float(torch.sqrt(n_chunks / (n_chunks - 1) * (resid**2).sum()) / counts.sum())
        return {"mean": round(mean, 5), "se": round(se, 5), "chunks": n_chunks}

    adapter.load_state_dict(best_state)
    report = {"config": {k: v for k, v in vars(args).items() if k not in ("recipient", "donor_gguf", "donor_dir")}}
    kept_losses = {}
    for name, corpus in (("dev", dev), ("test", test)):
        base = evaluate(adapter, head, corpus, device, args.batch, "base")
        true = evaluate(adapter, head, corpus, device, args.batch, "true")
        mism = evaluate(adapter, head, corpus, device, args.batch, "mismatched")
        report[name] = {
            "tokens": base["tokens"],
            "base_nll": round(base["nll"], 5),
            "true_rows_nll": round(true["nll"], 5),
            "mismatched_rows_nll": round(mism["nll"], 5),
            "true_minus_base": round(true["nll"] - base["nll"], 5),
            "mismatched_minus_base": round(mism["nll"] - base["nll"], 5),
            "base_ppl": round(float(np.exp(base["nll"])), 4),
            "true_rows_ppl": round(float(np.exp(true["nll"])), 4),
            "true_minus_base_paired": paired(true["losses"], base["losses"], corpus),
            "true_minus_mismatched_paired": paired(true["losses"], mism["losses"], corpus),
            "mean_gate_true": true.get("mean_gate"),
            "mean_gate_mismatched": mism.get("mean_gate"),
        }
        kept_losses[name] = true["losses"].numpy()
    print(json.dumps(report, indent=2), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save({"state": best_state, "layers": args.layers, "rank": args.rank, "report": report}, args.out)
        # per-token losses with the true rows, to compare two adapters token by token
        np.savez(os.path.splitext(args.out)[0] + ".nll.npz", **kept_losses)


if __name__ == "__main__":
    main()
