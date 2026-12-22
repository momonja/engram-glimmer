#!/usr/bin/env python3
"""Phase 0 go/no-go: can a single linear map carry donor vectors into the recipient's space?

Fits a ridge-regression map donor(5120) -> recipient(6656) on byte-identical shared tokens and
scores it on held-out shared tokens: the mapped donor vector must retrieve its own token among all
normal recipient tokens. Run for the input embedding and for the LM head.
"""

import argparse
import json

import numpy as np

from engram_glimmer.vocab import Vocab, shared_tokens
from engram_glimmer.weights import load_bf16, load_gguf_matrix


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """W minimizing |x W - y|^2 + lam * mean_diag(x'x) * |W|^2."""
    xtx = (x.T @ x).astype(np.float64)
    xtx[np.diag_indices_from(xtx)] += lam * np.trace(xtx) / len(xtx)
    return np.linalg.solve(xtx, (x.T @ y).astype(np.float64)).astype(np.float32)


def topk_accuracy(pred: np.ndarray, candidates: np.ndarray, target_idx: np.ndarray, ks=(1, 5), batch=1024) -> dict:
    cand = candidates / np.linalg.norm(candidates, axis=1, keepdims=True).clip(1e-8)
    hits = {k: 0 for k in ks}
    for i in range(0, len(pred), batch):
        p = pred[i : i + batch]
        sims = (p / np.linalg.norm(p, axis=1, keepdims=True).clip(1e-8)) @ cand.T
        top = np.argpartition(-sims, max(ks), axis=1)[:, : max(ks)]
        order = np.take_along_axis(-sims, top, axis=1).argsort(axis=1)
        top = np.take_along_axis(top, order, axis=1)
        for k in ks:
            hits[k] += int((top[:, :k] == target_idx[i : i + batch, None]).any(axis=1).sum())
    return {f"top{k}": round(100 * hits[k] / len(pred), 2) for k in ks}


def evaluate(name, donor, recipient, pairs, normal_ids, rng, holdout, lam, save):
    rec_ids, don_ids = pairs[:, 0], pairs[:, 1]
    perm = rng.permutation(len(pairs))
    test, train = perm[:holdout], perm[holdout:]
    mu_x, mu_y = donor[don_ids[train]].mean(0), recipient[rec_ids[train]].mean(0)
    x, y = donor[don_ids[train]] - mu_x, recipient[rec_ids[train]] - mu_y
    w = fit_ridge(x, y, lam)
    pred = (donor[don_ids[test]] - mu_x) @ w
    target = recipient[rec_ids[test]] - mu_y
    r2 = 1 - float(((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())
    position = {tid: i for i, tid in enumerate(normal_ids)}
    acc = topk_accuracy(pred, recipient[normal_ids] - mu_y, np.array([position[t] for t in rec_ids[test]]))
    # control: the same fit with donor rows shuffled must fail, or the score means nothing
    w_shuf = fit_ridge(x[rng.permutation(len(x))], y, lam)
    acc_shuf = topk_accuracy((donor[don_ids[test]] - mu_x) @ w_shuf, recipient[normal_ids] - mu_y,
                             np.array([position[t] for t in rec_ids[test]]))
    if save:
        np.savez(save, w=w, mu_x=mu_x, mu_y=mu_y)
    return {"space": name, "train": len(train), "heldout": len(test), "candidates": len(normal_ids),
            "heldout_r2": round(r2, 4), **acc, "shuffled_control_top1": acc_shuf["top1"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipient", required=True, help="Muse Glimmer GGUF")
    ap.add_argument("--donor-gguf", required=True, help="DeepSeek GGUF shard 1 (vocab)")
    ap.add_argument("--donor-embed", required=True, help="embed.safetensors")
    ap.add_argument("--donor-head", required=True, help="head.safetensors")
    ap.add_argument("--holdout", type=int, default=5000)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--save-prefix", help="save the fitted maps as <prefix>_embed.npz / _head.npz")
    args = ap.parse_args()

    rec_vocab, don_vocab = Vocab.from_gguf(args.recipient), Vocab.from_gguf(args.donor_gguf)
    pairs = np.array([(r, d) for r, d, _ in shared_tokens(rec_vocab, don_vocab)])
    normal_ids = np.array(sorted(rec_vocab.normal_bytes().values()))
    results = []
    for name, rec_tensor, don_path, don_tensor in (
        ("input_embedding", "token_embd.weight", args.donor_embed, "embed.weight"),
        ("lm_head", "output.weight", args.donor_head, "head.weight"),
    ):
        recipient = load_gguf_matrix(args.recipient, rec_tensor)
        donor = load_bf16(don_path, don_tensor)
        save = f"{args.save_prefix}_{name}.npz" if args.save_prefix else None
        results.append(evaluate(name, donor, recipient, pairs, normal_ids, np.random.default_rng(0),
                                args.holdout, args.ridge, save))
        print(json.dumps(results[-1]), flush=True)
        del recipient, donor


if __name__ == "__main__":
    main()
