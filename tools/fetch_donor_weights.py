#!/usr/bin/env python3
"""Fetch only the donor (DeepSeek-V4.1) weights the graft needs, by HTTP range requests.

About 3 GB instead of the 510 GB checkpoint: the Engram consumer weights (wkv, q_weight, k_weight)
of each Engram layer, plus the token embedding and LM head used to align the two models.
"""

import argparse
import os

from engram_glimmer.safetensors_io import fetch_tensors

REPO = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/"
ENGRAM_PARTS = ("q_weight", "k_weight", "wkv.weight", "wkv.scale")
JOBS = {
    "engram_layer1.safetensors": ("model-00047-of-00048", [f"layers.1.engram.{p}" for p in ENGRAM_PARTS]),
    "engram_layer14.safetensors": ("model-00048-of-00048", [f"layers.14.engram.{p}" for p in ENGRAM_PARTS]),
    "embed.safetensors": ("model-00002-of-00048", ["embed.weight"]),
    "head.safetensors": ("model-00043-of-00048", ["head.weight", "norm.weight"]),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    ap.add_argument("--only", nargs="*", choices=sorted(JOBS), help="fetch just these files")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for out_name, (shard, names) in JOBS.items():
        if args.only and out_name not in args.only:
            continue
        out_path = os.path.join(args.out_dir, out_name)
        if os.path.exists(out_path):
            print("have", out_path)
            continue
        tmp = out_path + ".part"
        header = fetch_tensors(REPO + shard + ".safetensors", names, tmp)
        os.replace(tmp, out_path)
        print("wrote", out_path, {k: v["shape"] for k, v in header.items()})


if __name__ == "__main__":
    main()
