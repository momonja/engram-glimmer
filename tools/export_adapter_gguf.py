#!/usr/bin/env python3
"""Export a trained graft adapter as a GGUF shard for the llama.cpp branch (give it with --shard).

The scalars are folded into the matrices, so the runtime only needs matrix products:

    engram_graft.<layer>.value.weight     W_value                     [donor_dim, 6144]
    engram_graft.<layer>.readout.weight   alpha * Qn                  [recipient_dim, donor_dim]
    engram_graft.<layer>.gate_h.weight    s / sqrt(rank) * P_h        [rank, recipient_dim]
    engram_graft.<layer>.gate_e.weight    P_e                         [rank, 6144]
    engram_graft.<layer>.gate_b.weight    b                           [1]
"""

import argparse
import os
import sys

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapter", help="adapter .pt written by train_adapter.py")
    ap.add_argument("out", help="GGUF to write")
    ap.add_argument("--gguf-py", default=os.path.expanduser("~/develop/llama.cpp/gguf-py"))
    ap.add_argument("--type", choices=["f16", "f32"], default="f16", help="type of the matrices")
    ap.add_argument("--arch", default="muse-glimmer")
    args = ap.parse_args()

    sys.path.insert(0, args.gguf_py)
    import gguf

    saved = torch.load(args.adapter, map_location="cpu")
    state, rank = saved["state"], saved["rank"]
    dtype = np.float16 if args.type == "f16" else np.float32

    writer = gguf.GGUFWriter(args.out, args.arch)
    writer.add_string("general.type", "adapter")
    writer.add_string("general.name", "Engram graft adapter")
    for layer in saved["layers"]:
        get = lambda name: state[f"tables.{layer}.{name}"].float().numpy()
        alpha, s, b = (float(get(n)) for n in ("alpha", "s", "b"))
        tensors = {
            "value": get("w_value"),
            "readout": get("qn") * alpha,
            "gate_h": get("p_h") * (s / rank**0.5),
            "gate_e": get("p_e"),
        }
        for name, array in tensors.items():
            writer.add_tensor(f"engram_graft.{layer}.{name}.weight", np.ascontiguousarray(array.astype(dtype)))
        writer.add_tensor(f"engram_graft.{layer}.gate_b.weight", np.array([b], dtype=np.float32))
        print(f"layer {layer}: alpha {alpha:.4f}, s {s:.4f}, b {b:.4f}, rank {rank}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
