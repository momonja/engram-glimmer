#!/usr/bin/env python3
"""Export a trained graft adapter as a GGUF shard for the llama.cpp branch (give it with --shard).

The scalars are folded into the matrices (see engram_glimmer.adapter.runtime_tensors), so the
runtime only needs matrix products:

    engram_graft.<layer>.value.weight     W_value                     [donor_dim, 6144]
    engram_graft.<layer>.readout.weight   alpha * Qn                  [recipient_dim, donor_dim]
    engram_graft.<layer>.readout.bias     -alpha * Qn u_mean          [recipient_dim]  (only when centered)
    engram_graft.<layer>.gate_h.weight    s / sqrt(rank) * P_h        [rank, recipient_dim]
    engram_graft.<layer>.gate_e.weight    P_e                         [rank, 6144]
    engram_graft.<layer>.gate_b.weight    b                           [1]
"""

import argparse
import os
import sys

import numpy as np

from engram_glimmer.adapter import load_adapter, runtime_tensors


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

    adapter, _ = load_adapter(args.adapter)
    dtype = np.float16 if args.type == "f16" else np.float32

    writer = gguf.GGUFWriter(args.out, args.arch)
    writer.add_string("general.type", "adapter")
    writer.add_string("general.name", "Engram graft adapter")
    for layer, module in adapter.tables.items():
        for name, array in runtime_tensors(module).items():
            # the matrices in the chosen type, the two small vectors always in float32
            array = array.astype(dtype if array.ndim == 2 else np.float32)
            writer.add_tensor(f"engram_graft.{layer}.{name}", np.ascontiguousarray(array))
        print(f"layer {layer}: alpha {float(module.alpha):.4f}, s {float(module.s):.4f}, b {float(module.b):.4f}, "
              f"rank {module.rank}, centered {bool(module.u_mean.abs().sum() > 0)}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
