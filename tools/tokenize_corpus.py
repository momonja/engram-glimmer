#!/usr/bin/env python3
"""Tokenize text files with the recipient vocab into raw int32 token files."""

import argparse
import os

import numpy as np

from engram_glimmer.llama_tools import tokenize_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--llama-tokenize", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("text", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.text:
        ids = np.asarray(tokenize_file(args.llama_tokenize, args.recipient, path), dtype="<i4")
        out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + ".i32")
        ids.tofile(out)
        print(out, len(ids), "tokens")


if __name__ == "__main__":
    main()
