#!/usr/bin/env python3
"""Measure the token bridge on real text.

* exact: the windowed bridge gives the same look-back as re-tokenizing everything (must be ~100%).
* native@k: the last k donor tokens at this position are exactly what the donor tokenizer produces
  for the full text at this byte offset, i.e. the k-gram is one the donor itself would have looked
  up on this text. Positions that are not native end inside a donor token.
* tokenizer parity: llama.cpp's donor tokenizer against the official tokenizer.json.
"""

import argparse
import json
import time

from engram_glimmer.bridge import DonorTokenizer, TokenBridge, recipient_token_bytes, reference_lookbacks
from engram_glimmer.llama_tools import tokenize_file


def measure(name, ids, rec_bytes, donor, chunk_tokens, n_chunks):
    step = max(chunk_tokens, len(ids) // n_chunks)
    chunks = [ids[i : i + chunk_tokens] for i in range(0, len(ids) - chunk_tokens + 1, step)][:n_chunks]
    # a chunk must not start in the middle of a character
    chunks = [c[next(i for i, t in enumerate(c) if rec_bytes[t] is None or rec_bytes[t][0] & 0xC0 != 0x80) :] for c in chunks]
    bridge = TokenBridge(rec_bytes, donor)
    live = exact = 0
    native = {2: 0, 3: 0, 4: 0}
    elapsed = 0.0
    for chunk in chunks:
        bridge.reset()
        t = time.perf_counter()
        got = [bridge.push(tok) for tok in chunk]
        elapsed += time.perf_counter() - t
        ref = reference_lookbacks(chunk, rec_bytes, donor)
        # native boundaries are judged per stretch of text between dead (control) tokens
        segment_of, full_by_segment, text = [], [], bytearray()
        for tok in chunk + [None]:
            raw = None if tok is None else rec_bytes[tok]
            if raw is None:
                full = donor.encode(text.decode("utf-8", "replace"))
                end_index, pos = {}, 0
                for i, d in enumerate(full):
                    pos += donor.byte_len[d]
                    end_index[pos] = i
                full_by_segment.append((full, end_index))
                text = bytearray()
            else:
                text += raw
            segment_of.append(len(full_by_segment) - (raw is None))
        offset = 0
        for tok, g, r, seg in zip(chunk, got, ref, segment_of):
            if rec_bytes[tok] is None:
                offset = 0
                assert g is None and r is None
                continue
            offset += len(rec_bytes[tok])
            if r is None:
                assert g is None
                continue
            live += 1
            exact += g == r
            full, end_index = full_by_segment[seg]
            i = end_index.get(offset)
            if i is not None:
                for k in native:
                    native[k] += full[max(0, i - k + 1) : i + 1][::-1] == r[:k]
    return {
        "corpus": name,
        "chunks": len(chunks),
        **bridge.stats.as_dict(),
        "exact_pct": round(100 * exact / live, 3),
        **{f"native@{k}_pct": round(100 * v / live, 2) for k, v in native.items()},
        "lookups_per_sec": round(live / elapsed),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--donor-gguf", required=True, help="vocab-only donor GGUF")
    ap.add_argument("--donor-tokenizer", required=True)
    ap.add_argument("--llama-tokenize", required=True)
    ap.add_argument("--text", nargs="+", required=True)
    ap.add_argument("--chunk-tokens", type=int, default=1500)
    ap.add_argument("--chunks", type=int, default=12)
    args = ap.parse_args()

    rec_bytes = recipient_token_bytes(args.recipient)
    donor = DonorTokenizer(args.donor_tokenizer, args.donor_gguf)
    for path in args.text:
        ids = tokenize_file(args.llama_tokenize, args.recipient, path)
        result = measure(path.split("/")[-1], ids, rec_bytes, donor, args.chunk_tokens, args.chunks)
        ours = donor.encode(open(path, encoding="utf-8").read())
        theirs = tokenize_file(args.llama_tokenize, args.donor_gguf, path)
        result["donor_tokens"] = len(ours)
        result["recipient_tokens"] = len(ids)
        result["llama_cpp_donor_tokenizer_parity"] = ours == theirs
        if ours != theirs:
            first = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
            result["parity_first_diff"] = {"index": first, "official": ours[first : first + 5], "llama_cpp": theirs[first : first + 5]}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
