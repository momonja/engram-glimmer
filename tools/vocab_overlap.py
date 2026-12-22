#!/usr/bin/env python3
"""Count byte-identical tokens between the recipient (Muse Glimmer) and donor (DeepSeek) vocabs.

These shared tokens are the anchors for fitting the donor -> recipient linear map.
"""

import argparse
import json

from engram_glimmer.ngram_hash import EngramHashSpec
from engram_glimmer.vocab import Vocab, shared_tokens


def script_of(raw: bytes) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "partial_utf8"
    if all(ord(c) < 128 for c in text):
        return "ascii"
    if any("\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff" for c in text):
        return "cjk_kana"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipient", required=True, help="Muse Glimmer GGUF")
    ap.add_argument("--donor", required=True, help="DeepSeek GGUF shard 1")
    ap.add_argument("--out", help="write shared (recipient_id, donor_id) pairs as JSON")
    args = ap.parse_args()

    recipient, donor = Vocab.from_gguf(args.recipient), Vocab.from_gguf(args.donor)
    spec = EngramHashSpec.from_gguf(args.donor)
    pairs = shared_tokens(recipient, donor)
    by_script: dict[str, int] = {}
    for _, _, raw in pairs:
        by_script[script_of(raw)] = by_script.get(script_of(raw), 0) + 1
    n_rec, n_don = len(recipient.normal_bytes()), len(donor.normal_bytes())
    report = {
        "recipient_tokens": len(recipient.tokens),
        "recipient_normal_tokens": n_rec,
        "donor_tokens": len(donor.tokens),
        "donor_normal_tokens": n_don,
        "shared_byte_identical": len(pairs),
        "shared_pct_of_recipient": round(100 * len(pairs) / n_rec, 2),
        "shared_pct_of_donor": round(100 * len(pairs) / n_don, 2),
        "shared_by_script": dict(sorted(by_script.items(), key=lambda kv: -kv[1])),
        "shared_distinct_compressed_ids": len({spec.token_map[d] for _, d, _ in pairs}),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w") as f:
            json.dump([[r, d] for r, d, _ in pairs], f)


if __name__ == "__main__":
    main()
