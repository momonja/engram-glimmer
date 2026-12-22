import os
import random

import numpy as np
import pytest

from engram_glimmer.bridge import TokenBridge, _incomplete_utf8_tail, reference_lookbacks
from engram_glimmer.ngram_hash import EngramHashSpec
from engram_glimmer.pipeline import NO_ROW, EngramLookup, fetch_vectors

HERE = os.path.dirname(__file__)
TEXT = (
    open(os.path.join(HERE, "..", "samples", "ja.txt"), encoding="utf-8").read()
    + "\nThe quick brown fox jumps over the lazy dog. In 1969, Apollo 11 landed on the Moon.\n"
    + "for (int i = 0; i < n_tokens; ++i) { printf(\"%d\\n\", tokens[i]); }  // naïve café 😀\n"
)


def random_pieces(text: str, rnd: random.Random, max_len: int = 7) -> list[bytes]:
    """Cut the text's bytes at random places, including inside characters."""
    raw, out, i = text.encode("utf-8"), [], 0
    while i < len(raw):
        n = rnd.randint(1, max_len)
        out.append(raw[i : i + n])
        i += n
    return out


def test_incomplete_utf8_tail():
    assert not _incomplete_utf8_tail(b"") and not _incomplete_utf8_tail(b"abc")
    full = "あ😀".encode()
    assert not _incomplete_utf8_tail(full)
    for cut in (1, 2, 4, 5, 6):
        assert _incomplete_utf8_tail(full[:cut])
    assert not _incomplete_utf8_tail(full[:3])


def test_donor_tokenizer_matches_llama_cpp_rules(donor_tokenizer):
    # user-defined tokens are matched as whole tokens, with their real ids
    assert 128821 in donor_tokenizer.encode("a <think> b")
    # control-token strings are plain text
    ids = donor_tokenizer.encode("x <｜User｜> y <｜begin▁of▁sentence｜>")
    assert all(t < 128000 for t in ids)
    # byte lengths add up to the text
    text = "東京都は日本の首都です。Hello <think>"
    assert sum(donor_tokenizer.byte_len[t] for t in donor_tokenizer.encode(text)) == len(text.encode())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_windowed_bridge_equals_reference(donor_tokenizer, seed):
    pieces = random_pieces(TEXT, random.Random(seed))
    vocab = list(dict.fromkeys(pieces))
    ids = [vocab.index(p) for p in pieces]
    bridge = TokenBridge(vocab, donor_tokenizer, first_window=16)
    got = [bridge.push(t) for t in ids]
    want = reference_lookbacks(ids, vocab, donor_tokenizer)
    assert got == want
    assert bridge.stats.capped == 0
    assert bridge.stats.partial_utf8 == sum(w is None for w in want) > 0
    assert all(len(w) <= 4 for w in want if w is not None)


def test_control_token_breaks_history(donor_tokenizer):
    vocab = [b"Tokyo", b" is", b" the", b" capital", None]
    bridge = TokenBridge(vocab, donor_tokenizer)
    first = [bridge.push(t) for t in (0, 1, 2, 3)]
    assert bridge.push(4) is None and bridge.stats.dead == 1
    again = [bridge.push(t) for t in (0, 1, 2, 3)]
    assert first == again  # nothing before the control token leaks into later n-grams
    assert len(first[0]) == 1 and len(first[3]) == 4


def test_long_text_without_breaks_stays_bounded(donor_tokenizer):
    vocab = [("あいうえおかきくけこ" * 3).encode()]
    bridge = TokenBridge(vocab, donor_tokenizer, max_window=128)
    for _ in range(100):
        assert bridge.push(0) is not None
    assert len(bridge._buf) <= 4 * 128 + len(vocab[0])


def test_lookup_rows_and_vectors(donor_tokenizer, donor_shard1, engram_file):
    from engram_glimmer.engram_table import EngramTable

    spec = EngramHashSpec.from_gguf(donor_shard1)
    vocab = ["日本の".encode(), "首都".encode(), "は".encode(), "東京".encode(), b"\xe3", None]
    lookup = EngramLookup(spec, TokenBridge(vocab, donor_tokenizer))
    rows = lookup.row_ids([0, 1, 2, 3, 4, 5, 3])
    assert rows.shape == (7, 2, 24)
    assert (rows[4] == NO_ROW).all() and (rows[5] == NO_ROW).all()  # partial character, control token
    assert (rows[[0, 1, 2, 3, 6]] != NO_ROW).all()
    assert rows[:, 0].max() < spec.offsets[1][0] <= rows[[0, 1, 2, 3, 6], 1].min()
    # the same text gives the same rows however the recipient cuts it into tokens
    other = EngramLookup(spec, TokenBridge(["日本".encode(), "の首都は東京".encode()], donor_tokenizer))
    assert (other.row_ids([0, 1])[1] == rows[3]).all()
    with EngramTable(engram_file) as table:
        vecs = fetch_vectors(table, rows)
    assert vecs.shape == (7, 2, 24, 256)
    assert not vecs[4].any() and vecs[3].any()
