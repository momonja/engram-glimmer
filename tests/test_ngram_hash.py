import pytest

from engram_glimmer.ngram_hash import DEAD, EngramHashSpec, NgramHashState, _is_prime, hash_rows


@pytest.fixture(scope="module")
def spec(donor_shard1):
    return EngramHashSpec.from_gguf(donor_shard1)


def test_is_prime():
    assert [n for n in range(30) if _is_prime(n)] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    assert _is_prime(16000057) and not _is_prime(16000059)


def test_spec_matches_reference_rules(spec):
    assert spec.layers == (1, 14)
    assert (spec.ngram_size, spec.heads_per_ngram, spec.cols_per_layer, spec.head_dim) == (4, 8, 24, 256)
    assert spec.total_rows == 768022850
    assert spec.offsets[1][0] == 384006168  # rows of the layer-1 table, per the official config
    assert spec.validate() == []
    assert spec.validate_multipliers_with_numpy()


def _normalize(text: str) -> str:
    """The official normalizer chain (NFKC, NFD, StripAccents, Lowercase, whitespace runs -> one
    space, Strip but keep a lone space), written with the standard library."""
    import re
    import unicodedata

    text = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    text = "".join(c for c in text if not unicodedata.category(c).startswith("M")).lower()
    text = re.sub(r"[ \t\r\n]+", " ", text)
    return text if text == " " else text.strip()


def test_token_map_matches_official_recipe(spec, donor_tokenizer_json):
    """Rebuild the compressed token map the way the official inference code does and compare it
    with the one stored in the GGUF."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(donor_tokenizer_json).compile()
    key_to_new, lookup = {}, []
    # ids run 0..129279; get_vocab_size(with_added_tokens=True) over-counts by 3 on this tokenizer
    for token_id in range(len(spec.token_map)):
        text = tok.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(token_id)
        else:
            key = _normalize(text) or text
        lookup.append(key_to_new.setdefault(key, len(key_to_new)))
    assert len(key_to_new) == spec.compressed_vocab_size
    assert tuple(lookup) == spec.token_map


def test_hash_rows_layout(spec):
    rows = hash_rows(spec, [10, 11, 12, 13], 0)
    assert len(rows) == 24
    for col, row in enumerate(rows):
        assert spec.offsets[0][col] <= row < spec.offsets[0][col] + spec.primes[0][col]
    # 2-gram heads only depend on the two most recent tokens
    other = hash_rows(spec, [10, 11, 99, 98], 0)
    assert rows[:8] == other[:8] and rows[8:] != other[8:]
    # layers hash differently and land in disjoint row ranges
    deep = hash_rows(spec, [10, 11, 12, 13], 1)
    assert min(deep) >= spec.offsets[1][0] > max(rows)


def test_padding_and_dead_tokens(spec):
    pad = spec.pad_id
    assert hash_rows(spec, [10], 0) == hash_rows(spec, [10, pad, pad, pad], 0)
    # look-back stops at a dead token: everything behind it is padding too
    assert hash_rows(spec, [10, 11, DEAD, 13], 0) == hash_rows(spec, [10, 11, pad, pad], 0)
    assert hash_rows(spec, [DEAD, 11, 12, 13], 0) is None


def test_streaming_state(spec):
    state = NgramHashState(spec, layer_indices=[0])
    ids = [5000, 6000, 7000, 8000, 9000]
    out = [state.push(t)[0] for t in ids]
    comp = [spec.token_map[t] for t in ids]
    assert out[0] == hash_rows(spec, [comp[0]], 0)
    assert out[4] == hash_rows(spec, [comp[4], comp[3], comp[2], comp[1]], 0)
    state.push(None)
    assert state.push(ids[0])[0] == hash_rows(spec, [comp[0]], 0)
