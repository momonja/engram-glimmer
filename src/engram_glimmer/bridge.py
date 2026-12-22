"""Bridge from the recipient's token stream to the donor's n-gram look-back.

The Engram table is keyed by n-grams of *donor* tokens. The recipient (Muse Glimmer) tokenizes the
same text differently, so at every recipient position the text generated so far is re-tokenized
with the donor tokenizer and its last few tokens become the look-back for the hash.

Rules:
* The result at a position depends only on tokens up to that position (causal), so prefill and
  decode agree and KV-cache reuse stays valid.
* A control or image token is a dead position: no look-up there, and no n-gram spans it.
* A position that ends in the middle of a UTF-8 character gets no look-up (the text is not a
  string yet); the character still becomes part of later n-grams.
* Only a trailing window of the text is re-tokenized. The window doubles until the last tokens stop
  changing; `reference_lookbacks` re-tokenizes everything and is what the window is tested against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .vocab import TOKEN_TYPE_NORMAL, Vocab, token_to_bytes


TOKEN_TYPE_USER_DEFINED = 4


class DonorTokenizer:
    """The donor's tokenizer, set up to tokenize exactly like llama.cpp does with parse_special
    off: plain BPE, where only the few user-defined tokens (e.g. `<think>`) are still matched as
    whole tokens and control tokens are never produced from text. The C++ runtime will tokenize
    with llama.cpp, so training data prepared here must agree with it token for token.
    """

    def __init__(self, tokenizer_json: str, donor_gguf: str):
        import json

        from tokenizers import Tokenizer

        vocab = Vocab.from_gguf(donor_gguf)
        self.byte_len = [len(token_to_bytes(t) or t.encode("utf-8")) for t in vocab.tokens]
        user_defined = {i for i, typ in enumerate(vocab.types) if typ == TOKEN_TYPE_USER_DEFINED}
        with open(tokenizer_json, encoding="utf-8") as f:
            spec = json.load(f)
        kept = [a for a in spec["added_tokens"] if a["id"] in user_defined]
        spec["added_tokens"] = kept
        self._tok = Tokenizer.from_str(json.dumps(spec)).compile()
        # rebuilding the tokenizer renumbers the kept added tokens; map them back to their real ids
        self._remap = {self._tok.token_to_id(a["content"]): a["id"] for a in kept}
        self._remap = {k: v for k, v in self._remap.items() if k != v}

    def encode(self, text: str) -> list[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if self._remap:
            remap = self._remap
            ids = [remap.get(t, t) for t in ids]
        return ids


def recipient_token_bytes(recipient_gguf: str) -> list[bytes | None]:
    """Bytes of every recipient token; None for control tokens."""
    vocab = Vocab.from_gguf(recipient_gguf)
    return [token_to_bytes(t) if typ == TOKEN_TYPE_NORMAL else None for t, typ in zip(vocab.tokens, vocab.types)]


def _incomplete_utf8_tail(buf: bytes | bytearray) -> bool:
    """True when buf ends inside a multi-byte character."""
    for back in range(1, min(4, len(buf)) + 1):
        b = buf[-back]
        if b & 0xC0 == 0x80:
            continue  # continuation byte, keep looking for the lead byte
        if b < 0x80:
            return False
        need = 2 if b & 0xE0 == 0xC0 else 3 if b & 0xF0 == 0xE0 else 4 if b & 0xF8 == 0xF0 else 1
        return back < need
    return False


@dataclass
class BridgeStats:
    positions: int = 0
    dead: int = 0
    partial_utf8: int = 0
    encodes: int = 0
    capped: int = 0  # window hit its limit before the tail settled
    window_bytes: int = 0

    def as_dict(self) -> dict:
        live = max(1, self.positions - self.dead - self.partial_utf8)
        return {
            "positions": self.positions,
            "dead": self.dead,
            "partial_utf8": self.partial_utf8,
            "capped": self.capped,
            "encodes_per_lookup": round(self.encodes / live, 2),
            "window_bytes_per_lookup": round(self.window_bytes / live, 1),
        }


@dataclass
class TokenBridge:
    recipient_bytes: Sequence[bytes | None]
    donor: DonorTokenizer
    ngram_size: int = 4
    first_window: int = 32
    max_window: int = 1024
    stats: BridgeStats = field(default_factory=BridgeStats)

    def __post_init__(self):
        self._buf = bytearray()
        self._truncated = False

    def reset(self) -> None:
        self._buf.clear()
        self._truncated = False

    def push(self, token_id: int | None) -> list[int] | None:
        """Feed one recipient token (None = image token).

        Returns the donor look-back, most recent first (up to ngram_size ids), or None when this
        position gets no look-up.
        """
        self.stats.positions += 1
        raw = None if token_id is None else self.recipient_bytes[token_id]
        if raw is None:
            self.reset()
            self.stats.dead += 1
            return None
        self._buf += raw
        if len(self._buf) > 4 * self.max_window:
            cut = len(self._buf) - 2 * self.max_window
            while self._buf[cut] & 0xC0 == 0x80:
                cut += 1
            del self._buf[:cut]
            self._truncated = True
        if _incomplete_utf8_tail(self._buf):
            self.stats.partial_utf8 += 1
            return None
        return self._tail()

    def _signature(self, ids: list[int]) -> tuple:
        tail = ids[-self.ngram_size :]
        return tuple((t, self.donor.byte_len[t]) for t in tail)

    def _tail(self) -> list[int]:
        buf, n = self._buf, len(self._buf)
        window, previous = self.first_window, None
        while True:
            start = max(0, n - window)
            while start > 0 and buf[start] & 0xC0 == 0x80:
                start -= 1
            ids = self.donor.encode(buf[start:].decode("utf-8", "replace"))
            self.stats.encodes += 1
            self.stats.window_bytes += n - start
            signature = self._signature(ids)
            whole = start == 0
            if whole and not self._truncated:
                break  # everything since the last break was tokenized: exact
            # settled: a window twice as long gives the same last tokens, and they do not touch
            # the first token of the window (whose left edge is arbitrary)
            if previous == signature and len(ids) > self.ngram_size:
                break
            if whole or window >= self.max_window:
                self.stats.capped += 1
                break
            previous, window = signature, window * 2
        return [t for t, _ in reversed(signature)]


def reference_lookbacks(
    token_ids: Iterable[int | None], recipient_bytes: Sequence[bytes | None], donor: DonorTokenizer, ngram_size: int = 4
) -> list[list[int] | None]:
    """The definition, without windows: re-tokenize all text since the last break at every position."""
    out: list[list[int] | None] = []
    buf = bytearray()
    for token_id in token_ids:
        raw = None if token_id is None else recipient_bytes[token_id]
        if raw is None:
            buf.clear()
            out.append(None)
            continue
        buf += raw
        if _incomplete_utf8_tail(buf):
            out.append(None)
            continue
        ids = donor.encode(buf.decode("utf-8", "replace"))
        out.append(ids[-ngram_size:][::-1])
    return out
