"""Token vocabularies as raw bytes, read from GGUF files.

Both models use a GPT-2 style byte-level BPE vocab: every token string is a sequence of characters
that each stand for one byte. Decoding that back to bytes makes tokens comparable across models.
"""

from __future__ import annotations

from dataclasses import dataclass

from .gguf_meta import read_header

TOKEN_TYPE_NORMAL = 1


def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's bytes_to_unicode()."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    chars = keep[:]
    extra = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(keep, chars)}


_DECODER = _byte_decoder()


def token_to_bytes(token: str) -> bytes | None:
    """Raw bytes of a byte-level token string, or None if it is not byte-level (special tokens)."""
    try:
        return bytes(_DECODER[c] for c in token)
    except KeyError:
        return None


@dataclass(frozen=True)
class Vocab:
    tokens: list[str]
    types: list[int]

    @classmethod
    def from_gguf(cls, path: str) -> "Vocab":
        kv = read_header(path).kv
        return cls(kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"])

    def normal_bytes(self) -> dict[bytes, int]:
        """bytes -> token id for every normal (non-special) byte-level token."""
        out: dict[bytes, int] = {}
        for i, (tok, typ) in enumerate(zip(self.tokens, self.types)):
            if typ != TOKEN_TYPE_NORMAL:
                continue
            raw = token_to_bytes(tok)
            if raw is not None:
                out.setdefault(raw, i)
        return out


def shared_tokens(a: Vocab, b: Vocab) -> list[tuple[int, int, bytes]]:
    """(id in a, id in b, bytes) for every byte-identical normal token."""
    b_map = b.normal_bytes()
    return [(ia, b_map[raw], raw) for raw, ia in a.normal_bytes().items() if raw in b_map]
