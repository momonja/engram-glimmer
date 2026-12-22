"""N-gram hash row ids for the DeepSeek-V4.1 Engram table.

Follows the official reference (deepseek-ai/DeepSeek-V4.1-Flash-1214, inference/engram.py, MIT):

* token ids are first mapped through the compressed token map;
* a position is hashed with the `ngram_size - 1` tokens before it; look-back stops at the start of
  the sequence and at any dead token (image span), and blocked slots are filled with the pad id;
* rolling = t0*m0, then for i = 1..ngram_size-1: rolling ^= t_i*m_i and the (i+1)-gram lands in
  `heads_per_ngram` buckets, row = rolling % prime + offset.

All hash constants come from the GGUF metadata of the donor model (shard 1), where the head offsets
are already global row numbers into the concatenated `per_layer_token_embd.weight` table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .gguf_meta import read_header

DEAD = -1  # a token that takes no part in any n-gram (image span)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin, exact for n < 3.3e24."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


@dataclass(frozen=True)
class EngramHashSpec:
    layers: tuple[int, ...]  # donor layer ids that own a table, e.g. (1, 14)
    ngram_size: int  # longest n-gram, e.g. 4 -> 2-, 3- and 4-grams
    heads_per_ngram: int
    multipliers: tuple[tuple[int, ...], ...]  # [layer][lookback]
    primes: tuple[tuple[int, ...], ...]  # [layer][col], col = (n - 2) * heads + head
    offsets: tuple[tuple[int, ...], ...]  # [layer][col], global row offsets
    pad_id: int  # already compressed
    compressed_vocab_size: int
    token_map: tuple[int, ...]  # donor token id -> compressed id
    head_dim: int
    bucket_start: int  # primes are searched upward from here

    @property
    def cols_per_layer(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def total_rows(self) -> int:
        return self.offsets[-1][-1] + self.primes[-1][-1]

    @classmethod
    def from_gguf(cls, path: str, arch: str = "deepseek41") -> "EngramHashSpec":
        kv = read_header(path).kv
        layers = tuple(kv[f"{arch}.ple.layers"])
        ngram_size = kv[f"{arch}.ple.ngram_size"]
        heads = kv[f"{arch}.ple.heads_per_ngram"]
        cols = (ngram_size - 1) * heads
        mult = kv[f"{arch}.ple.layer_multipliers"]
        primes = kv[f"{arch}.ple.head_vocab_sizes"]
        offsets = kv[f"{arch}.ple.head_offsets"]
        token_map = tuple(kv[f"{arch}.engram.token_map"])
        n = len(layers)
        assert len(mult) == n * ngram_size and len(primes) == len(offsets) == n * cols
        return cls(
            layers=layers,
            ngram_size=ngram_size,
            heads_per_ngram=heads,
            multipliers=tuple(tuple(mult[i * ngram_size : (i + 1) * ngram_size]) for i in range(n)),
            primes=tuple(tuple(primes[i * cols : (i + 1) * cols]) for i in range(n)),
            offsets=tuple(tuple(offsets[i * cols : (i + 1) * cols]) for i in range(n)),
            pad_id=token_map[kv[f"{arch}.engram.pad_token_id"]],
            compressed_vocab_size=kv[f"{arch}.engram.compressed_vocab_size"],
            token_map=token_map,
            head_dim=kv[f"{arch}.embedding_length_per_layer_input"],
            bucket_start=kv[f"{arch}.engram.vocab_size"],
        )

    def validate(self) -> list[str]:
        """Check the metadata against the rules of the reference implementation. Returns problems."""
        problems = []
        flat_primes = [p for layer in self.primes for p in layer]
        flat_offsets = [o for layer in self.offsets for o in layer]
        # primes: consecutive, never reused, each run of `heads` restarts at bucket_start
        seen: set[int] = set()
        expected = []
        for _ in range(len(self.layers) * (self.ngram_size - 1)):
            current = self.bucket_start - 1
            for _ in range(self.heads_per_ngram):
                current += 1
                while not _is_prime(current) or current in seen:
                    current += 1
                seen.add(current)
                expected.append(current)
        if expected != flat_primes:
            problems.append("head sizes are not the expected prime sequence")
        running = 0
        for off, prime in zip(flat_offsets, flat_primes):
            if off != running:
                problems.append(f"offset {off} != cumulative {running}")
                break
            running += prime
        if max(self.token_map) + 1 != self.compressed_vocab_size:
            problems.append("token map does not cover the compressed vocab")
        int64_max = (1 << 63) - 1
        bound = int64_max // self.compressed_vocab_size  # multipliers are odd and below this
        for layer in self.multipliers:
            for m in layer:
                if m % 2 == 0 or m >= bound:
                    problems.append(f"multiplier {m} is even or can overflow int64")
        return problems

    def validate_multipliers_with_numpy(self) -> bool:
        """Reproduce the multipliers from the reference RNG recipe (needs numpy)."""
        import numpy as np

        bound = max(1, (np.iinfo(np.int64).max // self.compressed_vocab_size) // 2)
        for layer_id, got in zip(self.layers, self.multipliers):
            rng = np.random.default_rng(10007 * layer_id)
            want = rng.integers(low=0, high=bound, size=(self.ngram_size,), dtype=np.int64) * 2 + 1
            if tuple(int(v) for v in want) != got:
                return False
        return True


def hash_rows(spec: EngramHashSpec, lookback: Sequence[int], layer_index: int) -> list[int] | None:
    """Row ids for one position.

    lookback: compressed ids, most recent first: [token at t, t-1, t-2, ...]; shorter than
    ngram_size near the start of the sequence; DEAD marks image tokens.
    Returns `cols_per_layer` global row ids, or None when the position itself is dead (the gate is
    shut there, so nothing has to be fetched).
    """
    if not lookback or lookback[0] == DEAD:
        return None
    mult = spec.multipliers[layer_index]
    primes, offsets = spec.primes[layer_index], spec.offsets[layer_index]
    heads = spec.heads_per_ngram
    blocked = False
    rows: list[int] = []
    rolling = 0
    for shift in range(spec.ngram_size):
        if shift >= len(lookback) or lookback[shift] == DEAD:
            blocked = True
        token = spec.pad_id if blocked else lookback[shift]
        product = token * mult[shift]
        rolling = product if shift == 0 else rolling ^ product
        if shift >= 1:
            base = (shift - 1) * heads
            for h in range(heads):
                rows.append(rolling % primes[base + h] + offsets[base + h])
    return rows


class NgramHashState:
    """Streaming version: feed donor token ids one at a time, get row ids for each position."""

    def __init__(self, spec: EngramHashSpec, layer_indices: Sequence[int] | None = None):
        self.spec = spec
        self.layer_indices = tuple(range(len(spec.layers)) if layer_indices is None else layer_indices)
        self._history: list[int] = []

    def reset(self) -> None:
        self._history.clear()

    def push(self, donor_token_id: int | None) -> list[list[int] | None]:
        """donor_token_id None = dead position (image token). Returns row ids per configured layer."""
        compressed = DEAD if donor_token_id is None else self.spec.token_map[donor_token_id]
        self._history.append(compressed)
        if len(self._history) > self.spec.ngram_size:
            del self._history[0]
        lookback = self._history[::-1]
        return [hash_rows(self.spec, lookback, li) for li in self.layer_indices]
