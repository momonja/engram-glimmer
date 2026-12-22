"""Recipient tokens in, Engram vectors out: bridge -> n-gram hash -> SSD rows."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .bridge import TokenBridge
from .engram_table import EngramTable
from .ngram_hash import EngramHashSpec, hash_rows

NO_ROW = -1


class EngramLookup:
    """Streaming look-up for one sequence.

    layer_indices picks which donor tables to use (0 = the layer-1 table, 1 = the layer-14 table).
    """

    def __init__(self, spec: EngramHashSpec, bridge: TokenBridge, layer_indices: Sequence[int] = (0, 1)):
        self.spec, self.bridge = spec, bridge
        self.layer_indices = tuple(layer_indices)

    def reset(self) -> None:
        self.bridge.reset()

    def push(self, token_id: int | None) -> np.ndarray:
        """Row ids for this position, int64 [layers, cols]; NO_ROW everywhere for a dead position."""
        out = np.full((len(self.layer_indices), self.spec.cols_per_layer), NO_ROW, dtype=np.int64)
        lookback = self.bridge.push(token_id)
        if lookback is not None:
            compressed = [self.spec.token_map[t] for t in lookback]
            for i, li in enumerate(self.layer_indices):
                out[i] = hash_rows(self.spec, compressed, li)
        return out

    def row_ids(self, token_ids: Iterable[int | None]) -> np.ndarray:
        """Row ids for a whole sequence from its start, int64 [positions, layers, cols]."""
        self.reset()
        return np.stack([self.push(t) for t in token_ids])


def fetch_vectors(table: EngramTable, row_ids: np.ndarray) -> np.ndarray:
    """float32 [..., head_dim] for an array of row ids; NO_ROW entries come back as zeros."""
    flat = row_ids.reshape(-1)
    live = flat != NO_ROW
    out = np.zeros((flat.size, table.head_dim), dtype=np.float32)
    if live.any():
        out[live] = table.read(flat[live].tolist())
    return out.reshape(*row_ids.shape, table.head_dim)
