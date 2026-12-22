"""The donor's Engram module for one layer, as in the official reference (inference/model.py).

Fetched rows -> wkv -> one key per hyper-connection copy plus a shared value; the gate is a
normalized dot product of the residual stream against the key, passed through a signed square root
and a sigmoid; the stream receives gate * value.
"""

from __future__ import annotations

import numpy as np

from .fp8 import decode_fp8_matrix
from .safetensors_io import load_tensor_bytes
from .weights import bf16_to_f32

NORM_EPS = 1e-20
CLAMP = 1e-6


class DonorEngram:
    def __init__(self, path: str, layer_id: int, dim: int = 5120, hc_mult: int = 4):
        prefix = f"layers.{layer_id}.engram."
        w, _, w_shape = load_tensor_bytes(path, prefix + "wkv.weight")
        s, _, s_shape = load_tensor_bytes(path, prefix + "wkv.scale")
        self.wkv = decode_fp8_matrix(w, s, w_shape, s_shape)  # [dim * (hc + 1), cols * head_dim]
        q, _, shape = load_tensor_bytes(path, prefix + "q_weight")
        k, _, _ = load_tensor_bytes(path, prefix + "k_weight")
        self.qk = bf16_to_f32(q, shape) * bf16_to_f32(k, shape)  # only ever used as a product
        self.dim, self.hc_mult = dim, hc_mult

    def key_value(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """rows: [n, cols, head_dim] -> key [n, hc, dim], value [n, dim]."""
        kv = rows.reshape(len(rows), -1) @ self.wkv.T
        key = kv[:, : self.hc_mult * self.dim].reshape(-1, self.hc_mult, self.dim)
        return key, kv[:, self.hc_mult * self.dim :]

    def gate(self, h: np.ndarray, key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """h, key: [n, hc, dim] -> (gate, dot), each [n, hc]."""
        rstd = 1 / np.sqrt((h**2).mean(-1) + NORM_EPS) / np.sqrt((key**2).mean(-1) + NORM_EPS)
        dot = (h * self.qk * key).sum(-1) * rstd * self.dim**-0.5
        signed_sqrt = np.copysign(np.sqrt(np.maximum(np.abs(dot), CLAMP)), dot)
        return 1 / (1 + np.exp(-signed_sqrt)), dot
