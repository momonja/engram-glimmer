"""Decode the donor's FP8 weights: E4M3 values with one E8M0 (power-of-two) scale per block."""

from __future__ import annotations

import numpy as np


def _e4m3_table() -> np.ndarray:
    """float8_e4m3fn: 1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinities."""
    out = np.empty(256, dtype=np.float32)
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exp, man = (byte >> 3) & 0xF, byte & 0x7
        if exp == 0:
            value = man / 8 * 2.0**-6
        elif exp == 15 and man == 7:
            value = float("nan")
        else:
            value = (1 + man / 8) * 2.0 ** (exp - 7)
        out[byte] = sign * value
    return out


E4M3 = _e4m3_table()
# float8_e8m0fnu: unsigned, exponent only
E8M0 = np.array([2.0 ** (e - 127) for e in range(255)] + [float("nan")], dtype=np.float32)


def decode_fp8_matrix(weight: bytes, scale: bytes, shape, scale_shape, block: int = 32) -> np.ndarray:
    """[out, in] float32 from E4M3 bytes and a [ceil(out/block), ceil(in/block)] E8M0 scale grid."""
    w = E4M3[np.frombuffer(weight, dtype=np.uint8)].reshape(shape)
    s = E8M0[np.frombuffer(scale, dtype=np.uint8)].reshape(scale_shape)
    s = np.repeat(np.repeat(s, block, axis=0), block, axis=1)[: shape[0], : shape[1]]
    return w * s


def decode_fp8_rows(weight: bytes, scale: bytes, n_rows: int, block: int = 32) -> np.ndarray:
    """Table rows: [n_rows, dim] E4M3 with a [n_rows, dim/block] E8M0 scale."""
    w = E4M3[np.frombuffer(weight, dtype=np.uint8)].reshape(n_rows, -1)
    s = E8M0[np.frombuffer(scale, dtype=np.uint8)].reshape(n_rows, -1)
    return w * np.repeat(s, block, axis=1)
