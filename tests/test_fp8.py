import numpy as np

from engram_glimmer.fp8 import E4M3, E8M0, decode_fp8_matrix


def test_e4m3_values():
    assert E4M3[0x00] == 0 and E4M3[0x38] == 1.0 and E4M3[0xB8] == -1.0
    assert E4M3[0x7E] == 448.0  # largest finite value
    assert E4M3[0x01] == 2.0**-9  # smallest subnormal
    assert np.isnan(E4M3[0x7F])


def test_e8m0_values():
    assert E8M0[127] == 1.0 and E8M0[128] == 2.0 and E8M0[126] == 0.5


def test_block_scales():
    weight = bytes([0x38]) * (64 * 33)  # all ones, [64, 33]
    scale = bytes([127, 128, 126, 129])  # [2, 2] blocks
    m = decode_fp8_matrix(weight, scale, (64, 33), (2, 2))
    assert m[0, 0] == 1 and m[0, 32] == 2 and m[32, 0] == 0.5 and m[63, 32] == 4
