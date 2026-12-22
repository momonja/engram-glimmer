import numpy as np

from engram_glimmer.engram_table import EngramTable, dequantize_row, dequantize_rows_np


def test_layout_and_dequant(engram_file):
    with EngramTable(engram_file, cache_rows=4) as table:
        assert (table.head_dim, table.n_rows, table.row_bytes, table.type_name) == (256, 768022850, 144, "IQ4_NL")
        rows = [0, 123456, table.n_rows - 1, 0]
        raw = table.read_raw(rows)
        assert raw[0] == raw[3] and all(len(r) == 144 for r in raw)
        fast = table.read(rows)
        assert fast.shape == (4, 256) and fast.dtype == np.float32
        for i, r in enumerate(raw):
            np.testing.assert_allclose(fast[i], dequantize_row(r, table.ggml_type), rtol=1e-6)
        # trained rows are roughly unit variance
        assert 0.5 < float(fast.std()) < 2.0


def test_cache_is_bounded(engram_file):
    with EngramTable(engram_file, cache_rows=8, io_threads=4) as table:
        table.read_raw(list(range(1000, 1032)))
        assert table.cache_bytes == 8 * table.row_bytes
        before = table.stats["reads"]
        table.read_raw([1031, 1030])
        assert table.stats["reads"] == before


def test_q8_dequant_synthetic():
    import struct

    row = b"".join(struct.pack("<e32b", 0.5, *range(-16, 16)) for _ in range(8))
    out = dequantize_rows_np(row, 1, 8)
    assert out.shape == (1, 256)
    np.testing.assert_allclose(out[0, :32], [0.5 * v for v in range(-16, 16)])
    np.testing.assert_allclose(out[0], dequantize_row(row, 8))
