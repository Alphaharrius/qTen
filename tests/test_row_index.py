"""Unit tests for zero-dependency vectorized integer row indexing."""

from __future__ import annotations

import numpy as np

from qten._row_index import _RowIndex, pack_int_rows


def test_pack_int_rows_rejects_additive_overflow() -> None:
    # Exact sum equals 2^63, which would wrap to -2^63 without additive overflow guards.
    assert pack_int_rows(np.array([[854775808, 223372036, 9]]), 10**9) is None

    # Exact int64 boundary: 63 bits fit, 64 bits do not.
    ones_63 = np.ones((1, 63), dtype=np.int64)
    packed_63 = pack_int_rows(ones_63, 2)
    assert packed_63 is not None
    assert int(packed_63[0]) == np.iinfo(np.int64).max
    assert pack_int_rows(np.ones((1, 64), dtype=np.int64), 2) is None

    # Trivial radix=1, out-of-range values, and high-dimensional overflow check.
    zeros = pack_int_rows(np.zeros((3, 10), dtype=np.int64), 1)
    assert zeros is not None
    assert np.array_equal(zeros, np.zeros(3, dtype=np.int64))
    assert pack_int_rows(np.array([[-1, 0]]), 4) is None
    assert pack_int_rows(np.array([[0, 4]]), 4) is None
    assert pack_int_rows(np.zeros((1, 1000), dtype=np.int64), 10**9) is None


def test_row_index_locate_with_mask_preserves_valid_matches_beside_oob_queries() -> (
    None
):
    index = _RowIndex(np.array([[1, 0], [0, 1]]), 2)

    idx_1, mask_1 = index.locate_with_mask(np.array([[0, 1], [2, 0]]))
    assert np.array_equal(mask_1, np.array([True, False]))
    assert int(idx_1[0]) == 1

    idx_2, mask_2 = index.locate_with_mask(np.array([[-1, 0], [1, 0], [0, 2], [0, 1]]))
    assert np.array_equal(mask_2, np.array([False, True, False, True]))
    assert np.array_equal(idx_2[[1, 3]], np.array([0, 1]))

    _idx_oob, mask_oob = index.locate_with_mask(np.array([[-1, 0], [2, 2]]))
    assert np.array_equal(mask_oob, np.array([False, False]))
    assert index.locate(np.array([[0, 1], [2, 0]])) is None

    # Radix 10^9 in 3D falls back to exact void sorting and handles boundary values.
    big_row = np.array([[854775808, 223372036, 9], [1, 2, 3]], dtype=np.int64)
    big_index = _RowIndex(big_row, 10**9)
    assert big_index.locate(np.array([[854775808, 223372036, 9]])) is not None
    assert int(big_index.locate(np.array([[854775808, 223372036, 9]]))[0]) == 0
    big_idx, big_mask = big_index.locate_with_mask(
        np.array([[854775808, 223372036, 9], [9, 9, 9]])
    )
    assert np.array_equal(big_mask, np.array([True, False]))
    assert int(big_idx[0]) == 0
