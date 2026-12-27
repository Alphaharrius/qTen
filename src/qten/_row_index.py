"""Zero-dependency vectorized integer row indexing for quantized lattice/mesh lookups."""

from __future__ import annotations

import numpy as np


def pack_int_rows(keys: np.ndarray, radix: int) -> np.ndarray | None:
    """Pack nonnegative integer rows into one int64, or ``None`` on overflow/range mismatch."""
    if radix <= 0:
        return None
    table = np.ascontiguousarray(keys, dtype=np.int64)
    if table.ndim != 2:
        raise ValueError(f"Expected 2D integer keys, got shape {table.shape}.")
    count, dimension = table.shape
    if dimension == 0 or count == 0:
        return np.zeros(count, dtype=np.int64)
    r_int = int(radix)
    if int(table.min()) < 0 or int(table.max()) >= r_int:
        return None
    limit = int(np.iinfo(np.int64).max)
    max_val = 0
    scale = 1
    for axis in range(dimension):
        term = (r_int - 1) * scale
        if term > limit - max_val:
            return None
        max_val += term
        if axis + 1 < dimension:
            if scale > limit // r_int:
                return None
            scale *= r_int
    scale = 1
    packed = np.zeros(count, dtype=np.int64)
    for axis in range(dimension):
        packed += table[:, axis] * np.int64(scale)
        if axis + 1 < dimension:
            scale *= r_int
    return packed


def row_void_view(keys: np.ndarray) -> np.ndarray:
    """View each contiguous int64 row as one fixed-width void key for argsort/searchsorted."""
    table = np.ascontiguousarray(keys, dtype=np.int64)
    if table.ndim != 2:
        raise ValueError(f"Expected 2D integer keys, got shape {table.shape}.")
    if table.shape[1] == 0:
        return np.zeros(table.shape[0], dtype=np.int64)
    width = table.dtype.itemsize * table.shape[1]
    return table.view(np.dtype((np.void, width))).reshape(-1)


def quantize_wrapped_frac(
    rows: np.ndarray,
    tol: float = 1e-9,
    scale: int = 1_000_000_000,
) -> np.ndarray:
    """Wrap fractional rows into ``[0, 1)``, snap boundary tolerances, and quantize mod ``scale``."""
    wrapped = np.mod(rows, 1.0)
    snapped = np.where(wrapped >= 1.0 - tol, 0.0, wrapped)
    snapped = np.where(snapped <= tol, 0.0, snapped)
    return np.mod(np.rint(snapped * scale).astype(np.int64), scale)


class _RowIndex:
    """Vectorized integer row lookup: pack to int64, or void-sort when that overflows."""

    def __init__(self, keys: np.ndarray, radix: int | None = None) -> None:
        self._radix = None if radix is None else int(radix)
        table = np.ascontiguousarray(keys, dtype=np.int64)
        self._dim = int(table.shape[1]) if table.ndim == 2 else 0
        packed = pack_int_rows(table, self._radix) if self._radix is not None else None
        self._packed = packed is not None
        source = packed if packed is not None else row_void_view(table)
        self._order = np.argsort(source, kind="mergesort")
        self._sorted = source[self._order]
        if self._sorted.size < 2:
            self.unique = True
        else:
            self.unique = bool(np.all(self._sorted[1:] != self._sorted[:-1]))

    def _encode_queries(self, keys: np.ndarray) -> np.ndarray | None:
        table = np.ascontiguousarray(keys, dtype=np.int64)
        if table.ndim != 2 or int(table.shape[1]) != self._dim:
            return None
        if self._packed:
            assert self._radix is not None
            return pack_int_rows(table, self._radix)
        return row_void_view(table)

    def locate_with_mask(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, matched_mask)`` matching each query row in the sorted index."""
        table = np.ascontiguousarray(keys, dtype=np.int64)
        n_query = int(table.shape[0]) if table.ndim >= 1 else 0
        if n_query == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=bool),
            )
        indices = np.zeros(n_query, dtype=np.int64)
        matched = np.zeros(n_query, dtype=bool)
        if (
            table.ndim != 2
            or int(table.shape[1]) != self._dim
            or self._sorted.size == 0
        ):
            return indices, matched
        if self._packed:
            assert self._radix is not None
            in_bounds = np.all((table >= 0) & (table < self._radix), axis=1)
            if not np.any(in_bounds):
                return indices, matched
            valid_rows = np.flatnonzero(in_bounds)
            sub_source = pack_int_rows(table[valid_rows], self._radix)
            assert sub_source is not None
            position = np.searchsorted(self._sorted, sub_source)
            in_range = position < self._sorted.size
            clipped = np.clip(position, 0, self._sorted.size - 1)
            sub_matched = in_range & (self._sorted[clipped] == sub_source)
            if np.any(sub_matched):
                hit_rows = valid_rows[sub_matched]
                indices[hit_rows] = self._order[position[sub_matched]]
                matched[hit_rows] = True
            return indices, matched
        source = row_void_view(table)
        position = np.searchsorted(self._sorted, source)
        in_range = position < self._sorted.size
        clipped = np.clip(position, 0, self._sorted.size - 1)
        matched = in_range & (self._sorted[clipped] == source)
        if np.any(matched):
            indices[matched] = self._order[position[matched]]
        return indices, matched

    def locate(self, keys: np.ndarray) -> np.ndarray | None:
        """Return the reference row index of every query, or ``None`` if non-unique or missing."""
        if not self.unique:
            return None
        source = self._encode_queries(keys)
        if source is None:
            return None
        if self._sorted.size == 0:
            return np.zeros(0, dtype=np.int64) if source.size == 0 else None
        position = np.searchsorted(self._sorted, source)
        in_range = position < self._sorted.size
        clipped = np.clip(position, 0, max(self._sorted.size - 1, 0))
        matched = in_range & (self._sorted[clipped] == source)
        if not np.all(matched):
            return None
        return self._order[position]
