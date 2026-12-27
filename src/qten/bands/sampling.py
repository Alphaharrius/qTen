"""Brillouin-zone sampling, path interpolation, and real-space upsampling."""

import math
import numpy as np
import sympy as sy
import torch
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import (
    Any,
    Sequence,
    Tuple,
    cast,
)
from sympy import ImmutableDenseMatrix
from .._row_index import _RowIndex
from ..geometries import (
    KPointSet,
    Lattice,
    Momentum,
    Offset,
    PeriodicBoundary,
    ReciprocalLattice,
)
from ..linalg.tensors import Tensor
from ..symbolics import (
    BzPath,
    HilbertSpace,
    MomentumSpace,
    U1Basis,
    brillouin_zone,
)


def _unit_fraction(value: sy.Expr) -> float:
    """Fractional part in ``[0, 1)`` without calling ``sy.floor``."""
    rational = sy.Rational(sy.together(sy.nsimplify(value)))
    return (int(rational.p) % int(rational.q)) / float(rational.q)


def _scaled_orbital_offsets(
    space: HilbertSpace,
    scale: tuple[int, ...],
) -> np.ndarray | None:
    """Orbital positions after scaling into the refined primitive cell.

    This is the fractional label ``upsample`` writes on the fine lattice.
    For example, under a 3x refinement a coarse site at ``3/4`` becomes ``1/4``.
    Spaces without an offset return ``None``.
    """
    rows: list[list[float]] = []
    for state in space.elements():
        try:
            offset = cast(U1Basis, state).irrep_of(Offset).fractional()
        except ValueError:
            return None
        rows.append(
            [
                _unit_fraction(offset.rep[axis, 0] * factor)
                for axis, factor in enumerate(scale)
            ]
        )
    if not rows:
        return None
    return np.asarray(rows, dtype=float)


def _wigner_seitz_placement(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis: np.ndarray,
    orbital_offsets: np.ndarray | None = None,
    fourier_sign: int = -1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fine-grid images of each coarse cell under the supercell Wigner–Seitz metric.

    ``basis`` stores primitive vectors in its columns, the same convention as
    ``lattice.basis @ rep``. ``fourier_sign`` is the sign ``s`` in
    ``H_ij(k) = sum_R t_ij(R) exp(2πi s k·R)``. The decay scan reads the
    ``s = -1`` coefficient, so that bond is ``-R + τ_j - τ_i``. The conjugate
    evaluation stores the same ``t_ij(R)`` at index ``-R`` and must use
    ``s = +1``, otherwise it minimum-images a different vector and the average
    of the two evaluations halves the bond. Every shortest image, including a
    tie with the centered cell, receives weight ``1/g``. Keeping only the
    centered representative would break ``H_ij(R) = H_ji(-R)†`` on an even
    mesh: ``[-N/2, N/2)`` is not closed under ``R → -R`` at the Nyquist face.
    Each accepted image differs from ``R`` by a supercell translation, so
    ``H(k)`` on the coarse mesh is unchanged.
    """
    placement, _selected = _wigner_seitz_plan(
        shape, scale, basis, orbital_offsets, fourier_sign
    )
    return placement


@dataclass(frozen=True)
class _WignerSeitzSelection:
    """Compact read-only Wigner--Seitz image selection deduplicated by shift vector."""

    shape: tuple[int, ...]
    images: np.ndarray
    masks_u: np.ndarray
    pair_to_u: np.ndarray | None
    neg_u: np.ndarray | None


@dataclass(frozen=True)
class _CompactWignerSeitzPlan:
    """Compact streaming Wigner--Seitz placement storing only active slots and unique shifts."""

    entries: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    pair_to_u: np.ndarray | None
    n_mesh: int


def _centered_mesh(shape: tuple[int, ...]) -> np.ndarray:
    centered_axes = []
    for size in shape:
        index = np.arange(size)
        centered_axes.append(np.where(index < (size + 1) // 2, index, index - size))
    return np.stack(np.meshgrid(*centered_axes, indexing="ij"), axis=-1).reshape(
        -1, len(shape)
    )


def _expand_selection_to_dicts(
    selection: _WignerSeitzSelection,
) -> list[dict[tuple[int, int], set[tuple[int, ...]]]]:
    """Expand compact selection masks into legacy per-slot dicts for compatibility callers."""
    shape = selection.shape
    mesh = _centered_mesh(shape)
    period = np.asarray(shape, dtype=np.int64)
    selected: list[dict[tuple[int, int], set[tuple[int, ...]]]] = [
        {} for _ in range(mesh.shape[0])
    ]
    pair_to_u = selection.pair_to_u
    if pair_to_u is not None:
        n_u = int(selection.masks_u.shape[-1])
        u_pairs: list[list[tuple[int, int]]] = [[] for _ in range(n_u)]
        rows, cols = np.nonzero(pair_to_u >= 0)
        for r_i, c_i in zip(rows.tolist(), cols.tolist(), strict=True):
            u_pairs[int(pair_to_u[r_i, c_i])].append((r_i, c_i))
        for k, image in enumerate(selection.images):
            mask_k = selection.masks_u[k]
            slots = np.flatnonzero(np.any(mask_k, axis=-1))
            for slot in slots.tolist():
                cell = tuple((mesh[slot] + period * image).tolist())
                bucket = selected[slot]
                for u_idx in np.flatnonzero(mask_k[slot]).tolist():
                    for pair in u_pairs[u_idx]:
                        bucket.setdefault(pair, set()).add(cell)
    else:
        for k, image in enumerate(selection.images):
            slots = np.flatnonzero(selection.masks_u[k])
            for slot in slots.tolist():
                cell = tuple((mesh[slot] + period * image).tolist())
                selected[slot].setdefault((0, 0), set()).add(cell)
    return selected


def _conjugate_wigner_seitz_placements(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis: np.ndarray,
    orbital_offsets: np.ndarray | None,
) -> tuple[_CompactWignerSeitzPlan, _CompactWignerSeitzPlan]:
    """Compact images for both Fourier signs, with the two pairings asserted."""
    positive, positive_sel = _compact_wigner_seitz_plan(
        shape, scale, basis, orbital_offsets, -1
    )
    negative, negative_sel = _compact_wigner_seitz_plan(
        shape, scale, basis, orbital_offsets, +1
    )
    _assert_conjugate_wigner_seitz(positive_sel, negative_sel, shape)
    return positive, negative


_WIGNER_SEITZ_TOLERANCE = 1e-8


def _array_cache_key(array: np.ndarray) -> tuple[Any, ...]:
    """Hashable geometry for one numeric array, independent of its strides."""
    values = np.ascontiguousarray(array)
    return (values.shape, str(values.dtype), values.tobytes())


def _array_from_cache_key(key: tuple[Any, ...]) -> np.ndarray:
    shape, dtype_name, payload = key
    flat = np.frombuffer(payload, dtype=np.dtype(dtype_name))
    return flat.reshape(shape).copy()


def _freeze_readonly(array: np.ndarray) -> None:
    array.flags.writeable = False


def _compact_wigner_seitz_plan(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis: np.ndarray,
    orbital_offsets: np.ndarray | None,
    fourier_sign: int,
) -> tuple[_CompactWignerSeitzPlan, _WignerSeitzSelection]:
    if fourier_sign not in (-1, 1):
        raise ValueError(f"fourier_sign must be -1 or +1, got {fourier_sign}.")
    offset_key = None if orbital_offsets is None else _array_cache_key(orbital_offsets)
    return _compact_wigner_seitz_plan_cached(
        tuple(int(size) for size in shape),
        tuple(int(factor) for factor in scale),
        _array_cache_key(basis),
        offset_key,
        int(fourier_sign),
        _WIGNER_SEITZ_TOLERANCE,
    )


@lru_cache(maxsize=16)
def _compact_wigner_seitz_plan_cached(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis_key: tuple[Any, ...],
    offset_key: tuple[Any, ...] | None,
    fourier_sign: int,
    tolerance: float,
) -> tuple[_CompactWignerSeitzPlan, _WignerSeitzSelection]:
    basis = _array_from_cache_key(basis_key)
    orbital_offsets = None if offset_key is None else _array_from_cache_key(offset_key)
    return _compute_compact_wigner_seitz_plan(
        shape, scale, basis, orbital_offsets, fourier_sign, tolerance
    )


def _wigner_seitz_plan(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis: np.ndarray,
    orbital_offsets: np.ndarray | None,
    fourier_sign: int,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    list[dict[tuple[int, int], set[tuple[int, ...]]]],
]:
    """Placement weights and the selected unwrapped cells for one Fourier sign.

    Repeated calls with the same mesh, scale, basis, orbital fractions, Fourier
    sign, and tie tolerance reuse one plan. The Hermitian check runs only when
    that plan is built. Returned arrays are read-only.
    """
    if fourier_sign not in (-1, 1):
        raise ValueError(f"fourier_sign must be -1 or +1, got {fourier_sign}.")
    offset_key = None if orbital_offsets is None else _array_cache_key(orbital_offsets)
    return _wigner_seitz_plan_cached(
        tuple(int(size) for size in shape),
        tuple(int(factor) for factor in scale),
        _array_cache_key(basis),
        offset_key,
        int(fourier_sign),
        _WIGNER_SEITZ_TOLERANCE,
    )


@lru_cache(maxsize=16)
def _wigner_seitz_plan_cached(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis_key: tuple[Any, ...],
    offset_key: tuple[Any, ...] | None,
    fourier_sign: int,
    tolerance: float,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    list[dict[tuple[int, int], set[tuple[int, ...]]]],
]:
    compact, selection = _compact_wigner_seitz_plan_cached(
        shape, scale, basis_key, offset_key, fourier_sign, tolerance
    )
    n_mesh = compact.n_mesh
    pair_to_u = compact.pair_to_u
    placement: list[tuple[np.ndarray, np.ndarray]] = []
    for active, fine_idx_act, w_act in compact.entries:
        fine_full = np.zeros(n_mesh, dtype=np.int64)
        fine_full[active] = fine_idx_act
        if pair_to_u is None:
            w_full = np.zeros(n_mesh, dtype=np.float64)
            w_full[active] = w_act
        else:
            n_orb = int(pair_to_u.shape[0])
            w_full = np.zeros((n_mesh, n_orb, n_orb), dtype=np.float64)
            w_full[active] = w_act[:, pair_to_u]
        _freeze_readonly(fine_full)
        _freeze_readonly(w_full)
        placement.append((fine_full, w_full))
    return placement, _expand_selection_to_dicts(selection)


def _compute_wigner_seitz_plan(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis: np.ndarray,
    orbital_offsets: np.ndarray | None,
    fourier_sign: int,
    tolerance: float,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    list[dict[tuple[int, int], set[tuple[int, ...]]]],
]:
    """Build one dense Wigner--Seitz plan by delegating to the compact implementation."""
    compact, selection = _compute_compact_wigner_seitz_plan(
        shape, scale, basis, orbital_offsets, fourier_sign, tolerance
    )
    n_mesh = compact.n_mesh
    pair_to_u = compact.pair_to_u
    placement: list[tuple[np.ndarray, np.ndarray]] = []
    for active, fine_idx_act, w_act in compact.entries:
        fine_full = np.zeros(n_mesh, dtype=np.int64)
        fine_full[active] = fine_idx_act
        if pair_to_u is None:
            w_full = np.zeros(n_mesh, dtype=np.float64)
            w_full[active] = w_act
        else:
            n_orb = int(pair_to_u.shape[0])
            w_full = np.zeros((n_mesh, n_orb, n_orb), dtype=np.float64)
            w_full[active] = w_act[:, pair_to_u]
        placement.append((fine_full, w_full))
    return placement, _expand_selection_to_dicts(selection)


def _compute_compact_wigner_seitz_plan(
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    basis: np.ndarray,
    orbital_offsets: np.ndarray | None,
    fourier_sign: int,
    tolerance: float,
) -> tuple[_CompactWignerSeitzPlan, _WignerSeitzSelection]:
    """Build one memory-safe streaming Wigner--Seitz plan deduplicated over orbital shifts."""
    if fourier_sign not in (-1, 1):
        raise ValueError(f"fourier_sign must be -1 or +1, got {fourier_sign}.")
    dim = len(shape)
    mesh = _centered_mesh(shape)
    n_mesh = int(mesh.shape[0])
    period_i = np.asarray(shape, dtype=np.int64)
    periods = period_i.astype(np.float64)
    enlarged = tuple(int(size * factor) for size, factor in zip(shape, scale))
    enlarged_i = np.asarray(enlarged, dtype=np.int64)

    unique_shifts: np.ndarray | None = None
    pair_to_u: np.ndarray | None = None
    neg_u: np.ndarray | None = None
    shift_cart: np.ndarray | None = None
    max_shift_norm = 0.0
    if orbital_offsets is not None:
        n_orb = int(orbital_offsets.shape[0])
        shift = orbital_offsets[None, :, :] - orbital_offsets[:, None, :]
        unique_shifts, inv = np.unique(
            shift.reshape(-1, dim), axis=0, return_inverse=True
        )
        pair_to_u = inv.reshape(n_orb, n_orb).astype(np.int32)
        neg_u = np.empty(int(unique_shifts.shape[0]), dtype=np.int32)
        if unique_shifts.shape[0] > 0:
            neg_u[pair_to_u] = pair_to_u.T
            if not np.allclose(unique_shifts[neg_u], -unique_shifts, atol=1e-15, rtol=0.0):
                raise RuntimeError(
                    "Internal error: orbital displacement table is not inversion-closed."
                )
            shift_cart = unique_shifts @ basis.T
            max_shift_norm = float(np.max(np.linalg.norm(shift_cart, axis=-1)))
        else:
            shift_cart = np.zeros((0, basis.shape[0]), dtype=np.float64)

    from ..geometries._lattice_reduce import wigner_seitz_candidate_shifts

    supercell = basis @ np.diag(periods)
    images = wigner_seitz_candidate_shifts(
        supercell,
        basis @ (fourier_sign * mesh).T,
        extra_radius=max_shift_norm,
    )
    n_img = int(images.shape[0])
    mesh_cart = (fourier_sign * mesh.astype(np.float64)) @ basis.T
    img_cart = (fourier_sign * images.astype(np.float64) * periods[None, :]) @ basis.T

    if shift_cart is None:
        best = np.full((n_mesh,), np.inf, dtype=np.float64)
        for k in range(n_img):
            dist = np.linalg.norm(mesh_cart + img_cart[k], axis=-1)
            np.minimum(best, dist, out=best)
        masks_u = np.empty((n_img, n_mesh), dtype=bool)
        count = np.zeros((n_mesh,), dtype=np.int32)
        for k in range(n_img):
            dist = np.linalg.norm(mesh_cart + img_cart[k], axis=-1)
            mask_k = dist <= best + tolerance
            masks_u[k] = mask_k
            count += mask_k
    else:
        n_u = int(shift_cart.shape[0])
        best = np.full((n_mesh, n_u), np.inf, dtype=np.float64)
        chunk = max(1, min(n_mesh, 2_000_000 // max(1, n_u)))
        for k in range(n_img):
            ik = img_cart[k]
            for st in range(0, n_mesh, chunk):
                en = min(n_mesh, st + chunk)
                cand_cart = mesh_cart[st:en] + ik
                dist = np.linalg.norm(
                    cand_cart[:, None, :] + shift_cart[None, :, :], axis=-1
                )
                np.minimum(best[st:en], dist, out=best[st:en])
        masks_u = np.empty((n_img, n_mesh, n_u), dtype=bool)
        count = np.zeros((n_mesh, n_u), dtype=np.int32)
        for k in range(n_img):
            ik = img_cart[k]
            for st in range(0, n_mesh, chunk):
                en = min(n_mesh, st + chunk)
                cand_cart = mesh_cart[st:en] + ik
                dist = np.linalg.norm(
                    cand_cart[:, None, :] + shift_cart[None, :, :], axis=-1
                )
                mask_k = dist <= best[st:en] + tolerance
                masks_u[k, st:en] = mask_k
                count[st:en] += mask_k

    _assert_hermitian_wigner_seitz(
        mesh, periods, images, masks_u, pair_to_u=pair_to_u, neg_u=neg_u
    )

    share = np.zeros(best.shape, dtype=np.float64)
    np.divide(1.0, count, out=share, where=count > 0)
    entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(n_img):
        mask_k = masks_u[k]
        active = np.flatnonzero(np.any(mask_k, axis=-1) if mask_k.ndim == 2 else mask_k)
        if active.size == 0:
            continue
        cand_act = mesh[active] + images[k].reshape(1, dim) * period_i.reshape(1, dim)
        fine_act = np.remainder(cand_act.astype(np.int64), enlarged_i)
        fine_idx_act = np.ravel_multi_index(
            tuple(fine_act[:, axis] for axis in range(dim)), enlarged
        ).astype(np.int64)
        w_act = mask_k[active].astype(np.float64) * share[active]
        _freeze_readonly(active)
        _freeze_readonly(fine_idx_act)
        _freeze_readonly(w_act)
        entries.append((active, fine_idx_act, w_act))

    images_ro = np.ascontiguousarray(images, dtype=np.int64)
    _freeze_readonly(images_ro)
    _freeze_readonly(masks_u)
    if pair_to_u is not None:
        _freeze_readonly(pair_to_u)
    if neg_u is not None:
        _freeze_readonly(neg_u)
    selection = _WignerSeitzSelection(
        shape=tuple(int(s) for s in shape),
        images=images_ro,
        masks_u=masks_u,
        pair_to_u=pair_to_u,
        neg_u=neg_u,
    )
    return _CompactWignerSeitzPlan(tuple(entries), pair_to_u, n_mesh), selection


def _first_pair_for_u(pair_to_u: np.ndarray | None, u_idx: int) -> tuple[int, int]:
    if pair_to_u is None:
        return (0, 0)
    rows, cols = np.nonzero(pair_to_u == u_idx)
    return (int(rows[0]), int(cols[0]))


def _assert_mask_pairing(
    mesh: np.ndarray,
    shape: tuple[int, ...],
    left_images: np.ndarray,
    left_masks: np.ndarray,
    right_images: np.ndarray,
    right_masks: np.ndarray,
    *,
    pair_to_u: np.ndarray | None,
    right_u_perm: np.ndarray | None,
    label: str,
) -> None:
    """Verify ``left(R, m, u) <= right(-R, -m - wrap_delta, perm[u])`` vectorized."""
    period = np.asarray(shape, dtype=np.int64)
    wrapped = np.mod(-mesh, period)
    partner_slot = np.ravel_multi_index(
        tuple(wrapped[:, axis] for axis in range(len(shape))), shape
    )
    wrap_delta = (mesh + mesh[partner_slot]) // period
    right_index = _RowIndex(right_images)
    has_u = left_masks.ndim == 3

    for k in range(int(left_images.shape[0])):
        mk = left_masks[k]
        active = np.flatnonzero(np.any(mk, axis=-1) if has_u else mk)
        if active.size == 0:
            continue
        m_partners = -left_images[k][None, :] - wrap_delta[active]
        uniq_m, inv_m = np.unique(m_partners, axis=0, return_inverse=True)
        k_partners = right_index.locate(uniq_m)
        if k_partners is None:
            for u_pos, m_row in enumerate(uniq_m):
                if right_index.locate(m_row[None, :]) is None:
                    slot = int(active[int(np.flatnonzero(inv_m == u_pos)[0])])
                    pair = (
                        _first_pair_for_u(
                            pair_to_u, int(np.flatnonzero(mk[slot])[0])
                        )
                        if has_u
                        else (0, 0)
                    )
                    cell = tuple((mesh[slot] + period * left_images[k]).tolist())
                    raise AssertionError(
                        f"{label} at R={tuple(mesh[slot].tolist())} pair={pair}: "
                        f"missing partner image for [{cell}]"
                    )
        assert k_partners is not None
        for u_pos, kp in enumerate(k_partners.tolist()):
            s_grp = active[inv_m == u_pos]
            lhs = left_masks[k, s_grp]
            rhs = right_masks[kp, partner_slot[s_grp]]
            if right_u_perm is not None:
                rhs = rhs[:, right_u_perm]
            if not np.array_equal(lhs, rhs):
                diff_pos = np.nonzero(lhs != rhs)
                slot = int(s_grp[int(diff_pos[0][0])])
                u_bad = int(diff_pos[1][0]) if has_u else 0
                pair = _first_pair_for_u(pair_to_u, u_bad)
                cell = tuple((mesh[slot] + period * left_images[k]).tolist())
                raise AssertionError(
                    f"{label} at R={tuple(mesh[slot].tolist())} pair={pair}: {cell}"
                )


def _assert_hermitian_wigner_seitz(
    mesh: np.ndarray,
    periods: np.ndarray,
    images: np.ndarray,
    masks: np.ndarray | list[np.ndarray],
    *,
    pair_to_u: np.ndarray | None = None,
    neg_u: np.ndarray | None = None,
) -> list[dict[tuple[int, int], set[tuple[int, ...]]]] | None:
    """``images(j, i, -R)`` is the negation of ``images(i, j, R)``."""
    if isinstance(masks, np.ndarray):
        period = np.asarray(periods, dtype=np.int64)
        axes = [int(p) for p in period.tolist()]
        _assert_mask_pairing(
            mesh,
            tuple(axes),
            images,
            masks,
            images,
            masks,
            pair_to_u=pair_to_u,
            right_u_perm=neg_u,
            label="Wigner–Seitz images break Hermitian pairing",
        )
        return None

    period = np.asarray(periods, dtype=int)
    selected: list[dict[tuple[int, int], set[tuple[int, ...]]]] = [
        {} for _ in range(mesh.shape[0])
    ]
    orbital_axes = masks[0].ndim == 3
    for image, mask in zip(images, masks):
        slots = np.flatnonzero(np.any(mask, axis=(-1, -2)) if orbital_axes else mask)
        for slot in slots:
            cell = tuple(int(value) for value in mesh[slot] + period * image)
            if orbital_axes:
                pairs = [
                    (int(row), int(column)) for row, column in np.argwhere(mask[slot])
                ]
            else:
                pairs = [(0, 0)]
            bucket = selected[int(slot)]
            for row, column in pairs:
                bucket.setdefault((row, column), set()).add(cell)
    lookup = {
        tuple(int(value) for value in row): index for index, row in enumerate(mesh)
    }
    half = (period + 1) // 2
    for mesh_slot, row in enumerate(mesh):
        wrapped = np.mod(-row, period)
        centered = np.where(wrapped < half, wrapped, wrapped - period)
        partner = lookup[tuple(int(value) for value in centered)]
        for (row_index, column_index), cells in selected[mesh_slot].items():
            mirrored = {tuple(-component for component in cell) for cell in cells}
            observed = selected[partner].get((column_index, row_index), set())
            if mirrored != observed:
                raise AssertionError(
                    "Wigner–Seitz images break Hermitian pairing at "
                    f"R={tuple(int(value) for value in row)} "
                    f"pair=({row_index}, {column_index}): {sorted(cells)} -> {sorted(observed)}"
                )
    return selected


def _assert_conjugate_wigner_seitz(
    positive: _WignerSeitzSelection | list[dict[tuple[int, int], set[tuple[int, ...]]]],
    negative: _WignerSeitzSelection | list[dict[tuple[int, int], set[tuple[int, ...]]]],
    shape: tuple[int, ...],
) -> None:
    """The ``s = +1`` images of ``-R`` are the negation of the ``s = -1`` images of ``R``."""
    if isinstance(positive, _WignerSeitzSelection) and isinstance(
        negative, _WignerSeitzSelection
    ):
        mesh = _centered_mesh(shape)
        _assert_mask_pairing(
            mesh,
            shape,
            positive.images,
            positive.masks_u,
            negative.images,
            negative.masks_u,
            pair_to_u=positive.pair_to_u,
            right_u_perm=None,
            label="Conjugate Wigner–Seitz images disagree",
        )
        _assert_mask_pairing(
            mesh,
            shape,
            negative.images,
            negative.masks_u,
            positive.images,
            positive.masks_u,
            pair_to_u=negative.pair_to_u,
            right_u_perm=None,
            label="Conjugate Wigner–Seitz images disagree",
        )
        return

    assert not isinstance(positive, _WignerSeitzSelection)
    assert not isinstance(negative, _WignerSeitzSelection)
    period = np.asarray(shape, dtype=int)
    mesh = _centered_mesh(shape)
    lookup = {
        tuple(int(value) for value in row): index for index, row in enumerate(mesh)
    }
    half = (period + 1) // 2
    for slot, row in enumerate(mesh):
        wrapped = np.mod(-row, period)
        centered = np.where(wrapped < half, wrapped, wrapped - period)
        partner = lookup[tuple(int(value) for value in centered)]
        pairs = set(positive[slot]) | set(negative[partner])
        for pair in pairs:
            cells = positive[slot].get(pair, set())
            mirrored = {tuple(-component for component in cell) for cell in cells}
            observed = negative[partner].get(pair, set())
            if mirrored != observed:
                raise AssertionError(
                    "Conjugate Wigner–Seitz images disagree at "
                    f"R={tuple(int(value) for value in row)} pair={pair}: "
                    f"{sorted(cells)} -> {sorted(observed)}"
                )


def _placement_tensor(
    array: np.ndarray,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Read a placement array. A cached plan is read-only, so copy it."""
    if array.flags.writeable:
        tensor = torch.as_tensor(array, device=device)
        if dtype is not None and tensor.dtype != dtype:
            return tensor.to(dtype=dtype)
        return tensor
    if dtype is None:
        return torch.tensor(array, device=device)
    return torch.tensor(array, dtype=dtype, device=device)


def _scatter_realspace(
    coefficients: torch.Tensor,
    placement: _CompactWignerSeitzPlan | list[tuple[np.ndarray, np.ndarray]] | None,
    target_indices: tuple[torch.Tensor, ...],
    enlarged_shape: tuple[int, ...],
) -> torch.Tensor:
    """Add each coarse coefficient onto its fine-grid images."""
    padded = coefficients.new_zeros((*enlarged_shape, *coefficients.shape[-2:]))
    if placement is None:
        padded[target_indices] = coefficients
        return padded
    orbitals = coefficients.shape[-2:]
    flat = padded.reshape(-1, *orbitals)
    values = coefficients.reshape(-1, *orbitals)
    if isinstance(placement, _CompactWignerSeitzPlan):
        pair_to_u = placement.pair_to_u
        pair_to_u_t = (
            _placement_tensor(pair_to_u, dtype=torch.long, device=coefficients.device)
            if pair_to_u is not None
            else None
        )
        n_orb_sq = max(1, int(orbitals[0]) * int(orbitals[1]))
        elem_bytes = max(1, int(values.element_size()))
        chunk_max = max(1, (64 * 1024 * 1024) // (n_orb_sq * elem_bytes))
        for active, fine_idx_act, w_act in placement.entries:
            n_act = int(active.shape[0])
            for st in range(0, n_act, chunk_max):
                en = min(n_act, st + chunk_max)
                act_t = _placement_tensor(
                    active[st:en], dtype=torch.long, device=coefficients.device
                )
                fine_t = _placement_tensor(
                    fine_idx_act[st:en], dtype=torch.long, device=coefficients.device
                )
                gate_u = _placement_tensor(
                    w_act[st:en], dtype=values.dtype, device=coefficients.device
                )
                src = values.index_select(0, act_t)
                if pair_to_u_t is None:
                    contribution = src * gate_u.reshape(-1, 1, 1)
                else:
                    contribution = src * gate_u[:, pair_to_u_t]
                flat.index_add_(0, fine_t, contribution)
        return padded
    for fine_index, weight in placement:
        gate = _placement_tensor(weight, device=coefficients.device)
        if not bool(torch.any(gate)):
            continue
        gate = gate.to(dtype=values.dtype)
        if gate.ndim == values.ndim:
            contribution = values * gate
        else:
            contribution = values * gate.reshape(-1, *([1] * (values.ndim - 1)))
        flat.index_add_(
            0,
            _placement_tensor(fine_index, dtype=torch.long, device=coefficients.device),
            contribution,
        )
    return padded


def _rectangular_upsample_data(
    data: torch.Tensor,
    shape: tuple[int, ...],
    scale: tuple[int, ...],
    *,
    basis: np.ndarray | None = None,
    orbital_offsets: np.ndarray | None = None,
) -> torch.Tensor:
    """Upsample a rectangular momentum grid without dense Fourier kernels.

    This is the FFT equivalent of applying the real cardinal-weight matrix in
    :func:`upsample`.  The two transforms are needed because taking the real
    part of the cardinal kernel averages its positive- and negative-frequency
    evaluations.  ``ifft`` places ``t(R)`` with Fourier sign ``-1``. ``fftn``
    stores that same coefficient at ``-R``, so it is placed with sign ``+1``
    and lands on the negated image.  Using one sign for both evaluations
    minimum-images ``R`` and ``-R`` as different bonds and halves the hopping.
    Even-grid Nyquist modes stay split symmetrically across the tied images.
    """
    enlarged_shape = tuple(size * factor for size, factor in zip(shape, scale))
    spatial_axes = tuple(range(len(shape)))
    old_size = math.prod(shape)
    new_size = math.prod(enlarged_shape)

    # Move each raw FFT coefficient to the same *centered* translation in the
    # enlarged cell.  For an even size, the half-period coefficient belongs to
    # the negative representative, matching the dense implementation.
    source_axes = [torch.arange(size, device=data.device) for size in shape]
    source_grid = torch.meshgrid(*source_axes, indexing="ij")
    target_indices = tuple(
        torch.where(axis < (size + 1) // 2, axis, axis - size) % enlarged_size
        for axis, size, enlarged_size in zip(source_grid, shape, enlarged_shape)
    )
    placement = None
    conjugate_placement = None
    if basis is not None and any(factor != 1 for factor in scale):
        placement, conjugate_placement = _conjugate_wigner_seitz_placements(
            shape,
            scale,
            np.asarray(basis, dtype=float),
            orbital_offsets,
        )

    positive_coefficients = torch.fft.ifftn(data, dim=spatial_axes)
    padded = _scatter_realspace(
        positive_coefficients, placement, target_indices, enlarged_shape
    )
    interpolated = torch.fft.fftn(padded, dim=spatial_axes)

    negative_coefficients = torch.fft.fftn(data, dim=spatial_axes) / old_size
    padded = _scatter_realspace(
        negative_coefficients, conjugate_placement, target_indices, enlarged_shape
    )
    interpolated = (
        interpolated + new_size * torch.fft.ifftn(padded, dim=spatial_axes)
    ) / 2

    if not data.is_complex():
        return interpolated.real.to(data.dtype)
    return interpolated


def _min_image_parts(value: sy.Expr) -> tuple[int, sy.Expr]:
    """Cell index and representative of ``value`` in ``(-1/2, 1/2]``."""
    reduced = sy.nsimplify(value)
    cell = int(sy.floor(reduced + sy.Rational(1, 2)))
    return cell, reduced - cell


def _sublattice_groups(
    space: HilbertSpace,
) -> OrderedDict[tuple[sy.Expr, ...], list[int]] | None:
    """Group matrix indices by fractional offset.

    Returns ``None`` when any basis state has no spatial offset.  Indices
    follow ``structure``, which is the matrix-axis order.
    """
    groups: OrderedDict[tuple[sy.Expr, ...], list[int]] = OrderedDict()
    for state, index in space.structure.items():
        try:
            offset = cast(U1Basis, state).irrep_of(Offset).fractional()
        except ValueError:
            return None
        key = tuple(sy.nsimplify(offset.rep[axis, 0]) % 1 for axis in range(offset.dim))
        groups.setdefault(key, []).append(int(index))
    return groups


def _fold_labels_are_unique(space: HilbertSpace, fine_lattice: Lattice) -> bool:
    """True when scaling every offset into ``fine_lattice`` keeps distinct labels."""
    folded = []
    for state, _index in space.structure.items():
        basis = cast(U1Basis, state)
        try:
            offset = basis.irrep_of(Offset)
        except ValueError:
            return False
        folded.append(basis.replace(offset.rebase(fine_lattice).fractional()))
    return len(set(folded)) == len(folded)


def _scaled_separation_reverses(
    anchor_key: tuple[sy.Expr, ...],
    partner_key: tuple[sy.Expr, ...],
    scale: tuple[int, ...],
) -> tuple[int, ...] | None:
    """Bloch cell ``m = c_old + c_new`` when scaling reverses a two-site bond.

    Each separation splits into an integer cell plus a minimum image in
    ``(-1/2, 1/2]``:

    ``tau1 - tau0 = c_old + delta_old`` and
    ``(s*tau1 mod 1) - (s*tau0 mod 1) = c_new + delta_new``.

    A reversal is ``delta_new = -delta_old``. Exchanging the sublattices and
    multiplying by ``exp(-2πi k·m)`` then puts the short bond on ``delta_new``
    with no leftover cell. ``m = 0`` is still a reversal: the honeycomb
    ``1/3 -> -1/3`` refinement only exchanges the sites. A bond that does not
    reverse, including a half-integer separation whose two images are the same
    representative, returns ``None``.
    """
    cells: list[int] = []
    for axis, factor in enumerate(scale):
        cell, stored = _min_image_parts(partner_key[axis] - anchor_key[axis])
        folded = (factor * partner_key[axis]) % 1 - (factor * anchor_key[axis]) % 1
        folded_cell, folded_min = _min_image_parts(folded)
        if sy.simplify(folded_min + stored) != 0:
            return None
        cells.append(cell + folded_cell)
    return tuple(cells)


def _restore_inverted_sublattice(
    data: torch.Tensor,
    space: HilbertSpace,
    k_space: MomentumSpace,
    scale: tuple[int, ...],
    fine_lattice: Lattice,
) -> torch.Tensor:
    """Undo a sublattice inversion left behind by folding coordinates.

    The gauge runs when the scaled separation is the opposite of the stored
    minimum image.  Exchanging the two sublattices and, when
    ``m = c_old + c_new`` is nonzero, multiplying the off-diagonal block by
    ``exp(-2πi k·m)`` puts the short bond on the refined neighbor.  A zero
    cell keeps the exchanged matrix in its original dtype.  Spaces that do
    not fold onto unique labels are left unchanged.
    """
    groups = _sublattice_groups(space)
    if groups is None or len(groups) != 2:
        return data
    if not _fold_labels_are_unique(space, fine_lattice):
        return data
    anchor_key, partner_key = sorted(
        groups, key=lambda key: sum(float(value) ** 2 for value in key)
    )
    anchor = groups[anchor_key]
    partner = groups[partner_key]
    if len(anchor) != len(partner):
        return data
    cell = _scaled_separation_reverses(anchor_key, partner_key, scale)
    if cell is None:
        return data

    count = int(data.shape[-1])
    states = list(space.elements())

    def _unit_cell_site_names(sublattice_key: tuple[sy.Expr, ...]) -> frozenset[str]:
        """Return verified ``unit_cell`` site names whose fractional offset matches ``sublattice_key``."""
        names: set[str] = set()
        for idx in groups[sublattice_key]:
            try:
                off = cast(U1Basis, states[idx]).irrep_of(Offset)
            except ValueError:
                continue
            lat_obj = off.space
            if not isinstance(lat_obj, Lattice):
                continue
            for site_name, site_off in lat_obj.unit_cell.items():
                if not isinstance(site_name, str):
                    continue
                frac_site = site_off.fractional()
                site_key = tuple(
                    sy.nsimplify(frac_site.rep[axis, 0]) % 1
                    for axis in range(frac_site.dim)
                )
                if site_key == sublattice_key:
                    names.add(site_name)
        return frozenset(names)

    def _internal_label_map(
        indices: list[int], *, strip_site_names: frozenset[str] = frozenset()
    ) -> dict[tuple[object, ...], int] | None:
        mapping: dict[tuple[object, ...], int] = {}
        for idx in indices:
            key = tuple(
                rep
                for rep in states[idx].base
                if not isinstance(rep, Offset)
                and not (type(rep) is str and rep in strip_site_names)
            )
            if key in mapping:
                # Duplicate non-offset quantum numbers on the same sublattice
                # cannot be bijectively paired without guessing.
                return None
            mapping[key] = idx
        return mapping

    pairs: list[tuple[int, int]] | None = None
    anchor_map = _internal_label_map(anchor)
    partner_map = _internal_label_map(partner)
    if (
        anchor_map is not None
        and partner_map is not None
        and set(anchor_map.keys()) == set(partner_map.keys())
    ):
        pairs = [(anchor_map[key], partner_map[key]) for key in anchor_map]
    else:
        # Only strip string labels that match verified distinct unit_cell site
        # identifiers for their own sublattice; never strip physical quantum
        # numbers such as Spin or PointGroupBasis.
        names_a = _unit_cell_site_names(anchor_key)
        names_b = _unit_cell_site_names(partner_key)
        strip_a = names_a - names_b
        strip_b = names_b - names_a
        if strip_a or strip_b:
            a_stripped = _internal_label_map(anchor, strip_site_names=strip_a)
            b_stripped = _internal_label_map(partner, strip_site_names=strip_b)
            if (
                a_stripped is not None
                and b_stripped is not None
                and set(a_stripped.keys()) == set(b_stripped.keys())
            ):
                pairs = [(a_stripped[key], b_stripped[key]) for key in a_stripped]

    if pairs is None:
        return data

    order = list(range(count))
    phase_ratios = [complex(1.0, 0.0)] * count
    has_nonunit_phase = False
    for left, right in pairs:
        order[left] = right
        order[right] = left
        c_left = complex(sy.N(states[left].coef))
        c_right = complex(sy.N(states[right].coef))
        if abs(c_left - c_right) > 1e-12:
            # Moving state `right` into slot `left` must preserve basis ray phase.
            phase_ratios[left] = c_right / c_left
            phase_ratios[right] = c_left / c_right
            has_nonunit_phase = True

    permutation = torch.tensor(order, device=data.device)
    gauged = data.index_select(1, permutation).index_select(2, permutation)
    if has_nonunit_phase:
        if not torch.is_complex(gauged):
            complex_dtype = (
                torch.complex128 if gauged.dtype == torch.float64 else torch.complex64
            )
            gauged = gauged.to(complex_dtype)
        p_vec = torch.tensor(phase_ratios, dtype=gauged.dtype, device=data.device)
        gauged = p_vec.conj().view(1, -1, 1) * gauged * p_vec.view(1, 1, -1)
    # m = 0 exchanges the sites and leaves a real matrix real. Skipping the
    # phase also keeps the rectangular FFT path off torch.exp.
    if all(shift == 0 for shift in cell):
        return gauged
    if not torch.is_complex(gauged):
        complex_dtype = (
            torch.complex128 if gauged.dtype == torch.float64 else torch.complex64
        )
        gauged = gauged.to(complex_dtype)

    fractional = np.mod(np.asarray(k_space.fractional_coords(), dtype=np.float64), 1.0)
    coords = torch.tensor(
        np.array(fractional[:, : len(scale)], dtype=np.float64, copy=True),
        dtype=torch.float64,
        device=data.device,
    )
    phase = torch.exp(
        -2j
        * torch.pi
        * (coords @ torch.tensor(cell, dtype=torch.float64, device=data.device))
    ).to(gauged.dtype)
    restored = gauged.clone()
    for row in anchor:
        for column in partner:
            restored[:, row, column] = gauged[:, row, column] * phase
            restored[:, column, row] = gauged[:, column, row] * phase.conj()
    return restored


def upsample(tensor: Tensor, scale: Tuple[int, ...]) -> Tensor:
    r"""
    Interpolate a momentum-resolved matrix tensor onto a denser BZ grid.

    The interpolation is performed in the localized (Wannier) representation:
    the sampled matrices are inverse Fourier transformed to hopping matrices on
    the original finite real-space cell, then evaluated on the momentum grid
    of the refined cell.  ``scale=(s1, ..., sd)`` divides each primitive
    vector by the corresponding positive integer and multiplies the real-space
    boundary generators by those same factors, so the physical torus is
    unchanged on a rectangular cell while the number of momentum sectors grows
    by ``prod(scale)``.  Unit-cell coordinates are multiplied by ``scale`` and
    reduced into the new primitive cell.  Distinct supercell images that land
    on one primitive site are merged.

    One coarsening cycle is the case this refinement is built for.  A
    two-sublattice crystal coarsened by a factor of 3 can map a ``1/4`` internal
    offset to ``3/4``.  ``upsample(..., (3, 3, 3))`` restores the primitive
    vectors and reduces ``3/4`` back to ``1/4``.  Leaving the coarse basis in
    place repeats only the supercell sublattice rather than restoring the
    primitive crystal.

    Centered representatives of the original translation quotient are used.
    At an even-period boundary, the half-period translation is assigned to the
    negative representative.  This convention is deterministic and generally
    gives the locality-friendly interpolation used for Wannier Hamiltonians.
    On a non-orthogonal cell the centered cube sticks out through the
    Wigner–Seitz boundary.  The blocked sublattice is restored on the coarse
    mesh first: a reversed ``3/4`` bond is exchanged and multiplied by the
    Bloch phase of the dropped coarse cell, so the orbital separation that
    enters the minimum-image search is the refined ``1/4``.  Each matrix
    element is then shared equally over every shortest image of the decay-scan
    bond ``-R + τ_j - τ_i``, ties included.  The conjugate cardinal evaluation
    stores that coefficient at ``-R`` and is placed with the opposite Fourier
    sign, so both evaluations describe one bond.  The centered representative
    is not privileged: on an even mesh it is not the negative of its partner,
    and keeping it whole breaks ``H_ij(R) = H_ji(-R)†``.  Coarse-grid values of
    the gauged Hamiltonian are unchanged by the image search, because every
    accepted image differs from the centered cell by a supercell translation.

    Blocking can invert a two-site bond: ``3 * 1/4 = 3/4`` is the long
    representative of ``-1/4``, while ``5 * 1/4 = 5/4`` reduces to ``+1/4``
    and does not reverse.  Folding a reversed label without changing ``H(k)``
    points the short bond at the wrong neighbor.  When the folded labels stay
    unique and the scaled separation is the opposite of the stored minimum
    image, the matrix is conjugated by the sublattice exchange and the Bloch
    phase of that coarse cell.  Bonds already in the minimum image, and
    supercell images that still share a primitive site, are not regauged.

    Parameters
    ----------
    tensor : Tensor
        Matrix tensor with dims ``(MomentumSpace, HilbertSpace, HilbertSpace)``.
        Its leading momentum space must be the complete Brillouin-zone grid of
        a finite periodic lattice.
    scale : Tuple[int, ...]
        Positive integer enlargement factor for each real-space boundary
        generator.

    Returns
    -------
    Tensor
        Interpolated tensor with dims ``(new_momentum_space, B_left, B_right)``.
        Spatial Bloch spaces are rebased onto the refined finite lattice.
        Offsets are reduced into that primitive cell when every basis label
        stays unique, so a coarse pair at ``0`` and ``3/4`` becomes ``0`` and
        ``1/4``.  Supercell images that would share one primitive site keep
        their cell index.  Complex input keeps its dtype.  Real input stays
        real when the sublattice exchange has cell ``m = 0``.  A nonzero Bloch
        phase promotes the matrix to complex.

    Notes
    -----
    This is exact on the original momentum grid but does not create additional
    physical information.  Reliable interpolation requires a consistent,
    localized Bloch/orbital gauge; independently sorted eigenvalues are not a
    substitute for the matrix-valued input.
    """
    if tensor.rank() != 3:
        raise ValueError(
            "upsample requires a rank-3 tensor with dims "
            "(MomentumSpace, HilbertSpace, HilbertSpace)."
        )
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError("upsample requires the first dimension to be a MomentumSpace.")
    if not isinstance(tensor.dims[1], HilbertSpace) or not isinstance(
        tensor.dims[2], HilbertSpace
    ):
        raise TypeError("upsample requires both matrix dimensions to be HilbertSpace.")
    if tensor.dims[1] != tensor.dims[2] or tensor.data.shape[1] != tensor.data.shape[2]:
        raise ValueError("upsample requires equal, square Hilbert-space matrix legs.")

    k_space = cast(MomentumSpace, tensor.dims[0])
    if k_space.dim == 0:
        raise ValueError("upsample requires a nonempty MomentumSpace.")
    reciprocal = _wannier_reciprocal_lattice(k_space)
    lattice = reciprocal.dual
    dim = lattice.dim

    if not isinstance(scale, tuple):
        raise TypeError("upsample scale must be a tuple of positive integers.")
    if len(scale) != dim:
        raise ValueError(
            f"upsample scale must have one entry per spatial dimension ({dim}), "
            f"got {len(scale)}."
        )
    if any(isinstance(value, bool) or not isinstance(value, int) for value in scale):
        raise TypeError("upsample scale entries must be positive integers (not bools).")
    if any(value <= 0 for value in scale):
        raise ValueError("upsample scale entries must all be positive.")

    # The interpolation contract requires the complete character group, not an
    # arbitrary path/subset that happens to use the same reciprocal lattice.
    complete_k_space = brillouin_zone(reciprocal)
    if k_space != complete_k_space:
        raise ValueError(
            "upsample requires the complete Brillouin-zone momentum grid in "
            "its canonical order."
        )

    boundary = lattice.boundaries.basis
    scale_matrix = ImmutableDenseMatrix.diag(*scale)
    # Column scaling is the momentum-grid enlargement used by the interpolant
    # below.  On a rectangular cell it equals ``scale_matrix @ boundary``, so
    # the refined primitive vectors describe the same physical torus.
    enlarged_boundary = ImmutableDenseMatrix(boundary @ scale_matrix)
    refined_basis = ImmutableDenseMatrix(lattice.basis @ scale_matrix.inv())

    def _as_column(rep: ImmutableDenseMatrix) -> ImmutableDenseMatrix:
        if rep.shape != (dim, 1):
            rep = ImmutableDenseMatrix(rep).reshape(dim, 1)
        return rep

    def _fractional_entry(entry: sy.Expr) -> sy.Expr:
        # Stay off ``sy.floor`` for rational coordinates.  The rectangular FFT
        # path is tested to avoid that call, which the dense kernel uses when
        # it recenters translations.
        value = sy.together(entry)
        if value.is_integer:
            return sy.Integer(0)
        if value.is_rational:
            rational = sy.Rational(value)
            return sy.Rational(int(rational.p) % int(rational.q), int(rational.q))
        return value - sy.floor(value)

    def _primitive_fraction(rep: ImmutableDenseMatrix) -> ImmutableDenseMatrix:
        column = _as_column(rep)
        return ImmutableDenseMatrix(
            dim, 1, [_fractional_entry(column[i, 0]) for i in range(dim)]
        )

    # Merge supercell images that become the same primitive site.  Without
    # this, a coarsened two-sublattice cell keeps its enlarged supercell basis
    # and centers at 0 and 3/4 rather than reducing to the primitive cell.
    merged_sites: OrderedDict[tuple[sy.Expr, ...], tuple[str, ImmutableDenseMatrix]] = (
        OrderedDict()
    )
    for name, site in lattice.unit_cell.items():
        reduced = _primitive_fraction(scale_matrix @ _as_column(site.rep))
        key = tuple(reduced[i, 0] for i in range(dim))
        if key not in merged_sites:
            merged_sites[key] = (name, reduced)
    fine_lattice = Lattice(
        basis=refined_basis,
        boundaries=PeriodicBoundary(enlarged_boundary),
        unit_cell={name: rep for name, rep in merged_sites.values()},
    )
    new_k_space = brillouin_zone(fine_lattice.dual)

    def _rehome_bloch_space(space: HilbertSpace) -> HilbertSpace:
        """Re-express spatial states in the refined cell.

        Rebasing multiplies lattice coordinates by ``scale``.  Those
        coordinates are then reduced into the primitive cell when every
        basis label stays unique.  A coarsened two-sublattice pair at ``0`` and
        ``3/4`` therefore becomes the primitive pair ``0`` and ``1/4``, which
        inversion about the bond midpoint permutes.  Leaving ``3/4`` at
        ``9/4`` makes that image miss the stored partner.  Supercell images
        that would land on one primitive site keep their cell index, so a
        supercell Hamiltonian does not collapse onto two labels.
        """
        states: list[U1Basis] = []
        rebased: list[Offset] = []
        for element in space.elements():
            state = cast(U1Basis, element)
            try:
                offset = state.irrep_of(Offset)
            except ValueError:
                # Abstract/non-spatial Hilbert spaces remain valid matrix labels.
                return space
            states.append(state)
            rebased.append(offset.rebase(fine_lattice))

        folded_states = [
            state.replace(offset.fractional())
            for state, offset in zip(states, rebased, strict=True)
        ]
        # Two supercell images can share one primitive site.  Building that
        # space would drop a label and break the matrix axis, so keep the
        # cell index instead.
        if len(set(folded_states)) == len(folded_states):
            return HilbertSpace.new(folded_states)
        return HilbertSpace.new(
            state.replace(offset) for state, offset in zip(states, rebased, strict=True)
        )

    left_space = _rehome_bloch_space(cast(HilbertSpace, tensor.dims[1]))
    right_space = _rehome_bloch_space(cast(HilbertSpace, tensor.dims[2]))

    # A diagonal positive boundary has the canonical Cartesian-product momentum
    # order used by ``brillouin_zone``.  Exploit that separability with FFTs:
    # memory is O(N_new * bands^2), rather than O(N_new * N_old), and runtime is
    # O(N_new log N_new), rather than quadratic.  Keep the dense implementation
    # below as the general fallback for skew periodic cells.
    rectangular_shape = lattice.diagonal_periods

    if rectangular_shape is not None:
        matrix_shape = tuple(tensor.data.shape[1:])
        coarse_space = cast(HilbertSpace, tensor.dims[1])
        gauged = _restore_inverted_sublattice(
            tensor.data,
            coarse_space,
            k_space,
            scale,
            fine_lattice,
        )
        fine_basis = np.array(refined_basis.evalf(), dtype=float)
        interpolated = _rectangular_upsample_data(
            gauged.reshape(*rectangular_shape, *matrix_shape),
            rectangular_shape,
            scale,
            basis=fine_basis,
            orbital_offsets=_scaled_orbital_offsets(coarse_space, scale),
        ).reshape(-1, *matrix_shape)
        return Tensor(
            data=interpolated,
            dims=(new_k_space, left_space, right_space),
        )

    # Only the dense cardinal kernel needs explicit centered translations.
    # The rectangular FFT path above applies the same convention directly in
    # integer index space.
    boundary_inv = boundary.inv()
    centered_reps: list[ImmutableDenseMatrix] = []
    for rep in lattice.boundaries.representatives():
        coeff = boundary_inv @ rep
        shift = ImmutableDenseMatrix(
            [sy.floor(coeff[i, 0] + sy.Rational(1, 2)) for i in range(dim)]
        )
        centered_reps.append(ImmutableDenseMatrix(rep - boundary @ shift))

    real_dtype = (
        torch.float32
        if tensor.data.dtype
        in (torch.float16, torch.bfloat16, torch.float32, torch.complex64)
        else torch.float64
    )
    complex_dtype = torch.complex64 if real_dtype == torch.float32 else torch.complex128
    device = tensor.data.device
    old_k = torch.tensor(
        np.array(k_space.fractional_coords(), dtype=np.float64, copy=True),
        dtype=real_dtype,
        device=device,
    )
    new_k = torch.tensor(
        np.array(new_k_space.fractional_coords(), dtype=np.float64, copy=True),
        dtype=real_dtype,
        device=device,
    )
    translations = torch.tensor(
        [[float(rep[i, 0]) for i in range(dim)] for rep in centered_reps],
        dtype=real_dtype,
        device=device,
    )
    old_kernel = torch.exp(
        (-2j * torch.pi * (old_k @ translations.T)).to(complex_dtype)
    )
    new_kernel = torch.exp(
        (-2j * torch.pi * (new_k @ translations.T)).to(complex_dtype)
    )

    # The real part implements the symmetric ±R treatment of Nyquist modes.
    # Without it, an even grid assigns a self-conjugate half-period mode to one
    # sign only; complex interpolation coefficients then turn Hermitian input
    # blocks non-Hermitian between samples.  Real cardinal weights interpolate
    # every original block exactly while preserving conjugation relations.
    gauged = _restore_inverted_sublattice(
        tensor.data,
        cast(HilbertSpace, tensor.dims[1]),
        k_space,
        scale,
        fine_lattice,
    )
    weights = (new_kernel @ old_kernel.conj().T).real / k_space.dim
    interpolated = torch.einsum("nk,kab->nab", weights.to(gauged.dtype), gauged)
    return Tensor(
        data=interpolated,
        dims=(new_k_space, left_space, right_space),
    )


def interpolate_path(
    recip: ReciprocalLattice,
    waypoints: Sequence[str],
    points: KPointSet,
    n_points: int = 100,
    wrap_fractional: bool = True,
) -> BzPath:
    """
    Build a sampled Brillouin-zone path in a reciprocal lattice.

    Parameters
    ----------
    recip : ReciprocalLattice
        Reciprocal lattice in which waypoint coordinates are interpreted.
    waypoints : Sequence[str]
        Waypoint names in path order, e.g. `["G", "X", "M", "G"]`.
    n_points : int
        Number of samples used along the full interpolated path.
    points : KPointSet
        Named reciprocal-space points carrying their source reciprocal lattice.
        They are rebased to `recip` before interpolation.
    wrap_fractional : bool, default=True
        If True, wrap each rebased waypoint into the canonical fractional cell
        before interpolation. Set to False to preserve raw rebased coordinates.
    Returns
    -------
    BzPath
        Sampled Brillouin-zone path with momentum space, waypoint labels, and
        path-order metadata.

    Raises
    ------
    TypeError
        If `points` is not a [`KPointSet`][qten.geometries.spatials.KPointSet].
    ValueError
        If fewer than two waypoints are supplied, if a named waypoint is not
        present in `points`, if `n_points` is too small for the number of
        waypoints, or if all waypoints are identical.

    Examples
    --------
    ```python
    path = interpolate_path(
        recip,
        waypoints=["G", "X", "M"],
        points=KPointSet.from_points(
            recip,
            {"G": (0.0, 0.0), "X": (0.5, 0.0), "M": (0.5, 0.5)},
        ),
    )
    ```

    ```python
    path = interpolate_path(
        recip=new_recip,
        waypoints=["G", "X", "M"],
        points=original_kpoints,  # KPointSet tied to old reciprocal basis
    )
    ```
    """
    if not isinstance(points, KPointSet):
        raise TypeError("points must be provided as a KPointSet.")
    if len(waypoints) < 2:
        raise ValueError("At least two waypoints are required to define a path.")
    rebased_points = points.rebase(recip)

    resolved_wp: list[Momentum] = []
    dim = recip.dim
    for i, wp in enumerate(waypoints):
        if wp not in rebased_points.points:
            raise ValueError(
                f"Waypoint {i} is the name '{wp}' but it was not found in "
                f"the points dictionary. Available names: "
                f"{sorted(rebased_points.points.keys()) if rebased_points.points else '(empty)'}."
            )
        rebased_wp = rebased_points.points[wp]
        resolved_wp.append(rebased_wp.fractional() if wrap_fractional else rebased_wp)

    if n_points < len(resolved_wp):
        raise ValueError(
            f"n_points ({n_points}) must be >= number of waypoints ({len(resolved_wp)})."
        )

    basis_mat = np.array(recip.basis.evalf(), dtype=float)
    wp_frac = np.array(
        [[float(k.rep[j, 0]) for j in range(dim)] for k in resolved_wp],
        dtype=float,
    )
    wp_cart = wp_frac @ basis_mat.T

    seg_lengths = np.array(
        [
            np.linalg.norm(wp_cart[i + 1] - wp_cart[i])
            for i in range(len(resolved_wp) - 1)
        ]
    )
    total_length = seg_lengths.sum()
    n_segments = len(resolved_wp) - 1

    if total_length < 1e-15:
        raise ValueError("All waypoints are identical; path has zero length.")

    remaining = n_points - n_segments - 1
    interior_per_seg = np.zeros(n_segments, dtype=int)
    if remaining > 0:
        ideal = (seg_lengths / total_length) * remaining
        interior_per_seg = np.floor(ideal).astype(int)
        deficit = remaining - interior_per_seg.sum()
        fracs = ideal - interior_per_seg
        for idx in np.argsort(-fracs)[:deficit]:
            interior_per_seg[idx] += 1

    all_fracs: list[np.ndarray] = []
    waypoint_indices: list[int] = []

    for seg in range(n_segments):
        n_interior = int(interior_per_seg[seg])
        n_seg_points = n_interior + 1
        t_vals = np.linspace(0.0, 1.0, n_seg_points, endpoint=False)
        start = wp_frac[seg]
        end = wp_frac[seg + 1]
        waypoint_indices.append(len(all_fracs))
        for t in t_vals:
            all_fracs.append(start + t * (end - start))

    waypoint_indices.append(len(all_fracs))
    all_fracs.append(wp_frac[-1])

    seen: dict[Momentum, int] = {}
    unique_momenta: list[Momentum] = []
    path_order: list[int] = []

    for frac in all_fracs:
        rep = ImmutableDenseMatrix(
            [sy.Rational(f).limit_denominator(10**9) for f in frac]
        )
        k = Momentum(rep=rep, space=recip)
        if k not in seen:
            seen[k] = len(unique_momenta)
            unique_momenta.append(k)
        path_order.append(seen[k])

    structure: OrderedDict[Momentum, int] = OrderedDict(
        (k, i) for i, k in enumerate(unique_momenta)
    )
    k_space = MomentumSpace(structure=structure)

    all_cart = np.stack(all_fracs) @ basis_mat.T
    diffs = np.diff(all_cart, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    positions = np.concatenate(([0.0], np.cumsum(dists)))

    return BzPath(
        k_space=k_space,
        labels=tuple(waypoints),
        waypoint_indices=tuple(waypoint_indices),
        path_order=tuple(path_order),
        path_positions=tuple(float(p) for p in positions),
    )


def _reciprocal_of_momentum_space(k_space: MomentumSpace) -> ReciprocalLattice:
    """Return the unique reciprocal lattice, preserving the historical errors."""
    if k_space.dim == 0:
        raise ValueError("MomentumSpace is empty")
    try:
        found = k_space.extract(ReciprocalLattice)
    except ValueError as exc:
        if "unique ReciprocalLattice" in str(exc):
            raise ValueError("Invalid BZ") from exc
        raise
    if not isinstance(found, ReciprocalLattice):
        raise TypeError(
            f"Space of momentum should be ReciprocalLattice, but got {type(found)}"
        )
    return found


def _wannier_reciprocal_lattice(k_space: MomentumSpace) -> ReciprocalLattice:
    return _reciprocal_of_momentum_space(k_space)
