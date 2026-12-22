"""Hermiticity, point-group, and time-reversal residuals of a Bloch operator.

The checks are dimension-agnostic. A caller supplies the point group and the
real-space fixpoint; time reversal is optional. ``polish_symmetry`` replaces
roundoff by the group average and leaves a matrix that already breaks the
symmetry untouched.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from ..geometries import Offset, ReciprocalLattice
from ..linalg.tensors import Tensor, norm
from ..phys.spin import Spin, as_spin, contains_spin
from ..precision import get_precision_config
from ..symbolics.hilbert_space import HilbertSpace
from ..symbolics.state_space import MomentumBlockSpace, MomentumSpace
from .action import SymmetryGroupLike, bind_symmetry
from .elements import PointGroupOpr
from .ops import _unwrapped_offset_image, hilbert_repr

_Log = Callable[[str, float], None]


def mesh_fractional_rows(momenta: MomentumSpace | Sequence[Any]) -> np.ndarray:
    """Fractional coordinates of a reciprocal mesh, one row per momentum.

    A [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] uses its
    cached coordinate array. A bare sequence falls back to the coordinate
    column of each momentum.
    """
    precision = get_precision_config()
    if isinstance(momenta, MomentumSpace):
        coords = momenta.fractional_coords()
        if coords.dtype == precision.np_float:
            return coords
        return np.asarray(coords, dtype=precision.np_float)
    if len(momenta) == 0:
        return np.zeros((0, 0), dtype=precision.np_float)
    dimension = int(momenta[0].space.dim)
    rows = np.empty((len(momenta), dimension), dtype=precision.np_float)
    for index, momentum in enumerate(momenta):
        rep = momentum.rep
        for axis in range(dimension):
            rows[index, axis] = float(rep[axis, 0])
    return rows


def scaled_mesh_keys(fractions: np.ndarray, period: int) -> np.ndarray:
    """Integer mesh keys of fractional coordinates on a cell of volume ``period``."""
    wrapped = fractions - np.floor(fractions)
    return np.rint(wrapped * period).astype(np.int64) % period


def _pack_rows(keys: np.ndarray, radix: int) -> np.ndarray | None:
    """Pack nonnegative integer rows into one int64, or ``None`` on overflow."""
    table = np.ascontiguousarray(keys, dtype=np.int64)
    count, dimension = table.shape
    if dimension == 0:
        return np.zeros(count, dtype=np.int64)
    limit = np.iinfo(np.int64).max
    scale = 1
    packed = np.zeros(count, dtype=np.int64)
    for axis in range(dimension):
        column = table[:, axis]
        if scale != 1 and count and int(column.max()) > limit // scale:
            return None
        packed = packed + column * np.int64(scale)
        if axis + 1 == dimension:
            break
        if radix <= 1 or scale > limit // radix:
            return None
        scale *= radix
    return packed


def _row_void(keys: np.ndarray) -> np.ndarray:
    """View each integer row as one void key so argsort can order them."""
    table = np.ascontiguousarray(keys, dtype=np.int64)
    if table.shape[1] == 0:
        return np.zeros(table.shape[0], dtype=np.int64)
    width = table.dtype.itemsize * table.shape[1]
    return table.view(np.dtype((np.void, width))).reshape(-1)


class _RowIndex:
    """Vectorized row lookup: pack to int64, or void-sort when that overflows."""

    def __init__(self, keys: np.ndarray, radix: int) -> None:
        self._radix = int(radix)
        packed = _pack_rows(keys, self._radix)
        self._packed = packed is not None
        source = packed if packed is not None else _row_void(keys)
        self._order = np.argsort(source, kind="mergesort")
        self._sorted = source[self._order]
        if self._sorted.size < 2:
            self.unique = True
        else:
            self.unique = bool(np.all(self._sorted[1:] != self._sorted[:-1]))

    def locate(self, keys: np.ndarray) -> np.ndarray | None:
        """Return the reference row of every query, or ``None`` if one is missing."""
        if not self.unique:
            return None
        source = _pack_rows(keys, self._radix) if self._packed else _row_void(keys)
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


def _mesh_image(
    index: _RowIndex,
    fractions: np.ndarray,
    rotation: np.ndarray,
    shift: np.ndarray,
    period: int,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Integer image of every mesh row. Missing rows come back as ``None``."""
    wrapped = fractions @ np.asarray(rotation, dtype=float).T + np.asarray(
        shift, dtype=float
    )
    wrapped = wrapped - np.floor(wrapped)
    return index.locate(scaled_mesh_keys(wrapped, period)), wrapped


def _one_to_one(destination: np.ndarray) -> bool:
    return np.unique(destination).size == destination.size


def spinful_band_blocks(
    opr: PointGroupOpr,
    space: Any,
    wrapped: np.ndarray,
    reciprocal_basis: np.ndarray,
) -> torch.Tensor:
    """``D(g, k) = exp(-i (g k) · T) D(g, Γ)``, one row per mesh momentum.

    ``T`` is the cell translation folded out of each orbital's image, the same
    vector the Fourier kernel reads from ``(r - r.fractional())``.
    """
    gamma = hilbert_repr(opr, space).data
    images: list[Any] = []
    try:
        for state in space.elements():
            images.append(_unwrapped_offset_image(opr, state.irrep_of(Offset)))
    except ValueError:
        images = []
    if not images:
        return gamma.unsqueeze(0).expand(wrapped.shape[0], -1, -1).contiguous()
    precision = get_precision_config()
    columns = []
    for image in images:
        cell = image - image.fractional()
        columns.append(
            np.array(cell.to_vec(np.ndarray), dtype=precision.np_float).reshape(-1)
        )
    translations = np.stack(columns, axis=1)
    exponent = (-1j * (wrapped @ reciprocal_basis.T) @ translations).astype(
        np.complex128
    )
    phase = torch.from_numpy(np.ascontiguousarray(exponent)).to(
        device=gamma.device, dtype=gamma.dtype
    )
    return gamma.unsqueeze(0) * torch.exp(phase).unsqueeze(1)


def hermiticity_error(operator: Tensor) -> float:
    """Relative residual ``||H - H†|| / ||H||``."""
    adjoint = operator.h(-2, -1)
    base = float(norm(operator).data.item())
    if base == 0.0:
        return 0.0
    return float(norm(operator - adjoint).data.item()) / base


def time_reversal_unitary(space: Any) -> np.ndarray | None:
    """Real matrix of ``i sigma_y`` in the orbital basis, or ``None`` without spin."""
    index_of: dict[tuple[Any, ...], int] = {}
    parsed: list[tuple[tuple[Any, ...], Any, int]] = []
    for psi in space.elements():
        try:
            spin = as_spin(psi.irrep_of(Spin))
        except ValueError:
            return None
        if spin is None:
            return None
        nons = tuple(rep for rep in psi.base if as_spin(rep) is None)
        index = int(space.structure[psi])
        index_of[(nons, spin)] = index
        parsed.append((nons, spin, index))
    width = int(getattr(space, "dim", len(parsed)))
    theta = np.zeros((width, width), dtype=float)
    for nons, spin, index in parsed:
        partner = Spin.down if spin.is_up else Spin.up
        other = index_of.get((nons, partner))
        if other is None:
            return None
        theta[other, index] = 1.0 if spin.is_up else -1.0
    return theta


def _rounded_fractions(operator: Tensor) -> np.ndarray:
    """Fractional coordinates rounded the same way as a momentum-pair lookup."""
    space = operator.dims[0]
    if isinstance(space, MomentumSpace):
        return np.round(np.mod(space.fractional_coords(), 1.0), 6)
    rows = []
    for momentum in space.elements():
        point = momentum[0] if isinstance(momentum, tuple) else momentum
        dimension = int(point.rep.shape[0])
        rows.append(
            [round(float(point.rep[axis, 0]) % 1.0, 6) for axis in range(dimension)]
        )
    return np.array(rows, dtype=float)


def _time_reversal_partner(operator: Tensor) -> np.ndarray | None:
    fractions = _rounded_fractions(operator)
    if fractions.size == 0:
        return np.zeros(0, dtype=np.int64)
    scale = 10**8
    reference = np.rint(np.round(fractions, 8) * scale).astype(np.int64)
    partner = np.rint(np.round(np.mod(-fractions, 1.0), 8) * scale).astype(np.int64)
    # Coordinates sit in ``0 .. 1e8``. Three of those do not pack into int64,
    # so the lookup falls back to a void-key search.
    index = _RowIndex(reference, scale + 1)
    if not index.unique:
        return None
    return index.locate(partner)


def time_reversal_error(operator: Tensor) -> float | None:
    """Relative residual ``||U H(k)* U^T - H(-k)|| / ||H||``.

    Returns ``None`` when the mesh does not contain ``-k`` or the basis has no spin.
    """
    theta = time_reversal_unitary(operator.dims[1])
    if theta is None:
        return None
    partner = _time_reversal_partner(operator)
    if partner is None:
        return None
    data = operator.data.detach().cpu().numpy()
    rotated = np.matmul(theta, np.matmul(data.conj(), theta.T))
    base = float(np.linalg.norm(data))
    if base == 0.0:
        return 0.0
    return float(np.linalg.norm(rotated - data[partner]) / base)


def _group_members(group: Any) -> tuple[Any, ...]:
    if hasattr(group, "elements"):
        return tuple(group.elements())
    return tuple(group)


def _placed(element: Any, center: Any) -> PointGroupOpr:
    operation = (
        element if isinstance(element, PointGroupOpr) else PointGroupOpr(element)
    )
    return operation.fixpoint_at(center, rebase=True)


def _center_of(fixpoint: Any, lattice: Any) -> Any:
    if isinstance(fixpoint, Offset):
        return fixpoint
    if callable(fixpoint):
        return fixpoint(lattice)
    return fixpoint


def _probe():
    from ..bands import _probe_affine, bandtransform

    return _probe_affine, bandtransform


def _symmetry_error_fast(
    operator: Tensor,
    group: Any,
    fixpoint: Any,
    base_norm: float,
    log: _Log | None,
    log_label: str,
    average: torch.Tensor | None = None,
) -> float | tuple[float, torch.Tensor] | None:
    """Max relative residual of every group element, without a symbolic k-map.

    Returns ``None`` when the operator is not a spinful momentum-space matrix
    on a reciprocal mesh, so the caller can use ``bandtransform``. When
    ``average`` is given, the same scan also returns the point-group average
    of that tensor.
    """
    if (
        operator.rank() != 3
        or not isinstance(operator.dims[1], HilbertSpace)
        or not contains_spin(operator.dims[1])
    ):
        return None
    space = operator.dims[0]
    momenta: MomentumSpace | list[Any]
    momenta = space if isinstance(space, MomentumSpace) else list(space.elements())
    if isinstance(momenta, MomentumSpace):
        if momenta.dim == 0:
            return None
        reciprocal = momenta.extract(ReciprocalLattice)
        count = momenta.dim
    else:
        if not momenta:
            return None
        reciprocal = momenta[0].space
        count = len(momenta)
    lattice = getattr(reciprocal, "lattice", None)
    if lattice is None:
        return None
    precision = get_precision_config()
    boundary = np.array(lattice.boundaries.basis.evalf(), dtype=precision.np_float)
    period = abs(int(round(float(np.linalg.det(boundary)))))
    if period == 0:
        return None
    fractions = mesh_fractional_rows(momenta)
    mesh_index = _RowIndex(scaled_mesh_keys(fractions, period), period)
    if not mesh_index.unique or mesh_index._sorted.size != count:
        return None
    reciprocal_basis = np.array(reciprocal.basis.evalf(), dtype=precision.np_float)
    center = _center_of(fixpoint, reciprocal.dual)
    hamiltonian = operator.data
    probe, _bandtransform = _probe()
    max_err = 0.0
    accumulated = torch.zeros_like(average) if average is not None else None
    order = 0
    for index, element in enumerate(_group_members(group)):
        started = time.perf_counter()
        opr = _placed(element, center)
        rotation, shift, _trace = probe(
            lambda momentum, opr=opr: opr @ momentum, reciprocal
        )
        destination, wrapped = _mesh_image(
            mesh_index, fractions, rotation, shift, period
        )
        if destination is None or not _one_to_one(destination):
            return None
        left = spinful_band_blocks(opr, operator.dims[1], wrapped, reciprocal_basis)
        if operator.dims[2] is operator.dims[1]:
            right = left
        else:
            right = spinful_band_blocks(
                opr, operator.dims[2], wrapped, reciprocal_basis
            )
        slots = torch.as_tensor(destination, dtype=torch.long)
        transformed = left @ hamiltonian @ right.mH
        gathered = hamiltonian[slots]
        err = float(torch.linalg.norm(transformed - gathered).item()) / base_norm
        max_err = max(max_err, err)
        if accumulated is not None and average is not None:
            left_avg = left.to(dtype=average.dtype)
            right_avg = (
                left_avg
                if operator.dims[2] is operator.dims[1]
                else right.to(dtype=average.dtype)
            )
            accumulated = accumulated + left_avg.mH @ average[slots] @ right_avg
        order += 1
        if log is not None:
            log(f"{log_label} {index}", started)
    if average is None:
        return max_err
    if order == 0 or accumulated is None:
        return None
    return max_err, accumulated / order


def _symmetry_error_elements(
    operator: Tensor,
    group: Any,
    fixpoint: Any,
    base_norm: float,
    log: _Log | None,
    log_label: str,
) -> float:
    """Same element-wise maximum, through ``bandtransform``."""
    from ..geometries import ReciprocalLattice

    lattice = operator.dims[0].extract(ReciprocalLattice).dual
    center = _center_of(fixpoint, lattice)
    bandtransform = _probe()[1]
    max_err = 0.0
    for index, element in enumerate(_group_members(group)):
        started = time.perf_counter()
        opr = _placed(element, center)
        transformed = bandtransform(opr, operator, opt="both").align_all(operator.dims)
        err = float(norm(transformed - operator).data.item()) / base_norm
        max_err = max(max_err, err)
        if log is not None:
            log(f"{log_label} {index}", started)
    return max_err


def point_group_symmetry_error(
    operator: Tensor,
    group: Any,
    *,
    fixpoint: Any,
    log: _Log | None = None,
    log_label: str = "point-group element",
) -> float:
    """Max relative residual ``max_g ||g H g^{-1} - H|| / ||H||``."""
    base_norm = float(norm(operator).data.item())
    if base_norm == 0.0:
        return 0.0
    fast = _symmetry_error_fast(operator, group, fixpoint, base_norm, log, log_label)
    if isinstance(fast, tuple):
        return float(fast[0])
    if fast is not None:
        return fast
    return _symmetry_error_elements(
        operator, group, fixpoint, base_norm, log, log_label
    )


def point_group_subspace_error(
    frame: Tensor[Any],
    group: SymmetryGroupLike,
    *,
    fixpoint: Offset[Any] | None = None,
    normalized: bool = True,
) -> float:
    r"""Max subspace-projector symmetry residual over all group operations and momenta.

    When ``normalized=True`` (default), returns the dimensionless projector
    distance bounded in ``[0, 1]``:

    .. math::

        \max_{g \in G,\, k} \frac{\|g P(k) g^{-1} - P(k)\|_F}{\sqrt{2 r}}
        = \max_{g \in G,\, k} \sqrt{1 - \frac{\|W(k)^\dagger (\mathcal{A}_g W)(k)\|_F^2}{r}}.

    When ``normalized=False``, returns the unnormalized Frobenius projector
    distance :math:`\max_{g \in G,\, k} \|g P(k) g^{-1} - P(k)\|_F` matching
    :meth:`~qten.pointgroups.action.BoundMagneticAction.subspace_residual`.

    Works uniformly for ordinary :class:`~qten.pointgroups.finite.FinitePointGroup`,
    :class:`~qten.pointgroups.magnetic.MagneticPointGroup`,
    :class:`~qten.pointgroups.magnetic.PlacedMagneticPointGroup`, and
    :class:`~qten.pointgroups.magnetic_spacegroup.MagneticSpaceGroup` via
    :func:`~qten.pointgroups.action.bind_symmetry`.
    """
    if frame.rank() != 3:
        raise ValueError(
            f"point_group_subspace_error requires a rank-3 Bloch frame, got rank {frame.rank()}."
        )
    k_space = frame.dims[0]
    orb_space = frame.dims[1]
    if not isinstance(k_space, (MomentumSpace, MomentumBlockSpace)):
        raise TypeError(
            f"frame.dims[0] must be MomentumSpace or MomentumBlockSpace, got {type(k_space).__name__}."
        )
    if not isinstance(orb_space, HilbertSpace):
        raise TypeError(
            f"frame.dims[1] must be HilbertSpace, got {type(orb_space).__name__}."
        )
    rank_r = int(frame.data.shape[-1])
    if rank_r == 0 or int(frame.data.shape[0]) == 0:
        return 0.0

    action = bind_symmetry(
        group,
        k_space,
        orb_space,
        fixpoint=fixpoint,
        device=frame.device,
    )
    residual = action.subspace_residual(frame, reduction="max")
    raw = (
        float(residual)
        if isinstance(residual, (int, float))
        else float(residual.data.real.max().item())
    )
    if normalized:
        return raw / math.sqrt(2.0 * float(rank_r))
    return raw


def point_group_average(
    operator: Tensor,
    data: torch.Tensor,
    group: Any,
    *,
    fixpoint: Any,
) -> torch.Tensor:
    """Group average ``(1/|G|) sum_g g(k)^H H(gk) g(k)``.

    The fast residual checks ``g(k) H(k) g(k)^H = H(gk)``. The inverse, which
    leaves an already symmetric matrix fixed, is ``g(k)^H H(gk) g(k)``. A
    spinless operator uses the same pullback as its residual, through
    ``bandtransform``.
    """
    if operator.rank() != 3:
        raise RuntimeError("Upscaled Hamiltonian is not a momentum-space matrix.")
    if not isinstance(operator.dims[1], HilbertSpace) or not contains_spin(
        operator.dims[1]
    ):
        return _spinless_point_group_average(operator, data, group, fixpoint)
    space = operator.dims[0]
    momenta: MomentumSpace | list[Any]
    momenta = space if isinstance(space, MomentumSpace) else list(space.elements())
    if isinstance(momenta, MomentumSpace):
        if momenta.dim == 0:
            raise RuntimeError("Upscaled Hamiltonian has no reciprocal mesh.")
        reciprocal = momenta.extract(ReciprocalLattice)
        count = momenta.dim
    else:
        if not momenta or getattr(momenta[0], "space", None) is None:
            raise RuntimeError("Upscaled Hamiltonian has no reciprocal mesh.")
        reciprocal = momenta[0].space
        count = len(momenta)
    lattice = getattr(reciprocal, "lattice", None)
    if lattice is None:
        raise RuntimeError("Upscaled Hamiltonian has no real-space lattice.")
    precision = get_precision_config()
    boundary = np.array(lattice.boundaries.basis.evalf(), dtype=precision.np_float)
    period = abs(int(round(float(np.linalg.det(boundary)))))
    if period == 0:
        raise RuntimeError("Upscaled mesh has a vanishing cell volume.")
    fractions = mesh_fractional_rows(momenta)
    mesh_index = _RowIndex(scaled_mesh_keys(fractions, period), period)
    if not mesh_index.unique or mesh_index._sorted.size != count:
        raise RuntimeError("Mesh is not a full reciprocal cell.")
    reciprocal_basis = np.array(reciprocal.basis.evalf(), dtype=precision.np_float)
    center = _center_of(fixpoint, reciprocal.dual)
    probe, _bandtransform = _probe()
    accumulated = torch.zeros_like(data)
    order = 0
    for element in _group_members(group):
        opr = _placed(element, center)
        rotation, shift, _trace = probe(
            lambda momentum, opr=opr: opr @ momentum, reciprocal
        )
        destination, wrapped = _mesh_image(
            mesh_index, fractions, rotation, shift, period
        )
        if destination is None:
            raise RuntimeError("Point group does not preserve the upscaled mesh.")
        if not _one_to_one(destination):
            raise RuntimeError(
                "Point-group image of the upscaled mesh is not one-to-one."
            )
        left = spinful_band_blocks(opr, operator.dims[1], wrapped, reciprocal_basis).to(
            dtype=data.dtype
        )
        if operator.dims[2] is operator.dims[1]:
            right = left
        else:
            right = spinful_band_blocks(
                opr, operator.dims[2], wrapped, reciprocal_basis
            ).to(dtype=data.dtype)
        gathered = data[torch.as_tensor(destination, dtype=torch.long)]
        accumulated = accumulated + left.mH @ gathered @ right
        order += 1
    if order == 0:
        raise RuntimeError("Point group has no elements to average.")
    return accumulated / order


def _spinless_point_group_average(
    operator: Tensor,
    data: torch.Tensor,
    group: Any,
    fixpoint: Any,
) -> torch.Tensor:
    """Pull every group image back with ``bandtransform`` and average them."""
    from ..geometries import ReciprocalLattice

    lattice = operator.dims[0].extract(ReciprocalLattice).dual
    center = _center_of(fixpoint, lattice)
    bandtransform = _probe()[1]
    current = Tensor(data=data, dims=operator.dims)
    accumulated = torch.zeros_like(data)
    order = 0
    for element in _group_members(group):
        opr = _placed(element, center)
        transformed = bandtransform(opr, current, opt="both").align_all(operator.dims)
        accumulated = accumulated + transformed.data
        order += 1
    if order == 0:
        raise RuntimeError("Point group has no elements to average.")
    return accumulated / order


def time_reversal_average(operator: Tensor, data: torch.Tensor) -> torch.Tensor:
    """``(H(k) + U_T^H H(-k)* U_T) / 2``, the inverse of the diagnostic map.

    The residual uses ``U_T H(k)* U_T^T = H(-k)`` with real ``U_T = i sigma_y``,
    so the covariant partner of ``H(k)`` is ``U_T^T H(-k)* U_T``.
    """
    theta = time_reversal_unitary(operator.dims[1])
    if theta is None:
        raise RuntimeError(
            "Upscaled Hamiltonian has no spin, so time reversal is undefined."
        )
    partner = _time_reversal_partner(operator)
    if partner is None:
        raise RuntimeError("Upscaled mesh does not contain -k.")
    unitary = torch.as_tensor(theta, dtype=data.dtype, device=data.device)
    reversed_h = data[torch.as_tensor(partner, dtype=torch.long)].conj()
    restored = torch.einsum("ia,kaj,jb->kib", unitary.T, reversed_h, unitary)
    return 0.5 * (data + restored)


def polish_symmetry(
    operator: Tensor,
    group: Any,
    *,
    fixpoint: Any,
    time_reversal: bool = True,
    log: _Log | None = None,
    log_label: str = "point-group element",
    residual_name: str = "point_group",
) -> tuple[Tensor, dict[str, float]]:
    """Assert the symmetry, then replace roundoff by the group average.

    A raw point-group or time-reversal residual of ``1e-5`` or more is a real
    break and still raises. After the average, both residuals and the
    hermiticity residual must sit at roundoff, and the matrix may move only by
    that residual. ``time_reversal=False`` skips the antiunitary average, as
    for a Chern insulator.
    """
    if not isinstance(time_reversal, bool):
        raise TypeError(f"time_reversal must be a bool, got {time_reversal!r}")
    base_norm = float(norm(operator).data.item())
    data: torch.Tensor | None = None
    averaged: torch.Tensor | None = None
    if base_norm == 0.0:
        raw_group = 0.0
    else:
        data = operator.data.detach().to(dtype=torch.complex128)
        fused = _symmetry_error_fast(
            operator,
            group,
            fixpoint,
            base_norm,
            log,
            log_label,
            average=data,
        )
        if isinstance(fused, tuple):
            raw_group = float(fused[0])
            averaged = fused[1]
        else:
            raw_group = float(
                point_group_symmetry_error(
                    operator, group, fixpoint=fixpoint, log=log, log_label=log_label
                )
            )
            averaged = None
    raw_tr = time_reversal_error(operator) if time_reversal else None
    if time_reversal:
        if raw_tr is None:
            raise RuntimeError("Upscaled Hamiltonian has no time-reversal mesh.")
        raw_tr = float(raw_tr)
        if raw_group >= 1e-5 or raw_tr >= 1e-5:
            raise AssertionError(
                "Upscaled Hamiltonian breaks symmetry before polish: "
                f"{residual_name}={raw_group:.3e} tr={raw_tr:.3e}."
            )
    elif raw_group >= 1e-5:
        raise AssertionError(
            "Upscaled Hamiltonian breaks symmetry before polish: "
            f"{residual_name}={raw_group:.3e}."
        )
    if data is None:
        data = operator.data.detach().to(dtype=torch.complex128)
    if averaged is None:
        averaged = point_group_average(operator, data, group, fixpoint=fixpoint)
    if time_reversal:
        averaged = time_reversal_average(operator, averaged)
    hermitian = 0.5 * (averaged + averaged.mH)
    polished = Tensor(data=hermitian.to(dtype=operator.data.dtype), dims=operator.dims)
    group_error = float(
        point_group_symmetry_error(
            polished, group, fixpoint=fixpoint, log=log, log_label=log_label
        )
    )
    tr_error = time_reversal_error(polished) if time_reversal else None
    herm = float(hermiticity_error(polished))
    if time_reversal:
        if tr_error is None:
            raise RuntimeError("Polished Hamiltonian lost its time-reversal mesh.")
        tr_error = float(tr_error)
        if group_error >= 1e-13 or tr_error >= 1e-13 or herm >= 1e-14:
            raise AssertionError(
                f"Symmetry polish left {residual_name}={group_error:.3e} "
                f"tr={tr_error:.3e} herm={herm:.3e}."
            )
        if raw_tr is None:
            raise RuntimeError("Upscaled Hamiltonian has no time-reversal mesh.")
        residual = max(raw_group, float(raw_tr))
    else:
        if group_error >= 1e-13 or herm >= 1e-14:
            raise AssertionError(
                f"Symmetry polish left {residual_name}={group_error:.3e} herm={herm:.3e}."
            )
        residual = raw_group
    base = float(data.abs().max())
    delta_max = float((hermitian - data).abs().max())
    if delta_max > 100.0 * residual * base + 1e-12:
        raise AssertionError(
            f"Symmetry polish moved the Hamiltonian by {delta_max:.3e}, "
            f"above the raw residual scale {residual:.3e}."
        )
    report: dict[str, float] = {
        "raw_point_group": raw_group,
        "raw_tr": 0.0 if raw_tr is None else float(raw_tr),
        "point_group": group_error,
        "tr": 0.0 if tr_error is None else float(tr_error),
        "herm": herm,
        "delta_max": delta_max,
    }
    return polished, report
