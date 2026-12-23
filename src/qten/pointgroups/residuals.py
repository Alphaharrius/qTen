"""Hermiticity, point-group, and time-reversal residuals of a Bloch operator.

The checks are dimension-agnostic. A caller supplies the point group and the
real-space fixpoint; time reversal is optional. ``polish_symmetry`` replaces
roundoff by the group average and leaves a matrix that already breaks the
symmetry untouched.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ..geometries import Offset, ReciprocalLattice
from ..linalg._numerics import (
    div_real_scalar,
    max_component_abs,
    require_finite_tensor,
)
from ..linalg.ops import _align_square_operator
from ..linalg.tensors import Tensor, norm
from ..phys.spin import Spin, as_spin, contains_spin
from ..precision import get_precision_config
from ..symbolics.hilbert_space import HilbertSpace
from ..symbolics.state_space import (
    MomentumBlockSpace,
    MomentumSpace,
    mesh_fractional_rows as mesh_fractional_rows,
)
from .action import SymmetryGroupLike, bind_symmetry
from .elements import PointGroupOpr
from .ops import _unwrapped_offset_image, hilbert_repr

_Log = Callable[[str, float], None]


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
    """Relative residual ``||H - H†||_F / ||H||_F`` in an aligned basis (scale-safe)."""
    aligned = _align_square_operator(operator, "hermiticity_error")
    data = aligned.data.detach().to(
        dtype=torch.complex128 if aligned.data.is_complex() else torch.float64
    )
    require_finite_tensor(data, "operator")
    scale = max_component_abs(data)
    if scale == 0.0:
        return 0.0
    scaled = div_real_scalar(data, scale)
    base = float(torch.linalg.norm(scaled).item())
    if base == 0.0:
        return 0.0
    return float(torch.linalg.norm(scaled - scaled.mH).item() / base)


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
    """Return the exact involutive ``k -> -k`` index permutation, or ``None`` if absent."""
    from ..geometries.transport import _extract_momentum_mesh

    space = operator.dims[0]
    recip = None
    if isinstance(space, (MomentumSpace, MomentumBlockSpace)):
        try:
            fractions, recip = _extract_momentum_mesh(space)
            fractions = np.asarray(fractions, dtype=np.float64)
        except (AttributeError, TypeError, ValueError):
            return None
    else:
        fractions = _rounded_fractions(operator)

    if fractions.size == 0:
        return np.zeros(0, dtype=np.int64)
    if fractions.ndim != 2:
        return None
    n_k = int(fractions.shape[0])

    # Prefer the exact reciprocal-mesh period |det(B)| for general integer boundary
    # matrices (including non-diagonal / sheared periodic boundaries); fall back to
    # high-precision fixed quantization if coordinates are non-commensurate.
    scale: int | None = None
    if recip is not None:
        try:
            boundary = np.array(
                recip.lattice.boundaries.basis.evalf(), dtype=np.float64
            )
            det_val = abs(int(round(float(np.linalg.det(boundary)))))
            if det_val > 0:
                scaled = fractions * float(det_val)
                if float(np.max(np.abs(scaled - np.rint(scaled)))) < 1e-7:
                    scale = det_val
        except (AttributeError, TypeError, ValueError):
            scale = None
    if scale is None:
        scale = 10**8

    reference = scaled_mesh_keys(fractions, scale)
    neg_keys = scaled_mesh_keys(-fractions, scale)
    index = _RowIndex(reference, scale + 1)
    if not index.unique:
        return None
    partner = index.locate(neg_keys)
    if partner is None:
        return None
    partner = np.asarray(partner, dtype=np.int64)
    if partner.shape != (n_k,):
        return None
    if not _one_to_one(partner):
        return None
    if not np.array_equal(partner[partner], np.arange(n_k, dtype=np.int64)):
        return None
    wrapped_sum = (fractions + fractions[partner] + 0.5) % 1.0 - 0.5
    if float(np.max(np.abs(wrapped_sum))) >= 1e-8:
        return None
    return partner


def time_reversal_partner(operator: Tensor) -> np.ndarray:
    """Return the exact involutive ``k -> -k`` bijection on ``operator.dims[0]``.

    Supports arbitrary nonsingular integer periodic boundary matrices (both
    diagonal and non-diagonal/sheared) without materializing lazy
    :class:`~qten.symbolics.state_space.MomentumSpace` meshes.

    Raises
    ------
    ValueError
        If the momentum mesh does not admit a unique involutive bijection
        mapping every ``k`` to ``-k (mod G)``.
    """
    partner = _time_reversal_partner(operator)
    if partner is None:
        raise ValueError(
            "Momentum mesh does not admit an involutive k -> -k bijection for time reversal."
        )
    return partner


def spinless_time_reversal_error(operator: Tensor) -> float:
    """Relative spinless time-reversal residual ``||H(k) - H(-k)*||_F / ||H||_F``.

    Aligns the last two symbolic Hilbert spaces onto a common basis and
    rescales by ``max(|Re(H)|, |Im(H)|)`` before computing Frobenius norms so
    arbitrary orbital basis orderings and extreme operator scales (e.g.
    ``1e-200`` or ``1e200``) stay covariant and free of underflow/overflow.

    Raises :class:`ValueError` if ``operator`` is not a valid square operator,
    contains non-finite values, or if ``operator.dims[0]`` does not admit an
    exact involutive ``k -> -k`` bijection.
    """
    aligned = _align_square_operator(operator, "spinless_time_reversal_error")
    partner = time_reversal_partner(aligned)
    data = aligned.data.detach().to(
        dtype=torch.complex128 if aligned.data.is_complex() else torch.float64
    )
    require_finite_tensor(data, "operator")
    scale = max_component_abs(data)
    if scale == 0.0:
        return 0.0
    scaled = div_real_scalar(data, scale)
    base = float(torch.linalg.norm(scaled).item())
    if base == 0.0:
        return 0.0
    partner_idx = torch.as_tensor(partner, dtype=torch.long, device=scaled.device)
    diff = scaled - scaled[partner_idx].conj()
    return float(torch.linalg.norm(diff).item() / base)


def polish_spinless_time_reversal(operator: Tensor) -> Tensor:
    """Enforce spinless TR ``H(k) <- 0.5 * (H(k) + H(-k)*)`` while preserving Hermiticity.

    Aligns the row and column symbolic Hilbert bases before symmetrizing and
    restores the caller's original symbolic column ordering afterward, so
    polishing is strictly covariant under arbitrary orbital permutations. Uses
    overflow-safe half-weighted sums (``0.5 * a + 0.5 * b``) and verifies
    finiteness before returning.

    Raises :class:`ValueError` if ``operator`` is not a valid square operator,
    contains non-finite values, or if ``operator.dims[0]`` does not admit an
    exact involutive ``k -> -k`` bijection.
    """
    orig_col_dim = operator.dims[-1]
    aligned = _align_square_operator(operator, "polish_spinless_time_reversal")
    partner = time_reversal_partner(aligned)
    src = aligned.data
    if src.dtype == torch.bool:
        raise TypeError(
            "polish_spinless_time_reversal does not support boolean tensors."
        )
    require_finite_tensor(src, "operator")
    work_dtype = torch.complex128 if src.is_complex() else torch.float64
    out_dtype = (
        src.dtype if (src.is_floating_point() or src.is_complex()) else torch.float64
    )
    work = src.to(dtype=work_dtype)
    partner_idx = torch.as_tensor(partner, dtype=torch.long, device=work.device)
    sym = 0.5 * work + 0.5 * work[partner_idx].conj()
    sym = 0.5 * sym + 0.5 * sym.mH
    out = sym.to(dtype=out_dtype)
    require_finite_tensor(out, "polished operator")
    polished = Tensor(data=out, dims=aligned.dims)
    if orig_col_dim is not aligned.dims[-1]:
        return polished.align(-1, orig_col_dim)
    return polished


def time_reversal_error(operator: Tensor) -> float | None:
    """Relative residual ``||U H(k)* U^T - H(-k)||_F / ||H||_F`` in an aligned basis.

    Returns ``None`` when the mesh does not contain ``-k`` or the basis has no spin.
    """
    aligned = _align_square_operator(operator, "time_reversal_error")
    theta = time_reversal_unitary(aligned.dims[-2])
    if theta is None:
        return None
    partner = _time_reversal_partner(aligned)
    if partner is None:
        return None
    data = aligned.data.detach().to(
        dtype=torch.complex128 if aligned.data.is_complex() else torch.float64
    )
    require_finite_tensor(data, "operator")
    scale = max_component_abs(data)
    if scale == 0.0:
        return 0.0
    scaled = div_real_scalar(data, scale)
    base = float(torch.linalg.norm(scaled).item())
    if base == 0.0:
        return 0.0
    unitary = torch.as_tensor(theta, dtype=scaled.dtype, device=scaled.device)
    rotated = torch.einsum("ia,kab,jb->kij", unitary, scaled.conj(), unitary)
    partner_idx = torch.as_tensor(partner, dtype=torch.long, device=scaled.device)
    return float(torch.linalg.norm(rotated - scaled[partner_idx]).item() / base)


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
    """Max relative residual ``max_g ||g H g^{-1} - H|| / ||H||`` (scale-safe)."""
    data = operator.data.detach().to(
        dtype=torch.complex128 if operator.data.is_complex() else torch.float64
    )
    require_finite_tensor(data, "operator")
    scale = max_component_abs(data)
    if scale == 0.0:
        return 0.0
    scaled_op = Tensor(data=div_real_scalar(data, scale), dims=operator.dims)
    base_norm = float(torch.linalg.norm(scaled_op.data).item())
    if base_norm == 0.0:
        return 0.0
    fast = _symmetry_error_fast(scaled_op, group, fixpoint, base_norm, log, log_label)
    if isinstance(fast, tuple):
        return float(fast[0])
    if fast is not None:
        return fast
    return _symmetry_error_elements(
        scaled_op, group, fixpoint, base_norm, log, log_label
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
        raise RuntimeError("Bloch Hamiltonian is not a momentum-space matrix.")
    if not isinstance(operator.dims[1], HilbertSpace) or not contains_spin(
        operator.dims[1]
    ):
        return _spinless_point_group_average(operator, data, group, fixpoint)
    space = operator.dims[0]
    momenta: MomentumSpace | list[Any]
    momenta = space if isinstance(space, MomentumSpace) else list(space.elements())
    if isinstance(momenta, MomentumSpace):
        if momenta.dim == 0:
            raise RuntimeError("Bloch Hamiltonian has no reciprocal mesh.")
        reciprocal = momenta.extract(ReciprocalLattice)
        count = momenta.dim
    else:
        if not momenta or getattr(momenta[0], "space", None) is None:
            raise RuntimeError("Bloch Hamiltonian has no reciprocal mesh.")
        reciprocal = momenta[0].space
        count = len(momenta)
    lattice = getattr(reciprocal, "lattice", None)
    if lattice is None:
        raise RuntimeError("Bloch Hamiltonian has no real-space lattice.")
    precision = get_precision_config()
    boundary = np.array(lattice.boundaries.basis.evalf(), dtype=precision.np_float)
    period = abs(int(round(float(np.linalg.det(boundary)))))
    if period == 0:
        raise RuntimeError("Reciprocal mesh has a vanishing cell volume.")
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
            raise RuntimeError("Point group does not preserve the reciprocal mesh.")
        if not _one_to_one(destination):
            raise RuntimeError(
                "Point-group image of the reciprocal mesh is not one-to-one."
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
    """``(H(k) + U_row^T H(-k)* U_col) / 2``, the inverse of the diagnostic map.

    The residual uses ``U_T H(k)* U_T^T = H(-k)`` with real ``U_T = i sigma_y``,
    so the covariant partner of ``H(k)`` is ``U_row^T H(-k)* U_col``. Supports
    distinct row/column orbital orderings and uses overflow-safe averaging.
    """
    theta_row = time_reversal_unitary(operator.dims[-2])
    theta_col = (
        theta_row
        if operator.dims[-1] is operator.dims[-2]
        else time_reversal_unitary(operator.dims[-1])
    )
    if theta_row is None or theta_col is None:
        raise RuntimeError(
            "Bloch Hamiltonian has no spin, so time reversal is undefined."
        )
    partner = _time_reversal_partner(operator)
    if partner is None:
        raise RuntimeError("Reciprocal mesh does not contain -k.")
    u_row = torch.as_tensor(theta_row, dtype=data.dtype, device=data.device)
    u_col = (
        u_row
        if theta_col is theta_row
        else torch.as_tensor(theta_col, dtype=data.dtype, device=data.device)
    )
    reversed_h = data[
        torch.as_tensor(partner, dtype=torch.long, device=data.device)
    ].conj()
    restored = torch.einsum("ia,kaj,jb->kib", u_row.T, reversed_h, u_col)
    return 0.5 * data + 0.5 * restored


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

    Aligns row and column symbolic Hilbert bases before symmetrizing (and
    restores the caller's original column ordering afterward), rescales by
    ``max(|Re(H)|, |Im(H)|)`` so extreme scales neither underflow nor overflow,
    and checks all post-polish residuals. ``time_reversal=False`` skips the
    antiunitary average, as for a Chern insulator.
    """
    if not isinstance(time_reversal, bool):
        raise TypeError(f"time_reversal must be a bool, got {time_reversal!r}")
    orig_col_dim = operator.dims[-1]
    aligned = _align_square_operator(operator, "polish_symmetry")
    raw_data = aligned.data.detach().to(
        dtype=torch.complex128 if aligned.data.is_complex() else torch.float64
    )
    require_finite_tensor(raw_data, "operator")
    scale = max_component_abs(raw_data)

    averaged: torch.Tensor | None = None
    if scale == 0.0:
        scaled_data = raw_data.to(dtype=torch.complex128)
        scaled_op = Tensor(data=scaled_data, dims=aligned.dims)
        raw_group = 0.0
    else:
        scaled_data = div_real_scalar(raw_data, scale).to(dtype=torch.complex128)
        scaled_op = Tensor(data=scaled_data, dims=aligned.dims)
        base_norm = float(torch.linalg.norm(scaled_data).item())
        fused = _symmetry_error_fast(
            scaled_op,
            group,
            fixpoint,
            base_norm,
            log,
            log_label,
            average=scaled_data,
        )
        if isinstance(fused, tuple):
            raw_group = float(fused[0])
            averaged = fused[1]
        else:
            raw_group = float(
                point_group_symmetry_error(
                    scaled_op, group, fixpoint=fixpoint, log=log, log_label=log_label
                )
            )
            averaged = None
    raw_tr = time_reversal_error(scaled_op) if time_reversal else None
    if time_reversal:
        if raw_tr is None:
            raise RuntimeError("Bloch Hamiltonian has no time-reversal mesh.")
        raw_tr = float(raw_tr)
        if raw_group >= 1e-5 or raw_tr >= 1e-5:
            raise AssertionError(
                "Bloch Hamiltonian breaks symmetry before polish: "
                f"{residual_name}={raw_group:.3e} tr={raw_tr:.3e}."
            )
    elif raw_group >= 1e-5:
        raise AssertionError(
            "Bloch Hamiltonian breaks symmetry before polish: "
            f"{residual_name}={raw_group:.3e}."
        )
    if averaged is None:
        averaged = point_group_average(scaled_op, scaled_data, group, fixpoint=fixpoint)
    if time_reversal:
        averaged = time_reversal_average(scaled_op, averaged)
    if operator.data.dtype == torch.bool:
        raise TypeError("polish_symmetry does not support boolean tensors.")
    out_dtype = (
        operator.data.dtype
        if (operator.data.is_floating_point() or operator.data.is_complex())
        else torch.complex128
    )
    hermitian = 0.5 * averaged + 0.5 * averaged.mH
    rescaled_data = (
        hermitian * scale if scale != 0.0 else torch.zeros_like(hermitian)
    ).to(dtype=out_dtype)
    require_finite_tensor(rescaled_data, "polished operator")
    polished_aligned = Tensor(data=rescaled_data, dims=aligned.dims)
    group_error = float(
        point_group_symmetry_error(
            polished_aligned, group, fixpoint=fixpoint, log=log, log_label=log_label
        )
    )
    tr_error = time_reversal_error(polished_aligned) if time_reversal else None
    herm = float(hermiticity_error(polished_aligned))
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
            raise RuntimeError("Bloch Hamiltonian has no time-reversal mesh.")
        residual = max(raw_group, float(raw_tr))
    else:
        if group_error >= 1e-13 or herm >= 1e-14:
            raise AssertionError(
                f"Symmetry polish left {residual_name}={group_error:.3e} herm={herm:.3e}."
            )
        residual = raw_group
    base_scaled = float(scaled_data.abs().max().item()) if scaled_data.numel() else 0.0
    delta_scaled = (
        float((hermitian - scaled_data).abs().max().item())
        if scaled_data.numel()
        else 0.0
    )
    delta_max = delta_scaled * scale
    if delta_scaled > 100.0 * residual * base_scaled + 1e-12:
        raise AssertionError(
            f"Symmetry polish moved the Hamiltonian by {delta_max:.3e}, "
            f"above the raw residual scale {residual:.3e}."
        )
    polished = (
        polished_aligned.align(-1, orig_col_dim)
        if orig_col_dim is not aligned.dims[-1]
        else polished_aligned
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
