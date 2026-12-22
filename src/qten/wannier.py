"""Dimension-independent symmetry-adapted Wannier spread.

A unitary ``U(k)`` acts on the right of a fixed subspace. The spread keeps
``1 - |M_nn|^2`` separate from a parameter-free phase penalty on
``v = |M_nn| M_nn``. Descent is Riemannian L-BFGS on the left-invariant
algebra ``U -> U exp(P)``. The fourth-moment Laplacian transports each
neighbor by ``diag(exp(-i b · tau))``. The moment is a mix of the mean and root-mean-square of
``||L(k)||_F^2``, divided by ``|det A|^{2/D}``. Descent uses a
stencil-symbol preconditioner inside L-BFGS when one is supplied.
``D`` is the lattice dimension. A caller may project each step into a
symmetry algebra; time reversal is optional.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

import numpy as np
import torch

from ._stencil import (
    _COMPLETENESS_TOL as _COMPLETENESS_TOL,
    NeighborStencil as NeighborStencil,
    _as_square_matrix as _as_square_matrix,
    _enumerate_short_integer_vectors as _enumerate_short_integer_vectors,
    _freeze_array as _freeze_array,
    _gram_components as _gram_components,
    _gram_schmidt as _gram_schmidt,
    _lll_reduce as _lll_reduce,
    _mesh_index as _mesh_index,
    _neighbor_table as _neighbor_table,
    _point_group_rotations as _point_group_rotations,
    _second_moment_rank as _second_moment_rank,
    _space_mesh as _space_mesh,
    _validate_stencil_arrays as _validate_stencil_arrays,
    _validate_stencil_symmetry as _validate_stencil_symmetry,
    build_neighbor_stencil as build_neighbor_stencil,
    finite_difference_neighbors as finite_difference_neighbors,
    shortest_shell_neighbors as shortest_shell_neighbors,
)
from .geometries import Offset
from .geometries.transport import (
    GeometryTransport,
    OrbitalEmbedding,
    PeriodicTransport,
    TransportSpec,
    resolve_transport,
)
from .linalg import (
    atan2,
    einsum,
    eigh,
    divide,
    fftn,
    from_numpy,
    ifftn,
    inference_mode,
    matrix_exp,
    multiply,
    offset,
    stack,
)
from .linalg.ops import _align_square_operator
from .linalg.tensors import Tensor, eye, reshape, zeros_like
from .symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    same_rays,
)

_UNITARY_TOL = 1e-8
_COVARIANT_TOL = 1e-6
_GRAD_TOL = 1e-7
_RELATIVE_DROP = 1e-12
_STALL_STEPS = 3
_ARMIJO_C = 1e-4
_ALPHA_FLOOR = 1e-12
_DEFAULT_ITERS = 500
_DEFAULT_H4_WEIGHT = 0.0
_FOURTH_Q_FLOOR = 1e-30
_LBFGS_MEMORY = 10
_CURVATURE_TOL = 1e-12

# (value, ascent gradient). The value is added as ``weight * n_band * value``.
ExtraMoment = Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor],
    tuple[Tensor, Tensor],
]


def _shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(int(size) for size in tensor.data.shape)


def _coerce(value: Any, *, like: Tensor | None = None) -> Tensor:
    """Accept a ``Tensor`` or a raw storage tensor and attach symbolic axes.

    A raw storage tensor keeps ``like.dims`` when the shapes match, so a
    symmetry projection that still returns storage stays on the same axes.
    """
    if isinstance(value, Tensor):
        return value
    if isinstance(value, np.ndarray) or not hasattr(value, "shape"):
        raise TypeError(f"Expected a tensor, got {type(value).__name__}.")
    shape = tuple(int(size) for size in value.shape)
    if like is not None and shape == _shape(like):
        return Tensor(data=value, dims=like.dims)
    return Tensor(data=value, dims=tuple(IndexSpace.linear(size) for size in shape))


def _maybe(value: Any, *, like: Tensor | None = None) -> Tensor | None:
    if value is None:
        return None
    return _coerce(value, like=like)


def _projected(project: Any, field: Tensor) -> Tensor:
    if project is None:
        return field
    return _coerce(project(field), like=field)


def _scalar(value: float) -> Tensor:
    return from_numpy(np.array(value, dtype=np.float64), ())


def _num(value: Any) -> float:
    if isinstance(value, Tensor):
        scalar = value.item()
        if isinstance(scalar, complex):
            raise TypeError(f"Expected a real scalar, got complex {scalar!r}.")
        return float(scalar)
    return float(value)


def _on(tensor: Tensor, like: Tensor) -> Tensor:
    if tensor.data.device != like.data.device:
        return tensor.to_device(like.device)
    return tensor


_FLOAT64 = from_numpy(np.array(0.0, dtype=np.float64), ()).data.dtype


def _as_float64(tensor: Tensor) -> Tensor:
    tensor = _coerce(tensor)
    if tensor.data.dtype == _FLOAT64:
        return tensor
    return tensor.astype("float64")


def _weight_axes(weights: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(w, w[:, None], w[None, :], w[None, :, None, None])`` built once per solve."""
    weights = _as_float64(weights)
    column = weights.unsqueeze(-1)
    row = weights.unsqueeze(0)
    stencil = row.unsqueeze(-1).unsqueeze(-1)
    return weights, column, row, stencil


def _phase_pair(phases: Tensor, dtype: Any) -> tuple[Tensor, Tensor]:
    phase = phases if phases.data.dtype == dtype else phases.astype(dtype)
    return phase.unsqueeze(0).unsqueeze(-1), phase.conj().unsqueeze(0).unsqueeze(-2)


def _orbital_positions(space: Any, lattice: Any) -> np.ndarray:
    """Cartesian orbital positions inside one coarse cell."""
    basis = np.array(lattice.basis.evalf(), dtype=float)
    columns = []
    for state in space.elements():
        try:
            fractional = state.irrep_of(Offset).fractional().rep
            tau = np.array(
                [float(fractional[axis, 0]) for axis in range(basis.shape[0])],
                dtype=float,
            )
        except (AttributeError, ValueError, TypeError):
            tau = np.zeros(basis.shape[0])
        columns.append(basis @ tau)
    return np.stack(columns)


def overlap_map(
    coefficients: Tensor,
    b_vectors: np.ndarray,
    positions: np.ndarray,
    neighbors: np.ndarray | Tensor,
) -> Tensor:
    """``M0(k, b) = <u_k | u_{k+b}>`` with the orbital Bloch phase.

    ``coefficients`` has shape ``(n_k, n_orb, n_band)``. The phase is
    ``exp(-i b · tau)``, so a k-independent orbital sits at ``tau``.
    """
    coefficients = _coerce(coefficients)
    k_space, orb_space, _band_space = coefficients.dims
    phase = np.exp(
        -1j * np.asarray(b_vectors, dtype=float) @ np.asarray(positions, dtype=float).T
    )
    if isinstance(neighbors, Tensor):
        neighbor_tensor = _on(neighbors, coefficients)
        neighbor_space = neighbor_tensor.dims[0]
    else:
        table = np.asarray(neighbors)
        neighbor_space = IndexSpace.linear(int(table.shape[0]))
        neighbor_tensor = _on(
            from_numpy(table, (neighbor_space, k_space), dtype="int64"),
            coefficients,
        )
    weight = from_numpy(
        np.ascontiguousarray(phase), (neighbor_space, orb_space)
    ).astype(coefficients.data.dtype)
    weight = _on(weight, coefficients)
    moved = coefficients[neighbor_tensor].permute(1, 0, 2, 3)
    return einsum("kam,ba,kban->kbmn", coefficients.conj(), weight, moved)


def _apply_gauge(unitary: Tensor, overlap: Tensor, neighbors: Tensor) -> Tensor:
    """``U(k)^H M0(k, b) U(k+b)``."""
    moved = unitary[neighbors].permute(1, 0, 2, 3)
    return einsum("kij,kbjm,kbmn->kbin", unitary.h(-2, -1), overlap, moved)


def spread_and_gradient(
    unitary: Tensor,
    overlap: Tensor,
    neighbors: Tensor,
    b_vectors: Tensor,
    weights: Tensor,
    *,
    _axes: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Parameter-free spread, ``Omega_I``, centers, and ascent gradient.

    ``r = |M_nn|`` and ``v = r M_nn``. The objective is
    ``Omega = sum_{n,b} w_b [(1 - mean_k r^2) + (1/2) (1 - |mean_k v|^2)]``.
    ``d Omega / d r = -(2 w_b / N_k) r (1 + |mean v| cos Delta phi)``, which
    is never positive. At ``M_nn = 0`` both ``v`` and the phase coefficient
    vanish, so the gradient stays finite without a smoothing width.

    The ascent gradient is ``-(2 / N_k) sum_b w_b (R - R^H)`` with
    ``R_mn = M_mn (M_nn* + c_n* / 2)`` and, for ``r > 0``,
    ``u = M_nn / r`` and ``c* = r (conj(mean v) + Re(conj(mean v) u) conj(u))``.
    ``c* = 0`` when ``r = 0``. ``d Omega = sum_k Re Tr(Delta^H G)`` along
    ``U -> U exp(Delta)``. Centers are the arguments of ``mean v`` and are
    reported only; they do not enter ``Omega``.
    """
    unitary = _coerce(unitary)
    overlap = _coerce(overlap)
    neighbors = _on(_coerce(neighbors), unitary)
    if _axes is None:
        b_vectors = _as_float64(b_vectors)
        _axes = _weight_axes(weights)
    weights, weight_column, weight_row, _weight_stencil = _axes
    mixed = _apply_gauge(unitary, overlap, neighbors)
    diagonal = mixed.diagonal()
    modulus = diagonal.abs()
    weighted = multiply(modulus, diagonal)
    n_k = _shape(unitary)[0]
    mean_v = weighted.mean(dim=0)
    mean_modulus = modulus.square().mean(dim=0)
    amplitude = offset(-mean_modulus, 1.0)
    phase = 0.5 * offset(-mean_v.abs().square(), 1.0)
    omega = multiply(amplitude + phase, weight_column).sum()
    mean_phase = atan2(mean_v.imag(), mean_v.real())
    centers = -(multiply(mean_phase, weight_column).transpose(0, 1) @ b_vectors)
    frobenius = mixed.abs().square().sum(dim=(-1, -2))
    n_band = _shape(unitary)[-1]
    omega_i = multiply(offset(-frobenius, n_band), weight_row).sum() / n_k
    mean_star = mean_v.conj().unsqueeze(0)
    real_part = multiply(mean_star, diagonal).real()
    positive = modulus > 0
    unit_star = positive.where(
        divide(diagonal.conj(), modulus.clamp(min=1e-300)),
        zeros_like(diagonal),
    )
    phase_coeff = multiply(modulus, mean_star) + multiply(real_part, unit_star)
    response = multiply(mixed, (diagonal.conj() + 0.5 * phase_coeff).unsqueeze(-2))
    assembled = response - response.h(-2, -1)
    coeff = (
        _weight_stencil
        if _weight_stencil.data.dtype == assembled.data.dtype
        else _weight_stencil.astype(assembled.data.dtype)
    )
    gradient = -(2.0 / n_k) * multiply(assembled, coeff).sum(dim=1)
    gradient = 0.5 * (gradient - gradient.h(-2, -1))
    return omega, omega_i, centers, gradient


def bond_phases(b_vectors: Tensor, positions: Tensor) -> Tensor:
    """``E(b) = diag(exp(-i b · tau))`` for qten's Bloch gauge.

    A bond whose destination lies in cell ``R`` enters ``H(k)`` as
    ``exp(+i k · R)``. The diagonal ``exp(-i b · tau)`` then makes
    ``E H(k+b) E^H - H(k)`` depend on the physical length
    ``|R + tau_beta - tau_alpha|``. The opposite sign drops ``tau`` and
    treats the in-cell dimer as shorter than the other three nearest bonds.
    """
    b_vectors = _coerce(b_vectors).astype("float64")
    positions = _coerce(positions).astype("float64")
    return (-1j * (b_vectors @ positions.transpose(0, 1))).exp()


def _gauge_hamiltonian(unitary: Tensor, hamiltonian: Tensor) -> Tensor:
    """``U(k)^H H0(k) U(k)``, returned Hermitian."""
    dressed = einsum("kia,kab,kbj->kij", unitary.h(-2, -1), hamiltonian, unitary)
    return 0.5 * (dressed + dressed.h(-2, -1))


def hopping_norm(hamiltonian: Tensor) -> Tensor:
    """``N_H = (1/N_k) sum_k ||H(k)||_F^2``, invariant under ``U(k)``."""
    hamiltonian = _coerce(hamiltonian)
    return hamiltonian.abs().square().sum() / _shape(hamiltonian)[0]


def _mesh_laplacian(
    field: Tensor,
    neighbors: Tensor,
    weights: Tensor,
    phases: Tensor | None = None,
    *,
    _ready: tuple[Tensor, tuple[Tensor, Tensor] | None] | None = None,
) -> Tensor:
    """Covariant difference on an inversion-symmetric stencil.

    ``phases[b, n] = exp(-i b · tau_n)`` transports a neighbor as
    ``E(b) field(k+b) E(b)^H``, which is ``D(b)^H field(k+b) D(b)`` for
    ``D(b) = diag(exp(+i b · tau))``. ``phases is None`` is the cell-periodic
    difference. Equal weights on ``b`` and ``-b`` make the operator
    self-adjoint, so the fourth-moment gradient stays ``[H, Delta L]``.
    """
    field = _coerce(field)
    neighbors = _on(_coerce(neighbors), field)
    if _ready is None:
        coeff = _weight_axes(weights)[3]
        if coeff.data.dtype != field.data.dtype:
            coeff = coeff.astype(field.data.dtype)
        phase_pair = (
            None
            if phases is None
            else _phase_pair(_on(_coerce(phases), field), field.data.dtype)
        )
    else:
        coeff, phase_pair = _ready
    moved = field[neighbors].permute(1, 0, 2, 3)
    if phase_pair is not None:
        left, right = phase_pair
        moved = multiply(multiply(left, moved), right)
    diff = moved - field.unsqueeze(1)
    lap = multiply(diff, coeff).sum(dim=1)
    return 0.5 * (lap + lap.h(-2, -1))


def characteristic_area(basis: np.ndarray) -> float:
    """``|det A|^{2/D}``, an area built from the coarse-cell volume.

    ``SL(D, Z)`` basis changes preserve the absolute determinant, so the area
    does not depend on the integer frame of the same cell. For example, a
    3x3x3 simple-cubic cell has volume ``27`` and characteristic area ``9``.
    """
    matrix = np.asarray(basis, dtype=float)
    dimension = int(matrix.shape[0]) if matrix.ndim == 2 else 0
    if matrix.ndim != 2 or matrix.shape != (dimension, dimension) or dimension < 1:
        raise ValueError(f"Cell basis must be square, got {matrix.shape}.")
    volume = abs(float(np.linalg.det(matrix)))
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError(f"Cell volume must be positive, got {volume}.")
    return volume ** (2.0 / dimension)


def _positive_area(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"cell_area must be a real number, got {value!r}")
    area = float(value)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError(f"cell_area must be positive and finite, got {area}")
    return area


def _mix_weight(value: float) -> float:
    """Return ``l4_mix`` after checking that it lies in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"l4_mix must be a real number, got {value!r}")
    eta = float(value)
    if not math.isfinite(eta) or eta < 0.0 or eta > 1.0:
        raise ValueError(f"l4_mix must lie in [0, 1], got {value!r}.")
    return eta


def hopping_fourth_and_gradient(
    hamiltonian: Tensor,
    neighbors: Tensor,
    weights: Tensor,
    norm_h: Tensor,
    phases: Tensor | None = None,
    cell_area: float = 1.0,
    l4_mix: float = 0.25,
    _ready: tuple[Tensor, tuple[Tensor, Tensor] | None] | None = None,
) -> tuple[Tensor, Tensor]:
    """Area-scaled elliptic fourth moment and its ascent gradient.

    ``L = Delta^phys H`` and ``e(k) = ||L(k)||_F^2``.
    ``Q2 = mean_k e(k)`` and ``Q4 = sqrt(mean_k e(k)^2)``.
    With ``eta = l4_mix``, ``Q_mix = (1 - eta) Q2 + eta Q4`` and the
    returned value is ``Q_mix / (N_H A_cell)``. The same sweep uses the
    weight ``w(k) = (1 - eta) + eta e(k) / Q4``, one more Laplacian
    ``B = Delta^phys(w L)``, and
    ``G = 2 / (N_k N_H A_cell) [H, B]``. ``eta = 0`` forces ``w = 1``.
    ``Q4 < 1e-30`` returns a zero value and a zero gradient.
    ``phases is None`` drops the sublattice embedding.
    """
    eta = _mix_weight(l4_mix)
    area = _positive_area(cell_area)
    hamiltonian = _coerce(hamiltonian)
    if _ready is None:
        weights = _as_float64(weights)
    norm_h = _coerce(norm_h)
    n_k = _shape(hamiltonian)[0]
    lap = _mesh_laplacian(hamiltonian, neighbors, weights, phases, _ready=_ready)
    energy = lap.abs().square().sum(dim=(-2, -1))
    q4 = math.sqrt(_num(energy.square().sum()) / n_k)
    if not math.isfinite(q4) or q4 < _FOURTH_Q_FLOOR:
        return _scalar(0.0), zeros_like(hamiltonian)
    q2 = _num(energy.mean())
    q_mix = (1.0 - eta) * q2 + eta * q4
    if eta == 0.0:
        weighted = lap
    else:
        field = offset(eta * (energy / q4), 1.0 - eta)
        weighted = multiply(
            field.unsqueeze(-1).unsqueeze(-1).astype(lap.data.dtype), lap
        )
    bilap = _mesh_laplacian(weighted, neighbors, weights, phases, _ready=_ready)
    commutator = hamiltonian @ bilap - bilap @ hamiltonian
    scale = _num(norm_h) * area
    gradient = (2.0 / (n_k * scale)) * commutator
    gradient = 0.5 * (gradient - gradient.h(-2, -1))
    return _scalar(q_mix / scale), gradient


def algebra_inner(left: Tensor, right: Tensor) -> Tensor:
    """``sum_k Re Tr(left^H right)``."""
    left = _coerce(left)
    right = _coerce(right)
    if left.data.shape == right.data.shape and left.data.device == right.data.device:
        reduced = (left.data.conj() * right.data).real.sum()
        return Tensor(data=reduced, dims=())
    return multiply(left.conj(), right).real().sum()


def symmetrize_algebra(
    step: Tensor,
    representation: Tensor,
    image: Tensor,
    theta: Tensor | None = None,
    partner: Tensor | None = None,
) -> Tensor:
    """Project one antihermitian field onto a unitary algebra, then optional ``Theta``.

    ``representation[g, k]`` is ``D_W(g, k)`` and ``image[g, k]`` is the mesh
    index of ``g k``. Pass both ``theta`` and ``partner`` to average with
    ``T_W(-k)``. Omitting them leaves a unitary point group, as in a Chern insulator.
    """
    # D(g,k)^H X(gk) D(g,k), summed over the group in one contraction.
    step = _coerce(step)
    representation = _on(_coerce(representation), step)
    image = _on(_coerce(image), step)
    gathered = step[image]
    accumulated = einsum(
        "gkji,gkjm,gkmn->kin",
        representation.conj(),
        gathered,
        representation,
    )
    averaged = accumulated / _shape(representation)[0]
    if theta is None and partner is None:
        return 0.5 * (averaged - averaged.h(-2, -1))
    if theta is None or partner is None:
        raise ValueError(
            "Time reversal needs both the sewing matrix and the -k partner."
        )
    theta = _on(_coerce(theta), step)
    partner = _on(_coerce(partner), step)
    reversed_step = averaged[partner].conj()
    sewing = theta[partner]
    symmetric = 0.5 * (averaged + sewing @ reversed_step @ sewing.h(-2, -1))
    return 0.5 * (symmetric - symmetric.h(-2, -1))


def _retract(unitary: Tensor, step: Tensor, alpha: float) -> Tensor:
    """Right translation by ``exp(alpha * step)``.

    ``step`` is antihermitian, so the exponential is unitary. A per-k SVD polar
    factor is not unique in its singular-vector phases and walks a covariant
    family off the point-group and time-reversal symmetry orbit, so the retraction
    does not polarize.
    """
    return unitary @ matrix_exp(alpha * step)


def _polar_factor(unitary: Tensor) -> Tensor:
    """Unique nearest unitary, via the Hermitian square root of ``U^H U``.

    The factor transforms as ``D U D^H`` whenever ``U`` does, unlike an SVD
    product whose column phases are chosen independently at each ``k``.
    ``eigh`` of ``U^H U`` keeps degenerate singular-vector phases aligned
    across the mesh; an SVD Lowdin factor does not.
    """
    gram = unitary.h(-2, -1) @ unitary
    gram = 0.5 * (gram + gram.h(-2, -1))
    factors = eigh(gram)
    inverse = factors.eigenvalues.real().clamp(min=1e-30).rsqrt()
    inverse = inverse.astype(factors.eigenvectors.data.dtype)
    inv_sqrt = (
        factors.eigenvectors @ inverse.diag_embed() @ factors.eigenvectors.h(-2, -1)
    )
    return unitary @ inv_sqrt


def _algebra_norm(field: Tensor) -> float:
    return math.sqrt(max(_num(algebra_inner(field, field)), 0.0))


def _curvature_accepted(step: Tensor, change: Tensor) -> bool:
    """Keep a pair only when ``<s, y>`` is safely positive."""
    inner = _num(algebra_inner(step, change))
    scale = _algebra_norm(step) * _algebra_norm(change)
    return inner > _CURVATURE_TOL * scale


def _remember_curvature(
    history: tuple[tuple[Tensor, Tensor], ...],
    step: Tensor,
    change: Tensor,
) -> tuple[tuple[Tensor, Tensor], ...]:
    """Append one ``(s, y)`` pair and drop the oldest past ``m = 10``."""
    if not _curvature_accepted(step, change):
        return history
    stored = (*history, (step.detach().clone(), change.detach().clone()))
    if len(stored) > _LBFGS_MEMORY:
        stored = stored[-_LBFGS_MEMORY:]
    return stored


def _apply_preconditioner(
    field: Tensor,
    precondition: Callable[[Tensor], Tensor] | None,
) -> Tensor:
    """Apply ``precondition``, or return ``field`` when it is the identity."""
    if precondition is None:
        return field
    return precondition(field)


def _steepest_base(
    gradient: Tensor,
    precondition: Callable[[Tensor], Tensor] | None,
    project: Any | None,
) -> Tensor:
    """Preconditioned steepest descent ``-M^{-1} G``.

    ``project`` is unused here. A symmetry constraint belongs inside
    ``precondition``; the gradient itself is already projected by the caller.
    """
    del project
    return -_apply_preconditioner(gradient, precondition)


def _lbfgs_direction(
    gradient: Tensor,
    history: tuple[tuple[Tensor, Tensor], ...],
    precondition: Callable[[Tensor], Tensor] | None,
) -> Tensor | None:
    """Two-loop inverse-Hessian application in the Euclidean metric.

    Pairs live in one fixed antihermitian subspace, so the left-invariant
    vector transport is the identity: ``s = α P`` and ``y = G_new - G_old``.
    Inner products stay ``sum_k Re Tr(A^H B)``. The middle scaling is
    ``gamma = <s, y> / <y, M^{-1} y>`` and the residual starts at
    ``gamma M^{-1} q``. ``None`` means the caller should use steepest descent.
    """
    if not history:
        return None
    query = gradient.clone()
    coeffs: list[tuple[Tensor, Tensor, float, float]] = []
    for step, change in reversed(history):
        inner = _num(algebra_inner(step, change))
        if not math.isfinite(inner) or inner == 0.0:
            return None
        rho = 1.0 / inner
        alpha = rho * _num(algebra_inner(step, query))
        query = query - alpha * change
        coeffs.append((step, change, rho, alpha))
    last_step, last_change = history[-1]
    curvature = _num(algebra_inner(last_step, last_change))
    metric = _num(
        algebra_inner(last_change, _apply_preconditioner(last_change, precondition))
    )
    if not math.isfinite(metric) or abs(metric) <= _CURVATURE_TOL:
        return None
    gamma = curvature / metric
    residual = gamma * _apply_preconditioner(query, precondition)
    for step, change, rho, alpha in reversed(coeffs):
        beta = rho * _num(algebra_inner(change, residual))
        residual = residual + (alpha - beta) * step
    return -residual


def _descent_direction(
    gradient: Tensor,
    history: tuple[tuple[Tensor, Tensor], ...],
    project: Any | None = None,
    precondition: Callable[[Tensor], Tensor] | None = None,
) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], ...], Tensor]:
    """L-BFGS direction, or preconditioned steepest descent when that fails.

    A non-descent direction, an empty memory, or a history pair that fails
    the curvature guard clears the memory. The third result is the steepest
    base ``-M^{-1} G`` used for that fallback.
    """
    base = _steepest_base(gradient, precondition, project)
    if any(not _curvature_accepted(step, change) for step, change in history):
        return base, (), base
    direction = _lbfgs_direction(gradient, history, precondition)
    if direction is None:
        return base, (), base
    if project is not None:
        direction = _projected(project, direction)
    if _num(algebra_inner(gradient, direction)) >= 0.0:
        return base, (), base
    return direction, history, base


def _trial_rejected(
    value: float, current: float, slope: float, alpha: float, min_diag: float
) -> bool:
    """Reject a trial that is not finite or fails Armijo.

    ``min_diag`` is retained so callers can still report the smallest
    ``|M_nn|``. The smoothed phase has no singularity there, so a vanishing
    diagonal is not a reason to reject the step.
    """
    del min_diag
    if not math.isfinite(value):
        return True
    return value > current + _ARMIJO_C * alpha * slope


def _armijo(
    unitary: Tensor,
    direction: Tensor,
    evaluate: Any,
    objective: float,
    slope: float,
    *,
    alpha0: float = 1.0,
    expand: bool = True,
) -> tuple[Tensor, float, float, tuple[Any, ...]] | None:
    """Armijo search. L-BFGS passes ``expand=False`` and starts at ``α = 1``.

    A curvature-scaled step should be accepted in one or two trials. Expansion
    remains available for a caller that still needs it. The third return is
    the accepted step length, so the L-BFGS displacement is ``s = α P``.
    The fourth return is the ``evaluate`` result already computed at that
    point, so the caller does not evaluate the same unitary again.
    """
    alpha = alpha0
    best_point: Tensor | None = None
    best_value: float | None = None
    best_alpha = alpha0
    best_outcome: tuple[Any, ...] | None = None
    for _attempt in range(48):
        updated = _retract(unitary, direction, alpha)
        outcome = tuple(evaluate(updated))
        value = float(outcome[0])
        if not _trial_rejected(value, objective, slope, alpha, 0.0) and (
            best_value is None or value < best_value
        ):
            best_point = updated
            best_value = value
            best_alpha = alpha
            best_outcome = outcome
            if not expand or alpha >= 256.0:
                break
            alpha *= 2.0
            continue
        if best_point is not None or alpha <= _ALPHA_FLOOR:
            break
        alpha *= 0.5
    if best_point is None or best_value is None or best_outcome is None:
        return None
    return best_point, best_value, best_alpha, best_outcome


def _is_steepest(direction: Tensor, base: Tensor) -> bool:
    """True when ``direction`` matches the steepest base ``-M^{-1} G``."""
    mismatch = _num((direction - base).norm())
    scale = max(1.0, _num(base.norm()))
    return mismatch <= 1e-8 * scale


def _safe_alpha(grad_norm: float) -> float:
    return min(1.0, 1.0 / max(grad_norm, 1.0))


def _convergence_decision(
    drop: float,
    objective: float,
    grad_norm: float,
    steepest: bool,
    streak: int,
) -> tuple[str | None, int, bool]:
    """Decide whether a completed step ends the descent.

    Returns ``(stop or None, streak, force_steepest)``. A tiny decrease does
    not count as convergence while the gradient is above tolerance. A
    quasi-Newton step in that situation is replaced by steepest descent. The
    ``relative_drop`` stop requires three consecutive steepest steps, each
    below the relative threshold.
    """
    if grad_norm <= _GRAD_TOL:
        return "grad_tol", streak, False
    small = drop <= _RELATIVE_DROP * max(1.0, abs(objective))
    if not small:
        return None, 0, False
    if not steepest:
        return None, 0, True
    streak += 1
    if streak >= _STALL_STEPS:
        return "relative_drop", streak, False
    return None, streak, True


def line_search_step(
    direction: Tensor,
    gradient: Tensor,
    grad_norm: float,
    objective: float,
    search: Any,
    base: Tensor,
) -> tuple[Tensor, Any, str | None]:
    """Search along ``direction``. A failed L-BFGS direction retries ``base``.

    ``base`` is ``-M^{-1} G``. ``search(direction, alpha0, expand, slope)``
    returns an accepted step or ``None``. The primary search starts at
    ``α = 1`` and only backtracks. The third result is
    ``line_search_stalled`` only when that steepest direction also fails.
    """
    slope = _num(algebra_inner(gradient, direction))
    if slope >= 0.0:
        direction = base
        slope = _num(algebra_inner(gradient, direction))
    accepted = search(direction, 1.0, False, slope)
    if accepted is not None:
        return direction, accepted, None
    if _is_steepest(direction, base):
        return direction, None, "line_search_stalled"
    direction = base
    slope = _num(algebra_inner(gradient, direction))
    accepted = search(direction, _safe_alpha(grad_norm), False, slope)
    if accepted is None:
        return direction, None, "line_search_stalled"
    return direction, accepted, None


def _grid_permutation(
    fractions: np.ndarray, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Map an arbitrarily ordered mesh onto a rectangular cell and back.

    ``to_grid[slot]`` is the mesh row stored at that cell, and ``from_grid[row]``
    is the cell slot of that row. Both are permutations when the mesh is a
    full reciprocal cell.
    """
    grid = _mesh_index(fractions, shape)
    count = int(np.prod(shape))
    if grid.shape != (count, len(shape)):
        raise RuntimeError(
            f"Momentum mesh has {grid.shape[0]} points; the cell {shape} has {count}."
        )
    flat = np.ravel_multi_index(
        tuple(np.asarray(grid[:, axis], dtype=int) for axis in range(len(shape))),
        shape,
    )
    if int(np.unique(flat).size) != count:
        raise RuntimeError("Momentum mesh visits a grid point more than once.")
    to_grid = np.empty(count, dtype=np.int64)
    to_grid[flat] = np.arange(count, dtype=np.int64)
    return to_grid, flat.astype(np.int64, copy=False)


def _stencil_inverse(
    shape: tuple[int, ...],
    shifts: np.ndarray,
    weights: np.ndarray,
    cell_area: float,
    h4_weight: float,
    n_band: int,
) -> np.ndarray:
    """``M^{-1}(n) = 1 / (1 + 2 hat_mu + 2 h4_weight n_band hat_mu^2)``.

    ``mu(n) = sum_b w_b (1 - cos(2 pi sum_d n_d shift_{b,d} / N_d))`` and
    ``hat_mu = mu / A_cell``. Bin indices are the raw FFT indices: the cosine
    is unchanged when an integer shift is reduced modulo ``N_d``.
    """
    area = _positive_area(cell_area)
    axes = np.meshgrid(
        *[np.arange(length, dtype=np.float64) for length in shape],
        indexing="ij",
    )
    mu = np.zeros(shape, dtype=np.float64)
    for shift, weight in zip(
        np.asarray(shifts, dtype=float), np.asarray(weights, dtype=float), strict=True
    ):
        phase = np.zeros(shape, dtype=np.float64)
        for axis, step in enumerate(shift):
            phase = phase + axes[axis] * (float(step) / float(shape[axis]))
        mu = mu + float(weight) * (1.0 - np.cos(2.0 * math.pi * phase))
    hat = mu / area
    denominator = (
        1.0 + 2.0 * hat + (2.0 * float(h4_weight) * int(n_band)) * np.square(hat)
    )
    return 1.0 / denominator


def mesh_preconditioner(
    fractions: np.ndarray,
    shape: tuple[int, ...],
    shifts: np.ndarray,
    weights: np.ndarray,
    *,
    cell_area: float,
    h4_weight: float,
    n_band: int,
    project: Callable[[Tensor], Tensor] | None = None,
) -> Callable[[Tensor], Tensor]:
    """Spectral inverse of the spread-plus-fourth-moment stencil.

    The multiplier is real and positive for ``h4_weight >= 0``. Applying it
    in the FFT basis, then taking the antihermitian part, is symmetric in
    ``sum_k Re Tr(A^H B)``. ``project`` is omitted when the algebra is
    unconstrained. ``h4_weight = 0`` still divides by ``A_cell``.
    """
    periods = tuple(int(size) for size in shape)
    to_grid, from_grid = _grid_permutation(np.asarray(fractions, dtype=float), periods)
    inverse = _stencil_inverse(periods, shifts, weights, cell_area, h4_weight, n_band)
    mesh_spaces = tuple(IndexSpace.linear(length) for length in periods)
    axes = tuple(range(len(periods)))
    flat_space = IndexSpace.linear(int(np.prod(periods)))
    multiplier_f64 = from_numpy(
        np.ascontiguousarray(inverse), mesh_spaces, dtype="float64"
    )
    multiplier_f64 = multiplier_f64.unsqueeze(-1).unsqueeze(-1)
    multipliers: dict[tuple[Any, Any], Tensor] = {}

    def precond(field: Tensor) -> Tensor:
        field = _coerce(field)
        key = (field.data.dtype, field.data.device)
        multiplier = multipliers.get(key)
        if multiplier is None:
            cast = (
                multiplier_f64
                if multiplier_f64.data.dtype == field.data.dtype
                else multiplier_f64.astype(field.data.dtype)
            )
            multipliers[key] = _on(cast, field)
            multiplier = multipliers[key]
        band_dims = field.dims[-2:]
        flat = Tensor(data=field.data[to_grid], dims=(flat_space,) + band_dims)
        grid = reshape(flat, mesh_spaces + band_dims)
        spectrum = fftn(grid, dim=axes)
        filtered = ifftn(multiply(spectrum, multiplier), dim=axes)
        back = reshape(filtered, (flat_space,) + band_dims)
        restored = Tensor(data=back.data[from_grid], dims=field.dims)
        restored = 0.5 * (restored - restored.h(-2, -1))
        return _projected(project, restored)

    return precond


def minimize_spread(
    unitary: Tensor,
    overlap: Tensor,
    neighbors: Tensor,
    b_vectors: Tensor,
    weights: Tensor,
    *,
    project: Any | None = None,
    max_iter: int = _DEFAULT_ITERS,
    hamiltonian: Tensor | None = None,
    phases: Tensor | None = None,
    h4_weight: float = _DEFAULT_H4_WEIGHT,
    cell_area: float = 1.0,
    extra_weight: float = 0.0,
    extra_moment: ExtraMoment | None = None,
    l4_mix: float = 0.25,
    precondition: Callable[[Tensor], Tensor] | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Riemannian L-BFGS of the spread plus the optional elliptic hopping moment.

    ``J = Omega + h4_weight * n_band * Q_mix / (N_H A_cell)``.
    ``l4_mix`` blends the mean and root-mean-square of ``||Delta H||_F^2``
    and defaults to 0.25. ``project`` maps an antihermitian field into the
    symmetric subalgebra. ``precondition`` approximates the inverse Hessian
    and defaults to the identity. Memory is 10 pairs. Transport is the
    identity on that fixed subspace, and the search direction is projected
    once more. ``h4_weight`` multiplies the area-scaled moment and defaults
    to 0. ``J`` is kept monotone.
    ``extra_moment(dressed, neighbors, phases, weights, norm_h)`` may add a
    caller term ``extra_weight * n_band * value``. It is off unless both the
    weight and the moment are set. A direction that does not descend clears
    the memory and falls back to ``-M^{-1} G``. A tiny L-BFGS step does the
    same while the gradient is above tolerance; ``relative_drop`` requires
    three such steepest steps.
    """
    eta = _mix_weight(l4_mix)
    started = time.perf_counter()
    unitary = _coerce(unitary)
    overlap = _coerce(overlap)
    neighbors = _on(_coerce(neighbors), unitary)
    b_vectors = _as_float64(b_vectors)
    weights = _as_float64(weights)
    axes = _weight_axes(weights)
    if hamiltonian is not None:
        hamiltonian = _coerce(hamiltonian)
    if phases is not None:
        phases = _on(_coerce(phases), unitary)
    n_band = _shape(unitary)[-1]
    if hamiltonian is not None:
        hamiltonian = 0.5 * (hamiltonian + hamiltonian.h(-2, -1))
    norm_h = hopping_norm(hamiltonian) if hamiltonian is not None else None
    use_fourth = (
        hamiltonian is not None
        and float(h4_weight) != 0.0
        and norm_h is not None
        and _num(norm_h) > 0.0
    )
    use_extra = (
        extra_moment is not None
        and float(extra_weight) != 0.0
        and hamiltonian is not None
        and phases is not None
        and norm_h is not None
        and _num(norm_h) > 0.0
    )
    area = _positive_area(cell_area) if use_fourth else 0.0
    lap_coeff = axes[3]
    if lap_coeff.data.dtype != unitary.data.dtype:
        lap_coeff = lap_coeff.astype(unitary.data.dtype)
    phase_pair = None if phases is None else _phase_pair(phases, unitary.data.dtype)
    lap_ready = (lap_coeff, phase_pair)

    def evaluate(point: Tensor) -> tuple[float, Tensor, float, float]:
        omega_w, _invariant, _centers, gradient = spread_and_gradient(
            point, overlap, neighbors, b_vectors, weights, _axes=axes
        )
        omega_h4 = 0.0
        extra_value = 0.0
        dressed = None
        if (use_fourth or use_extra) and hamiltonian is not None:
            dressed = _gauge_hamiltonian(point, hamiltonian)
        if use_fourth and dressed is not None and norm_h is not None:
            hat_h4, gradient_h4 = hopping_fourth_and_gradient(
                dressed, neighbors, weights, norm_h, phases, area, eta, _ready=lap_ready
            )
            omega_h4 = _num(hat_h4)
            gradient = gradient + (float(h4_weight) * n_band) * gradient_h4
        if (
            use_extra
            and extra_moment is not None
            and dressed is not None
            and norm_h is not None
            and phases is not None
        ):
            raw_extra, gradient_extra = extra_moment(
                dressed, neighbors, phases, weights, norm_h
            )
            extra_value = _num(raw_extra)
            gradient = gradient + (float(extra_weight) * n_band) * gradient_extra
        gradient = 0.5 * (gradient - gradient.h(-2, -1))
        gradient = _projected(project, gradient)
        objective = _num(omega_w) + (float(h4_weight) * n_band) * omega_h4
        if use_extra:
            objective = objective + (float(extra_weight) * n_band) * extra_value
        return objective, gradient, omega_h4, extra_value

    current = unitary
    objective, gradient, omega_h4_0, extra_0 = evaluate(current)
    objective_before = objective
    omega0, omega_i0, _centers0, _gradient0 = spread_and_gradient(
        current, overlap, neighbors, b_vectors, weights, _axes=axes
    )
    invariant = _num(omega_i0)
    iterations = 0
    stop = "max_iters"
    streak = 0
    history: tuple[tuple[Tensor, Tensor], ...] = ()
    grad_norm = _algebra_norm(gradient)
    if grad_norm <= _GRAD_TOL:
        stop = "grad_tol"
    else:
        for iterations in range(1, max_iter + 1):

            def search(
                trial_direction: Tensor, alpha0: float, expand: bool, slope: float
            ) -> Any:
                return _armijo(
                    current,
                    trial_direction,
                    evaluate,
                    objective,
                    slope,
                    alpha0=alpha0,
                    expand=expand,
                )

            gradient_used = gradient
            direction, history, base = _descent_direction(
                gradient, history, project, precondition
            )
            proposed_steepest = _is_steepest(direction, base)
            direction, accepted, stalled = line_search_step(
                direction, gradient, grad_norm, objective, search, base
            )
            if stalled is not None or accepted is None:
                iterations -= 1
                stop = "line_search_stalled"
                break
            # The line search can replace a rejected L-BFGS direction by
            # preconditioned steepest descent. That model is not reused.
            if not proposed_steepest and _is_steepest(direction, base):
                history = ()
            updated, new_objective, alpha, outcome = accepted
            drop = objective - new_objective
            current = updated
            objective, gradient, _omega_h4, _extra = outcome
            grad_norm = _algebra_norm(gradient)
            decision, streak, force_steepest = _convergence_decision(
                drop,
                objective,
                grad_norm,
                _is_steepest(direction, base),
                streak,
            )
            if decision is not None:
                stop = decision
                break
            if force_steepest:
                history = ()
                continue
            step_field = alpha * direction
            change = gradient - gradient_used
            step_field = _projected(project, step_field)
            change = _projected(project, change)
            history = _remember_curvature(history, step_field, change)
    current = _polar_factor(current)
    final_j, gradient, omega_h4_after, extra_after = evaluate(current)
    final, final_i, centers, _gradient = spread_and_gradient(
        current, overlap, neighbors, b_vectors, weights, _axes=axes
    )
    grad_norm = _algebra_norm(gradient)
    stats: dict[str, Any] = {
        "iters": float(iterations),
        "grad": grad_norm,
        "omega_I": _num(final_i),
        "omega_before": _num(omega0),
        "omega_after": _num(final),
        "tilde_before": _num(omega0) - invariant,
        "tilde_after": _num(final) - _num(final_i),
        "omega_h4_before": float(omega_h4_0),
        "omega_h4_after": float(omega_h4_after),
        "extra_before": float(extra_0),
        "extra_after": float(extra_after),
        "objective_before": float(objective_before),
        "objective_after": float(final_j),
        "h4_weight": float(h4_weight) if use_fourth else 0.0,
        "extra_weight": float(extra_weight) if use_extra else 0.0,
        "cell_area": float(area) if use_fourth else 0.0,
        "stop": stop,
        "seconds": time.perf_counter() - started,
        "invariant_change": abs(_num(final_i) - invariant),
    }
    return current, {**stats, "centers": centers.detach()}


def _covariant_residual(
    unitary: Tensor,
    representation: Tensor,
    image: Tensor,
    theta: Tensor | None = None,
    partner: Tensor | None = None,
) -> float:
    """Distance from a unitary field to the supplied symmetry algebra."""
    unitary = _coerce(unitary)
    representation = _on(_coerce(representation), unitary)
    image = _on(_coerce(image), unitary)
    residual = 0.0
    for element in range(_shape(representation)[0]):
        dressed = representation[element]
        expected = dressed @ unitary @ dressed.h(-2, -1)
        residual = max(residual, _num((unitary[image[element]] - expected).norm()))
    if theta is None and partner is None:
        return residual
    if theta is None or partner is None:
        raise ValueError(
            "Time reversal needs both the sewing matrix and the -k partner."
        )
    theta = _on(_coerce(theta), unitary)
    partner = _on(_coerce(partner), unitary)
    expected_tr = theta @ unitary.conj() @ theta.h(-2, -1)
    residual = max(residual, _num((unitary[partner] - expected_tr).norm()))
    return residual


def _gauge_mesh(gauge: Any) -> tuple[np.ndarray, Any]:
    """Fractional rows of a gauge axis and the reciprocal lattice they live on."""
    return _space_mesh(gauge.dims[0])


def _coefficient_momenta(gauge: Any) -> list[Any]:
    """Momentum of each coefficient row, unwrapping a ``(k_old, k_new)`` pair."""
    momenta = []
    for label in gauge.dims[0].elements():
        momenta.append(label[0] if isinstance(label, tuple) else label)
    return momenta


def _resolve_fixpoint(fixpoint: Any, lattice: Any) -> Offset:
    """Accept an ``Offset``, a ``lattice -> Offset`` callable, or fractional coordinates."""
    if isinstance(fixpoint, Offset):
        return fixpoint
    if callable(fixpoint):
        found = fixpoint(lattice)
        if not isinstance(found, Offset):
            raise TypeError(
                f"fixpoint callable must return an Offset, got {type(found).__name__}"
            )
        return found
    import sympy as sy

    dimension = int(getattr(lattice, "dim", 0) or len(tuple(lattice.shape)))
    coords = [0] * dimension if fixpoint is None else list(fixpoint)
    if len(coords) != dimension:
        raise ValueError(
            f"fixpoint has length {len(coords)}, lattice dimension is {dimension}"
        )
    return Offset(sy.ImmutableDenseMatrix(coords), lattice)


def _real_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def subspace_sewing(
    gauge: Any,
    *,
    point_group: Any | None = None,
    fixpoint: Any = None,
    time_reversal: bool = False,
) -> dict[str, Any]:
    """``D_W(g, k)`` and, when requested, ``T_W(k)`` of one subspace gauge.

    ``time_reversal=False`` does not look for ``Spin`` and does not require
    ``-k`` on the mesh. ``point_group=None`` leaves the unitary algebra
    unconstrained by a spatial symmetry.
    """
    if not isinstance(time_reversal, bool):
        raise TypeError(f"time_reversal must be a bool, got {time_reversal!r}")
    from .bands import _probe_affine
    from .pointgroups.elements import PointGroupOpr
    from .pointgroups.residuals import (
        scaled_mesh_keys,
        spinful_band_blocks,
        time_reversal_unitary,
    )

    fractions, reciprocal = _gauge_mesh(gauge)
    fractions = np.asarray(fractions, dtype=float)
    lattice = reciprocal.lattice
    boundary = np.array(lattice.boundaries.basis.evalf(), dtype=float)
    period = abs(int(round(float(np.linalg.det(boundary)))))
    keys = scaled_mesh_keys(fractions, period)
    lookup = {
        tuple(int(value) for value in row): index for index, row in enumerate(keys)
    }
    if len(lookup) != fractions.shape[0]:
        raise RuntimeError("The gauge mesh is not a full reciprocal cell.")
    reciprocal_basis = np.array(reciprocal.basis.evalf(), dtype=float)
    center = _resolve_fixpoint(fixpoint, lattice)
    # A plain Tensor keeps batched matmul. MomentumBlockTensor rejects a
    # rank-2 sewing matrix, and the caller still receives its own subclass.
    coefficients = Tensor(data=gauge.data, dims=gauge.dims).astype("complex128")
    k_space, orb_space, band_space = coefficients.dims
    images: list[np.ndarray] = []
    representations: list[Tensor] = []
    members = (
        ()
        if point_group is None
        else (
            point_group.elements()
            if hasattr(point_group, "elements")
            else tuple(point_group)
        )
    )
    for element, member in enumerate(members):
        operation = PointGroupOpr(member).fixpoint_at(center, rebase=True)

        def _transform_momentum(
            momentum: Any, operation: PointGroupOpr = operation
        ) -> Any:
            return operation @ momentum

        rotation, shift, _trace = _probe_affine(_transform_momentum, reciprocal)
        wrapped = fractions @ np.asarray(rotation, dtype=float).T + np.asarray(
            shift, dtype=float
        )
        wrapped = wrapped - np.floor(wrapped)
        destination = []
        for row in scaled_mesh_keys(wrapped, period):
            slot = lookup.get(tuple(int(value) for value in row))
            if slot is None:
                raise RuntimeError("The point group does not preserve the gauge mesh.")
            destination.append(slot)
        images.append(np.asarray(destination, dtype=np.int64))
        block = Tensor(
            data=spinful_band_blocks(
                operation, gauge.dims[1], wrapped, reciprocal_basis
            ),
            dims=(k_space, orb_space, orb_space),
        ).astype("complex128")
        destination_index = _on(
            from_numpy(
                np.asarray(destination, dtype=np.int64), (k_space,), dtype="int64"
            ),
            coefficients,
        )
        moved = coefficients[destination_index].h(-2, -1)
        dressed = einsum("kbi,kia,kaj->kbj", moved, block, coefficients)
        unitarity = dressed.h(-2, -1) @ dressed
        ident = eye((k_space, band_space, band_space)).astype(dressed.data.dtype)
        mismatch = _num((unitarity - ident).norm(dim=(-2, -1)).amax())
        if mismatch > _UNITARY_TOL:
            raise RuntimeError(
                f"Point-group sewing at element {element} misses unitarity by {float(mismatch):.3e}."
            )
        representations.append(dressed)
    theta = None
    partner_index = None
    partner_tensor = None
    if time_reversal:
        theta_matrix = time_reversal_unitary(gauge.dims[1])
        if theta_matrix is None:
            raise RuntimeError(
                "The orbital basis has no spin, so time reversal is undefined."
            )
        partner_lookup = {
            tuple(np.round(row % 1.0, 8)): index
            for index, row in enumerate(np.asarray(fractions, dtype=float))
        }
        partner = []
        for row in np.asarray(fractions, dtype=float):
            slot = partner_lookup.get(tuple(np.round((-row) % 1.0, 8)))
            if slot is None:
                raise RuntimeError("The mesh does not contain -k.")
            partner.append(slot)
        partner_index = np.asarray(partner, dtype=np.int64)
        partner_tensor = _on(
            from_numpy(partner_index, (k_space,), dtype="int64"),
            coefficients,
        )
        sewing = from_numpy(
            np.asarray(theta_matrix), (orb_space, orb_space), dtype="complex128"
        )
        reversed_coeff = coefficients[partner_tensor].h(-2, -1)
        theta = reversed_coeff @ sewing @ coefficients.conj()
        ident = eye((k_space, band_space, band_space)).astype(theta.data.dtype)
        mismatch = _num((theta.h(-2, -1) @ theta - ident).norm(dim=(-2, -1)).amax())
        if mismatch > _UNITARY_TOL:
            raise RuntimeError(
                f"Time-reversal sewing misses unitarity by {float(mismatch):.3e}."
            )
    diag_periods = lattice.diagonal_periods
    shape = diag_periods if diag_periods is not None else lattice.invariant_factors
    packed: dict[str, Any] = {
        "coefficients": coefficients,
        "fractions": np.asarray(fractions, dtype=float),
        "shape": shape,
        "diagonal_periods": diag_periods,
        "reciprocal_basis": reciprocal_basis,
        "positions": _orbital_positions(gauge.dims[1], lattice),
    }
    if representations:
        group_space = IndexSpace.linear(len(representations))
        packed["representations"] = stack(representations, group_space)
        packed["images"] = from_numpy(
            np.stack(images), (group_space, k_space), dtype="int64"
        )
    if theta is not None and partner_tensor is not None:
        packed["theta"] = theta
        packed["partner"] = partner_tensor
    return packed


@inference_mode()
def optimize_gauge(
    gauge: Any,
    *,
    point_group: Any | None = None,
    fixpoint: Any = None,
    time_reversal: bool = False,
    operator: Any | None = None,
    h4_weight: float = 0.0,
    max_iter: int = _DEFAULT_ITERS,
    extra_moment: ExtraMoment | None = None,
    extra_weight: float = 0.0,
    l4_mix: float = 0.25,
    precondition: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Minimize the spread of ``gauge`` and return ``W0 U`` with its statistics.

    The stencil, the overlap, and the sublattice phases are built from the
    gauge mesh. ``point_group`` may be omitted. ``time_reversal=False`` skips
    Kramers sewing, so a spinless Chern subspace can use this directly.
    ``h4_weight`` multiplies the area-scaled elliptic moment and defaults to 0.
    ``l4_mix`` blends that moment and defaults to 0.25. ``precondition=True``
    builds the stencil-symbol operator ``M^{-1}``; ``False`` leaves L-BFGS
    unpreconditioned.
    """
    h4_weight = _real_number(h4_weight, "h4_weight")
    l4_mix = _mix_weight(l4_mix)
    if not isinstance(precondition, bool):
        raise TypeError(f"precondition must be a bool, got {precondition!r}")
    extra_weight = _real_number(extra_weight, "extra_weight")
    if not isinstance(time_reversal, bool):
        raise TypeError(f"time_reversal must be a bool, got {time_reversal!r}")
    packed = subspace_sewing(
        gauge,
        point_group=point_group,
        fixpoint=fixpoint,
        time_reversal=time_reversal,
    )
    diag_periods = packed.get("diagonal_periods")
    if diag_periods is None:
        raise ValueError(
            "optimize_gauge requires a positive diagonal periodic lattice boundary "
            "(sheared cells are unsupported)."
        )
    b_vectors, weights, shifts = finite_difference_neighbors(
        packed["reciprocal_basis"],
        diag_periods,
        point_group,
        time_reversal=time_reversal,
    )
    grid = _mesh_index(packed["fractions"], diag_periods)
    neighbors = _neighbor_table(grid, shifts, diag_periods)
    coefficients = packed["coefficients"]
    k_space, _orb_space, band_space = coefficients.dims
    neighbor_space = IndexSpace.linear(int(b_vectors.shape[0]))
    coord_space = IndexSpace.linear(int(b_vectors.shape[1]))
    neighbor_tensor = from_numpy(neighbors, (neighbor_space, k_space), dtype="int64")
    b_tensor = from_numpy(b_vectors, (neighbor_space, coord_space), dtype="float64")
    weight_tensor = from_numpy(weights, (neighbor_space,), dtype="float64")
    overlap = overlap_map(coefficients, b_vectors, packed["positions"], neighbor_tensor)
    n_band = int(band_space.dim)
    identity = eye((k_space, band_space, band_space)).astype("complex128")
    representations = packed.get("representations")
    images = packed.get("images")
    theta = packed.get("theta")
    partner = packed.get("partner")
    if representations is None and theta is not None:
        group_space = IndexSpace.linear(1)
        representations = eye((group_space, k_space, band_space, band_space)).astype(
            "complex128"
        )
        images = from_numpy(
            np.arange(_shape(coefficients)[0], dtype=np.int64).reshape(1, -1),
            (group_space, k_space),
            dtype="int64",
        )

    if representations is not None and images is not None:
        repr_tensor = representations
        image_tensor = images

        def project(step: Tensor) -> Tensor:
            return symmetrize_algebra(step, repr_tensor, image_tensor, theta, partner)

        project_fn: Callable[[Tensor], Tensor] | None = project
    else:
        project_fn = None
    coarse = None
    phases = None
    area = 1.0
    moment_weight = extra_weight
    moment = extra_moment
    weight4 = 0.0
    need_extra = operator is not None and moment is not None and moment_weight != 0.0
    need_fourth = operator is not None and h4_weight != 0.0
    if need_extra or need_fourth:
        # Keep the block-space matmul, which gathers H(k) for each pair.
        # The solver then sees a plain batch with the gauge's own axes.
        folded_mb = gauge.h(-2, -1) @ operator @ gauge
        folded = Tensor(
            data=folded_mb.data, dims=(k_space, band_space, band_space)
        ).astype("complex128")
        if _shape(folded) != (_shape(coefficients)[0], n_band, n_band):
            raise RuntimeError(
                f"Coarse Hamiltonian shape {_shape(folded)} does not match the gauge "
                f"({_shape(coefficients)[0]}, {n_band}, {n_band})."
            )
        coarse = folded
        lattice = _gauge_mesh(gauge)[1].lattice
        dimension = int(packed["reciprocal_basis"].shape[0])
        columns = _orbital_positions(gauge.dims[2], lattice)
        if columns.shape != (n_band, dimension):
            raise RuntimeError(
                f"Coarse columns have positions {columns.shape}, expected ({n_band}, {dimension})."
            )
        if float(np.ptp(columns, axis=0).max()) == 0.0:
            raise RuntimeError(
                "Coarse Hamiltonian columns are missing their cell offsets."
            )
        phases = bond_phases(
            b_tensor,
            from_numpy(columns, (band_space, coord_space), dtype="float64"),
        )
        if need_fourth:
            weight4 = h4_weight
            area = characteristic_area(np.array(lattice.basis.evalf(), dtype=float))
        if not need_extra:
            moment = None
            moment_weight = 0.0
    precond_fn = None
    if precondition:
        area_lattice = _gauge_mesh(gauge)[1].lattice
        area_cell = characteristic_area(
            np.array(area_lattice.basis.evalf(), dtype=float)
        )
        precond_fn = mesh_preconditioner(
            packed["fractions"],
            diag_periods,
            shifts,
            weights,
            cell_area=area_cell,
            h4_weight=weight4,
            n_band=n_band,
            project=project_fn,
        )
    optimized, stats = minimize_spread(
        identity,
        overlap,
        neighbor_tensor,
        b_tensor,
        weight_tensor,
        project=project_fn,
        max_iter=max_iter,
        hamiltonian=coarse,
        phases=phases,
        h4_weight=weight4,
        cell_area=area,
        extra_weight=moment_weight,
        extra_moment=moment,
        l4_mix=l4_mix,
        precondition=precond_fn,
    )
    if representations is not None and images is not None:
        residual = _covariant_residual(
            optimized, representations, images, theta, partner
        )
        if residual > _COVARIANT_TOL:
            raise RuntimeError(
                f"Optimized gauge leaves the symmetry orbit by {residual:.3e}."
            )
    else:
        residual = 0.0
    stats["symmetry_residual"] = residual
    stats["n_neighbors"] = int(b_vectors.shape[0])
    centers = stats.pop("centers")
    stats["centers"] = np.asarray(centers.detach().data.cpu())
    updated = einsum("kai,kij->kaj", coefficients, optimized)
    data = updated.data.to(dtype=gauge.data.dtype, device=gauge.data.device)
    return replace(gauge, data=data), stats


def symmetrize_magnetic_algebra(
    step: Tensor,
    action: Any,
    induced_sewings: list[Tensor] | tuple[Tensor, ...],
) -> Tensor:
    r"""Project an anti-Hermitian :math:`\mathfrak{u}(r)` gauge step onto the equivariant subalgebra of ``action``.

    Supports arbitrary Type I-IV :class:`~qten.pointgroups.magnetic.BoundMagneticAction`
    objects. Enforces
    :math:`X(g \cdot q) = B_g(q)\, X(q)^{(*\epsilon_g)}\, B_g(q)^\dagger`
    and skew-Hermiticity :math:`X^\dagger = -X`.
    """
    step = _coerce(step)
    skew = 0.5 * (step - step.h(-2, -1))
    order = int(action.order)
    if len(induced_sewings) != order:
        raise ValueError(
            f"Expected {order} induced sewings matching action.order, got {len(induced_sewings)}."
        )
    device = skew.data.device
    dtype = skew.data.dtype
    x_data = skew.data
    acc = torch.zeros_like(x_data)
    for g in range(order):
        eps = bool(action.operations[g].antiunitary)
        inv_g = int(action.inverse_table[g])
        kp_inv = torch.from_numpy(action.k_permutation(inv_g).copy()).to(
            device=device, dtype=torch.long
        )
        b_src = induced_sewings[g].data.to(device=device, dtype=dtype).index_select(0, kp_inv)
        x_src = x_data.index_select(0, kp_inv)
        x_act = x_src.conj() if eps else x_src
        acc = acc + torch.matmul(torch.matmul(b_src, x_act), b_src.mH)
    acc = acc / float(order)
    acc = 0.5 * (acc - acc.mH)
    return Tensor(data=acc, dims=skew.dims)


def _magnetic_covariant_residual(
    unitary: Tensor,
    action: Any,
    induced_sewings: list[Tensor] | tuple[Tensor, ...],
) -> float:
    """Max Frobenius violation of ``U(g q) == B_g(q) U(q)^{(*eps_g)} B_g(q)^H`` over all ``g``."""
    u_data = _coerce(unitary).data
    device = u_data.device
    dtype = u_data.dtype
    order = int(action.order)
    residual = 0.0
    for g in range(order):
        eps = bool(action.operations[g].antiunitary)
        kp = torch.from_numpy(action.k_permutation(g).copy()).to(
            device=device, dtype=torch.long
        )
        b_g = induced_sewings[g].data.to(device=device, dtype=dtype)
        u_act = u_data.conj() if eps else u_data
        expected = torch.matmul(torch.matmul(b_g, u_act), b_g.mH)
        diff = u_data.index_select(0, kp) - expected
        err = float(torch.linalg.matrix_norm(diff, ord="fro").amax().item())
        residual = max(residual, err)
    return residual


@inference_mode()
def optimize_magnetic_gauge(
    gauge: Any,
    action: Any,
    *,
    operator: Any | None = None,
    coarse_hamiltonian: Any | None = None,
    h4_weight: float = 0.0,
    max_iter: int = _DEFAULT_ITERS,
    extra_moment: ExtraMoment | None = None,
    extra_weight: float = 0.0,
    l4_mix: float = 0.25,
    precondition: bool = True,
    orbital_positions: np.ndarray | None = None,
    coarse_positions: np.ndarray | None = None,
    symmetry_tol: float = _COVARIANT_TOL,
) -> tuple[Any, dict[str, Any]]:
    r"""Symmetry-constrained Marzari-Vanderbilt Wannier localization for arbitrary Type I-IV magnetic groups.

    Minimizes the Wannier spread functional over right unitary gauge rotations
    ``W(k) -> W(k) U(k)`` while preserving the exact induced sewing matrices of
    ``action`` (:class:`~qten.pointgroups.magnetic.BoundMagneticAction`).
    Supports both standard ``Tensor`` (on ``MomentumSpace``) and
    ``MomentumBlockTensor`` (on diagonal ``MomentumBlockSpace``).
    """
    h4_weight = _real_number(h4_weight, "h4_weight")
    l4_mix = _mix_weight(l4_mix)
    if not isinstance(precondition, bool):
        raise TypeError(f"precondition must be a bool, got {precondition!r}")
    extra_weight = _real_number(extra_weight, "extra_weight")
    sym_tol = _real_number(symmetry_tol, "symmetry_tol")

    fractions, reciprocal = _gauge_mesh(gauge)
    fractions = np.asarray(fractions, dtype=float)
    lattice = reciprocal.lattice
    diag_periods = lattice.diagonal_periods
    if diag_periods is None:
        raise ValueError(
            "optimize_magnetic_gauge requires a positive diagonal periodic lattice boundary "
            "(sheared cells are unsupported)."
        )
    reciprocal_basis = np.array(reciprocal.basis.evalf(), dtype=float)

    # Align a plain complex128 frame on action's momentum/orbital spaces to extract induced sewings.
    coefficients = Tensor(data=gauge.data, dims=gauge.dims).astype("complex128")
    k_space, _orb_space, band_space = coefficients.dims
    n_k = int(coefficients.data.shape[0])
    n_band = int(band_space.dim)
    if n_k != int(action.momentum_space.dim):
        raise ValueError(
            f"gauge momentum count {n_k} does not match action momentum_space dim {action.momentum_space.dim}."
        )
    if not np.allclose(
        np.mod(fractions, 1.0),
        np.mod(action.momentum_space.fractional_coords(), 1.0),
        atol=1e-8,
        rtol=0.0,
    ):
        raise ValueError(
            "gauge momentum coordinates do not match action.momentum_space order."
        )
    coeff_for_action = Tensor(
        data=coefficients.data,
        dims=(action.momentum_space, coefficients.dims[1], band_space),
    )
    if coeff_for_action.dims[1] != action.orbital_space:
        coeff_for_action = coeff_for_action.align(1, action.orbital_space)
        coefficients = Tensor(
            data=coeff_for_action.data,
            dims=(k_space, action.orbital_space, band_space),
        )

    induced_sewings = [
        action.induced_sewing(coeff_for_action, g) for g in range(action.order)
    ]
    # Validate that input gauge is already symmetry-closed under action.
    init_frame_res = float(action.frame_residual(coeff_for_action, induced_sewings))
    if init_frame_res > max(sym_tol, 1e-5):
        raise ValueError(
            f"Input gauge is not closed under action (frame_residual={init_frame_res:.3e})."
        )

    pg_elems = tuple(elem.element for elem in action.group.elements)
    b_vectors, weights, shifts = finite_difference_neighbors(
        reciprocal_basis,
        diag_periods,
        pg_elems,
        time_reversal=bool(action.space_group.antiunitary_indices),
    )
    grid = _mesh_index(fractions, diag_periods)
    neighbors = _neighbor_table(grid, shifts, diag_periods)
    neighbor_space = IndexSpace.linear(int(b_vectors.shape[0]))
    coord_space = IndexSpace.linear(int(b_vectors.shape[1]))
    neighbor_tensor = from_numpy(neighbors, (neighbor_space, k_space), dtype="int64")
    b_tensor = from_numpy(b_vectors, (neighbor_space, coord_space), dtype="float64")
    weight_tensor = from_numpy(weights, (neighbor_space,), dtype="float64")
    positions = (
        np.asarray(orbital_positions, dtype=float)
        if orbital_positions is not None
        else _orbital_positions(coefficients.dims[1], lattice)
    )
    overlap = overlap_map(coefficients, b_vectors, positions, neighbor_tensor)
    identity = eye((k_space, band_space, band_space)).astype("complex128")

    def project(step: Tensor) -> Tensor:
        return symmetrize_magnetic_algebra(step, action, induced_sewings)

    coarse = None
    phases = None
    area = 1.0
    moment_weight = extra_weight
    moment = extra_moment
    weight4 = 0.0
    has_ham = coarse_hamiltonian is not None or operator is not None
    need_extra = has_ham and moment is not None and moment_weight != 0.0
    need_fourth = has_ham and h4_weight != 0.0
    if need_extra or need_fourth:
        if coarse_hamiltonian is not None:
            folded = Tensor(
                data=coarse_hamiltonian.data, dims=(k_space, band_space, band_space)
            ).astype("complex128")
        else:
            assert operator is not None
            folded_mb = gauge.h(-2, -1) @ operator @ gauge
            folded = Tensor(
                data=folded_mb.data, dims=(k_space, band_space, band_space)
            ).astype("complex128")
        if _shape(folded) != (n_k, n_band, n_band):
            raise RuntimeError(
                f"Coarse Hamiltonian shape {_shape(folded)} does not match gauge ({n_k}, {n_band}, {n_band})."
            )
        coarse = folded
        dimension = int(reciprocal_basis.shape[0])
        columns = (
            np.asarray(coarse_positions, dtype=float)
            if coarse_positions is not None
            else _orbital_positions(gauge.dims[2], lattice)
        )
        if columns.shape != (n_band, dimension):
            raise RuntimeError(
                f"Coarse columns have positions {columns.shape}, expected ({n_band}, {dimension})."
            )
        phases = bond_phases(
            b_tensor,
            from_numpy(columns, (band_space, coord_space), dtype="float64"),
        )
        if need_fourth:
            weight4 = h4_weight
            area = characteristic_area(np.array(lattice.basis.evalf(), dtype=float))
        if not need_extra:
            moment = None
            moment_weight = 0.0

    precond_fn = None
    if precondition:
        area_cell = characteristic_area(np.array(lattice.basis.evalf(), dtype=float))
        precond_fn = mesh_preconditioner(
            fractions,
            diag_periods,
            shifts,
            weights,
            cell_area=area_cell,
            h4_weight=weight4,
            n_band=n_band,
            project=project,
        )

    optimized, stats = minimize_spread(
        identity,
        overlap,
        neighbor_tensor,
        b_tensor,
        weight_tensor,
        project=project,
        max_iter=max_iter,
        hamiltonian=coarse,
        phases=phases,
        h4_weight=weight4,
        cell_area=area,
        extra_weight=moment_weight,
        extra_moment=moment,
        l4_mix=l4_mix,
        precondition=precond_fn,
    )
    residual = _magnetic_covariant_residual(optimized, action, induced_sewings)
    if residual > sym_tol:
        raise RuntimeError(
            f"Optimized magnetic gauge leaves the symmetry orbit by {residual:.3e}."
        )
    updated = einsum("kai,kij->kaj", coefficients, optimized)
    updated_for_action = Tensor(
        data=updated.data,
        dims=(action.momentum_space, action.orbital_space, band_space),
    )
    frame_res = float(action.frame_residual(updated_for_action, induced_sewings))
    stats["symmetry_residual"] = residual
    stats["frame_symmetry_residual"] = frame_res
    stats["n_neighbors"] = int(b_vectors.shape[0])
    centers = stats.pop("centers")
    stats["centers"] = np.asarray(centers.detach().data.cpu())
    data = updated.data.to(dtype=gauge.data.dtype, device=gauge.data.device)
    # Restore original orbital axis order if we aligned it for action.
    if coefficients.dims[1] != gauge.dims[1]:
        restored = Tensor(data=data, dims=coefficients.dims).align(1, gauge.dims[1])
        data = restored.data
    return replace(gauge, data=data), stats


def gauge_invariant_spread(
    target: Tensor,
    *,
    stencil: NeighborStencil | None = None,
    input_kind: Literal["frame", "projector"] = "frame",
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    include_orbital_phase: bool | None = None,
    transport: TransportSpec = None,
    point_group: Any | None = None,
    time_reversal: bool = True,
    require_full_rank: bool = False,
    n_bands: int | None = None,
    check_orthonormal: bool = False,
    chunk_k: int | None = None,
) -> Tensor:
    r"""Evaluate the gauge-invariant Marzari--Vanderbilt or shortest-shell spread ``Omega_I``.

    When ``input_kind="frame"``, computes

    .. math::
        \Omega_I = \sum_{\mathbf{b}} w_{\mathbf{b}} \left(
            N - \frac{1}{N_k} \sum_{\mathbf{k}}
            \|U(\mathbf{k})^\dagger T(\mathbf{k}, \mathbf{b}) U(\mathbf{k}+\mathbf{b})\|_F^2
        \right)

    streaming over neighbors without materializing dense
    ``(N_k, N_orb, N_orb)`` projectors, while preserving PyTorch autograd.
    When ``input_kind="projector"``, evaluates
    ``sum_b w_b (N - (1/N_k) sum_k Re Tr[P(k)^H T(k, b) P(k+b) T(k, b)^H])``.

    See :class:`NeighborStencil` for unit conventions (``length^2`` for MV vs
    dimensionless for ``shortest_shell``) and transport/embedding semantics.
    """
    if not isinstance(target, Tensor):
        raise TypeError(f"target must be a qten Tensor, got {type(target).__name__}.")
    if target.rank() != 3:
        raise ValueError(
            f"gauge_invariant_spread expects a rank-3 Tensor (k, orb, band/orb), got rank {target.rank()}."
        )
    if input_kind not in ("frame", "projector"):
        raise ValueError(
            f"input_kind must be 'frame' or 'projector', got {input_kind!r}."
        )
    if transport is not None and include_orbital_phase is not None:
        raise ValueError(
            "Pass either 'transport' or 'include_orbital_phase', not both."
        )
    if include_orbital_phase is not None and not isinstance(include_orbital_phase, bool):
        raise TypeError(
            f"include_orbital_phase must be a bool or None, got {include_orbital_phase!r}"
        )
    if stencil is not None and include_orbital_phase is not None:
        raise ValueError(
            "Cannot specify 'include_orbital_phase' together with a prebuilt 'stencil'."
        )
    if not isinstance(check_orthonormal, bool):
        raise TypeError(
            f"check_orthonormal must be a bool, got {check_orthonormal!r}"
        )
    if chunk_k is not None:
        if isinstance(chunk_k, bool) or not isinstance(chunk_k, int) or chunk_k < 1:
            raise ValueError(f"chunk_k must be a positive int or None, got {chunk_k!r}.")
    if n_bands is not None:
        if isinstance(n_bands, bool) or not isinstance(n_bands, int) or n_bands < 1:
            raise ValueError(f"n_bands must be a positive int or None, got {n_bands!r}.")

    work_tensor = (
        _align_square_operator(target, "gauge_invariant_spread")
        if input_kind == "projector"
        else target
    )
    if not isinstance(work_tensor.dims[1], (HilbertSpace, IndexSpace)):
        raise TypeError(
            "gauge_invariant_spread requires a HilbertSpace or IndexSpace on axis 1, "
            f"got {type(work_tensor.dims[1]).__name__}."
        )

    eff_stencil = (
        build_neighbor_stencil(
            work_tensor,
            work_tensor.dims[1],
            scheme=scheme,
            include_orbital_phase=include_orbital_phase,
            transport=transport,
            point_group=point_group,
            time_reversal=time_reversal,
            require_full_rank=require_full_rank,
        )
        if stencil is None
        else stencil
    )
    if not isinstance(eff_stencil, NeighborStencil):
        raise TypeError(
            f"stencil must be a NeighborStencil or None, got {type(eff_stencil).__name__}."
        )
    if stencil is not None and transport is not None:
        stencil_has_embedding = eff_stencil.orbital_phases is not None or (
            eff_stencil.transport is not None
            and not isinstance(eff_stencil.transport, PeriodicTransport)
        )
        if stencil_has_embedding:
            raise ValueError(
                "Cannot pass 'transport' with a stencil that already carries orbital "
                "phases or non-periodic transport (would double-count or conflict with "
                "stencil geometry)."
            )

    if eff_stencil.momentum_space is not None:
        k_target = work_tensor.dims[0]
        k_stencil = eff_stencil.momentum_space
        if not (type(k_target) is type(k_stencil) and k_target == k_stencil):
            if not isinstance(k_target, (MomentumSpace, MomentumBlockSpace)):
                raise ValueError(
                    "gauge_invariant_spread: target axis 0 does not match stencil momentum_space."
                )
            f_target, lat_target = _space_mesh(k_target)
            f_stencil, lat_stencil = _space_mesh(k_stencil)
            if (
                lat_target != lat_stencil
                or f_target.shape != f_stencil.shape
                or not np.allclose(
                    np.mod(f_target, 1.0),
                    np.mod(f_stencil, 1.0),
                    atol=1e-9,
                    rtol=0.0,
                )
            ):
                raise ValueError(
                    "gauge_invariant_spread: target momentum space does not match "
                    "stencil momentum_space."
                )

    eff_transport: GeometryTransport | None
    use_legacy_phases = False
    if stencil is not None and transport is not None:
        eff_transport = resolve_transport(
            transport,
            work_tensor.dims[1]
            if isinstance(work_tensor.dims[1], HilbertSpace)
            else None,
        )
    elif eff_stencil.transport is not None:
        eff_transport = eff_stencil.transport
    elif eff_stencil.orbital_phases is not None:
        eff_transport = None
        use_legacy_phases = True
    else:
        eff_transport = PeriodicTransport()

    needs_stencil_orb_align = (
        eff_stencil.orbital_space is not None
        and work_tensor.dims[1] != eff_stencil.orbital_space
        and (
            use_legacy_phases
            or (
                eff_transport is not None
                and eff_transport.orbital_space is None
                and not isinstance(eff_transport, PeriodicTransport)
            )
        )
    )
    if needs_stencil_orb_align and eff_stencil.orbital_space is not None:
        if not same_rays(work_tensor.dims[1], eff_stencil.orbital_space):
            raise ValueError(
                "gauge_invariant_spread: orbital axis does not match stencil orbital_space."
            )
        work_tensor = work_tensor.align(1, eff_stencil.orbital_space)
        if input_kind == "projector":
            work_tensor = _align_square_operator(work_tensor, "gauge_invariant_spread")

    data = work_tensor.data
    n_k, n_orb, n_last = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
    if n_k == 0:
        raise ValueError("gauge_invariant_spread requires a non-empty momentum mesh.")
    if input_kind == "frame":
        if n_bands is not None and n_bands != n_last:
            raise ValueError(
                f"n_bands ({n_bands}) must match the frame column count ({n_last})."
            )
    else:
        if n_bands is not None and n_bands > n_orb:
            raise ValueError(
                f"n_bands ({n_bands}) cannot exceed the orbital dimension ({n_orb})."
            )
    _validate_stencil_arrays(
        eff_stencil,
        n_k=n_k,
        n_orb=n_orb,
        check_orbital_phases=use_legacy_phases,
    )

    need_complex = data.is_complex() or (
        eff_transport.requires_complex
        if eff_transport is not None
        else (eff_stencil.orbital_phases is not None)
    )
    calc_dtype = torch.complex128 if need_complex else torch.float64
    work = data if data.dtype == calc_dtype else data.to(dtype=calc_dtype)

    if check_orthonormal:
        if input_kind == "frame":
            gram = torch.matmul(work.mH, work)
            ident = torch.eye(n_last, dtype=calc_dtype, device=work.device)
            ortho_err = float((gram - ident).abs().amax().item())
            if not math.isfinite(ortho_err) or ortho_err > _UNITARY_TOL:
                raise ValueError(
                    f"Input frame is not orthonormal (max |U^H U - I| = {ortho_err:.3e})."
                )
        else:
            herm_err = float((work - work.mH).abs().amax().item())
            idem_err = float((torch.matmul(work, work) - work).abs().amax().item())
            if (
                not math.isfinite(herm_err)
                or not math.isfinite(idem_err)
                or herm_err > _UNITARY_TOL
                or idem_err > _UNITARY_TOL
            ):
                raise ValueError(
                    "Input projector is not Hermitian idempotent "
                    f"(herm_err={herm_err:.3e}, idem_err={idem_err:.3e})."
                )
            if n_bands is not None:
                tr_k = torch.diagonal(work, dim1=-2, dim2=-1).real.sum(dim=-1)
                tr_err = float((tr_k - float(n_bands)).abs().amax().item())
                if not math.isfinite(tr_err) or tr_err > _UNITARY_TOL * max(n_orb, 1):
                    raise ValueError(
                        f"Input projector trace deviates from n_bands={n_bands} by {tr_err:.3e}."
                    )

    nb_tensor = torch.from_numpy(
        np.array(eff_stencil.neighbors, dtype=np.int64, copy=True)
    ).to(device=work.device)
    bound_transport = None
    eb_tensor = None
    if eff_transport is not None:
        if not isinstance(work_tensor.dims[0], (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                "gauge_invariant_spread requires a MomentumSpace or MomentumBlockSpace "
                f"on axis 0, got {type(work_tensor.dims[0]).__name__}."
            )
        if isinstance(eff_transport, OrbitalEmbedding):
            bound_emb = eff_transport.bind(
                work_tensor.dims[0],
                work_tensor.dims[1],
                device=work.device,
                dtype=calc_dtype,
            )
            eb_tensor = bound_emb.phases_for(
                eff_stencil.b_vectors, dtype=calc_dtype, device=work.device
            )
        else:
            bound_transport = eff_transport.bind(
                work_tensor.dims[0],
                work_tensor.dims[1],
                device=work.device,
                dtype=calc_dtype,
            )
    elif eff_stencil.orbital_phases is not None:
        eb_tensor = torch.from_numpy(
            np.array(eff_stencil.orbital_phases, dtype=np.complex128, copy=True)
        ).to(dtype=calc_dtype, device=work.device)

    step = n_k if chunk_k is None else chunk_k
    ov_total = torch.zeros((), dtype=torch.float64, device=work.device)
    n_b = int(eff_stencil.weights.shape[0])

    for b_idx in range(n_b):
        w_b = float(eff_stencil.weights[b_idx])
        b_vec = eff_stencil.b_vectors[b_idx]
        eb = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            nb_chunk = nb_tensor[b_idx, k0:k1]
            loc = work[k0:k1]
            nbr = work[nb_chunk]
            if bound_transport is not None:
                src_idx = torch.arange(k0, k1, dtype=torch.long, device=work.device)
                if input_kind == "frame":
                    ov = bound_transport.overlap(
                        loc,
                        nbr,
                        b_vec,
                        src_indices=src_idx,
                        dst_indices=nb_chunk,
                    )
                    frob = (
                        ov.real.square().sum() + ov.imag.square().sum()
                        if ov.is_complex()
                        else ov.square().sum()
                    )
                else:
                    nbr_t = bound_transport.transport_operator(
                        nbr,
                        b_vec,
                        src_indices=src_idx,
                        dst_indices=nb_chunk,
                    )
                    frob = (loc.conj() * nbr_t).real.sum()
            elif input_kind == "frame":
                if eb is not None:
                    nbr = nbr * eb.unsqueeze(0).unsqueeze(-1)
                ov = torch.matmul(loc.mH, nbr)
                frob = (
                    ov.real.square().sum() + ov.imag.square().sum()
                    if ov.is_complex()
                    else ov.square().sum()
                )
            else:
                if eb is not None:
                    nbr = nbr * eb.unsqueeze(0).unsqueeze(-1) * eb.conj().unsqueeze(0).unsqueeze(-2)
                frob = (loc.conj() * nbr).real.sum()
            ov_total = ov_total + w_b * frob

    if n_bands is not None:
        rank_eff: torch.Tensor | float = float(n_bands)
    elif input_kind == "frame":
        rank_eff = float(n_last)
    else:
        rank_eff = torch.diagonal(work, dim1=-2, dim2=-1).real.sum() / float(n_k)

    weight_sum = float(np.sum(eff_stencil.weights))
    omega_i = weight_sum * rank_eff - ov_total / float(n_k)
    return Tensor(data=omega_i, dims=())


from ._disentangle import (  # noqa: E402
    DisentangleResult as DisentangleResult,
    disentangle_subspace as disentangle_subspace,
)
from .linalg.symmetry import (  # noqa: E402
    SymmetricDisentangleResult as SymmetricDisentangleResult,
    disentangle_subspace_symmetric as disentangle_subspace_symmetric,
)
