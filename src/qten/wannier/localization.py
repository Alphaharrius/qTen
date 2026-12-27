"""Riemannian L-BFGS Marzari-Vanderbilt Wannier gauge localization.

Layer 4 of :mod:`qten.wannier` (depends on :mod:`qten.wannier.stencil` and
:mod:`qten.wannier.spread`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from .._row_index import _RowIndex
from ..geometries import Offset
from ..linalg import (
    einsum,
    eigh,
    fftn,
    from_numpy,
    ifftn,
    inference_mode,
    matrix_exp,
    multiply,
    stack,
)
from ..linalg._numerics import (
    require_finite_tensor,
    validate_nonneg_finite,
)
from ..linalg.tensors import Tensor, eye, reshape
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    same_rays,
)
from .spread import (
    _as_float64,
    _coerce,
    _complex_dtype_for,
    _gauge_hamiltonian,
    _mix_weight,
    _num,
    _on,
    _orbital_positions,
    _phase_pair,
    _positive_area,
    _projected,
    _shape,
    _weight_axes,
    bond_phases,
    characteristic_area,
    hopping_fourth_and_gradient,
    hopping_norm,
    overlap_map,
    spread_and_gradient,
)
from .stencil import (
    _mesh_index,
    _neighbor_table,
    _space_mesh,
    finite_difference_neighbors,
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
_LBFGS_MEMORY = 10
_CURVATURE_TOL = 1e-12

# (value, ascent gradient). The value is added as ``weight * n_band * value``.
ExtraMoment = Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor],
    tuple[Tensor, Tensor],
]


@dataclass(frozen=True)
class LocalizationOptions:
    """Stopping criteria for Marzari-Vanderbilt Riemannian L-BFGS localization.

    Stopping evaluates a mixed absolute/relative drop predicate:
    ``drop <= relative_drop_tol * max(1.0, abs(objective))`` (equivalently
    ``scaled_drop <= relative_drop_tol``) for ``stall_steps`` consecutive
    steepest-descent steps. Telemetry reports both ``scaled_drop`` (matching
    the stopping predicate) and pure ``relative_drop = drop / max(|J|, 1e-30)``.
    """

    grad_tol: float = _GRAD_TOL
    relative_drop_tol: float = _RELATIVE_DROP
    stall_steps: int = _STALL_STEPS

    def __post_init__(self) -> None:
        gt = _real_number(self.grad_tol, "grad_tol")
        if gt < 0.0:
            raise ValueError(f"grad_tol must be >= 0, got {self.grad_tol!r}.")
        rd = _real_number(self.relative_drop_tol, "relative_drop_tol")
        if rd < 0.0:
            raise ValueError(
                f"relative_drop_tol must be >= 0, got {self.relative_drop_tol!r}."
            )
        if isinstance(self.stall_steps, bool) or not isinstance(self.stall_steps, int):
            raise TypeError(
                f"stall_steps must be an int, got {type(self.stall_steps).__name__}."
            )
        if self.stall_steps < 1:
            raise ValueError(f"stall_steps must be >= 1, got {self.stall_steps!r}.")
        object.__setattr__(self, "grad_tol", gt)
        object.__setattr__(self, "relative_drop_tol", rd)


@dataclass(frozen=True)
class LocalizationStep:
    """Immutable per-iteration telemetry emitted to ``on_step`` callbacks.

    ``relative_drop`` is ``drop / max(abs(objective), 1e-30)`` whereas
    ``scaled_drop`` is ``drop / max(1.0, abs(objective))`` matching the
    mixed absolute/relative stopping threshold ``relative_drop_tol``.
    """

    iteration: int
    objective: float
    drop: float
    relative_drop: float
    grad_norm: float
    step_size: float
    steepest: bool
    stall_streak: int
    decision: str | None = None
    scaled_drop: float = 0.0


def _resolve_localization_options(
    options: LocalizationOptions | None,
) -> LocalizationOptions:
    if options is None:
        return LocalizationOptions()
    if not isinstance(options, LocalizationOptions):
        raise TypeError(
            f"options must be a LocalizationOptions or None, got {type(options).__name__}."
        )
    return options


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
    *,
    grad_tol: float = _GRAD_TOL,
    relative_drop_tol: float = _RELATIVE_DROP,
    stall_steps: int = _STALL_STEPS,
) -> tuple[str | None, int, bool]:
    """Decide whether a completed step ends the descent.

    Returns ``(stop or None, streak, force_steepest)``. A tiny decrease does
    not count as convergence while the gradient is above tolerance. A
    quasi-Newton step in that situation is replaced by steepest descent. The
    ``relative_drop`` stop requires ``stall_steps`` consecutive steepest steps,
    each below ``relative_drop_tol``.
    """
    if grad_norm <= grad_tol:
        return "grad_tol", streak, False
    small = drop <= relative_drop_tol * max(1.0, abs(objective))
    if not small:
        return None, 0, False
    if not steepest:
        return None, 0, True
    streak += 1
    if streak >= stall_steps:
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
    options: LocalizationOptions | None = None,
    on_step: Callable[[LocalizationStep], None] | None = None,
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
    ``options.stall_steps`` consecutive steepest steps.
    """
    eff_opts = _resolve_localization_options(options)
    if on_step is not None and not callable(on_step):
        raise TypeError(
            f"on_step must be callable or None, got {type(on_step).__name__}."
        )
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
    last_step_drop: float | None = None
    last_step_rel_drop: float | None = None
    last_step_scaled_drop: float | None = None
    history: tuple[tuple[Tensor, Tensor], ...] = ()
    grad_norm = _algebra_norm(gradient)
    if grad_norm <= eff_opts.grad_tol:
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
            used_steepest = _is_steepest(direction, base)
            if not proposed_steepest and used_steepest:
                history = ()
            updated, new_objective, alpha, outcome = accepted
            drop = float(objective - new_objective)
            current = updated
            objective, gradient, _omega_h4, _extra = outcome
            grad_norm = _algebra_norm(gradient)
            rel_drop = float(drop / max(abs(objective), 1e-30))
            scaled_drop = float(drop / max(1.0, abs(objective)))
            last_step_drop = drop
            last_step_rel_drop = rel_drop
            last_step_scaled_drop = scaled_drop
            decision, streak, force_steepest = _convergence_decision(
                drop,
                objective,
                grad_norm,
                used_steepest,
                streak,
                grad_tol=eff_opts.grad_tol,
                relative_drop_tol=eff_opts.relative_drop_tol,
                stall_steps=eff_opts.stall_steps,
            )
            if on_step is not None:
                on_step(
                    LocalizationStep(
                        iteration=iterations,
                        objective=float(objective),
                        drop=drop,
                        relative_drop=rel_drop,
                        grad_norm=float(grad_norm),
                        step_size=float(alpha),
                        steepest=used_steepest,
                        stall_streak=streak,
                        decision=decision,
                        scaled_drop=scaled_drop,
                    )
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
        "final_grad_norm": grad_norm,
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
        "stop_reason": stop,
        "last_step_drop": last_step_drop,
        "last_step_rel_drop": last_step_rel_drop,
        "last_step_scaled_drop": last_step_scaled_drop,
        "grad_tol": eff_opts.grad_tol,
        "relative_drop_tol": eff_opts.relative_drop_tol,
        "stall_steps": eff_opts.stall_steps,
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
    from ..bands import _probe_affine
    from ..pointgroups.elements import PointGroupOpr
    from ..pointgroups.residuals import (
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
    mesh_index = _RowIndex(keys, period)
    if not mesh_index.unique:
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
        destination = mesh_index.locate(scaled_mesh_keys(wrapped, period))
        if destination is None:
            raise RuntimeError("The point group does not preserve the gauge mesh.")
        images.append(destination)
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
        neg_wrapped = (-fractions) - np.floor(-fractions)
        partner_index = mesh_index.locate(scaled_mesh_keys(neg_wrapped, period))
        if partner_index is None:
            raise RuntimeError("The mesh does not contain -k.")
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
    options: LocalizationOptions | None = None,
    on_step: Callable[[LocalizationStep], None] | None = None,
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
        options=options,
        on_step=on_step,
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
    updated = einsum("kai,kij->kaj", coefficients, optimized)
    out_dtype = _complex_dtype_for(gauge.data.dtype)
    data = updated.data.to(dtype=out_dtype, device=gauge.data.device)
    out_gauge = replace(gauge, data=data)

    # Recompute post-cast telemetry on the actual returned gauge tensor.
    out_eval = data.to(device=coefficients.data.device, dtype=torch.complex128)
    eye_b = torch.eye(n_band, dtype=torch.complex128, device=out_eval.device).unsqueeze(
        0
    )
    orth_err = (
        float(
            torch.linalg.matrix_norm(out_eval.mH @ out_eval - eye_b, ord="fro")
            .amax()
            .item()
        )
        if out_eval.shape[0] > 0 and n_band > 0
        else 0.0
    )
    stats["max_orth_error"] = orth_err
    if out_dtype != torch.complex128:
        coeff_out = Tensor(data=out_eval, dims=coefficients.dims)
        ov_out = overlap_map(coeff_out, b_vectors, packed["positions"], neighbor_tensor)
        om_out, omi_out, ctr_out, _ = spread_and_gradient(
            identity, ov_out, neighbor_tensor, b_tensor, weight_tensor
        )
        stats["omega_after"] = _num(om_out)
        stats["omega_i"] = _num(omi_out)
        stats["centers"] = np.asarray(ctr_out.detach().data.cpu())
        if representations is not None and images is not None:
            u_eff = einsum("kai,kaj->kij", coefficients.conj(), coeff_out)
            residual = _covariant_residual(
                u_eff, representations, images, theta, partner
            )
    stats["symmetry_residual"] = residual
    stats["n_neighbors"] = int(b_vectors.shape[0])
    if "centers" in stats and isinstance(stats["centers"], Tensor):
        stats["centers"] = np.asarray(stats["centers"].detach().data.cpu())
    return out_gauge, stats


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
        kp_inv = torch.as_tensor(
            np.ascontiguousarray(action.k_permutation(inv_g)),
            device=device,
            dtype=torch.long,
        )
        b_src = (
            induced_sewings[g]
            .data.to(device=device, dtype=dtype)
            .index_select(0, kp_inv)
        )
        x_src = x_data.index_select(0, kp_inv)
        x_act = x_src.conj() if eps else x_src
        acc.add_(torch.matmul(torch.matmul(b_src, x_act), b_src.mH))
    acc.div_(float(order))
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
        kp = torch.as_tensor(
            np.ascontiguousarray(action.k_permutation(g)),
            device=device,
            dtype=torch.long,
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
    options: LocalizationOptions | None = None,
    on_step: Callable[[LocalizationStep], None] | None = None,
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
    sym_tol = validate_nonneg_finite(symmetry_tol, "symmetry_tol")
    require_finite_tensor(gauge.data, "gauge")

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
    k_space, orig_orb_space, band_space = coefficients.dims
    n_k = int(coefficients.data.shape[0])
    n_band = int(band_space.dim)
    if n_k != int(action.momentum_space.dim):
        raise ValueError(
            f"gauge momentum count {n_k} does not match action momentum_space dim {action.momentum_space.dim}."
        )
    from ..geometries.transport import _extract_momentum_mesh

    action_fractions, _action_recip = _extract_momentum_mesh(action.momentum_space)
    if not np.allclose(
        np.mod(fractions, 1.0),
        np.mod(action_fractions, 1.0),
        atol=1e-8,
        rtol=0.0,
    ):
        raise ValueError(
            "gauge momentum coordinates do not match action.momentum_space order."
        )
    coeff_for_action = Tensor(
        data=coefficients.data,
        dims=(action.momentum_space, orig_orb_space, band_space),
    )
    orb_perm: list[int] | None = None
    if orig_orb_space != action.orbital_space:
        if not same_rays(orig_orb_space, action.orbital_space):
            raise ValueError(
                "gauge orbital HilbertSpace must span the same rays as action.orbital_space."
            )
        # Map each basis state in action.orbital_space back to its ray index in orig_orb_space
        # so caller-supplied orbital_positions can be reordered identically.
        orig_ray_map = {
            state.base: idx for idx, state in enumerate(orig_orb_space.elements())
        }
        orb_perm = [
            orig_ray_map[state.base] for state in action.orbital_space.elements()
        ]
        coeff_for_action = coeff_for_action.align(1, action.orbital_space)
        coefficients = Tensor(
            data=coeff_for_action.data,
            dims=(k_space, action.orbital_space, band_space),
        )

    induced_sewings = [
        action.induced_sewing(coeff_for_action, g, check_orthonormal=(g == 0))
        for g in range(action.order)
    ]
    # Validate that input gauge is already symmetry-closed under action.
    init_frame_res = float(action.frame_residual(coeff_for_action, induced_sewings))
    if not math.isfinite(init_frame_res) or init_frame_res > sym_tol:
        raise ValueError(
            f"Input gauge is not closed under action (frame_residual={init_frame_res:.3e} > symmetry_tol={sym_tol:.3e})."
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
    if orbital_positions is not None:
        positions = np.asarray(orbital_positions, dtype=float)
        if positions.shape[0] != int(orig_orb_space.dim):
            raise ValueError(
                f"orbital_positions has {positions.shape[0]} rows, expected {int(orig_orb_space.dim)}."
            )
        if orb_perm is not None:
            positions = positions[orb_perm]
    else:
        positions = _orbital_positions(coefficients.dims[1], lattice)
    overlap = overlap_map(coefficients, b_vectors, positions, neighbor_tensor)
    identity = eye((k_space, band_space, band_space)).astype("complex128")

    order = int(action.order)
    dev = coefficients.data.device
    kp_inv_list = [
        torch.as_tensor(
            np.ascontiguousarray(action.k_permutation(int(action.inverse_table[g]))),
            device=dev,
            dtype=torch.long,
        )
        for g in range(order)
    ]
    b_src_list = [
        induced_sewings[g]
        .data.to(device=dev, dtype=torch.complex128)
        .index_select(0, kp_inv_list[g])
        .contiguous()
        for g in range(order)
    ]
    b_src_h_list = [b.mH.contiguous() for b in b_src_list]
    eps_list = [bool(action.operations[g].antiunitary) for g in range(order)]

    def project(step: Tensor) -> Tensor:
        step_c = _coerce(step)
        if step_c.data.device != dev or step_c.data.dtype != torch.complex128:
            return symmetrize_magnetic_algebra(step_c, action, induced_sewings)
        skew = 0.5 * (step_c.data - step_c.data.mH)
        acc = torch.zeros_like(skew)
        for g in range(order):
            x_src = skew.index_select(0, kp_inv_list[g])
            x_act = x_src.conj() if eps_list[g] else x_src
            acc.add_(torch.matmul(torch.matmul(b_src_list[g], x_act), b_src_h_list[g]))
        acc.div_(float(order))
        acc = 0.5 * (acc - acc.mH)
        return Tensor(data=acc, dims=step_c.dims)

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
            if coarse_hamiltonian.rank() != 3:
                raise ValueError(
                    f"coarse_hamiltonian must be rank 3, got rank {coarse_hamiltonian.rank()}."
                )
            require_finite_tensor(coarse_hamiltonian.data, "coarse_hamiltonian")
            ch_t = coarse_hamiltonian
            # Align band axes onto gauge's band_space when symbolic HilbertSpaces are used.
            for ax in (1, 2):
                cdim = ch_t.dims[ax]
                if cdim is band_space or cdim == band_space:
                    continue
                if isinstance(cdim, HilbertSpace) and isinstance(
                    band_space, HilbertSpace
                ):
                    if not same_rays(cdim, band_space):
                        raise ValueError(
                            f"coarse_hamiltonian axis {ax} does not span the same rays as gauge band space."
                        )
                    ch_t = ch_t.align(ax, band_space)
                elif int(cdim.dim) != n_band:
                    raise ValueError(
                        f"coarse_hamiltonian axis {ax} dim {cdim.dim} != gauge band dim {n_band}."
                    )
            # Align momentum axis while respecting MomentumBlockSpace lattice bridges.
            ch_kdim = ch_t.dims[0]
            if ch_kdim is not k_space and ch_kdim != k_space:
                if isinstance(ch_kdim, MomentumSpace) and isinstance(
                    k_space, MomentumSpace
                ):
                    try:
                        ch_t = ch_t.align(0, k_space)
                    except (TypeError, ValueError):
                        ch_frac, _ = _extract_momentum_mesh(ch_kdim)
                        if not np.allclose(
                            np.mod(ch_frac, 1.0),
                            np.mod(fractions, 1.0),
                            atol=1e-8,
                            rtol=0.0,
                        ):
                            raise
                elif isinstance(ch_kdim, (MomentumSpace, MomentumBlockSpace)):
                    ch_frac, _ = _extract_momentum_mesh(ch_kdim)
                    if ch_frac.shape != fractions.shape:
                        raise ValueError(
                            f"coarse_hamiltonian momentum shape {ch_frac.shape} != gauge {fractions.shape}."
                        )
                    if not np.allclose(
                        np.mod(ch_frac, 1.0),
                        np.mod(fractions, 1.0),
                        atol=1e-8,
                        rtol=0.0,
                    ):
                        # Reorder momentum sectors by exact fractional coordinate match.
                        ch_grid = _mesh_index(ch_frac, diag_periods)
                        target_grid = _mesh_index(fractions, diag_periods)
                        radix = int(max(diag_periods)) if diag_periods else 1
                        ch_index = _RowIndex(ch_grid, radix)
                        if not ch_index.unique:
                            raise ValueError(
                                "coarse_hamiltonian momentum grid contains duplicate points."
                            )
                        src_idx = ch_index.locate(target_grid)
                        if src_idx is None:
                            raise ValueError(
                                "coarse_hamiltonian momentum points do not match gauge mesh."
                            )
                        diff_k = np.mod(ch_frac[src_idx] - fractions + 0.5, 1.0) - 0.5
                        if not np.allclose(diff_k, 0.0, atol=1e-8, rtol=0.0):
                            raise ValueError(
                                "coarse_hamiltonian momentum coordinates do not match "
                                "gauge mesh within tolerance."
                            )
                        idx_t = torch.as_tensor(
                            src_idx, dtype=torch.long, device=ch_t.data.device
                        )
                        ch_t = Tensor(
                            data=ch_t.data.index_select(0, idx_t),
                            dims=(k_space, band_space, band_space),
                        )
            folded = Tensor(
                data=ch_t.data, dims=(k_space, band_space, band_space)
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
        options=options,
        on_step=on_step,
    )
    residual = _magnetic_covariant_residual(optimized, action, induced_sewings)
    if residual > sym_tol:
        raise RuntimeError(
            f"Optimized magnetic gauge leaves the symmetry orbit by {residual:.3e}."
        )
    updated = einsum("kai,kij->kaj", coefficients, optimized)
    out_dtype = _complex_dtype_for(gauge.data.dtype)
    data_aligned = updated.data.to(dtype=out_dtype, device=gauge.data.device)

    # Evaluate post-cast telemetry on the actual returned tensor.
    eval_aligned = data_aligned.to(
        device=coefficients.data.device, dtype=torch.complex128
    )
    eye_b = torch.eye(
        n_band, dtype=torch.complex128, device=eval_aligned.device
    ).unsqueeze(0)
    orth_err = (
        float(
            torch.linalg.matrix_norm(eval_aligned.mH @ eval_aligned - eye_b, ord="fro")
            .amax()
            .item()
        )
        if eval_aligned.shape[0] > 0 and n_band > 0
        else 0.0
    )
    updated_for_action = Tensor(
        data=eval_aligned,
        dims=(action.momentum_space, action.orbital_space, band_space),
    )
    frame_res = float(action.frame_residual(updated_for_action, induced_sewings))
    if out_dtype != torch.complex128:
        coeff_out = Tensor(data=eval_aligned, dims=coefficients.dims)
        ov_out = overlap_map(coeff_out, b_vectors, positions, neighbor_tensor)
        om_out, omi_out, ctr_out, _ = spread_and_gradient(
            identity, ov_out, neighbor_tensor, b_tensor, weight_tensor
        )
        stats["omega_after"] = _num(om_out)
        stats["omega_i"] = _num(omi_out)
        stats["centers"] = np.asarray(ctr_out.detach().data.cpu())
        u_eff = einsum("kai,kaj->kij", coefficients.conj(), coeff_out)
        residual = _magnetic_covariant_residual(u_eff, action, induced_sewings)
    stats["max_orth_error"] = orth_err
    stats["symmetry_residual"] = residual
    stats["frame_symmetry_residual"] = frame_res
    stats["n_neighbors"] = int(b_vectors.shape[0])
    if "centers" in stats and isinstance(stats["centers"], Tensor):
        stats["centers"] = np.asarray(stats["centers"].detach().data.cpu())

    data = data_aligned
    # Restore original orbital axis order if we aligned it for action.
    if coefficients.dims[1] != gauge.dims[1]:
        restored = Tensor(data=data, dims=coefficients.dims).align(1, gauge.dims[1])
        data = restored.data
    return replace(gauge, data=data), stats


__all__ = [
    "ExtraMoment",
    "LocalizationOptions",
    "LocalizationStep",
    "algebra_inner",
    "line_search_step",
    "mesh_preconditioner",
    "minimize_spread",
    "optimize_gauge",
    "optimize_magnetic_gauge",
    "subspace_sewing",
    "symmetrize_algebra",
    "symmetrize_magnetic_algebra",
]
