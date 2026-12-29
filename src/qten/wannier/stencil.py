"""Reciprocal-space finite-difference neighbor stencils and Bloch mesh helpers.

Extracted into a standalone low-level module so :mod:`qten.wannier.spread`, :mod:`qten.wannier.localization`,
:mod:`qten.wannier.disentangle`, and :mod:`qten.wannier.symmetric` depend strictly downward
without circular imports. Public symbols remain re-exported from
:mod:`qten.wannier`.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._row_index import _RowIndex
from ..geometries import ReciprocalLattice
from ..geometries.transport import (
    GeometryTransport,
    OrbitalEmbedding,
    PeriodicTransport,
    TransportSpec,
    resolve_transport,
)
from ..linalg.tensors import Tensor
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
)

_COMPLETENESS_TOL = 1e-12


def _gram_components(gram: np.ndarray) -> list[float]:
    """Independent entries of a symmetric matrix, diagonal first, then upper triangle.

    Dimension 3 keeps the historical order ``(00, 11, 22, 01, 02, 12)``.
    """
    dimension = gram.shape[0]
    packed = [float(gram[axis, axis]) for axis in range(dimension)]
    for row in range(dimension):
        for col in range(row + 1, dimension):
            packed.append(float(gram[row, col]))
    return packed


def _as_square_matrix(value: Any, dimension: int) -> np.ndarray | None:
    """Return ``value`` as a ``dimension`` by ``dimension`` float matrix, or ``None``."""
    raw = value.evalf() if hasattr(value, "evalf") else value
    try:
        matrix = np.array(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    if matrix.shape == (dimension, dimension):
        return matrix
    return None


def _point_group_rotations(point_group: Any, dimension: int) -> list[np.ndarray]:
    """Cartesian matrices of ``point_group`` in the lattice dimension.

    ``rotation3`` is preferred when it already has that shape, which is the
    historical choice for a 3D group. A 1D or 2D group uses its spatial irrep.
    """
    elements = (
        point_group.elements() if hasattr(point_group, "elements") else point_group
    )
    matrices: list[np.ndarray] = []
    for element in elements:
        matrix = None
        if hasattr(element, "rotation3") or hasattr(element, "irrep"):
            rotation3 = getattr(element, "rotation3", None)
            if rotation3 is not None:
                matrix = _as_square_matrix(rotation3, dimension)
            if matrix is None:
                irrep = getattr(element, "irrep", None)
                if irrep is not None:
                    matrix = _as_square_matrix(irrep, dimension)
        else:
            matrix = _as_square_matrix(element, dimension)
        if matrix is None:
            raise ValueError(
                f"Point-group element has no {dimension}x{dimension} Cartesian matrix."
            )
        matrices.append(matrix)
    return matrices


def _validate_stencil_symmetry(
    b_vectors: np.ndarray,
    point_group: Any | None,
    dimension: int,
    *,
    time_reversal: bool,
) -> None:
    if point_group is None and not time_reversal:
        return
    scale = float(np.max(np.linalg.norm(b_vectors, axis=1)))
    tolerance = 1e-6 * max(scale, 1.0)
    if point_group is not None:
        for matrix in _point_group_rotations(point_group, dimension):
            for vector in b_vectors:
                image = matrix @ vector
                if np.min(np.linalg.norm(b_vectors - image, axis=1)) > tolerance:
                    raise RuntimeError(
                        "Finite-difference neighbors are not closed under the point group."
                    )
    if time_reversal:
        for vector in b_vectors:
            if np.min(np.linalg.norm(b_vectors + vector, axis=1)) > tolerance:
                raise RuntimeError(
                    "Finite-difference neighbors are not closed under time reversal."
                )


def finite_difference_neighbors(
    reciprocal_basis: np.ndarray,
    shape: tuple[int, ...],
    point_group: Any | None = None,
    *,
    time_reversal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shortest reciprocal shells whose weights complete ``sum w b b^T = I_D``.

    ``b`` is Cartesian, with the same ``2 pi`` reciprocal basis as the lattice.
    ``D`` is 1, 2, or 3. ``point_group``, when given, must map the chosen
    stencil onto itself. ``time_reversal`` requires every ``b`` to bring ``-b``.
    The returned integer shifts index the mesh.
    """
    if not isinstance(time_reversal, bool):
        raise TypeError(f"time_reversal must be a bool, got {time_reversal!r}")
    basis = np.asarray(reciprocal_basis, dtype=float)
    mesh = np.asarray(shape, dtype=float)
    dimension = int(basis.shape[0])
    if dimension not in {1, 2, 3}:
        raise ValueError(
            f"Finite-difference neighbors support dimensions 1, 2, and 3, got {dimension}."
        )
    if basis.shape != (dimension, dimension) or mesh.shape != (dimension,):
        raise ValueError(
            f"Reciprocal basis {basis.shape} does not match mesh {tuple(int(v) for v in mesh)}."
        )
    found: list[tuple[float, np.ndarray, np.ndarray]] = []
    for shift_tuple in itertools.product(range(-2, 3), repeat=dimension):
        if all(value == 0 for value in shift_tuple):
            continue
        shift = np.array(shift_tuple, dtype=int)
        cartesian = basis @ (shift / mesh)
        found.append((float(np.linalg.norm(cartesian)), cartesian, shift))
    found.sort(key=lambda item: (round(item[0], 8), tuple(int(v) for v in item[2])))
    shells: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for length, cartesian, shift in found:
        if not shells or abs(length - float(np.linalg.norm(shells[-1][0][0]))) > 1e-8:
            shells.append([])
        shells[-1].append((cartesian, shift))
    chosen: list[list[tuple[np.ndarray, np.ndarray]]] = []
    weights: np.ndarray | None = None
    target = np.zeros(dimension * (dimension + 1) // 2, dtype=float)
    target[:dimension] = 1.0
    for count in range(1, len(shells) + 1):
        chosen = shells[:count]
        columns = []
        for shell in chosen:
            gram = np.zeros((dimension, dimension))
            for cartesian, _shift in shell:
                gram += np.outer(cartesian, cartesian)
            columns.append(_gram_components(gram))
        system = np.stack(columns, axis=1)
        solved, _residual, _rank, _sv = np.linalg.lstsq(system, target, rcond=None)
        mismatch = float(np.linalg.norm(system @ solved - target))
        if mismatch < 1e-10 and np.all(solved >= -1e-10):
            weights = np.clip(solved, 0.0, None)
            break
    if weights is None:
        raise RuntimeError("No finite-difference shell completes sum w b b^T = I.")
    vectors = []
    assigned = []
    shifts = []
    for weight, shell in zip(weights, chosen, strict=True):
        for cartesian, shift in shell:
            vectors.append(cartesian)
            assigned.append(weight)
            shifts.append(shift)
    b_vectors = np.stack(vectors)
    shell_weights = np.asarray(assigned, dtype=float)
    shift_array = np.stack(shifts)
    gram = np.zeros((dimension, dimension))
    for vector, weight in zip(b_vectors, shell_weights, strict=True):
        gram += weight * np.outer(vector, vector)
    completeness = float(np.linalg.norm(gram - np.eye(dimension)))
    if completeness > _COMPLETENESS_TOL:
        raise RuntimeError(f"Finite-difference weights miss I by {completeness:.3e}.")
    _validate_stencil_symmetry(
        b_vectors, point_group, dimension, time_reversal=time_reversal
    )
    return b_vectors, shell_weights, shift_array


def _second_moment_rank(
    b_vectors: np.ndarray, weights: np.ndarray, dimension: int
) -> tuple[np.ndarray, int]:
    second_moment = np.einsum("b,bi,bj->ij", weights, b_vectors, b_vectors)
    svals = np.linalg.svdvals(second_moment)
    top = float(svals[0]) if svals.size > 0 else 0.0
    if top <= 0.0:
        return second_moment, 0
    span_rank = int(np.sum(svals > 1e-10 * top))
    return second_moment, min(span_rank, dimension)


def _gram_schmidt(
    b_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unnormalized Gram--Schmidt orthogonalization of columns."""
    dimension = int(b_mat.shape[1])
    b_star = np.empty_like(b_mat, dtype=np.float64)
    mu = np.zeros((dimension, dimension), dtype=np.float64)
    norm_sq = np.empty(dimension, dtype=np.float64)
    for col in range(dimension):
        vec = b_mat[:, col].copy()
        for prev in range(col):
            denom = float(norm_sq[prev])
            coeff = (
                float(np.dot(b_mat[:, col], b_star[:, prev])) / denom
                if denom > 0.0
                else 0.0
            )
            mu[col, prev] = coeff
            vec = vec - coeff * b_star[:, prev]
        b_star[:, col] = vec
        norm_sq[col] = float(np.dot(vec, vec))
    return b_star, mu, norm_sq


def _lll_reduce(
    basis: np.ndarray,
    *,
    delta: float = 0.99,
    max_iter: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(B_red, U)`` with unimodular ``U`` in ``GL(D, Z)``."""
    dimension = int(basis.shape[1])
    u_int = np.eye(dimension, dtype=np.int64)
    if dimension == 1:
        return np.array(basis, dtype=np.float64, copy=True), u_int

    b_work = np.array(basis, dtype=np.float64, copy=True)
    _b_star, mu, norm_sq = _gram_schmidt(b_work)
    k = 1
    iteration = 0
    while k < dimension and iteration < max_iter:
        iteration += 1
        for prev in range(k - 1, -1, -1):
            if abs(mu[k, prev]) > 0.5:
                coeff = int(round(float(mu[k, prev])))
                if coeff != 0:
                    u_int[:, k] -= coeff * u_int[:, prev]
                    b_work = basis @ u_int.astype(np.float64)
                    _b_star, mu, norm_sq = _gram_schmidt(b_work)
        if norm_sq[k] >= (delta - mu[k, k - 1] ** 2) * norm_sq[k - 1]:
            k += 1
        else:
            u_int[:, [k, k - 1]] = u_int[:, [k - 1, k]]
            b_work = basis @ u_int.astype(np.float64)
            _b_star, mu, norm_sq = _gram_schmidt(b_work)
            k = max(k - 1, 1)
    return basis @ u_int.astype(np.float64), u_int


def _enumerate_short_integer_vectors(
    b_red: np.ndarray,
    radius: float,
) -> list[np.ndarray]:
    """Enumerate all nonzero ``m in Z^D`` with ``||b_red @ m|| <= radius``."""
    _q, r = np.linalg.qr(b_red)
    r = np.array(r, dtype=np.float64, copy=True)
    dimension = int(r.shape[0])
    for row in range(dimension):
        if r[row, row] < 0.0:
            r[row, :] *= -1.0
    min_diag = float(np.min(np.diag(r)))
    if not math.isfinite(min_diag) or min_diag <= 0.0:
        raise ValueError("reciprocal_basis is numerically singular after reduction.")

    coords = [0] * dimension
    found: list[np.ndarray] = []
    tol_sq = 1e-12 * max(radius * radius, 1.0)

    def _recurse(level: int, rem_sq: float) -> None:
        center = sum(
            float(r[level, col]) * coords[col] for col in range(level + 1, dimension)
        )
        span = math.sqrt(max(rem_sq, 0.0))
        diag = float(r[level, level])
        lo = math.ceil((-center - span) / diag - 1e-12)
        hi = math.floor((-center + span) / diag + 1e-12)
        for m_val in range(lo, hi + 1):
            coords[level] = m_val
            diff = diag * m_val + center
            next_rem = rem_sq - diff * diff
            if next_rem < -tol_sq:
                continue
            if level == 0:
                if any(val != 0 for val in coords):
                    vec = np.array(coords, dtype=np.int64)
                    if float(np.linalg.norm(b_red @ vec.astype(np.float64))) <= radius:
                        found.append(vec)
            else:
                _recurse(level - 1, max(next_rem, 0.0))
        coords[level] = 0

    _recurse(dimension - 1, radius * radius)
    return found


def shortest_shell_neighbors(
    reciprocal_basis: np.ndarray,
    shape: tuple[int, ...],
    point_group: Any | None = None,
    *,
    time_reversal: bool = True,
    tol: float = 1e-6,
    require_full_rank: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-length shortest nonzero reciprocal mesh neighbors with uniform weights."""
    if not isinstance(time_reversal, bool):
        raise TypeError(f"time_reversal must be a bool, got {time_reversal!r}")
    if not isinstance(require_full_rank, bool):
        raise TypeError(f"require_full_rank must be a bool, got {require_full_rank!r}")
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or float(tol) < 0.0
        or not math.isfinite(float(tol))
    ):
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")

    basis = np.asarray(reciprocal_basis, dtype=float)
    mesh = np.asarray(shape, dtype=int)
    dimension = int(basis.shape[0]) if basis.ndim >= 1 else 0
    if dimension not in {1, 2, 3}:
        raise ValueError(
            f"shortest_shell_neighbors supports dimensions 1, 2, and 3, got {dimension}."
        )
    if basis.shape != (dimension, dimension) or mesh.shape != (dimension,):
        raise ValueError(
            f"Reciprocal basis {basis.shape} does not match mesh {tuple(int(v) for v in mesh)}."
        )
    if not bool(np.all(np.isfinite(basis))):
        raise ValueError("reciprocal_basis must contain finite values.")
    if np.any(mesh <= 0):
        raise ValueError(f"Mesh dimensions must be positive, got {shape!r}.")

    basis_scale = float(np.max(np.abs(basis)))
    if not math.isfinite(basis_scale) or basis_scale <= 0.0:
        raise ValueError("reciprocal_basis is singular (all entries are zero).")
    svals_b = np.linalg.svdvals(basis / basis_scale)
    if not bool(np.all(np.isfinite(svals_b))) or float(svals_b[-1]) <= 1e-13 * float(
        svals_b[0]
    ):
        raise ValueError("reciprocal_basis is singular or numerically rank-deficient.")

    mesh_f = mesh.astype(float)
    step_basis = basis / mesh_f[None, :]
    step_scale = float(np.max(np.abs(step_basis)))
    if not math.isfinite(step_scale) or step_scale <= 0.0:
        raise ValueError("Scaled reciprocal step basis is zero or non-finite.")
    step_scaled = step_basis / step_scale
    svals_a = np.linalg.svdvals(step_scaled)
    if not bool(np.all(np.isfinite(svals_a))) or float(svals_a[-1]) <= 1e-13 * float(
        svals_a[0]
    ):
        raise ValueError(
            "Scaled reciprocal step basis is singular or numerically rank-deficient."
        )

    b_red, u_int = _lll_reduce(step_scaled)
    min_col_norm = min(float(np.linalg.norm(b_red[:, col])) for col in range(dimension))
    r_bound = min_col_norm * (1.0 + float(tol)) * (1.0 + 1e-9)
    m_list = _enumerate_short_integer_vectors(b_red, r_bound)
    if not m_list:
        raise RuntimeError("Failed to find any nonzero shortest-shell lattice vector.")

    cands: list[tuple[float, np.ndarray]] = []
    seen: set[tuple[int, ...]] = set()
    for m_vec in m_list:
        shift = (u_int @ m_vec).astype(np.int64)
        key = tuple(int(val) for val in shift)
        if key in seen or all(val == 0 for val in key):
            continue
        seen.add(key)
        scaled_len = float(np.linalg.norm(step_scaled @ shift.astype(np.float64)))
        cands.append((scaled_len, shift))

    min_len_scaled = min(item[0] for item in cands)
    cutoff = min_len_scaled * (1.0 + float(tol))
    kept = [item[1] for item in cands if item[0] <= cutoff]
    kept.sort(key=lambda shift: tuple(int(val) for val in shift))
    shift_array = np.stack(kept)
    b_vectors = (step_basis @ shift_array.astype(np.float64).T).T
    shell_weights = np.full(len(kept), 1.0 / len(kept), dtype=np.float64)

    _validate_stencil_symmetry(
        b_vectors, point_group, dimension, time_reversal=time_reversal
    )
    _second_moment, span_rank = _second_moment_rank(b_vectors, shell_weights, dimension)
    if span_rank < dimension:
        msg = (
            f"Shortest reciprocal shell has second-moment rank {span_rank} < {dimension}; "
            "directions orthogonal to the shell receive zero weight."
        )
        if require_full_rank:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return b_vectors, shell_weights, shift_array


def _mesh_index(fractions: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    mesh = np.asarray(shape, dtype=float)
    grid = np.rint(fractions * mesh).astype(int) % np.asarray(shape, dtype=int)
    return grid


def _neighbor_table(
    grid: np.ndarray, shifts: np.ndarray, shape: tuple[int, ...]
) -> np.ndarray:
    """Mesh index of ``k + b`` for every neighbor. Shape ``(n_b, n_k)``."""
    period = np.asarray(shape, dtype=np.int64)
    grid_i = np.asarray(grid, dtype=np.int64)
    radix = int(np.max(period)) if period.size else 1
    index = _RowIndex(grid_i, radix)
    if not index.unique:
        raise RuntimeError("The momentum mesh does not have one k-point per cell.")
    table = np.empty((shifts.shape[0], grid_i.shape[0]), dtype=np.int64)
    for neighbor, shift in enumerate(shifts):
        images = np.mod(grid_i + np.asarray(shift, dtype=np.int64), period)
        slots = index.locate(images)
        if slots is None:
            raise RuntimeError(f"Neighbor {shift.tolist()} leaves the coarse mesh.")
        table[neighbor] = slots
    return table


def _space_mesh(space: Any) -> tuple[np.ndarray, Any]:
    """Fractional rows of a momentum-like axis and the reciprocal lattice they live on."""
    if isinstance(space, MomentumSpace):
        return (
            np.asarray(space.fractional_coords(), dtype=float),
            space.extract(ReciprocalLattice),
        )
    if isinstance(space, MomentumBlockSpace):
        from ..symbolics.state_space import lazy_momentum_block

        block = lazy_momentum_block(space)
        if block is not None:
            base = np.asarray(block.left_space.fractional_coords(), dtype=float)
            rows = base[np.asarray(block.left_idx, dtype=np.int64)]
            return rows, block.left_space.extract(ReciprocalLattice)
    from ..symbolics.state_space import mesh_fractional_rows

    momenta = [
        label[0] if isinstance(label, tuple) else label for label in space.elements()
    ]
    return np.asarray(mesh_fractional_rows(momenta), dtype=float), momenta[0].space


def _freeze_array(arr: np.ndarray, *, dtype: Any | None = None) -> np.ndarray:
    copy = np.array(arr, dtype=dtype if dtype is not None else arr.dtype, copy=True)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True)
class NeighborStencil:
    r"""Immutable finite-difference reciprocal-mesh stencil and Bloch phases."""

    scheme: Literal["marzari_vanderbilt", "shortest_shell"]
    units: Literal["length^2", "dimensionless"]
    b_vectors: np.ndarray
    weights: np.ndarray
    shifts: np.ndarray
    neighbors: np.ndarray
    second_moment: np.ndarray
    span_rank: int
    include_orbital_phase: bool
    orbital_phases: np.ndarray | None
    shape: tuple[int, ...]
    orbital_space: HilbertSpace | IndexSpace | None = None
    momentum_space: MomentumSpace | MomentumBlockSpace | None = None
    transport: GeometryTransport | None = None

    def __post_init__(self) -> None:
        for name, raw_val in (("shifts", self.shifts), ("neighbors", self.neighbors)):
            raw = np.asarray(raw_val)
            if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
                raise TypeError(
                    f"NeighborStencil.{name} must be an integer array, got dtype {raw.dtype}."
                )
        for name, raw_val in (
            ("b_vectors", self.b_vectors),
            ("weights", self.weights),
            ("second_moment", self.second_moment),
        ):
            raw = np.asarray(raw_val)
            if raw.dtype == np.bool_ or np.iscomplexobj(raw):
                raise TypeError(
                    f"NeighborStencil.{name} must be a real numeric array, got dtype {raw.dtype}."
                )
        object.__setattr__(
            self, "b_vectors", _freeze_array(self.b_vectors, dtype=np.float64)
        )
        object.__setattr__(
            self, "weights", _freeze_array(self.weights, dtype=np.float64)
        )
        object.__setattr__(self, "shifts", _freeze_array(self.shifts, dtype=np.int64))
        object.__setattr__(
            self, "neighbors", _freeze_array(self.neighbors, dtype=np.int64)
        )
        object.__setattr__(
            self, "second_moment", _freeze_array(self.second_moment, dtype=np.float64)
        )
        if self.orbital_phases is not None:
            object.__setattr__(
                self,
                "orbital_phases",
                _freeze_array(self.orbital_phases, dtype=np.complex128),
            )


def _validate_stencil_arrays(
    stencil: NeighborStencil,
    *,
    n_k: int,
    n_orb: int,
    check_orbital_phases: bool,
) -> None:
    """Validate structural shapes, finiteness, and index bounds of a ``NeighborStencil``."""
    weights = np.asarray(stencil.weights)
    if weights.ndim != 1 or int(weights.shape[0]) == 0:
        raise ValueError(
            f"Stencil weights must be a non-empty 1D array, got shape {weights.shape}."
        )
    if not bool(np.all(np.isfinite(weights))):
        raise ValueError("Stencil weights must contain only finite values.")
    n_b = int(weights.shape[0])

    b_vectors = np.asarray(stencil.b_vectors)
    if (
        b_vectors.ndim != 2
        or int(b_vectors.shape[0]) != n_b
        or int(b_vectors.shape[1]) == 0
    ):
        raise ValueError(
            f"Stencil b_vectors must have shape ({n_b}, D) with D >= 1, got {b_vectors.shape}."
        )
    if not bool(np.all(np.isfinite(b_vectors))):
        raise ValueError("Stencil b_vectors must contain only finite values.")

    shifts = np.asarray(stencil.shifts)
    if shifts.shape != b_vectors.shape:
        raise ValueError(
            f"Stencil shifts shape {shifts.shape} does not match "
            f"b_vectors shape {b_vectors.shape}."
        )

    neighbors = np.asarray(stencil.neighbors)
    if (
        neighbors.ndim != 2
        or neighbors.dtype == np.bool_
        or not np.issubdtype(neighbors.dtype, np.integer)
    ):
        raise ValueError(
            f"Stencil neighbors must be a 2D integer array, got shape {neighbors.shape} "
            f"with dtype {neighbors.dtype}."
        )
    if neighbors.shape != (n_b, n_k):
        raise ValueError(
            f"Stencil neighbor table shape {neighbors.shape} does not match "
            f"(n_b, n_k)=({n_b}, {n_k})."
        )
    if n_k > 0 and neighbors.size > 0:
        nb_min = int(neighbors.min())
        nb_max = int(neighbors.max())
        if nb_min < 0 or nb_max >= n_k:
            raise ValueError(
                f"Stencil neighbor indices out of range [0, {n_k}): "
                f"min={nb_min}, max={nb_max}."
            )

    if check_orbital_phases and stencil.orbital_phases is not None:
        phases = np.asarray(stencil.orbital_phases)
        if phases.shape != (n_b, n_orb):
            raise ValueError(
                f"Stencil orbital_phases shape {phases.shape} does not match "
                f"(n_b, n_orb)=({n_b}, {n_orb})."
            )
        if not bool(np.all(np.isfinite(phases))):
            raise ValueError("Stencil orbital_phases must contain only finite values.")


def build_neighbor_stencil(
    k_space_or_tensor: Tensor | MomentumSpace | MomentumBlockSpace,
    orbital_space: HilbertSpace | IndexSpace | None = None,
    *,
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    include_orbital_phase: bool | None = None,
    transport: TransportSpec = None,
    point_group: Any | None = None,
    time_reversal: bool = True,
    require_full_rank: bool = False,
) -> NeighborStencil:
    """Build a reusable :class:`NeighborStencil` without materializing ``MomentumSpace``."""
    if scheme not in ("marzari_vanderbilt", "shortest_shell"):
        raise ValueError(
            f"scheme must be 'marzari_vanderbilt' or 'shortest_shell', got {scheme!r}."
        )
    if transport is not None and include_orbital_phase is not None:
        raise ValueError(
            "Pass either 'transport' or 'include_orbital_phase', not both."
        )
    if include_orbital_phase is not None and not isinstance(
        include_orbital_phase, bool
    ):
        raise TypeError(
            f"include_orbital_phase must be a bool or None, got {include_orbital_phase!r}"
        )

    if isinstance(k_space_or_tensor, Tensor):
        if k_space_or_tensor.rank() < 2:
            raise ValueError(
                f"Expected tensor of rank >= 2, got rank {k_space_or_tensor.rank()}."
            )
        k_axis: Any = k_space_or_tensor.dims[0]
        eff_orb: Any = (
            k_space_or_tensor.dims[1] if orbital_space is None else orbital_space
        )
    else:
        k_axis = k_space_or_tensor
        eff_orb = orbital_space

    fractions, reciprocal = _space_mesh(k_axis)
    fractions = np.mod(np.asarray(fractions, dtype=float), 1.0)
    shape = reciprocal.diagonal_periods
    if shape is None:
        raise ValueError(
            "build_neighbor_stencil requires positive diagonal periodic lattice "
            "boundaries (sheared cells are unsupported)."
        )
    basis = np.array(reciprocal.basis.evalf(), dtype=float)
    dimension = len(shape)

    scaled = fractions * np.asarray(shape, dtype=float)
    if not np.allclose(scaled, np.rint(scaled), rtol=0.0, atol=1e-6):
        raise ValueError(
            "build_neighbor_stencil requires a rectangular periodic momentum grid "
            "aligned with reciprocal.diagonal_periods."
        )
    if int(fractions.shape[0]) != int(math.prod(shape)):
        raise ValueError("Momentum points do not form a complete reciprocal grid.")

    if scheme == "marzari_vanderbilt":
        b_vectors, weights, shifts = finite_difference_neighbors(
            basis, shape, point_group, time_reversal=time_reversal
        )
        units: Literal["length^2", "dimensionless"] = "length^2"
    else:
        b_vectors, weights, shifts = shortest_shell_neighbors(
            basis,
            shape,
            point_group,
            time_reversal=time_reversal,
            require_full_rank=require_full_rank,
        )
        units = "dimensionless"

    grid = _mesh_index(fractions, shape)
    neighbors = _neighbor_table(grid, shifts, shape)
    second_moment, span_rank = _second_moment_rank(b_vectors, weights, dimension)

    orbital_phases: np.ndarray | None = None
    stored_orb_space: HilbertSpace | IndexSpace | None = None
    eff_transport: GeometryTransport
    eff_include: bool

    if transport is None:
        eff_include = True if include_orbital_phase is None else include_orbital_phase
        if eff_include:
            if not isinstance(eff_orb, HilbertSpace):
                raise TypeError(
                    "include_orbital_phase=True requires a HilbertSpace orbital_space "
                    f"(got {type(eff_orb).__name__})."
                )
            eff_emb = OrbitalEmbedding.from_space(eff_orb)
            eff_transport = eff_emb
            orbital_phases = eff_emb.phases_numpy(b_vectors)
            stored_orb_space = eff_orb
        else:
            eff_transport = PeriodicTransport()
    else:
        eff_transport = resolve_transport(
            transport, eff_orb if isinstance(eff_orb, HilbertSpace) else None
        )
        if isinstance(eff_transport, PeriodicTransport):
            if eff_orb is not None and eff_transport.orbital_space is not None:
                eff_transport.bind(k_axis, eff_orb)
            eff_include = False
            orbital_phases = None
            stored_orb_space = (
                eff_orb if isinstance(eff_orb, (HilbertSpace, IndexSpace)) else None
            )
        elif isinstance(eff_transport, OrbitalEmbedding):
            if eff_orb is not None:
                bound_emb = eff_transport.bind(k_axis, eff_orb)
                if eff_transport.orbital_space is None and isinstance(
                    eff_orb, HilbertSpace
                ):
                    eff_transport = OrbitalEmbedding(
                        eff_transport.positions, orbital_space=eff_orb
                    )
                orbital_phases = bound_emb.phases_numpy(b_vectors)
                stored_orb_space = (
                    eff_orb
                    if isinstance(eff_orb, (HilbertSpace, IndexSpace))
                    else eff_transport.orbital_space
                )
            else:
                orbital_phases = eff_transport.phases_numpy(b_vectors)
                stored_orb_space = eff_transport.orbital_space
            eff_include = True
        else:
            if eff_orb is not None:
                eff_transport.bind(k_axis, eff_orb)
            eff_include = False
            orbital_phases = None
            stored_orb_space = (
                eff_orb
                if isinstance(eff_orb, (HilbertSpace, IndexSpace))
                else (
                    eff_transport.orbital_space
                    if isinstance(
                        eff_transport.orbital_space, (HilbertSpace, IndexSpace)
                    )
                    else None
                )
            )

    return NeighborStencil(
        scheme=scheme,
        units=units,
        b_vectors=b_vectors,
        weights=weights,
        shifts=shifts,
        neighbors=neighbors,
        second_moment=second_moment,
        span_rank=span_rank,
        include_orbital_phase=eff_include,
        orbital_phases=orbital_phases,
        shape=shape,
        orbital_space=stored_orb_space,
        momentum_space=k_axis,
        transport=eff_transport,
    )


__all__ = [
    "NeighborStencil",
    "_COMPLETENESS_TOL",
    "_as_square_matrix",
    "_freeze_array",
    "_gram_components",
    "_mesh_index",
    "_neighbor_table",
    "_point_group_rotations",
    "_second_moment_rank",
    "_space_mesh",
    "_validate_stencil_arrays",
    "_validate_stencil_symmetry",
    "build_neighbor_stencil",
    "finite_difference_neighbors",
    "shortest_shell_neighbors",
]
