r"""Quantum geometry and first Chern number of momentum-resolved band Hamiltonians.

This module computes geometric properties of an isolated occupied-band
subspace carried by a rank-3 [`Tensor`][qten.linalg.tensors.Tensor] with dims
``(MomentumSpace, HilbertSpace, HilbertSpace)``. The Hamiltonian is
diagonalized independently at every momentum, and the ``n_occupied``
lowest-energy eigenvectors define the occupied projector \(P(k)\).

Core API
--------
- [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor]
  Gauge-invariant quantum geometric tensor obtained from finite differences
  of the occupied projector.
- [`fubini_study_metric`][qten.topology.fubini_study_metric]
  Symmetric metric given by the real part of the quantum geometric tensor.
- [`berry_curvature`][qten.topology.berry_curvature]
  Local Berry curvature given by its imaginary antisymmetric part.
- [`chern_number`][qten.topology.chern_number]
  First Chern number computed either with discrete FHS link variables or by
  integrating the finite-difference Berry curvature.
- [`FHSResult`][qten.topology.FHSResult], [`QGTResult`][qten.topology.QGTResult]
  Result mappings returned by ``method="fhs"`` and ``method="qgt"``.

Mathematical convention
-----------------------
For occupied projector \(P(k)\), QTen uses

\[
Q_{ij}(k) = \operatorname{Tr}\!\left[
    P(k)\,\partial_i P(k)\,\partial_j P(k)
\right],
\qquad
g_{ij}(k) = \operatorname{Re} Q_{ij}(k),
\qquad
\Omega_{ij}(k) = 2\operatorname{Im} Q_{ij}(k).
\]

The curvature sign agrees with the oriented plaquette used by
[`chern_number(..., method="fhs")`][qten.topology.chern_number]. Projector
derivatives make these local quantities invariant under phase changes and
general unitary rotations among occupied eigenvectors.

Momentum-grid convention
------------------------
Finite differences follow every primitive quotient direction \(e_i\). Tensor
components are therefore expressed per reciprocal-grid step. Local
quantum-geometric results retain the input ``MomentumSpace`` as their first
symbolic dimension. Their data therefore use the flat momentum-space order
rather than an unlabeled rectangular reshape.

Numerical methods
-----------------
The default Chern method is the gauge-invariant
Fukui--Hatsugai--Suzuki (FHS) link-variable formula. It is the preferred
finite-mesh topological invariant because a sufficiently resolved, isolated
bundle gives an integer up to floating-point error. Integrating QGT-derived
curvature exposes the connection between local quantum geometry and topology,
but is a central-finite-difference estimate and generally approaches an
integer only as the momentum mesh is refined.
"""

from dataclasses import dataclass
import math
from typing import Literal, overload, TypedDict
import warnings

import numpy as np
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

from ..geometries import PeriodicBoundary, ReciprocalLattice
from ..geometries.transport import (
    BoundGeometryTransport,
    GeometryTransport,
    TransportSpec,
    resolve_transport,
)
from ..linalg._numerics import require_finite_tensor
from ..linalg.decompose import eigh
from ..linalg.tensors import Tensor
from ..symbolics import HilbertSpace, IndexSpace, MomentumSpace


@dataclass(frozen=True)
class _Grid:
    occupied: torch.Tensor
    neighbors: tuple[torch.Tensor, ...]
    canonical_indices: torch.Tensor
    momentum_space: MomentumSpace
    orbital_space: HilbertSpace
    step_basis: np.ndarray
    direct_gap: float

    @property
    def momentum_dim(self) -> int:
        return len(self.neighbors)


def _primitive_step_basis(reciprocal_lattice: ReciprocalLattice) -> np.ndarray:
    """Return ``B_step`` whose column ``a`` is the unwrapped Cartesian step for ``rep + e_a``."""
    direct_boundary = reciprocal_lattice.lattice.boundaries
    if not isinstance(direct_boundary, PeriodicBoundary):
        raise ValueError("The momentum grid requires periodic lattice boundaries.")
    recip_basis = np.array(reciprocal_lattice.basis.evalf(), dtype=np.float64)
    b_dir = np.array(direct_boundary.basis.evalf(), dtype=np.float64)
    return np.linalg.solve(b_dir, recip_basis.T).T


def _resolve_and_bind_topology_transport(
    transport: TransportSpec,
    k_space: MomentumSpace,
    orbital_space: HilbertSpace | IndexSpace,
    *,
    device: torch.device,
) -> tuple[GeometryTransport, BoundGeometryTransport]:
    """Resolve ``transport`` (default periodic) and bind in ``complex128``."""
    eff = resolve_transport(
        transport,
        orbital_space if isinstance(orbital_space, HilbertSpace) else None,
        default="periodic",
    )
    bound = eff.bind(k_space, orbital_space, device=device, dtype=torch.complex128)
    return eff, bound


def _combined_fhs_slack(
    n_band: int,
    frame_ortho_tol: float | None,
    bound_transport: BoundGeometryTransport,
    *,
    margin: float = 1e-6,
) -> float | None:
    """Return exact log-determinant slack bound, or ``None`` if full SVD is required."""
    if frame_ortho_tol is None:
        return None
    t_log_bound = bound_transport.log_norm_bound
    if t_log_bound is None:
        return None
    return (
        max(0, n_band - 1) * (math.log1p(float(frame_ortho_tol)) + t_log_bound) + margin
    )


def _validate_units(units: str) -> Literal["grid_step", "cartesian"]:
    if units not in ("grid_step", "cartesian"):
        raise ValueError(f"units must be 'grid_step' or 'cartesian', got {units!r}.")
    return units  # type: ignore[return-value]


def _diagonal_chern_index(
    coords: np.ndarray,
    boundary: PeriodicBoundary,
    grid_shape: tuple[int, ...],
) -> tuple[np.ndarray, tuple[np.ndarray, ...]] | None:
    """Canonical slot of each momentum, for a diagonal cell whose shape matches."""
    basis = boundary.basis
    if (
        not basis.is_diagonal()
        or coords.ndim != 2
        or coords.shape[1] != len(grid_shape)
    ):
        return None
    periods = np.array(
        [int(basis[axis, axis]) for axis in range(coords.shape[1])], dtype=np.float64
    )
    if tuple(int(period) for period in periods) != grid_shape or np.any(periods <= 0):
        return None
    scaled = coords * periods
    nearest = np.rint(scaled)
    if not np.allclose(scaled, nearest, rtol=0.0, atol=1e-6):
        return None
    rows = np.mod(nearest, periods).astype(np.int64)
    flat = np.ravel_multi_index(np.ascontiguousarray(rows.T), grid_shape)
    if int(np.unique(flat).size) != int(flat.size):
        raise ValueError("Duplicate momentum quotient representative.")
    if int(flat.size) != int(np.prod(grid_shape)):
        raise ValueError("Momentum points do not form a complete reciprocal grid.")
    order = np.empty(flat.size, dtype=np.int64)
    order[flat] = np.arange(flat.size, dtype=np.int64)
    canon = np.stack(np.unravel_index(np.arange(flat.size), grid_shape), axis=1)
    neighbors: list[np.ndarray] = []
    for axis, period in enumerate(grid_shape):
        shifted = np.array(canon, copy=True)
        shifted[:, axis] = (shifted[:, axis] + 1) % period
        neighbors.append(
            np.asarray(
                np.ravel_multi_index(np.ascontiguousarray(shifted.T), grid_shape),
                dtype=np.int64,
            )
        )
    return order, tuple(neighbors)


def _momentum_mesh_indexing(
    k_space: MomentumSpace,
    *,
    device: torch.device,
    require_diagonal: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[int, ...], int]:
    """Canonical ordering and primitive forward-neighbor tables for ``k_space``."""
    if k_space.dim == 0:
        raise ValueError("The momentum grid must not be empty.")
    coords = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    momentum_dim = int(coords.shape[1])
    if momentum_dim not in (1, 2, 3):
        raise ValueError(
            "A one-, two-, or three-dimensional momentum grid is required."
        )

    reciprocal_lattice = k_space.extract(ReciprocalLattice)
    direct_boundary = reciprocal_lattice.lattice.boundaries
    if not isinstance(direct_boundary, PeriodicBoundary):
        raise ValueError("The momentum grid requires periodic lattice boundaries.")
    dual_boundary = PeriodicBoundary(ImmutableDenseMatrix(direct_boundary.basis.T))
    diag_periods = reciprocal_lattice.diagonal_periods
    grid_shape = (
        diag_periods
        if diag_periods is not None
        else reciprocal_lattice.invariant_factors
    )
    diagonal = (
        None
        if diag_periods is None
        else _diagonal_chern_index(coords, direct_boundary, diag_periods)
    )

    def rep_key(rep: ImmutableDenseMatrix) -> tuple[sy.Expr, ...]:
        return tuple(sy.sympify(rep[i, 0]) for i in range(rep.rows))

    if diagonal is None:
        if require_diagonal:
            raise ValueError(
                "A diagonal periodic reciprocal mesh matching diagonal_periods is required."
            )
        momenta = k_space.elements()
        representative_to_index: dict[tuple[sy.Expr, ...], int] = {}
        for row, momentum in enumerate(momenta):
            integer_rep = ImmutableDenseMatrix(direct_boundary.basis.T @ momentum.rep)
            if any(not sy.sympify(value).is_integer for value in integer_rep):
                raise ValueError(
                    "Momentum grid contains a point outside the reciprocal quotient."
                )
            key = rep_key(dual_boundary.wrap(integer_rep))
            if key in representative_to_index:
                raise ValueError(f"Duplicate momentum quotient representative {key}.")
            representative_to_index[key] = row

        canonical_reps = dual_boundary.representatives()
        if len(representative_to_index) != len(canonical_reps) or any(
            rep_key(rep) not in representative_to_index for rep in canonical_reps
        ):
            raise ValueError("Momentum points do not form a complete reciprocal grid.")
        canonical_position = {
            rep_key(rep): position for position, rep in enumerate(canonical_reps)
        }
        canonical_indices = torch.tensor(
            [representative_to_index[rep_key(rep)] for rep in canonical_reps],
            dtype=torch.long,
            device=device,
        )
        neighbor_lists = tuple(
            [rep_key(dual_boundary.wrap(rep + unit)) for rep in canonical_reps]
            for unit in (
                ImmutableDenseMatrix(
                    [int(component == direction) for component in range(momentum_dim)]
                )
                for direction in range(momentum_dim)
            )
        )
        neighbors = tuple(
            torch.tensor(
                [canonical_position[key] for key in keys],
                dtype=torch.long,
                device=device,
            )
            for keys in neighbor_lists
        )
        return canonical_indices, neighbors, grid_shape, momentum_dim

    order, neighbor_rows = diagonal
    canonical_indices = torch.as_tensor(order, dtype=torch.long, device=device)
    neighbors = tuple(
        torch.as_tensor(row, dtype=torch.long, device=device) for row in neighbor_rows
    )
    return canonical_indices, neighbors, grid_shape, momentum_dim


def _singularity_and_min_sv_from_overlaps(
    mat_flat: torch.Tensor,
    log_flat: torch.Tensor,
    *,
    singular_tol: float,
    ortho_slack: float | None,
) -> tuple[torch.Tensor, float]:
    """Identify singular overlaps ``sigma_min < singular_tol`` and exact min singular value.

    Uses memory-bounded chunked SVD together with exact Gershgorin and
    Cholesky lower-bound screening on the Gram matrix for high-rank batches.
    When ``ortho_slack is None``, no log-determinant pre-screen is applied so
    every link is checked directly.
    """
    n_links = int(log_flat.numel())
    if n_links == 0:
        return torch.zeros(0, dtype=torch.bool, device=log_flat.device), float("nan")

    n_band = int(mat_flat.shape[-1])
    if n_band == 1:
        sv_1 = mat_flat[:, 0, 0].abs().to(dtype=torch.float64)
        sing_1 = (~torch.isfinite(sv_1)) | (sv_1 < singular_tol)
        if bool(torch.isnan(sv_1).any()):
            return sing_1, float("nan")
        if bool((~torch.isfinite(sv_1)).any()):
            return sing_1, 0.0
        return sing_1, float(sv_1.min().item())

    chunk = max(64, min(4096, (4 * 1024 * 1024) // max(1, n_band * n_band)))
    sing_flat = torch.zeros(n_links, dtype=torch.bool, device=mat_flat.device)
    has_nan = False
    has_inf = False
    min_sv = float("inf")
    s_best = float("inf")

    def _record_sv(indices: torch.Tensor, sv_vals: torch.Tensor) -> None:
        nonlocal has_nan, has_inf, min_sv, s_best
        sv_r = sv_vals.real.to(dtype=torch.float64)
        bad_blk = (~torch.isfinite(sv_r)) | (sv_r < singular_tol)
        sing_flat[indices] = bad_blk
        if bool(torch.isnan(sv_r).any()):
            has_nan = True
            s_best = 0.0
        elif bool((~torch.isfinite(sv_r)).any()):
            has_inf = True
            s_best = 0.0
        else:
            blk_min = float(sv_r.min().item())
            if blk_min < min_sv:
                min_sv = blk_min
            if blk_min < s_best:
                s_best = blk_min

    def _eval_svd_indices(indices: torch.Tensor) -> None:
        nonlocal has_nan, has_inf, s_best
        n_idx = int(indices.numel())
        for st in range(0, n_idx, chunk):
            sub = indices[st : min(n_idx, st + chunk)]
            m_sub = mat_flat[sub]
            finite_sub = torch.isfinite(m_sub).all(dim=(-2, -1))
            if bool((~finite_sub).any()):
                bad_sub = sub[~finite_sub]
                m_bad = m_sub[~finite_sub]
                sing_flat[bad_sub] = True
                if bool(torch.isnan(m_bad).any()):
                    has_nan = True
                else:
                    has_inf = True
                s_best = 0.0
                sub = sub[finite_sub]
                m_sub = m_sub[finite_sub]
            if int(sub.numel()) > 0:
                sv_blk = torch.linalg.svdvals(m_sub)[:, -1]
                _record_sv(sub, sv_blk)

    if ortho_slack is None:
        cand_indices = torch.arange(n_links, device=mat_flat.device, dtype=torch.long)
    else:
        finite = torch.isfinite(log_flat)
        if bool(finite.any()):
            safe_log = torch.where(
                finite, log_flat, torch.full_like(log_flat, float("inf"))
            )
            worst_idx = int(torch.argmin(safe_log).item())
            worst_t = torch.tensor([worst_idx], device=mat_flat.device, dtype=torch.long)
            _eval_svd_indices(worst_t)
            s0_finite = s_best if math.isfinite(s_best) else 0.0
            cutoff = math.log(max(max(s0_finite, singular_tol), 1e-300)) + ortho_slack
            cand_mask = (~finite) | (log_flat <= cutoff)
            cand_mask[worst_idx] = False
            cand_indices = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
        else:
            cand_indices = torch.arange(
                n_links, device=mat_flat.device, dtype=torch.long
            )
            s_best = 0.0

    n_cand = int(cand_indices.numel())
    if n_cand > 0:
        if n_cand <= 64 or n_band <= 8:
            _eval_svd_indices(cand_indices)
        else:
            work_dtype = (
                torch.complex128 if mat_flat.is_complex() else torch.float64
            )
            eye = torch.eye(n_band, dtype=work_dtype, device=mat_flat.device)
            eps_f64 = float(torch.finfo(torch.float64).eps)
            for st in range(0, n_cand, chunk):
                idx_blk = cand_indices[st : min(n_cand, st + chunk)]
                m_blk = mat_flat[idx_blk]
                safe_mask = torch.isfinite(m_blk).all(dim=(-2, -1)) & (
                    m_blk.abs().amax(dim=(-2, -1)) <= 1e100
                )
                if bool((~safe_mask).any()):
                    _eval_svd_indices(idx_blk[~safe_mask])
                if bool(safe_mask.any()):
                    safe_idx = idx_blk[safe_mask]
                    m_safe = m_blk[safe_mask]
                    if m_safe.dtype != work_dtype:
                        m_safe = m_safe.to(dtype=work_dtype)
                    gram = torch.matmul(m_safe.mH, m_safe)
                    diag_raw = torch.diagonal(gram, dim1=-2, dim2=-1)
                    diag_g = diag_raw.real
                    off_sum = gram.abs().sum(dim=-1) - diag_raw.abs()
                    gersh_lb = (diag_g - off_sum).amin(dim=-1)
                    norm_sq = diag_g.sum(dim=-1).clamp_min(0.0)
                    margin = 100.0 * float(n_band + 1) * eps_f64 * norm_sq + 1e-28
                    w_local = int(torch.argmin(gersh_lb).item())
                    _eval_svd_indices(safe_idx[w_local : w_local + 1])
                    tau = max(s_best if math.isfinite(s_best) else 0.0, singular_tol)
                    if not math.isfinite(tau) or tau > 1e100:
                        rem_idx = safe_idx[
                            torch.arange(
                                int(safe_idx.numel()), device=safe_idx.device
                            )
                            != w_local
                        ]
                        if int(rem_idx.numel()) > 0:
                            _eval_svd_indices(rem_idx)
                        continue
                    thresh_sq = tau * tau + margin
                    rem_mask = (~torch.isfinite(gersh_lb)) | (gersh_lb <= thresh_sq)
                    rem_mask[w_local] = False
                    if bool(rem_mask.any()):
                        shifted = (
                            gram[rem_mask] - thresh_sq[rem_mask][:, None, None] * eye
                        )
                        _, info = torch.linalg.cholesky_ex(shifted)
                        chol_fail = info != 0
                        if bool(chol_fail.any()):
                            final_idx = safe_idx[rem_mask][chol_fail]
                            _eval_svd_indices(final_idx)

    if has_nan:
        return sing_flat, float("nan")
    if has_inf:
        return sing_flat, 0.0
    return sing_flat, min_sv


def _fhs_links_from_overlaps(
    overlap: torch.Tensor,
    *,
    singular_tol: float,
    ortho_slack: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute FHS link phases via ``slogdet`` and singularity via ``sigma_min``."""
    overlap_c = (
        overlap
        if overlap.dtype == torch.complex128
        else overlap.to(dtype=torch.complex128)
    )
    sign, logabsdet = torch.linalg.slogdet(overlap_c)
    orig_shape = logabsdet.shape
    n_band = int(overlap_c.shape[-1])
    mat_flat = overlap_c.reshape(-1, n_band, n_band)
    log_flat = logabsdet.reshape(-1).to(dtype=torch.float64)
    sing_flat, min_sv = _singularity_and_min_sv_from_overlaps(
        mat_flat, log_flat, singular_tol=singular_tol, ortho_slack=ortho_slack
    )
    return sign, logabsdet, sing_flat.reshape(orig_shape), min_sv


def _fhs_links_and_singularity(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    singular_tol: float,
    ortho_slack: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute FHS link phases via ``slogdet`` and link singularity via ``sigma_min``."""
    left_c = left if left.dtype == torch.complex128 else left.to(dtype=torch.complex128)
    right_c = (
        right if right.dtype == torch.complex128 else right.to(dtype=torch.complex128)
    )
    overlap = left_c.mH @ right_c
    return _fhs_links_from_overlaps(
        overlap, singular_tol=singular_tol, ortho_slack=ortho_slack
    )


def _topology_grid(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None,
    gap_tolerance: float,
    *,
    warning_stacklevel: int = 3,
) -> _Grid:
    if bloch_hamiltonian.rank() != 3:
        raise ValueError("bloch_hamiltonian must have dimensions (k, band, band).")
    if not isinstance(bloch_hamiltonian.dims[0], MomentumSpace):
        raise TypeError("The first dimension must be a MomentumSpace.")
    if not isinstance(bloch_hamiltonian.dims[1], HilbertSpace):
        raise TypeError("The second dimension must be a HilbertSpace.")
    if not isinstance(bloch_hamiltonian.dims[2], HilbertSpace):
        raise TypeError("The third dimension must be a HilbertSpace.")
    if isinstance(gap_tolerance, bool) or not isinstance(gap_tolerance, (int, float)):
        raise ValueError(
            f"gap_tolerance must be a non-negative real number, got {gap_tolerance!r}."
        )
    gap_tol = float(gap_tolerance)
    if math.isnan(gap_tol) or gap_tol < 0.0:
        raise ValueError(
            f"gap_tolerance must be non-negative and not NaN, got {gap_tolerance!r}."
        )

    data = bloch_hamiltonian.data
    if data.dtype == torch.bool:
        raise TypeError("bloch_hamiltonian must have numeric dtype, not bool.")
    require_finite_tensor(data, "bloch_hamiltonian")
    if data.shape[-2] != data.shape[-1]:
        raise ValueError("The Hamiltonian must be square at every momentum.")
    n_bands = data.shape[-1]
    if n_occupied is None:
        n_occupied = n_bands // 2
    if isinstance(n_occupied, bool) or not isinstance(n_occupied, int):
        raise ValueError(f"n_occupied must be an integer or None, got {n_occupied!r}.")
    if not 0 < n_occupied < n_bands:
        raise ValueError("n_occupied must lie strictly between 0 and n_bands.")

    k_space = bloch_hamiltonian.dims[0]
    canonical_indices, neighbors, _grid_shape, _momentum_dim = _momentum_mesh_indexing(
        k_space, device=data.device, require_diagonal=False
    )

    decomposition = eigh(bloch_hamiltonian)
    energies = decomposition.eigenvalues.data
    eigenvectors = decomposition.eigenvectors.data
    direct_gap = float(
        (energies[..., n_occupied] - energies[..., n_occupied - 1]).min().item()
    )
    if not math.isfinite(direct_gap) or direct_gap <= gap_tol:
        warnings.warn(
            f"Minimum direct gap is {direct_gap:.6e}; the occupied bundle is "
            "not isolated, so its topology and quantum geometry are not well-defined.",
            RuntimeWarning,
            stacklevel=warning_stacklevel,
        )

    occupied = eigenvectors[..., :n_occupied]
    occupied = occupied[canonical_indices]
    step_basis = _primitive_step_basis(k_space.extract(ReciprocalLattice))
    orb_axis = decomposition.eigenvectors.dims[1]
    assert isinstance(orb_axis, HilbertSpace)
    return _Grid(
        occupied=occupied,
        neighbors=neighbors,
        canonical_indices=canonical_indices,
        momentum_space=k_space,
        orbital_space=orb_axis,
        step_basis=step_basis,
        direct_gap=direct_gap,
    )


def _backward_neighbors(
    neighbors: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    bwd_list: list[torch.Tensor] = []
    for forward in neighbors:
        backward = torch.empty_like(forward)
        backward[forward] = torch.arange(
            forward.numel(), dtype=torch.long, device=forward.device
        )
        bwd_list.append(backward)
    return tuple(bwd_list)


def _triple_trace(
    m_0a: torch.Tensor,
    m_ab: torch.Tensor,
    m_0b: torch.Tensor,
) -> torch.Tensor:
    """Compute ``Tr[M_{0a} M_{ab} M_{0b}^H]`` over batched matrices."""
    return (torch.matmul(m_0a, m_ab) * m_0b.conj()).sum(dim=(-2, -1))


def _lifted_gram_qgt(
    u_canon: torch.Tensor,
    canonical_indices: torch.Tensor,
    neighbors: tuple[torch.Tensor, ...],
    step_basis: np.ndarray,
    k_space: MomentumSpace,
    eff_transport: GeometryTransport,
    bound_transport: BoundGeometryTransport,
    *,
    units: Literal["grid_step", "cartesian"] = "grid_step",
) -> Tensor | None:
    """Compute cancellation-resistant PSD finite-difference QGT from lifted root frames.

    Lifting materializes the full root frame ``psi_all`` of shape
    ``(N_k, N_root, n_band)`` (smaller than ``(N_k, N_orb, N_orb)`` projectors,
    though not strictly chunk-bounded) before evaluating chunked finite
    differences. Returns ``None`` if ``bound_transport`` does not implement
    root-space lifting (callers should fall back to :func:`_triangle_loop_qgt`).
    """
    eff_units = _validate_units(units)
    if not eff_transport.has_hilbert_space_lift:
        raise ValueError(
            "Quantum geometric tensor requires a transport with "
            "has_hilbert_space_lift=True."
        )
    u_c = (
        u_canon
        if u_canon.dtype == torch.complex128
        else u_canon.to(dtype=torch.complex128)
    )
    n_k = int(u_c.shape[0])
    d = len(neighbors)
    chunk_size = 1024

    psi_chunks: list[torch.Tensor] = []
    root_idx_chunks: list[torch.Tensor] = []
    root_bound: BoundGeometryTransport | None = None
    for k0 in range(0, n_k, chunk_size):
        k1 = min(k0 + chunk_size, n_k)
        lifted = bound_transport._lift_to_root(
            u_c[k0:k1],
            canonical_indices[k0:k1],
            device=u_c.device,
            dtype=torch.complex128,
        )
        if lifted is None:
            return None
        psi_blk, rb, ridx_blk = lifted
        if root_bound is None:
            root_bound = rb
        elif rb is not root_bound:
            return None
        psi_chunks.append(psi_blk)
        root_idx_chunks.append(ridx_blk)

    assert root_bound is not None
    psi_all = torch.cat(psi_chunks, dim=0)
    root_indices = torch.cat(root_idx_chunks, dim=0)
    bwd = _backward_neighbors(neighbors)

    inv_step_t: torch.Tensor | None = None
    if eff_units == "cartesian":
        inv_step_t = torch.from_numpy(
            np.ascontiguousarray(np.linalg.inv(step_basis).T)
        ).to(device=u_c.device, dtype=torch.complex128)

    qgt_canon = torch.empty((n_k, d, d), dtype=torch.complex128, device=u_c.device)
    for k0 in range(0, n_k, chunk_size):
        k1 = min(k0 + chunk_size, n_k)
        bs = k1 - k0
        psi_0 = psi_all[k0:k1]
        src_r = root_indices[k0:k1]
        a_list: list[torch.Tensor] = []
        for axis in range(d):
            idx_p = neighbors[axis][k0:k1]
            idx_m = bwd[axis][k0:k1]
            b_vec = step_basis[:, axis]
            psi_p = root_bound.apply_left(
                psi_all[idx_p],
                b_vec,
                src_indices=src_r,
                dst_indices=root_indices[idx_p],
            )
            psi_m = root_bound.apply_left(
                psi_all[idx_m],
                -b_vec,
                src_indices=src_r,
                dst_indices=root_indices[idx_m],
            )
            a_i = 0.5 * (
                torch.matmul(psi_p, torch.matmul(psi_p.mH, psi_0))
                - torch.matmul(psi_m, torch.matmul(psi_m.mH, psi_0))
            )
            a_list.append(a_i.reshape(bs, -1))
        g_mat = torch.stack(a_list, dim=1)
        if inv_step_t is not None:
            g_mat = torch.matmul(inv_step_t, g_mat)
        q_blk = torch.matmul(g_mat.conj(), g_mat.transpose(-2, -1))
        qgt_canon[k0:k1] = 0.5 * (q_blk + q_blk.mH)

    ordered_qgt = torch.empty_like(qgt_canon)
    ordered_qgt[canonical_indices] = qgt_canon
    component_space = IndexSpace.linear(d)
    return Tensor(
        data=ordered_qgt,
        dims=(k_space, component_space, component_space),
    )


def _triangle_loop_qgt(
    u_canon: torch.Tensor,
    canonical_indices: torch.Tensor,
    neighbors: tuple[torch.Tensor, ...],
    step_basis: np.ndarray,
    k_space: MomentumSpace,
    eff_transport: GeometryTransport,
    bound_transport: BoundGeometryTransport,
    *,
    units: Literal["grid_step", "cartesian"] = "grid_step",
) -> Tensor:
    """Compute Hermitian PSD finite-difference QGT via the exact triangle-loop formula."""
    eff_units = _validate_units(units)
    if not eff_transport.has_hilbert_space_lift:
        raise ValueError(
            "Triangle-loop quantum geometric tensor requires a transport with "
            "has_hilbert_space_lift=True."
        )
    u_c = (
        u_canon
        if u_canon.dtype == torch.complex128
        else u_canon.to(dtype=torch.complex128)
    )
    n_k = int(u_c.shape[0])
    d = len(neighbors)
    bwd = _backward_neighbors(neighbors)
    b_zero = np.zeros(d, dtype=np.float64)

    m_self = bound_transport.overlap(
        u_c,
        u_c,
        b_zero,
        src_indices=canonical_indices,
        dst_indices=canonical_indices,
    )
    m_fwd: list[torch.Tensor] = []
    m_bwd: list[torch.Tensor] = []
    for axis in range(d):
        nb_f = neighbors[axis]
        nb_b = bwd[axis]
        mf = bound_transport.overlap(
            u_c,
            u_c[nb_f],
            step_basis[:, axis],
            src_indices=canonical_indices,
            dst_indices=canonical_indices[nb_f],
        )
        m_fwd.append(mf)
        m_bwd.append(mf[nb_b].mH)

    qgt_canon = torch.empty((n_k, d, d), dtype=torch.complex128, device=u_c.device)
    for i in range(d):
        nb_fi = neighbors[i]
        nb_bi = bwd[i]
        t_pp = _triple_trace(m_fwd[i], m_self[nb_fi], m_fwd[i])
        t_mm = _triple_trace(m_bwd[i], m_self[nb_bi], m_bwd[i])
        m_2i = bound_transport.overlap(
            u_c[nb_bi],
            u_c[nb_fi],
            2.0 * step_basis[:, i],
            src_indices=canonical_indices[nb_bi],
            dst_indices=canonical_indices[nb_fi],
        )
        t_mp = _triple_trace(m_bwd[i], m_2i, m_fwd[i])
        qgt_canon[:, i, i] = (0.25 * (t_pp + t_mm - 2.0 * t_mp.real)).real.to(
            dtype=torch.complex128
        )
        for j in range(i + 1, d):
            acc = torch.zeros((n_k,), dtype=torch.complex128, device=u_c.device)
            for s in (1, -1):
                nb_s = neighbors[i] if s == 1 else bwd[i]
                m_0s = m_fwd[i] if s == 1 else m_bwd[i]
                for t in (1, -1):
                    nb_t = neighbors[j] if t == 1 else bwd[j]
                    m_0t = m_fwd[j] if t == 1 else m_bwd[j]
                    b_mid = float(t) * step_basis[:, j] - float(s) * step_basis[:, i]
                    m_st = bound_transport.overlap(
                        u_c[nb_s],
                        u_c[nb_t],
                        b_mid,
                        src_indices=canonical_indices[nb_s],
                        dst_indices=canonical_indices[nb_t],
                    )
                    acc = acc + float(s * t) * _triple_trace(m_0s, m_st, m_0t)
            qgt_canon[:, i, j] = 0.25 * acc
            qgt_canon[:, j, i] = qgt_canon[:, i, j].conj()

    if eff_units == "cartesian":
        inv_step = torch.from_numpy(np.ascontiguousarray(np.linalg.inv(step_basis))).to(
            device=qgt_canon.device, dtype=torch.complex128
        )
        qgt_canon = torch.einsum("ai,kab,bj->kij", inv_step, qgt_canon, inv_step)
        qgt_canon = 0.5 * (qgt_canon + qgt_canon.mH)

    ordered_qgt = torch.empty_like(qgt_canon)
    ordered_qgt[canonical_indices] = qgt_canon
    component_space = IndexSpace.linear(d)
    return Tensor(
        data=ordered_qgt,
        dims=(k_space, component_space, component_space),
    )


def _overlap_fubini_study_metric(
    u_canon: torch.Tensor,
    canonical_indices: torch.Tensor,
    neighbors: tuple[torch.Tensor, ...],
    step_basis: np.ndarray,
    k_space: MomentumSpace,
    bound_transport: BoundGeometryTransport,
    *,
    units: Literal["grid_step", "cartesian"] = "grid_step",
) -> Tensor:
    """Directional overlap-distance metric estimator (not guaranteed PSD on finite grids)."""
    eff_units = _validate_units(units)
    u_c = (
        u_canon
        if u_canon.dtype == torch.complex128
        else u_canon.to(dtype=torch.complex128)
    )
    n_k = int(u_c.shape[0])
    n_band = int(u_c.shape[-1])
    d = len(neighbors)
    bwd = _backward_neighbors(neighbors)

    frob_fwd: list[torch.Tensor] = []
    for axis in range(d):
        nb_f = neighbors[axis]
        mf = bound_transport.overlap(
            u_c,
            u_c[nb_f],
            step_basis[:, axis],
            src_indices=canonical_indices,
            dst_indices=canonical_indices[nb_f],
        )
        frob_fwd.append((mf.real.square() + mf.imag.square()).sum(dim=(-2, -1)))

    g_canon = torch.empty((n_k, d, d), dtype=torch.float64, device=u_c.device)
    for i in range(d):
        g_canon[:, i, i] = float(n_band) - 0.5 * (frob_fwd[i] + frob_fwd[i][bwd[i]])
        for j in range(i + 1, d):
            nb_p = neighbors[j][neighbors[i]]
            nb_p_inv = bwd[j][bwd[i]]
            m_p = bound_transport.overlap(
                u_c,
                u_c[nb_p],
                step_basis[:, i] + step_basis[:, j],
                src_indices=canonical_indices,
                dst_indices=canonical_indices[nb_p],
            )
            f_p = (m_p.real.square() + m_p.imag.square()).sum(dim=(-2, -1))

            nb_m = bwd[j][neighbors[i]]
            nb_m_inv = neighbors[j][bwd[i]]
            m_m = bound_transport.overlap(
                u_c,
                u_c[nb_m],
                step_basis[:, i] - step_basis[:, j],
                src_indices=canonical_indices,
                dst_indices=canonical_indices[nb_m],
            )
            f_m = (m_m.real.square() + m_m.imag.square()).sum(dim=(-2, -1))
            val = ((f_m + f_m[nb_m_inv]) - (f_p + f_p[nb_p_inv])) / 8.0
            g_canon[:, i, j] = val
            g_canon[:, j, i] = val

    if eff_units == "cartesian":
        inv_step = torch.from_numpy(np.ascontiguousarray(np.linalg.inv(step_basis))).to(
            device=g_canon.device, dtype=torch.float64
        )
        g_canon = torch.einsum("ai,kab,bj->kij", inv_step, g_canon, inv_step)
        g_canon = 0.5 * (g_canon + g_canon.transpose(-2, -1))

    ordered_g = torch.empty_like(g_canon)
    ordered_g[canonical_indices] = g_canon
    component_space = IndexSpace.linear(d)
    return Tensor(
        data=ordered_g,
        dims=(k_space, component_space, component_space),
    )


def quantum_geometric_tensor(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    gap_tolerance: float = 1e-8,
    *,
    transport: TransportSpec = None,
    units: Literal["grid_step", "cartesian"] = "grid_step",
) -> Tensor:
    r"""Compute the occupied-subspace quantum geometric tensor on a 1-D, 2-D,
    or 3-D grid.

    The occupied projector is built from the ``n_occupied`` lowest-energy
    eigenvectors at every momentum. Central differences along every primitive
    reciprocal-grid direction approximate \(\partial_iP\), after which
    \(Q_{ij}=\operatorname{Tr}[P(\partial_iP)(\partial_jP)]\) is evaluated.

    Parameters
    ----------
    bloch_hamiltonian : Tensor
        Rank-3 Hermitian [`Tensor`][qten.linalg.tensors.Tensor] with dims
        ``(MomentumSpace, HilbertSpace, HilbertSpace)``. The final two data
        axes must be square Hilbert-space matrices at each momentum and are
        aligned onto a common Hilbert space.
    n_occupied : int | None, optional
        Number of lowest-energy bands included in the occupied projector.
        Defaults to half the Hamiltonian bands using integer division.
    gap_tolerance : float, optional
        Minimum acceptable direct gap between bands ``n_occupied - 1`` and
        ``n_occupied``. A gap at or below this value emits a
        `RuntimeWarning`, because the selected bundle is not
        numerically isolated. Defaults to ``1e-8``.

    Returns
    -------
    Tensor
        Complex QGT with dims ``(MomentumSpace, IndexSpace(d),
        IndexSpace(d))`` and shape ``(N_k, d, d)``, where ``d`` is the
        momentum-space dimension. The first dimension is the input
        Hamiltonian's momentum space, so momentum labels and their ordering
        are preserved. Components are measured per reciprocal-grid step, not
        per Cartesian inverse-length unit.

    Raises
    ------
    TypeError
        If the first tensor dimension is not a
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace], or either
        matrix dimension is not a `HilbertSpace`.
    ValueError
        If the tensor is not rank 3, its Hamiltonian blocks are not square,
        ``n_occupied`` is invalid, the momentum space is not 1-D, 2-D, or 3-D,
        the boundary is not periodic, or momentum points do not form a unique
        complete reciprocal quotient.

    Notes
    -----
    The projector formulation is invariant under arbitrary momentum-dependent
    unitary rotations within the occupied subspace. It therefore remains
    well-defined when occupied bands cross each other, provided the occupied
    subspace stays separated from the empty bands.

    See Also
    --------
    [`fubini_study_metric`][qten.topology.fubini_study_metric]
        Real part of this tensor.
    [`berry_curvature`][qten.topology.berry_curvature]
        Imaginary antisymmetric part of this tensor.
    [`chern_number`][qten.topology.chern_number]
        Brillouin-zone topological invariant.
    """
    _validate_units(units)
    grid = _topology_grid(bloch_hamiltonian, n_occupied, gap_tolerance)
    return _quantum_geometric_tensor_from_grid(grid, transport=transport, units=units)


def _quantum_geometric_tensor_from_grid(
    grid: _Grid,
    *,
    transport: TransportSpec = None,
    units: Literal["grid_step", "cartesian"] = "grid_step",
) -> Tensor:
    """Compute a labeled QGT from an already diagonalized topology grid."""
    eff_t, bound_t = _resolve_and_bind_topology_transport(
        transport,
        grid.momentum_space,
        grid.orbital_space,
        device=grid.occupied.device,
    )
    lifted_res = _lifted_gram_qgt(
        grid.occupied,
        grid.canonical_indices,
        grid.neighbors,
        grid.step_basis,
        grid.momentum_space,
        eff_t,
        bound_t,
        units=units,
    )
    if lifted_res is not None:
        return lifted_res
    return _triangle_loop_qgt(
        grid.occupied,
        grid.canonical_indices,
        grid.neighbors,
        grid.step_basis,
        grid.momentum_space,
        eff_t,
        bound_t,
        units=units,
    )


def fubini_study_metric(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    gap_tolerance: float = 1e-8,
    *,
    transport: TransportSpec = None,
    units: Literal["grid_step", "cartesian"] = "grid_step",
) -> Tensor:
    r"""Compute the occupied-subspace Fubini--Study metric on a 1-D, 2-D,
    or 3-D grid.

    This function returns \(g_{ij}(k)=\operatorname{Re}Q_{ij}(k)\), where the
    QGT is computed by
    [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor].

    Parameters
    ----------
    bloch_hamiltonian : Tensor
        Rank-3 Hermitian [`Tensor`][qten.linalg.tensors.Tensor] with dims
        ``(MomentumSpace, HilbertSpace, HilbertSpace)``.
    n_occupied : int | None, optional
        Number of lowest-energy occupied bands. Defaults to half the bands.
    gap_tolerance : float, optional
        Direct-gap warning threshold. Defaults to ``1e-8``.

    Returns
    -------
    Tensor
        Real metric with dims ``(MomentumSpace, IndexSpace(d),
        IndexSpace(d))`` and shape ``(N_k, d, d)``. Components are expressed
        per reciprocal-grid step.

    Raises
    ------
    TypeError
        If the first tensor dimension is not a momentum space.
    ValueError
        If the Hamiltonian, occupied-band selection, or reciprocal grid is
        invalid. See
        [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor]
        for the complete validation contract.

    See Also
    --------
    [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor]
        Complex parent tensor of the metric and curvature.
    [`berry_curvature`][qten.topology.berry_curvature]
        Berry curvature from the imaginary part of the QGT.
    """
    return quantum_geometric_tensor(
        bloch_hamiltonian, n_occupied, gap_tolerance, transport=transport, units=units
    ).real()


def berry_curvature(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    gap_tolerance: float = 1e-8,
    *,
    transport: TransportSpec = None,
    units: Literal["grid_step", "cartesian"] = "grid_step",
) -> Tensor:
    r"""Compute occupied-subspace Berry curvature on a 1-D, 2-D, or 3-D grid.

    QTen uses \(\Omega_{ij}(k)=2\operatorname{Im}Q_{ij}(k)\). In two dimensions,
    the \(xy\) orientation agrees with
    [`chern_number(..., method="fhs")`][qten.topology.chern_number].

    Parameters
    ----------
    bloch_hamiltonian : Tensor
        Rank-3 Hermitian [`Tensor`][qten.linalg.tensors.Tensor] with dims
        ``(MomentumSpace, HilbertSpace, HilbertSpace)``.
    n_occupied : int | None, optional
        Number of lowest-energy occupied bands. Defaults to half the bands.
    gap_tolerance : float, optional
        Direct-gap warning threshold. Defaults to ``1e-8``.

    Returns
    -------
    Tensor
        Pointwise real antisymmetric curvature tensor at every momentum, with dims
        ``(MomentumSpace, IndexSpace(d), IndexSpace(d))`` and shape
        ``(N_k, d, d)``. In two dimensions, summing
        ``curvature.data[..., 0, 1]`` and dividing by ``2*pi`` gives the
        central-finite-difference estimate of the first Chern number.

    Raises
    ------
    TypeError
        If the first tensor dimension is not a momentum space.
    ValueError
        If the Hamiltonian, occupied-band selection, or reciprocal grid is
        invalid. See
        [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor]
        for the complete validation contract.

    Notes
    -----
    This is QGT-derived curvature, not the compact plaquette flux returned by
    ``chern_number(..., method="fhs")``. Its integral need not be exactly
    quantized on a finite grid.

    See Also
    --------
    [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor]
        Complex tensor from which the curvature is derived.
    [`chern_number`][qten.topology.chern_number]
        FHS or curvature-integral Chern number.
    """
    qgt = quantum_geometric_tensor(
        bloch_hamiltonian, n_occupied, gap_tolerance, transport=transport, units=units
    )
    return 2.0 * qgt.imag()


class FHSResult(TypedDict):
    r"""Result of [`chern_number(..., method="fhs")`][qten.topology.chern_number].

    Discrete Fukui--Hatsugai--Suzuki Chern number on a complete 2-D
    reciprocal mesh. The runtime object is a plain ``dict``.

    Attributes
    ----------
    chern : float
        Sum of oriented plaquette phases divided by \(2\pi\).
    nearest_integer : int
        ``numpy.rint(chern)`` as a convenience diagnostic, not a proof that
        the bundle is isolated.
    direct_gap : float
        Minimum occupied-to-empty direct gap over the mesh.
    berry_flux : Tensor
        Plaquette phase in radians as a labeled
        [`Tensor`][qten.linalg.tensors.Tensor] with dims ``(MomentumSpace,)``
        and shape ``(N_k,)``. Momentum \(k\) labels the plaquette anchored at
        \(k\); the order matches the input Hamiltonian momentum space.

    See Also
    --------
    [`chern_number`][qten.topology.chern_number]
        Public constructor of this mapping.
    """

    chern: float
    nearest_integer: int
    direct_gap: float
    berry_flux: Tensor


class QGTResult(TypedDict):
    r"""Result of [`chern_number(..., method="qgt")`][qten.topology.chern_number].

    Chern number from integrated projector Berry curvature, plus the local
    quantum-geometric tensors. The runtime object is a plain ``dict``.

    Attributes
    ----------
    chern : float
        \((2\pi)^{-1}\sum_k\Omega_{xy}(k)\) from central finite differences.
        Approaches an integer only as the mesh is refined.
    nearest_integer : int
        ``numpy.rint(chern)`` as a convenience diagnostic.
    direct_gap : float
        Minimum occupied-to-empty direct gap over the mesh.
    quantum_geometric_tensor : Tensor
        Complex QGT with dims
        ``(MomentumSpace, IndexSpace(2), IndexSpace(2))`` and shape
        ``(N_k, 2, 2)``. Components are per reciprocal-grid step.
    fubini_study_metric : Tensor
        Real part of ``quantum_geometric_tensor``, same dims and shape.
    berry_curvature : Tensor
        \(\Omega_{ij}=2\operatorname{Im}Q_{ij}\), same dims and shape. The
        \(xy\) orientation matches the FHS plaquette.

    See Also
    --------
    [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor]
        Standalone QGT used to build this mapping.
    [`chern_number`][qten.topology.chern_number]
        Public constructor of this mapping.
    """

    chern: float
    nearest_integer: int
    direct_gap: float
    quantum_geometric_tensor: Tensor
    fubini_study_metric: Tensor
    berry_curvature: Tensor


def _discrete_chern_number(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    gap_tolerance: float = 1e-8,
    *,
    transport: TransportSpec = None,
) -> FHSResult:
    """Compute the occupied-band Chern number with the discrete FHS formula."""
    grid = _topology_grid(
        bloch_hamiltonian,
        n_occupied,
        gap_tolerance,
        warning_stacklevel=4,
    )
    if grid.momentum_dim != 2:
        raise ValueError("The first Chern number requires a two-dimensional grid.")

    neighbor_x, neighbor_y = grid.neighbors
    n_band = int(grid.occupied.shape[-1])
    ortho_tol_eff = (
        1e-10 if grid.occupied.dtype in (torch.float64, torch.complex128) else 1e-4
    )
    _eff_t, bound_t = _resolve_and_bind_topology_transport(
        transport,
        grid.momentum_space,
        grid.orbital_space,
        device=grid.occupied.device,
    )
    slack = _combined_fhs_slack(n_band, ortho_tol_eff, bound_t, margin=1e-5)
    m_x = bound_t.overlap(
        grid.occupied,
        grid.occupied[neighbor_x],
        grid.step_basis[:, 0],
        src_indices=grid.canonical_indices,
        dst_indices=grid.canonical_indices[neighbor_x],
    )
    m_y = bound_t.overlap(
        grid.occupied,
        grid.occupied[neighbor_y],
        grid.step_basis[:, 1],
        src_indices=grid.canonical_indices,
        dst_indices=grid.canonical_indices[neighbor_y],
    )
    link_x, _lx_log, sing_x, _lx_sv = _fhs_links_from_overlaps(
        m_x, singular_tol=1e-14, ortho_slack=slack
    )
    link_y, _ly_log, sing_y, _ly_sv = _fhs_links_from_overlaps(
        m_y, singular_tol=1e-14, ortho_slack=slack
    )
    if bool((sing_x | sing_y).any()):
        raise RuntimeError(
            "A neighboring occupied-subspace overlap is singular; "
            "increase the momentum-grid resolution."
        )

    plaquette = link_x * link_y[neighbor_x] * link_x[neighbor_y].conj() * link_y.conj()
    canonical_flux = torch.angle(plaquette)
    ordered_flux = torch.empty_like(canonical_flux)
    ordered_flux[grid.canonical_indices] = canonical_flux
    flux = Tensor(data=ordered_flux, dims=(grid.momentum_space,))
    chern = float((flux.data.sum() / (2.0 * torch.pi)).item())
    return {
        "chern": chern,
        "nearest_integer": int(np.rint(chern)),
        "direct_gap": grid.direct_gap,
        "berry_flux": flux,
    }


class FrameFHSResult(TypedDict):
    """Result of :func:`frame_chern_number` using the discrete FHS construction."""

    chern: float
    nearest_integer: int | None
    berry_flux: Tensor
    min_link_singular_value: float
    min_link_logabsdet: float
    has_singular_links: bool


class SliceChernResult(TypedDict):
    """Result of :func:`slice_chern_numbers` on a 3D orthonormal frame."""

    axis: int
    plane_axes: tuple[int, int]
    grid_shape: tuple[int, int, int]
    cherns: np.ndarray
    nearest_integers: tuple[int | None, ...]
    berry_flux: Tensor
    min_link_singular_value: np.ndarray
    min_link_logabsdet: np.ndarray
    singular_slices: np.ndarray
    canonical_order: np.ndarray


def _validate_frame_inputs(
    frame: Tensor,
    *,
    singular_tol: float,
    on_singular: Literal["raise", "nan"],
    orthonormality_tol: float,
    fn_name: str,
    check_orthonormal: bool = True,
) -> tuple[torch.Tensor, MomentumSpace, HilbertSpace | IndexSpace, float | None]:
    if not isinstance(frame, Tensor):
        raise TypeError(
            f"{fn_name}: frame must be a qten Tensor, got {type(frame).__name__}."
        )
    if frame.rank() != 3:
        raise ValueError(
            f"{fn_name} expects a rank-3 Tensor (MomentumSpace, HilbertSpace, band), got rank {frame.rank()}."
        )
    if not isinstance(frame.dims[0], MomentumSpace):
        raise TypeError(f"{fn_name}: dims[0] must be a MomentumSpace.")
    if not isinstance(frame.dims[1], (HilbertSpace, IndexSpace)):
        raise TypeError(f"{fn_name}: dims[1] must be a HilbertSpace or IndexSpace.")
    if not isinstance(check_orthonormal, bool):
        raise TypeError(
            f"{fn_name}: check_orthonormal must be a bool, got {check_orthonormal!r}."
        )
    if isinstance(singular_tol, bool) or not isinstance(singular_tol, (int, float)):
        raise TypeError(f"singular_tol must be a real number, got {singular_tol!r}")
    if not math.isfinite(float(singular_tol)) or float(singular_tol) <= 0.0:
        raise ValueError(
            f"singular_tol must be positive and finite, got {singular_tol!r}"
        )
    if on_singular not in ("raise", "nan"):
        raise ValueError(f"on_singular must be 'raise' or 'nan', got {on_singular!r}")
    if isinstance(orthonormality_tol, bool) or not isinstance(
        orthonormality_tol, (int, float)
    ):
        raise TypeError(
            f"orthonormality_tol must be a real number, got {orthonormality_tol!r}"
        )
    if not math.isfinite(float(orthonormality_tol)) or float(orthonormality_tol) <= 0.0:
        raise ValueError(
            f"orthonormality_tol must be positive and finite, got {orthonormality_tol!r}"
        )

    data = frame.data
    if data.dtype == torch.bool:
        raise TypeError(f"{fn_name}: boolean frames are not supported.")
    n_k, n_orb, n_band = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
    if n_k == 0:
        raise ValueError(f"{fn_name}: the momentum grid must not be empty.")
    if not (0 < n_band <= n_orb):
        raise ValueError(
            f"{fn_name}: frame band count ({n_band}) must satisfy 0 < n_band <= n_orb ({n_orb})."
        )
    if check_orthonormal:
        target_dtype = torch.complex128 if data.is_complex() else torch.float64
        ident = torch.eye(n_band, dtype=target_dtype, device=data.device)
        ortho_err = 0.0
        for k0 in range(0, n_k, 1024):
            blk = data[k0 : min(k0 + 1024, n_k)]
            if blk.dtype != target_dtype:
                blk = blk.to(dtype=target_dtype)
            gram = torch.matmul(blk.mH, blk)
            err_c = float(torch.linalg.matrix_norm(gram - ident).amax().item())
            if not math.isfinite(err_c):
                ortho_err = err_c
                break
            if err_c > ortho_err:
                ortho_err = err_c
        if not math.isfinite(ortho_err) or ortho_err > float(orthonormality_tol):
            raise ValueError(
                f"{fn_name}: frame columns are not orthonormal within tolerance "
                f"{float(orthonormality_tol):.3e} (max ||U^H U - I||_F = {ortho_err:.3e})."
            )
        return data, frame.dims[0], frame.dims[1], float(orthonormality_tol)
    return data, frame.dims[0], frame.dims[1], None


def frame_quantum_geometric_tensor(
    frame: Tensor,
    *,
    transport: TransportSpec = None,
    units: Literal["grid_step", "cartesian"] = "grid_step",
    orthonormality_tol: float = 1e-6,
    check_orthonormal: bool = True,
) -> Tensor:
    r"""Compute the Hermitian PSD quantum geometric tensor from an orthonormal frame.

    Uses a cancellation-resistant lifted-frame Gram formulation when the transport
    supports root-space lifting (falling back to the exact triangle-loop overlap
    formula for custom transports declaring ``has_hilbert_space_lift=True``), so
    projected transports retain extrinsic parent-space quantum geometry.
    """
    _validate_units(units)
    data, k_space, orb_space, _tol = _validate_frame_inputs(
        frame,
        singular_tol=1e-14,
        on_singular="raise",
        orthonormality_tol=orthonormality_tol,
        fn_name="frame_quantum_geometric_tensor",
        check_orthonormal=check_orthonormal,
    )
    canonical_indices, neighbors, _grid_shape, _momentum_dim = _momentum_mesh_indexing(
        k_space, device=data.device, require_diagonal=False
    )
    step_basis = _primitive_step_basis(k_space.extract(ReciprocalLattice))
    eff_t, bound_t = _resolve_and_bind_topology_transport(
        transport, k_space, orb_space, device=data.device
    )
    u_canon = data[canonical_indices]
    lifted_res = _lifted_gram_qgt(
        u_canon,
        canonical_indices,
        neighbors,
        step_basis,
        k_space,
        eff_t,
        bound_t,
        units=units,
    )
    if lifted_res is not None:
        return lifted_res
    return _triangle_loop_qgt(
        u_canon,
        canonical_indices,
        neighbors,
        step_basis,
        k_space,
        eff_t,
        bound_t,
        units=units,
    )


def frame_fubini_study_metric(
    frame: Tensor,
    *,
    transport: TransportSpec = None,
    units: Literal["grid_step", "cartesian"] = "grid_step",
    method: Literal["qgt", "overlap"] = "qgt",
    orthonormality_tol: float = 1e-6,
    check_orthonormal: bool = True,
) -> Tensor:
    r"""Compute the Fubini--Study metric from an orthonormal frame.

    - ``method="qgt"`` (default): real part of
      :func:`frame_quantum_geometric_tensor`. Guaranteed Hermitian PSD on any
      finite grid for transports with ``has_hilbert_space_lift=True``.
    - ``method="overlap"``: directional finite-difference overlap estimator.
      Not guaranteed positive semidefinite on finite grids; eigenvalues are
      never clipped.
    """
    if method == "qgt":
        return frame_quantum_geometric_tensor(
            frame,
            transport=transport,
            units=units,
            orthonormality_tol=orthonormality_tol,
            check_orthonormal=check_orthonormal,
        ).real()
    if method != "overlap":
        raise ValueError(f"method must be 'qgt' or 'overlap', got {method!r}.")
    _validate_units(units)
    data, k_space, orb_space, _tol = _validate_frame_inputs(
        frame,
        singular_tol=1e-14,
        on_singular="raise",
        orthonormality_tol=orthonormality_tol,
        fn_name="frame_fubini_study_metric",
        check_orthonormal=check_orthonormal,
    )
    canonical_indices, neighbors, _grid_shape, _momentum_dim = _momentum_mesh_indexing(
        k_space, device=data.device, require_diagonal=False
    )
    step_basis = _primitive_step_basis(k_space.extract(ReciprocalLattice))
    _eff_t, bound_t = _resolve_and_bind_topology_transport(
        transport, k_space, orb_space, device=data.device
    )
    u_canon = data[canonical_indices]
    return _overlap_fubini_study_metric(
        u_canon,
        canonical_indices,
        neighbors,
        step_basis,
        k_space,
        bound_t,
        units=units,
    )


def frame_berry_curvature(
    frame: Tensor,
    *,
    transport: TransportSpec = None,
    units: Literal["grid_step", "cartesian"] = "grid_step",
    orthonormality_tol: float = 1e-6,
    check_orthonormal: bool = True,
) -> Tensor:
    r"""Compute Berry curvature :math:`\Omega_{ij}=2\operatorname{Im}Q_{ij}` from a frame."""
    qgt = frame_quantum_geometric_tensor(
        frame,
        transport=transport,
        units=units,
        orthonormality_tol=orthonormality_tol,
        check_orthonormal=check_orthonormal,
    )
    return 2.0 * qgt.imag()


def frame_chern_number(
    frame: Tensor,
    *,
    transport: TransportSpec = None,
    singular_tol: float = 1e-14,
    on_singular: Literal["raise", "nan"] = "raise",
    orthonormality_tol: float = 1e-6,
) -> FrameFHSResult:
    """Compute the discrete 2D FHS Chern number directly from an orthonormal frame.

    Unlike :func:`chern_number`, this does not require a parent Hamiltonian or
    eigendecomposition. Link singularity is determined by the minimum overlap
    singular value ``sigma_min(M_{k, b}) < singular_tol``, while ``slogdet``
    provides link phases without determinant underflow at high band rank.
    When the frame or bound transport has no rigorous norm upper bound, every
    link is verified directly via chunked SVD.
    """
    data, k_space, orb_space, ortho_tol = _validate_frame_inputs(
        frame,
        singular_tol=singular_tol,
        on_singular=on_singular,
        orthonormality_tol=orthonormality_tol,
        fn_name="frame_chern_number",
    )
    canonical_indices, neighbors, _grid_shape, momentum_dim = _momentum_mesh_indexing(
        k_space, device=data.device, require_diagonal=False
    )
    if momentum_dim != 2:
        raise ValueError("frame_chern_number requires a two-dimensional momentum grid.")

    step_basis = _primitive_step_basis(k_space.extract(ReciprocalLattice))
    _eff_t, bound_t = _resolve_and_bind_topology_transport(
        transport, k_space, orb_space, device=data.device
    )
    u_canon = data[canonical_indices]
    n_band = int(u_canon.shape[-1])
    slack = _combined_fhs_slack(n_band, ortho_tol, bound_t, margin=1e-6)
    nb_x, nb_y = neighbors
    m_x = bound_t.overlap(
        u_canon,
        u_canon[nb_x],
        step_basis[:, 0],
        src_indices=canonical_indices,
        dst_indices=canonical_indices[nb_x],
    )
    m_y = bound_t.overlap(
        u_canon,
        u_canon[nb_y],
        step_basis[:, 1],
        src_indices=canonical_indices,
        dst_indices=canonical_indices[nb_y],
    )
    link_x, log_x, sing_x, min_sv_x = _fhs_links_from_overlaps(
        m_x, singular_tol=float(singular_tol), ortho_slack=slack
    )
    link_y, log_y, sing_y, min_sv_y = _fhs_links_from_overlaps(
        m_y, singular_tol=float(singular_tol), ortho_slack=slack
    )
    plaq_sing = sing_x | sing_y[nb_x] | sing_x[nb_y] | sing_y
    has_singular = bool((sing_x | sing_y).any())
    min_sv = min(min_sv_x, min_sv_y)
    min_logdet = float(min(float(log_x.min().item()), float(log_y.min().item())))

    if has_singular and on_singular == "raise":
        raise RuntimeError(
            "A neighboring subspace overlap is singular "
            f"(min sigma_min = {min_sv:.3e} < {float(singular_tol):.3e})."
        )

    plaq = link_x * link_y[nb_x] * link_x[nb_y].conj() * link_y.conj()
    canonical_flux = torch.angle(plaq)
    if has_singular:
        canonical_flux = torch.where(
            plaq_sing,
            torch.full_like(canonical_flux, float("nan")),
            canonical_flux,
        )
    ordered_flux = torch.empty_like(canonical_flux)
    ordered_flux[canonical_indices] = canonical_flux
    flux = Tensor(data=ordered_flux, dims=(k_space,))
    if has_singular:
        return {
            "chern": float("nan"),
            "nearest_integer": None,
            "berry_flux": flux,
            "min_link_singular_value": min_sv,
            "min_link_logabsdet": min_logdet,
            "has_singular_links": True,
        }
    chern = float((flux.data.sum() / (2.0 * torch.pi)).item())
    return {
        "chern": chern,
        "nearest_integer": int(np.rint(chern)),
        "berry_flux": flux,
        "min_link_singular_value": min_sv,
        "min_link_logabsdet": min_logdet,
        "has_singular_links": False,
    }


def slice_chern_numbers(
    frame: Tensor,
    *,
    axis: int = 2,
    transport: TransportSpec = None,
    singular_tol: float = 1e-14,
    on_singular: Literal["raise", "nan"] = "raise",
    orthonormality_tol: float = 1e-6,
    chunk_slices: int | None = None,
) -> SliceChernResult:
    """Compute FHS 2D slice Chern numbers across every fixed coordinate along ``axis``.

    For a 3D diagonal periodic mesh ``(N_0, N_1, N_2)`` and ``axis in {0, 1, 2}``,
    slices are indexed along ``axis`` with right-handed in-plane orientation
    ``plane_axes = ((axis + 1) % 3, (axis + 2) % 3)``. General sheared 3D
    periodic boundaries are not supported by this slicing routine. Note that
    numerical link singularity (``min_link_singular_value < singular_tol``) is
    distinct from physical band-gap closure; callers analyzing gapless 3D band
    structures should combine ``~singular_slices`` with a direct-gap screen
    before rounding slice invariants. Pass ``chunk_slices`` to control slice
    batching and bound temporary overlap memory (defaults to streaming one slice
    at a time).
    """
    if isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis!r}.")
    if chunk_slices is not None:
        if (
            isinstance(chunk_slices, bool)
            or not isinstance(chunk_slices, int)
            or chunk_slices < 1
        ):
            raise ValueError(
                f"chunk_slices must be a positive integer or None, got {chunk_slices!r}."
            )
    data, k_space, orb_space, ortho_tol = _validate_frame_inputs(
        frame,
        singular_tol=singular_tol,
        on_singular=on_singular,
        orthonormality_tol=orthonormality_tol,
        fn_name="slice_chern_numbers",
    )
    canonical_indices, _neighbors, grid_shape, momentum_dim = _momentum_mesh_indexing(
        k_space, device=data.device, require_diagonal=True
    )
    if momentum_dim != 3 or len(grid_shape) != 3:
        raise ValueError(
            "slice_chern_numbers requires a three-dimensional periodic grid."
        )

    step_basis = _primitive_step_basis(k_space.extract(ReciprocalLattice))
    _eff_t, bound_t = _resolve_and_bind_topology_transport(
        transport, k_space, orb_space, device=data.device
    )
    n0, n1, n2 = grid_shape
    a1, a2 = (axis + 1) % 3, (axis + 2) % 3
    n_band = int(data.shape[2])
    slack = _combined_fhs_slack(n_band, ortho_tol, bound_t, margin=1e-6)
    idx_slices = canonical_indices.reshape(n0, n1, n2).permute(axis, a1, a2)

    n_slices = int(idx_slices.shape[0])
    n_a1, n_a2 = int(idx_slices.shape[1]), int(idx_slices.shape[2])
    n_plane = n_a1 * n_a2
    step = 1 if chunk_slices is None else min(n_slices, chunk_slices)

    ang_slices = torch.empty(
        (n_slices, n_a1, n_a2), dtype=torch.float64, device=data.device
    )
    min_sv_per_slice = np.empty((n_slices,), dtype=np.float64)
    min_log_per_slice = np.empty((n_slices,), dtype=np.float64)
    slice_sing = np.zeros((n_slices,), dtype=bool)
    cherns = np.empty((n_slices,), dtype=np.float64)
    nearest: list[int | None] = []

    for s0 in range(0, n_slices, step):
        s1 = min(s0 + step, n_slices)
        src_idx = idx_slices[s0:s1]
        dst_1 = torch.roll(src_idx, -1, dims=1)
        dst_2 = torch.roll(src_idx, -1, dims=2)
        u_chunk = data[src_idx]
        if u_chunk.dtype != torch.complex128:
            u_chunk = u_chunk.to(dtype=torch.complex128)
        m_1 = bound_t.overlap(
            u_chunk,
            torch.roll(u_chunk, -1, dims=1),
            step_basis[:, a1],
            src_indices=src_idx,
            dst_indices=dst_1,
        )
        m_2 = bound_t.overlap(
            u_chunk,
            torch.roll(u_chunk, -1, dims=2),
            step_basis[:, a2],
            src_indices=src_idx,
            dst_indices=dst_2,
        )
        link_1, log_1 = torch.linalg.slogdet(m_1)
        link_2, log_2 = torch.linalg.slogdet(m_2)

        for offset in range(s1 - s0):
            s = s0 + offset
            mat_s = torch.cat(
                (
                    m_1[offset].reshape(-1, n_band, n_band),
                    m_2[offset].reshape(-1, n_band, n_band),
                ),
                dim=0,
            )
            log_s = torch.cat(
                (
                    log_1[offset].reshape(-1).to(dtype=torch.float64),
                    log_2[offset].reshape(-1).to(dtype=torch.float64),
                ),
                dim=0,
            )
            sing_s, sv_s = _singularity_and_min_sv_from_overlaps(
                mat_s, log_s, singular_tol=float(singular_tol), ortho_slack=slack
            )
            sing_1_s = sing_s[:n_plane].reshape(n_a1, n_a2)
            sing_2_s = sing_s[n_plane:].reshape(n_a1, n_a2)
            is_sing = bool((sing_1_s | sing_2_s).any().item())
            min_sv_per_slice[s] = sv_s
            min_log_per_slice[s] = float(
                torch.minimum(log_1[offset].amin(), log_2[offset].amin()).item()
            )
            slice_sing[s] = is_sing
            if is_sing and on_singular == "raise":
                raise RuntimeError(
                    f"Slice {s} along axis {axis} has a singular overlap "
                    f"(min sigma_min = {sv_s:.3e} < {float(singular_tol):.3e})."
                )

            plaq_s = (
                link_1[offset]
                * torch.roll(link_2[offset], -1, dims=0)
                * torch.roll(link_1[offset], -1, dims=1).conj()
                * link_2[offset].conj()
            )
            ang_s = torch.angle(plaq_s).to(dtype=torch.float64)
            if is_sing:
                plaq_sing_s = (
                    sing_1_s
                    | torch.roll(sing_2_s, -1, dims=0)
                    | torch.roll(sing_1_s, -1, dims=1)
                    | sing_2_s
                )
                ang_s = torch.where(
                    plaq_sing_s, torch.full_like(ang_s, float("nan")), ang_s
                )
                cherns[s] = float("nan")
                nearest.append(None)
            else:
                val = float((ang_s.sum() / (2.0 * torch.pi)).item())
                cherns[s] = val
                nearest.append(int(np.rint(val)))
            ang_slices[s] = ang_s

    inv_perm = [0, 0, 0]
    inv_perm[axis] = 0
    inv_perm[a1] = 1
    inv_perm[a2] = 2
    ang_canon = ang_slices.permute(*inv_perm).reshape(-1)
    ordered_flux = torch.empty_like(ang_canon)
    ordered_flux[canonical_indices] = ang_canon
    berry_flux = Tensor(data=ordered_flux, dims=(k_space,))

    return {
        "axis": int(axis),
        "plane_axes": (a1, a2),
        "grid_shape": (n0, n1, n2),
        "cherns": cherns,
        "nearest_integers": tuple(nearest),
        "berry_flux": berry_flux,
        "min_link_singular_value": min_sv_per_slice,
        "min_link_logabsdet": min_log_per_slice,
        "singular_slices": slice_sing,
        "canonical_order": canonical_indices.detach().cpu().numpy().astype(np.int64),
    }


@overload
def chern_number(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    gap_tolerance: float = 1e-8,
    *,
    method: Literal["fhs"] = "fhs",
    transport: TransportSpec = None,
) -> FHSResult: ...


@overload
def chern_number(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    gap_tolerance: float = 1e-8,
    *,
    method: Literal["qgt"],
    transport: TransportSpec = None,
) -> QGTResult: ...


def chern_number(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    gap_tolerance: float = 1e-8,
    *,
    method: Literal["fhs", "qgt"] = "fhs",
    transport: TransportSpec = None,
) -> FHSResult | QGTResult:
    r"""Compute the first Chern number of an occupied band subspace.

    The ``n_occupied`` lowest-energy eigenstates define an occupied bundle over
    a complete two-dimensional periodic momentum grid. Two numerical methods
    are available:

    - ``method="fhs"`` computes normalized determinant link variables between
      neighboring occupied subspaces and sums their oriented plaquette phases.
      This gauge-invariant Fukui--Hatsugai--Suzuki construction is the default
      and the recommended finite-grid topological invariant.
    - ``method="qgt"`` computes the projector quantum geometric tensor, takes
      \(\Omega_{xy}=2\operatorname{Im}Q_{xy}\), and evaluates
      \(C=(2\pi)^{-1}\sum_k\Omega_{xy}(k)\). It additionally returns all local
      quantum-geometric data.

    Parameters
    ----------
    bloch_hamiltonian : Tensor
        Rank-3 Hermitian [`Tensor`][qten.linalg.tensors.Tensor] with dims
        ``(MomentumSpace, HilbertSpace, HilbertSpace)``. The first data axis
        enumerates a complete two-dimensional reciprocal quotient; the last
        two axes are square Bloch-Hamiltonian matrices and are aligned onto
        a common Hilbert space.
    n_occupied : int | None, optional
        Number of lowest-energy bands defining the occupied subspace. It must
        lie strictly between zero and the total band count. Defaults to half
        the bands using integer division.
    gap_tolerance : float, optional
        Warning threshold for the minimum direct gap
        \(\min_k[E_{n_\mathrm{occupied}}(k)-
        E_{n_\mathrm{occupied}-1}(k)]\). A gap at or below this value emits a
        `RuntimeWarning`, because the occupied bundle is not
        isolated and its Chern number is not well-defined. Defaults to
        ``1e-8``.
    method : {"fhs", "qgt"}, optional
        Numerical construction. ``"fhs"`` uses discrete determinant link
        variables and is robustly quantized on a suitable finite mesh.
        ``"qgt"`` integrates central-finite-difference curvature and exposes
        local quantum geometry. Defaults to ``"fhs"``.

    Returns
    -------
    dict[str, Any]
        Result mapping. Both methods return:

        - ``"chern"``: raw floating-point Chern value.
        - ``"nearest_integer"``: nearest integer obtained with `numpy.rint`.
        - ``"direct_gap"``: minimum occupied-to-empty direct gap.

        For ``method="fhs"`` the mapping also contains ``"berry_flux"``, the
        oriented plaquette phase in radians as a labeled `Tensor` with dims
        ``(MomentumSpace,)`` and shape ``(N_k,)``. Momentum \(k\) labels the
        plaquette anchored at \(k\), and the order matches the input
        `MomentumSpace`.

        For ``method="qgt"`` the mapping instead contains labeled `Tensor`
        values: ``"quantum_geometric_tensor"`` and
        ``"fubini_study_metric"`` and ``"berry_curvature"`` all have shape
        ``(N_k, 2, 2)``. Each retains the input momentum space as its first
        dimension.

    Raises
    ------
    TypeError
        If the first tensor dimension is not a
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace], or either
        matrix dimension is not a `HilbertSpace`.
    ValueError
        If ``method`` is unsupported; the input is not a rank-3 square Bloch
        Hamiltonian; ``n_occupied`` is outside the valid range; the momentum
        space is not two-dimensional and periodic; or its points do not form a
        unique complete reciprocal quotient.
    RuntimeError
        For ``method="fhs"``, if a neighboring occupied-subspace overlap has
        determinant magnitude below ``1e-14``. This indicates a singular link;
        increasing the momentum-grid resolution may resolve it.

    Warns
    -----
    RuntimeWarning
        If the minimum direct gap is no larger than ``gap_tolerance``.

    Notes
    -----
    The FHS value satisfies

    \[
    C_\mathrm{FHS} = \frac{1}{2\pi}
    \sum_k \operatorname{Arg}\!\left[
      U_x(k)U_y(k+e_x)U_x(k+e_y)^*U_y(k)^*
    \right],
    \]

    where \(U_i(k)\) is the phase of the determinant of the occupied-subspace
    overlap between \(k\) and \(k+e_i\). Determinants make the formula
    invariant under arbitrary unitary changes of occupied-band basis.

    ``nearest_integer`` is a convenience diagnostic, not proof that the bundle
    is isolated or the mesh is sufficiently resolved. Inspect ``direct_gap``
    and, when necessary, repeat the calculation on finer momentum grids.

    The flux tensor is intentionally flat for every cell: its symbolic
    `MomentumSpace` dimension preserves labels without implying rectangular
    heatmap adjacency. This is especially important for sheared cells, whose
    quotient-representative order is not a rectangular Brillouin-zone heatmap.

    Examples
    --------
    Use the robust finite-grid method:

    ```python
    result = chern_number(hamiltonian, n_occupied=1)
    invariant = result["nearest_integer"]
    flux = result["berry_flux"]
    ```

    Request the differential-geometric decomposition:

    ```python
    geometry = chern_number(hamiltonian, n_occupied=1, method="qgt")
    metric = geometry["fubini_study_metric"]
    curvature = geometry["berry_curvature"]
    ```

    See Also
    --------
    [`quantum_geometric_tensor`][qten.topology.quantum_geometric_tensor]
        Gauge-invariant local quantum geometric tensor.
    [`fubini_study_metric`][qten.topology.fubini_study_metric]
        Metric part of the QGT.
    [`berry_curvature`][qten.topology.berry_curvature]
        Curvature part of the QGT.
    """
    if method == "fhs":
        return _discrete_chern_number(
            bloch_hamiltonian, n_occupied, gap_tolerance, transport=transport
        )
    if method != "qgt":
        raise ValueError("method must be 'fhs' or 'qgt'.")

    grid = _topology_grid(bloch_hamiltonian, n_occupied, gap_tolerance)
    if grid.momentum_dim != 2:
        raise ValueError("The first Chern number requires a two-dimensional grid.")
    qgt = _quantum_geometric_tensor_from_grid(
        grid, transport=transport, units="grid_step"
    )
    curvature = 2.0 * qgt.imag()
    chern = float(curvature.data[..., 0, 1].sum() / (2.0 * np.pi))
    return {
        "chern": chern,
        "nearest_integer": int(np.rint(chern)),
        "direct_gap": grid.direct_gap,
        "quantum_geometric_tensor": qgt,
        "fubini_study_metric": qgt.real(),
        "berry_curvature": curvature,
    }


__all__ = [
    "FHSResult",
    "FrameFHSResult",
    "QGTResult",
    "SliceChernResult",
    "berry_curvature",
    "chern_number",
    "frame_berry_curvature",
    "frame_chern_number",
    "frame_fubini_study_metric",
    "frame_quantum_geometric_tensor",
    "fubini_study_metric",
    "quantum_geometric_tensor",
    "slice_chern_numbers",
]
