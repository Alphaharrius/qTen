"""Symmetry diagnostics for quantum geometry, transport covariance, Berry curvature,
Wilson loops, symmetry eigenvalues, and topological consistency checks.

All routines accept Type I-IV :class:`~qten.pointgroups.magnetic.BoundMagneticAction`
objects, remain ``qten.Tensor``-first, and avoid ``MomentumSpace`` materialization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import sympy as sy
import torch

from ..geometries.spatials import ReciprocalLattice
from ..geometries.transport import (
    OrbitalEmbedding,
    ProjectedTransport,
    TransportSpec,
    resolve_transport,
)
from ..linalg._numerics import (
    require_finite_tensor,
    stable_polar_orthonormalize,
    validate_nonneg_finite,
)
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.tensors import Tensor
from ..pointgroups.corep import (
    CorepInfo,
    LittleGroupDecomposition,
    decompose_little_group_representation,
)
from ..linalg._validation import (
    align_bloch_frame as _align_bloch_frame_spaces,
    scalar_residual as _scalar_residual,
)
from ..pointgroups.action import BoundMagneticAction
from ..pointgroups.magnetic import classify_antiunitary_matrix
from ..symbolics import HilbertSpace, same_rays
from ..symbolics.state_space import IndexSpace, MomentumSpace
from .chern import frame_berry_curvature


def _align_frame(
    frame: Tensor[Any], action: BoundMagneticAction, label: str
) -> Tensor[Any]:
    return _align_bloch_frame_spaces(
        frame, action.momentum_space, action.orbital_space, label
    )


def _cartesian_rotations_and_taus(
    action: BoundMagneticAction,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    sg = action.canonical_space_group
    basis = sg.frame.basis
    basis_inv = sy.ImmutableDenseMatrix(sy.simplify(basis.inv()))
    b_np = np.array(
        [
            [float(complex(sy.N(basis[i, j], 30)).real) for j in range(sg.dim)]
            for i in range(sg.dim)
        ],
        dtype=np.float64,
    )
    r_carts: list[np.ndarray] = []
    tau_carts: list[np.ndarray] = []
    for g in range(sg.order):
        r_c_sy = sy.simplify(basis @ sg.operations[g].opr.g.irrep @ basis_inv)
        r_c = np.array(
            [
                [float(complex(sy.N(r_c_sy[i, j], 30)).real) for j in range(sg.dim)]
                for i in range(sg.dim)
            ],
            dtype=np.float64,
        )
        tau_dir = np.array(
            [
                float(complex(sy.N(sg.translations_exact[g][ax, 0], 30)).real)
                for ax in range(sg.dim)
            ],
            dtype=np.float64,
        )
        r_carts.append(r_c)
        tau_carts.append(b_np @ tau_dir)
    return r_carts, tau_carts


def _mesh_grid_and_step(
    k_space: MomentumSpace,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], dict[tuple[int, ...], int]]:
    q_mesh = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    recip = k_space.extract(ReciprocalLattice)
    lat = recip.lattice
    diag_periods = lat.diagonal_periods
    if diag_periods is None:
        raise ValueError(
            "Periodic grid diagnostics require a positive diagonal lattice boundary."
        )
    shape = tuple(int(p) for p in diag_periods)
    grid = np.rint(q_mesh * np.asarray(shape, dtype=np.float64)).astype(
        np.int64
    ) % np.asarray(shape, dtype=np.int64)
    lookup = {tuple(int(v) for v in row): idx for idx, row in enumerate(grid)}
    if len(lookup) != q_mesh.shape[0]:
        raise ValueError("Momentum mesh is not a complete uniform reciprocal grid.")
    recip_basis = np.array(recip.basis.evalf(), dtype=np.float64)
    return q_mesh, recip_basis, shape, lookup


# ---------------------------------------------------------------------------
# 1. Orbital Embedding & Projected Transport Covariance Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransportCovarianceReport:
    """Covariance verification report for :class:`OrbitalEmbedding` or :class:`ProjectedTransport`."""

    is_covariant: bool
    max_residual: float
    per_operation_residuals: tuple[float, ...]
    tol: float


def verify_orbital_embedding_covariance(
    embedding: OrbitalEmbedding,
    action: BoundMagneticAction,
    *,
    tol: float = 1e-8,
) -> TransportCovarianceReport:
    r"""Verify that ``embedding`` transforms covariantly under ``action`` (Types I-IV).

    Checks the exact Type-II parallel-transport identity for every primitive
    reciprocal step :math:`b` and every operation :math:`g \in G`:

    .. math::

        U_g^{II}(k)^\dagger \, T(g \cdot k, g \cdot b) \, U_g^{II}(k + b)
        = e^{-i (g \cdot b) \cdot \tau_{g,\mathrm{cart}}} \, T(k, b)^{(*\epsilon_g)}.
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    if not isinstance(embedding, OrbitalEmbedding):
        raise TypeError(
            f"embedding must be OrbitalEmbedding, got {type(embedding).__name__}."
        )
    k_space = action.momentum_space
    if not isinstance(k_space, MomentumSpace):
        raise TypeError("verify_orbital_embedding_covariance requires a MomentumSpace.")
    _q_mesh, recip_basis, shape, lookup = _mesh_grid_and_step(k_space)
    dim = len(shape)
    grid = np.rint(
        np.asarray(k_space.fractional_coords(), dtype=np.float64)
        * np.asarray(shape, dtype=np.float64)
    ).astype(np.int64) % np.asarray(shape, dtype=np.int64)

    bound_emb = embedding.bind(
        k_space, action.orbital_space, device=action._device, dtype=torch.complex128
    )
    r_carts, tau_carts = _cartesian_rotations_and_taus(action)
    eye_orb = torch.eye(
        action.orbital_space.dim, dtype=torch.complex128, device=action._device
    )

    # Probe primitive grid steps b_mu = G_mu / N_mu.
    b_vecs = [recip_basis[:, ax] / float(shape[ax]) for ax in range(dim)]
    dst_indices_list: list[torch.Tensor] = []
    for ax in range(dim):
        shifted = grid.copy()
        shifted[:, ax] = (shifted[:, ax] + 1) % shape[ax]
        dst = np.array(
            [lookup[tuple(int(v) for v in row)] for row in shifted], dtype=np.int64
        )
        dst_indices_list.append(
            torch.from_numpy(dst).to(device=action._device, dtype=torch.long)
        )

    n_orb = action.orbital_space.dim
    scale = math.sqrt(float(max(n_orb, 1)))
    per_op: list[float] = []
    for g in range(action.order):
        eps = action.operations[g].antiunitary
        sign = -1.0 if eps else 1.0
        r_c = r_carts[g]
        tau_c = tau_carts[g]
        u_g = action.sewing(g, convention="type_ii").data.to(
            device=action._device, dtype=torch.complex128
        )
        max_g = 0.0
        for ax, b_vec in enumerate(b_vecs):
            dst_idx = dst_indices_list[ax]
            b_img = sign * (r_c @ b_vec)
            # T(k, b) is diagonal exp(-i b . r) -> phases_for returns (1, n_orb)
            t_b = bound_emb.phases_for(
                b_vec.reshape(1, -1), dtype=torch.complex128, device=action._device
            )[0]
            t_b_img = bound_emb.phases_for(
                b_img.reshape(1, -1), dtype=torch.complex128, device=action._device
            )[0]
            # LHS: U_g(k)^H diag(t_b_img) U_g(k + b)
            u_dst = u_g.index_select(0, dst_idx)
            lhs = torch.matmul(u_g.mH, t_b_img.view(1, -1, 1) * u_dst)
            phase_tau = complex(np.exp(-1j * float(np.dot(b_img, tau_c))))
            t_rhs_diag = phase_tau * (t_b.conj() if eps else t_b)
            rhs = (t_rhs_diag.view(1, -1, 1) * eye_orb.unsqueeze(0)).expand_as(lhs)
            err = (
                float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").amax().item())
                / scale
            )
            max_g = max(max_g, err)
        per_op.append(max_g)

    max_res = max(per_op) if per_op else 0.0
    return TransportCovarianceReport(
        is_covariant=max_res <= tol_f,
        max_residual=max_res,
        per_operation_residuals=tuple(per_op),
        tol=tol_f,
    )


def verify_projected_transport_covariance(
    transport: ProjectedTransport,
    parent_action: BoundMagneticAction,
    *,
    tol: float = 1e-7,
) -> TransportCovarianceReport:
    r"""Verify that a :class:`ProjectedTransport` built from a :math:`G`-equivariant frame
    transforms covariantly under the induced sewings of ``parent_action``:

    .. math::

        B_g(k)^\dagger \, T_{\mathrm{proj}}(g \cdot k, g \cdot b) \, B_g(k + b)
        = e^{-i (g \cdot b) \cdot \tau_{g,\mathrm{cart}}} \, T_{\mathrm{proj}}(k, b)^{(*\epsilon_g)}.
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    if not isinstance(transport, ProjectedTransport):
        raise TypeError(
            f"transport must be ProjectedTransport, got {type(transport).__name__}."
        )
    k_space = parent_action.momentum_space
    if not isinstance(k_space, MomentumSpace):
        raise TypeError(
            "verify_projected_transport_covariance requires a MomentumSpace."
        )
    _q_mesh, recip_basis, shape, lookup = _mesh_grid_and_step(k_space)
    dim = len(shape)
    grid = np.rint(
        np.asarray(k_space.fractional_coords(), dtype=np.float64)
        * np.asarray(shape, dtype=np.float64)
    ).astype(np.int64) % np.asarray(shape, dtype=np.int64)

    frame_t = _align_frame(transport.isometry, parent_action, "transport.isometry")
    r_sub = int(frame_t.data.shape[-1])
    sub_space = frame_t.dims[2]
    bound_proj = transport.bind(
        k_space, sub_space, device=parent_action._device, dtype=torch.complex128
    )
    r_carts, tau_carts = _cartesian_rotations_and_taus(parent_action)
    sewings = [
        parent_action.induced_sewing(frame_t, g).data.to(
            device=parent_action._device, dtype=torch.complex128
        )
        for g in range(parent_action.order)
    ]

    n_k = k_space.dim
    src_all = torch.arange(n_k, dtype=torch.long, device=parent_action._device)
    eye_sub = (
        torch.eye(r_sub, dtype=torch.complex128, device=parent_action._device)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
    )
    b_vecs = [recip_basis[:, ax] / float(shape[ax]) for ax in range(dim)]
    dst_indices_list: list[torch.Tensor] = []
    for ax in range(dim):
        shifted = grid.copy()
        shifted[:, ax] = (shifted[:, ax] + 1) % shape[ax]
        dst = np.array(
            [lookup[tuple(int(v) for v in row)] for row in shifted], dtype=np.int64
        )
        dst_indices_list.append(
            torch.from_numpy(dst).to(device=parent_action._device, dtype=torch.long)
        )

    scale = math.sqrt(float(max(r_sub, 1)))
    per_op: list[float] = []
    for g in range(parent_action.order):
        eps = parent_action.operations[g].antiunitary
        sign = -1.0 if eps else 1.0
        r_c = r_carts[g]
        tau_c = tau_carts[g]
        b_g = sewings[g]
        kp = torch.from_numpy(parent_action.k_permutation(g).copy()).to(
            device=parent_action._device, dtype=torch.long
        )
        max_g = 0.0
        for ax, b_vec in enumerate(b_vecs):
            dst_idx = dst_indices_list[ax]
            b_img = sign * (r_c @ b_vec)
            dst_img = kp.index_select(0, dst_idx)
            # T_proj(k, b) = overlap(I, I; b, src=k, dst=k+b)
            t_kb = bound_proj.overlap(
                eye_sub, eye_sub, b_vec, src_indices=src_all, dst_indices=dst_idx
            )
            t_gkb = bound_proj.overlap(
                eye_sub, eye_sub, b_img, src_indices=kp, dst_indices=dst_img
            )
            lhs = torch.matmul(
                torch.matmul(b_g.mH, t_gkb), b_g.index_select(0, dst_idx)
            )
            phase_tau = complex(np.exp(-1j * float(np.dot(b_img, tau_c))))
            rhs = phase_tau * (t_kb.conj() if eps else t_kb)
            err = (
                float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").amax().item())
                / scale
            )
            max_g = max(max_g, err)
        per_op.append(max_g)

    max_res = max(per_op) if per_op else 0.0
    return TransportCovarianceReport(
        is_covariant=max_res <= tol_f,
        max_residual=max_res,
        per_operation_residuals=tuple(per_op),
        tol=tol_f,
    )


# ---------------------------------------------------------------------------
# 2. Berry Curvature Symmetry Diagnostics & Chern Selection Rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BerrySymmetryDiagnostics:
    """Symmetry audit of Cartesian Berry curvature 2-form :math:`\\Omega_{ij}(k)` under ``action``."""

    is_symmetric: bool
    max_residual: float
    relative_residual: float
    per_operation_residuals: tuple[float, ...]
    forbidden_planes: tuple[tuple[int, int], ...]
    plane_integrals: dict[tuple[int, int], float]
    forbidden_plane_violation: float
    berry_curvature: Tensor[Any]


def berry_curvature_symmetry_diagnostics(
    frame_or_curvature: Tensor[Any],
    action: BoundMagneticAction,
    *,
    transport: TransportSpec = None,
    tol: float = 1e-5,
    abs_tol: float = 1e-12,
    forbidden_tol: float | None = None,
) -> BerrySymmetryDiagnostics:
    r"""Verify Cartesian Berry curvature symmetry and Chern-plane selection rules under ``action``.

    Checks the dimension-independent 2-form transformation law for every
    :math:`g \in G` (Types I-IV):

    .. math::

        \Omega_{\mathrm{cart}}(g \cdot k)
        = (-1)^{\epsilon_g} \, R_{g,\mathrm{cart}} \, \Omega_{\mathrm{cart}}(k) \, R_{g,\mathrm{cart}}^T.

    Accepts either:
    - a Bloch frame with dims ``(MomentumSpace, HilbertSpace, band)`` whose
      orbital space spans the same rays as ``action.orbital_space`` (aligned
      automatically regardless of orbital permutation); or
    - a precomputed Cartesian Berry curvature with dims
      ``(MomentumSpace, IndexSpace(d), IndexSpace(d))``.

    ``tol`` bounds the scale-invariant relative residual
    ``max_residual / max_k ||Omega(k)||_F`` (with no ``1.0`` denominator floor).
    ``abs_tol`` treats vanishing numerical-noise curvatures with
    ``max_residual <= abs_tol`` as symmetric. ``forbidden_tol`` bounds the
    integrated flux on symmetry-forbidden planes (defaults to ``tol``).
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    abs_tol_f = validate_nonneg_finite(abs_tol, "abs_tol")
    forb_tol_f = (
        tol_f
        if forbidden_tol is None
        else validate_nonneg_finite(forbidden_tol, "forbidden_tol")
    )
    k_space = action.momentum_space
    if not isinstance(k_space, MomentumSpace):
        raise TypeError(
            "berry_curvature_symmetry_diagnostics requires a MomentumSpace."
        )
    dim = action.space_group.dim
    if dim < 2:
        raise ValueError(f"Berry curvature requires dim >= 2, got dim={dim}.")
    if frame_or_curvature.rank() != 3:
        raise ValueError(
            "berry_curvature_symmetry_diagnostics expects a rank-3 Tensor, "
            f"got rank {frame_or_curvature.rank()}."
        )
    require_finite_tensor(frame_or_curvature.data, "frame_or_curvature")

    # Distinguish Bloch frames (HilbertSpace orbital axis spanning action.orbital_space)
    # from precomputed Cartesian Berry curvature tensors (IndexSpace(d), IndexSpace(d)).
    dim1, dim2 = frame_or_curvature.dims[1], frame_or_curvature.dims[2]
    if isinstance(dim1, HilbertSpace):
        if not same_rays(dim1, action.orbital_space):
            raise ValueError(
                "frame orbital HilbertSpace must span the same rays as action.orbital_space."
            )
        frame_al = _align_frame(frame_or_curvature, action, "frame")
        curv_t = frame_berry_curvature(frame_al, transport=transport, units="cartesian")
    elif (
        isinstance(dim1, IndexSpace)
        and isinstance(dim2, IndexSpace)
        and int(frame_or_curvature.data.shape[1]) == dim
        and int(frame_or_curvature.data.shape[2]) == dim
    ):
        curv_t = frame_or_curvature
        if curv_t.dims[0] != k_space:
            curv_t = curv_t.align(0, k_space)
    else:
        raise ValueError(
            "berry_curvature_symmetry_diagnostics expects either a Bloch frame "
            "(MomentumSpace, HilbertSpace, band) or a Cartesian curvature tensor "
            f"(MomentumSpace, IndexSpace({dim}), IndexSpace({dim})), got dims "
            f"{tuple(type(d).__name__ for d in frame_or_curvature.dims)} with shape "
            f"{tuple(frame_or_curvature.data.shape)}."
        )

    require_finite_tensor(curv_t.data, "berry_curvature")
    if curv_t.data.is_complex():
        imag_max = (
            float(curv_t.data.imag.abs().amax().item())
            if curv_t.data.numel() > 0
            else 0.0
        )
        real_max = (
            float(curv_t.data.real.abs().amax().item())
            if curv_t.data.numel() > 0
            else 0.0
        )
        if imag_max > max(1e-12, 1e-8 * real_max):
            raise ValueError(
                f"Berry curvature must be real-valued, got max imaginary part {imag_max:.3e}."
            )
        omega = curv_t.data.real.detach().cpu().numpy().astype(np.float64)
    else:
        omega = curv_t.data.detach().cpu().numpy().astype(np.float64)  # (N_k, d, d)
    r_carts, _tau_carts = _cartesian_rotations_and_taus(action)

    per_op: list[float] = []
    for g in range(action.order):
        sign = -1.0 if action.operations[g].antiunitary else 1.0
        r_c = r_carts[g]
        kp = action.k_permutation(g)
        expected = sign * np.einsum("ij,kjl,ml->kim", r_c, omega, r_c)
        diff = omega[kp] - expected
        err = (
            float(np.max(np.linalg.norm(diff, axis=(-2, -1))))
            if omega.shape[0] > 0
            else 0.0
        )
        per_op.append(err)

    max_res = max(per_op) if per_op else 0.0
    scale = (
        float(np.max(np.linalg.norm(omega, axis=(-2, -1))))
        if omega.shape[0] > 0
        else 0.0
    )
    if scale == 0.0:
        rel_res = 0.0
    else:
        rel_res = max_res / scale

    # Compute exact group-averaged bivector survival to detect symmetry-forbidden Chern planes.
    # For each plane (i, j) with i < j, average E_{ij} = e_i e_j^T - e_j e_i^T over (-1)^eps R E R^T.
    forbidden: list[tuple[int, int]] = []
    plane_integrals: dict[tuple[int, int], float] = {}
    recip = k_space.extract(ReciprocalLattice)
    recip_basis = np.array(recip.basis.evalf(), dtype=np.float64)
    bz_vol = abs(float(np.linalg.det(recip_basis)))
    d_vol = bz_vol / float(max(omega.shape[0], 1))

    for i in range(dim):
        for j in range(i + 1, dim):
            e_ij = np.zeros((dim, dim), dtype=np.float64)
            e_ij[i, j] = 1.0
            e_ij[j, i] = -1.0
            avg_biv = np.zeros((dim, dim), dtype=np.float64)
            for g in range(action.order):
                sign = -1.0 if action.operations[g].antiunitary else 1.0
                r_c = r_carts[g]
                avg_biv += sign * (r_c @ e_ij @ r_c.T)
            avg_biv /= float(action.order)
            if float(np.linalg.norm(avg_biv)) < 1e-10:
                forbidden.append((i, j))
            # Integrated flux: in 2D, (1/(2pi)) * sum_k Omega_{01}(k) * (BZ area / N_k) = C_{01}.
            # In higher dim, average planar curvature integral normalized by 2pi.
            val = float(np.sum(omega[:, i, j]) * d_vol / (2.0 * math.pi))
            plane_integrals[(i, j)] = val

    forb_viol = max((abs(plane_integrals[p]) for p in forbidden), default=0.0)
    sym_ok = (max_res <= abs_tol_f) or (rel_res <= tol_f)
    is_sym = sym_ok and (forb_viol <= forb_tol_f)
    return BerrySymmetryDiagnostics(
        is_symmetric=is_sym,
        max_residual=max_res,
        relative_residual=rel_res,
        per_operation_residuals=tuple(per_op),
        forbidden_planes=tuple(forbidden),
        plane_integrals=plane_integrals,
        forbidden_plane_violation=forb_viol,
        berry_curvature=curv_t,
    )


# ---------------------------------------------------------------------------
# 3. Wilson Loop Symmetry Diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WilsonLoopSymmetryDiagnostics:
    """Hybrid Wannier charge center (Wilson loop) symmetry diagnostics along a reciprocal axis."""

    axis: int
    wcc: Tensor[Any]
    k_perp_coords: np.ndarray
    checked_operations: tuple[int, ...]
    per_operation_residuals: dict[int, float]
    max_residual: float
    is_symmetric: bool
    skipped_operations: tuple[int, ...] = ()
    uses_embedding: bool = False
    transport_covariant: bool = True


def _resolve_transport_embedding_provenance(
    eff_transport: Any,
    action: BoundMagneticAction,
    tol: float,
) -> tuple[bool, bool]:
    """Walk ``ProjectedTransport.parent`` chains to determine embedding provenance and covariance.

    Returns ``(uses_embedding, transport_covariant)`` where:
    - ``uses_embedding`` is ``True`` iff the root transport in the chain is an
      :class:`~qten.geometries.transport.OrbitalEmbedding`.
    - ``transport_covariant`` checks subspace covariance of any projected
      isometry operating on ``action``'s own momentum and orbital spaces.
    """
    cur = eff_transport
    seen: set[int] = set()
    transport_covariant = True
    while isinstance(cur, ProjectedTransport):
        obj_id = id(cur)
        if obj_id in seen:
            break
        seen.add(obj_id)
        iso = cur.isometry
        if (
            iso.rank() == 3
            and isinstance(iso.dims[0], MomentumSpace)
            and isinstance(iso.dims[1], HilbertSpace)
            and iso.dims[0].dim == action.momentum_space.dim
            and same_rays(iso.dims[1], action.orbital_space)
        ):
            try:
                iso_res = _scalar_residual(action.subspace_residual(iso))
                if not math.isfinite(iso_res) or iso_res > tol:
                    transport_covariant = False
            except (TypeError, ValueError):
                pass
        cur = cur.parent
    return isinstance(cur, OrbitalEmbedding), transport_covariant


def _circular_spectrum_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Minimum max-norm distance between two sorted WCC spectra modulo 1 (in (-0.5, 0.5])."""
    a_mod = np.sort(np.mod(a, 1.0))
    b_mod = np.sort(np.mod(b, 1.0))
    n = len(a_mod)
    if n == 0:
        return 0.0
    # Because both lists lie on the circle S^1, the optimal bijection is a cyclic shift!
    best = float("inf")
    for shift in range(n):
        b_rot = np.roll(b_mod, shift)
        diffs = np.abs(np.mod(a_mod - b_rot + 0.5, 1.0) - 0.5)
        best = min(best, float(np.max(diffs)))
    return best


def wilson_loop_symmetry_diagnostics(
    frame: Tensor[Any],
    action: BoundMagneticAction,
    axis: int = 0,
    *,
    transport: TransportSpec = None,
    tol: float = 1e-5,
) -> WilsonLoopSymmetryDiagnostics:
    r"""Compute hybrid Wannier charge centers (Wilson loop eigenphases) along ``axis``
    and check their symmetry under all axis-preserving / axis-reversing operations in ``action``.

    For every operation :math:`g = \{R_g \mid \tau_g\} \in G` whose real-space
    action maps coordinate ``axis`` into :math:`\sigma_g x_{\mathrm{axis}} + \tau_{g,\mathrm{axis}}`
    (:math:`\sigma_g \in \{+1, -1\}` without mixing perpendicular coordinates),
    verifies that the sorted WCC spectrum satisfies

    .. math::

        \{x_n(g \cdot k_\perp)\} \equiv \{\sigma_g x_n(k_\perp) + \tau_{g,\mathrm{axis}} \pmod 1\}
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    frame_al = _align_frame(frame, action, "frame")
    k_space = action.momentum_space
    if not isinstance(k_space, MomentumSpace):
        raise TypeError("wilson_loop_symmetry_diagnostics requires a MomentumSpace.")
    q_mesh, recip_basis, shape, lookup = _mesh_grid_and_step(k_space)
    dim = len(shape)
    ax = int(axis)
    if ax < 0 or ax >= dim:
        raise ValueError(f"axis must be in [0, {dim}), got {axis}.")

    n_par = shape[ax]
    perp_axes = tuple(i for i in range(dim) if i != ax)
    perp_shape = tuple(shape[i] for i in perp_axes)
    n_perp = int(math.prod(perp_shape)) if perp_shape else 1
    rank = int(frame_al.data.shape[-1])
    device = action._device

    w_data = stable_polar_orthonormalize(
        frame_al.data.to(device=device, dtype=torch.complex128),
        min_sv=1e-12,
        label="frame",
    )
    eff_transport = resolve_transport(transport, action.orbital_space)
    bound_t = eff_transport.bind(
        k_space, action.orbital_space, device=device, dtype=torch.complex128
    )
    uses_embedding, transport_covariant = _resolve_transport_embedding_provenance(
        eff_transport, action, tol_f
    )

    b_step = recip_basis[:, ax] / float(n_par)

    # Enumerate every perpendicular base point k_perp in lexicographic grid order.
    perp_tuples = list(np.ndindex(*perp_shape)) if perp_shape else [()]
    perp_lookup = {pt: idx for idx, pt in enumerate(perp_tuples)}
    k_perp_coords = np.zeros((n_perp, max(dim - 1, 0)), dtype=np.float64)
    wcc_arr = np.zeros((n_perp, rank), dtype=np.float64)

    for p_idx, p_grid in enumerate(perp_tuples):
        for j_p, pa in enumerate(perp_axes):
            k_perp_coords[p_idx, j_p] = float(p_grid[j_p]) / float(shape[pa])

        # Gather Wilson loop chain k_0, k_1, ..., k_{n_par - 1} -> k_0 along axis.
        chain: list[int] = []
        for step_i in range(n_par):
            full_pt = [0] * dim
            full_pt[ax] = step_i
            for j_p, pa in enumerate(perp_axes):
                full_pt[pa] = p_grid[j_p]
            chain.append(lookup[tuple(full_pt)])

        wilson = torch.eye(rank, dtype=torch.complex128, device=device)
        for step_i in range(n_par):
            src_k = chain[step_i]
            dst_k = chain[(step_i + 1) % n_par]
            src_t = torch.tensor([src_k], dtype=torch.long, device=device)
            dst_t = torch.tensor([dst_k], dtype=torch.long, device=device)
            ov = bound_t.overlap(
                w_data[src_t],
                w_data[dst_t],
                b_step,
                src_indices=src_t,
                dst_indices=dst_t,
            )[0]
            # Unitarize link overlap via polar factor for gauge-invariant Wilson eigenvalues.
            ov_u = stable_polar_orthonormalize(ov, min_sv=1e-12, label="wilson_link")
            wilson = wilson @ ov_u

        eigs = batched_cpu_linalg(torch.linalg.eigvals, wilson)
        # Convention: W = prod <u_k | u_{k+b}> ~ exp(-i sum A_k dk) = exp(-2 pi i x_WCC),
        # so x_WCC = -Arg(lambda) / (2 pi) in (-0.5, 0.5]!
        phases = -np.angle(eigs.detach().cpu().numpy()) / (2.0 * math.pi)
        phases = np.mod(phases + 0.5, 1.0) - 0.5
        wcc_arr[p_idx] = np.sort(phases)

    # Check every operation g whose real-space row R_g[ax, :] = sigma_g * e_ax^T
    # (and whose reciprocal action preserves the k_perp fiber, i.e. R_g[:, ax] = sigma_g * e_ax).
    sg = action.canonical_space_group
    checked_ops: list[int] = []
    skipped_ops: list[int] = []
    per_op_res: dict[int, float] = {}
    grid_all = np.rint(q_mesh * np.asarray(shape, dtype=np.float64)).astype(
        np.int64
    ) % np.asarray(shape, dtype=np.int64)

    for g in range(sg.order):
        r_int = sg.direct_matrices[g]
        row_ok = (
            all(int(r_int[ax, j]) == 0 for j in range(dim) if j != ax)
            and abs(int(r_int[ax, ax])) == 1
        )
        col_ok = all(int(r_int[i, ax]) == 0 for i in range(dim) if i != ax)
        if not (row_ok and col_ok):
            continue
        sigma_g = int(r_int[ax, ax])
        tau_raw = float(complex(sy.N(sg.translations_exact[g][ax, 0], 30)).real)
        tau_ax = tau_raw if uses_embedding else 0.0
        # If root transport is PeriodicTransport (no orbital positions) and tau_ax
        # has a nonzero fractional translation, this nonsymmorphic operation cannot
        # be verified: record it in skipped_operations and do not report full symmetry.
        if not uses_embedding and abs(tau_raw - round(tau_raw)) > 1e-9:
            skipped_ops.append(g)
            continue

        checked_ops.append(g)
        kp = action.k_permutation(g)
        max_g = 0.0
        for p_idx, p_grid in enumerate(perp_tuples):
            # Map base point (k_par=0, k_perp) under g to find destination k_perp'.
            full_pt = [0] * dim
            for j_p, pa in enumerate(perp_axes):
                full_pt[pa] = p_grid[j_p]
            k_src = lookup[tuple(full_pt)]
            k_dst = int(kp[k_src])
            dst_grid = grid_all[k_dst]
            dst_perp = tuple(int(dst_grid[pa]) for pa in perp_axes)
            dst_p_idx = perp_lookup[dst_perp]
            expected_spec = sigma_g * wcc_arr[p_idx] + tau_ax
            dist = _circular_spectrum_distance(wcc_arr[dst_p_idx], expected_spec)
            max_g = max(max_g, dist)
        per_op_res[g] = max_g

    max_res = max(per_op_res.values(), default=0.0)
    wcc_t = Tensor(
        data=torch.from_numpy(wcc_arr).to(
            device=frame.data.device, dtype=torch.float64
        ),
        dims=(IndexSpace.linear(n_perp), IndexSpace.linear(rank)),
    )
    is_sym = (max_res <= tol_f) and (len(skipped_ops) == 0) and transport_covariant
    return WilsonLoopSymmetryDiagnostics(
        axis=ax,
        wcc=wcc_t,
        k_perp_coords=k_perp_coords,
        checked_operations=tuple(checked_ops),
        per_operation_residuals=per_op_res,
        max_residual=max_res,
        is_symmetric=is_sym,
        skipped_operations=tuple(skipped_ops),
        uses_embedding=uses_embedding,
        transport_covariant=transport_covariant,
    )


# ---------------------------------------------------------------------------
# 4. Symmetry Eigenvalue Extraction & Topological Consistency Checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymmetryEigenvalueReport:
    """Symmetry eigenvalues, irrep decomposition, and antiunitary CorepInfo at one momentum ``k_index``."""

    k_index: int
    k_frac: np.ndarray
    unitary_eigenvalues: dict[int, np.ndarray]
    decomposition: LittleGroupDecomposition
    corep_infos: tuple[CorepInfo, ...]


def symmetry_eigenvalues(
    frame: Tensor[Any],
    action: BoundMagneticAction,
    k_index: int,
    *,
    elements: list[int] | tuple[int, ...] | None = None,
    tol: float = 1e-6,
) -> SymmetryEigenvalueReport:
    """Extract symmetry eigenvalues, irrep multiplicities, and corep info of ``frame`` at ``k_index``."""
    tol_f = validate_nonneg_finite(tol, "tol")
    frame_al = _align_frame(frame, action, "frame")
    lg = action.little_group(k_index)
    w_k = Tensor(
        data=frame_al.data[lg.k_index],
        dims=(action.orbital_space, frame_al.dims[2]),
    )
    decomp = decompose_little_group_representation(lg, w_k, tol=tol_f)
    u_mats = lg.subspace_representation(w_k, unitary_only=True, tol=max(tol_f, 1e-6))

    selected_local = (
        tuple(range(lg.n_unitary))
        if elements is None
        else tuple(
            loc
            for loc, g_idx in enumerate(lg.unitary_group_indices)
            if g_idx in set(int(e) for e in elements)
        )
    )
    eigs_map: dict[int, np.ndarray] = {}
    for loc in selected_local:
        g_idx = lg.unitary_group_indices[loc]
        vals = batched_cpu_linalg(
            torch.linalg.eigvals, u_mats[loc].data.to(dtype=torch.complex128)
        )
        arr = vals.detach().cpu().numpy()
        # Deterministic sort by phase angle.
        order_idx = np.argsort(np.angle(arr))
        arr_sorted = arr[order_idx].copy()
        arr_sorted.setflags(write=False)
        eigs_map[g_idx] = arr_sorted

    active_coreps = tuple(
        c_info
        for mult, c_info in zip(decomp.multiplicities, decomp.corep_infos, strict=True)
        if mult > 0
    )
    return SymmetryEigenvalueReport(
        k_index=lg.k_index,
        k_frac=lg.k_frac,
        unitary_eigenvalues=eigs_map,
        decomposition=decomp,
        corep_infos=active_coreps,
    )


@dataclass(frozen=True)
class TopologicalConsistencyReport:
    """Combined topological & magnetic symmetry consistency audit for an isolated Bloch bundle."""

    is_consistent: bool
    subspace_symmetry_residual: float
    berry_diagnostics: BerrySymmetryDiagnostics | None
    kramers_rank_consistent: bool
    kramers_violation_k_indices: tuple[int, ...]
    inversion_index: int | None
    trim_inversion_parities: dict[int, np.ndarray]
    fu_kane_applicable: bool
    fu_kane_reason: str
    fu_kane_parity_product: int | None


def topological_symmetry_consistency(
    frame: Tensor[Any],
    action: BoundMagneticAction,
    *,
    transport: TransportSpec = None,
    tol: float = 1e-5,
) -> TopologicalConsistencyReport:
    """Run a comprehensive symmetry-topology consistency audit on an isolated Bloch frame.

    Checks:
    1. Subspace equivariance residual under ``action`` (Types I-IV), strictly
       honoring the caller-supplied ``tol``.
    2. Berry curvature symmetry and Chern-plane selection rules (for ``dim >= 2``).
    3. Kramers even-rank consistency at every momentum where an antiunitary
       little-group element squares to ``-I`` on the orbital space.
    4. Fu-Kane inversion parity product, computed **only** when all physical
       prerequisites hold: occupied subspace is symmetric within ``tol``,
       pure time reversal with Kramers square ``Theta^2 = -I`` acts on the
       occupied subspace, true spatial inversion ``R_dir = -I_d`` with
       ``R_3 = -I_3`` (distinguishing 2D ``C_2z`` from spatial inversion) is
       present, all ``2^d`` TRIMs are covered on the mesh, full complex
       inversion eigenvalues at every TRIM lie within ``tol`` of ``+/- 1``,
       ``[I, Theta] = 0`` on the occupied subspace at every TRIM, and both
       ``+1`` and ``-1`` parity multiplicities at every TRIM are even.
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    frame_al = _align_frame(frame, action, "frame")
    rank = int(frame_al.data.shape[-1])
    sub_res = _scalar_residual(action.subspace_residual(frame_al))

    dim = action.space_group.dim
    berry_diag: BerrySymmetryDiagnostics | None = None
    if dim >= 2 and isinstance(action.momentum_space, MomentumSpace):
        berry_diag = berry_curvature_symmetry_diagnostics(
            frame_al, action, transport=transport, tol=tol_f
        )

    # Check Kramers even-rank condition at every k where an antiunitary element a in A_q has M M* = -I.
    kramers_bad: list[int] = []
    if action.space_group.antiunitary_indices and (rank % 2 != 0):
        n_k = int(action.momentum_space.dim)
        for k_i in range(n_k):
            for g in action.space_group.antiunitary_indices:
                if int(action.k_permutation(g)[k_i]) == k_i:
                    sq_info = action.classify_antiunitary_square(g, k_i)
                    if sq_info.classification == "kramers":
                        kramers_bad.append(k_i)
                        break
    kramers_ok = len(kramers_bad) == 0

    # Detect true unitary spatial inversion: R_dir == -I_d AND R_3 == -I_3 (if rotation3 present).
    # In 2D, C_2z has R_dir = -I_2 but R_3 = diag(-1, -1, +1) (det=+1), which is NOT spatial inversion.
    sg = action.canonical_space_group
    neg_eye = -np.eye(dim, dtype=np.int64)
    neg_eye3 = sy.ImmutableDenseMatrix(-sy.eye(3))
    inv_idx: int | None = None
    has_neg_eye_non_inv = False
    for g in sg.unitary_indices:
        if np.array_equal(sg.direct_matrices[g], neg_eye):
            rot3 = sg.operations[g].opr.g.rotation3
            if rot3 is None or sy.simplify(rot3 - neg_eye3) == sy.zeros(3, 3):
                inv_idx = g
                break
            has_neg_eye_non_inv = True

    trim_parities: dict[int, np.ndarray] = {}
    fu_kane_applicable = False
    fu_kane_reason = ""
    fu_kane_prod: int | None = None

    if inv_idx is not None:
        kp_inv = action.k_permutation(inv_idx)
        n_k = int(action.momentum_space.dim)
        b_inv_all = action.induced_sewing(frame_al, inv_idx).data.to(
            dtype=torch.complex128
        )
        for k_i in range(n_k):
            if int(kp_inv[k_i]) == k_i:
                vals = batched_cpu_linalg(torch.linalg.eigvals, b_inv_all[k_i])
                arr = vals.detach().cpu().numpy().astype(np.complex128, copy=True)
                # Deterministic sort by (real, imag) preserving full complex values (never truncating).
                order = np.lexsort((arr.imag, arr.real))
                arr_sorted = arr[order].copy()
                arr_sorted.setflags(write=False)
                trim_parities[k_i] = arr_sorted

    # Strictly validate all Fu-Kane applicability preconditions.
    tr_idx = sg.time_reversal_index
    eig_tol = max(tol_f, 1e-12)
    if sub_res > tol_f:
        fu_kane_reason = (
            f"subspace_not_symmetric (residual={sub_res:.3e} > tol={tol_f:.3e})"
        )
    elif tr_idx is None:
        fu_kane_reason = "no_pure_time_reversal_in_magnetic_space_group"
    elif inv_idx is None:
        fu_kane_reason = (
            "c2_rotation_is_not_3d_spatial_inversion"
            if has_neg_eye_non_inv
            else "no_spatial_inversion_in_magnetic_space_group"
        )
    elif rank <= 0 or rank % 2 != 0:
        fu_kane_reason = f"occupied_rank_must_be_positive_even (rank={rank})"
    elif len(trim_parities) != (1 << dim):
        fu_kane_reason = f"incomplete_trim_coverage (found {len(trim_parities)}, required {1 << dim})"
    else:
        # Verify at every TRIM:
        # (a) pure TR acts as Kramers (B_T B_T* = -I) on the occupied subspace,
        # (b) full complex inversion eigenvalues lie within eig_tol of +1 or -1,
        # (c) B_I commutes with antiunitary B_T (B_I B_T = B_T B_I*) so Kramers partners share parity,
        # (d) both +1 and -1 multiplicities are strictly even.
        b_inv_all = action.induced_sewing(frame_al, inv_idx).data.to(
            dtype=torch.complex128
        )
        b_tr_all = action.induced_sewing(frame_al, tr_idx).data.to(
            dtype=torch.complex128
        )
        kp_tr = action.k_permutation(tr_idx)
        sp_r = IndexSpace.linear(rank)
        scale_r = math.sqrt(float(rank))
        prod = 1
        reason_fail: str | None = None
        for k_i, eig_vals in trim_parities.items():
            if int(kp_tr[k_i]) != k_i:
                reason_fail = f"trim_k_index_{k_i}_not_fixed_by_time_reversal"
                break
            b_tr_k = b_tr_all[k_i]
            tr_info = classify_antiunitary_matrix(
                Tensor(data=b_tr_k, dims=(sp_r, sp_r)), tol=max(tol_f, 1e-8)
            )
            if tr_info.classification != "kramers" or tr_info.sign != -1:
                reason_fail = (
                    f"time_reversal_not_kramers_on_occupied_subspace_at_k={k_i} "
                    f"(classification={tr_info.classification!r})"
                )
                break
            b_inv_k = b_inv_all[k_i]
            comm_err = (
                float(
                    torch.linalg.matrix_norm(
                        b_inv_k @ b_tr_k - b_tr_k @ b_inv_k.conj(), ord="fro"
                    ).item()
                )
                / scale_r
            )
            if not math.isfinite(comm_err) or comm_err > max(tol_f, 1e-6):
                reason_fail = (
                    f"inversion_and_time_reversal_do_not_commute_at_k={k_i} "
                    f"(residual={comm_err:.3e})"
                )
                break
            n_plus = 0
            n_minus = 0
            for lam in eig_vals:
                if abs(lam - 1.0) <= eig_tol:
                    n_plus += 1
                elif abs(lam + 1.0) <= eig_tol:
                    n_minus += 1
                else:
                    reason_fail = f"non_real_or_non_involutory_inversion_eigenvalue_{lam!r}_at_k={k_i}"
                    break
            if reason_fail is not None:
                break
            if (n_plus % 2 != 0) or (n_minus % 2 != 0):
                reason_fail = (
                    f"odd_inversion_parity_multiplicity_at_k={k_i} "
                    f"(n_plus={n_plus}, n_minus={n_minus})"
                )
                break
            if (n_minus // 2) % 2 == 1:
                prod *= -1

        if reason_fail is None:
            fu_kane_applicable = True
            fu_kane_reason = "ok"
            fu_kane_prod = prod
        else:
            fu_kane_reason = reason_fail

    is_consistent = (
        sub_res <= tol_f
        and kramers_ok
        and (berry_diag is None or berry_diag.is_symmetric)
    )
    return TopologicalConsistencyReport(
        is_consistent=is_consistent,
        subspace_symmetry_residual=sub_res,
        berry_diagnostics=berry_diag,
        kramers_rank_consistent=kramers_ok,
        kramers_violation_k_indices=tuple(kramers_bad),
        inversion_index=inv_idx,
        trim_inversion_parities=trim_parities,
        fu_kane_applicable=fu_kane_applicable,
        fu_kane_reason=fu_kane_reason,
        fu_kane_parity_product=fu_kane_prod,
    )


__all__ = [
    "BerrySymmetryDiagnostics",
    "SymmetryEigenvalueReport",
    "TopologicalConsistencyReport",
    "TransportCovarianceReport",
    "WilsonLoopSymmetryDiagnostics",
    "berry_curvature_symmetry_diagnostics",
    "symmetry_eigenvalues",
    "topological_symmetry_consistency",
    "verify_orbital_embedding_covariance",
    "verify_projected_transport_covariance",
    "wilson_loop_symmetry_diagnostics",
]
