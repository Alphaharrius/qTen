"""Hard-subspace SMV and Grassmann disentanglement over arbitrary transports.

This internal module implements the shared reduced-space formulation for
minimizing the gauge-invariant spread functional

.. math::

    \\Omega_I(V) = r \\sum_{\\mathbf{b}} w_{\\mathbf{b}}
    - \\frac{1}{N_k} \\sum_{\\mathbf{k},\\mathbf{b}} w_{\\mathbf{b}}
      \\|Q(\\mathbf{k})^\\dagger T(\\mathbf{k},\\mathbf{b})
        Q(\\mathbf{k}+\\mathbf{b})\\|_F^2

over subspaces :math:`\\operatorname{col}(Q(\\mathbf{k})) \\subseteq
\\operatorname{col}(F(\\mathbf{k}))` that optionally preserve a uniform-rank
frozen subspace :math:`F_f(\\mathbf{k}) \\subseteq \\operatorname{col}(Q(\\mathbf{k}))`.

All gradient norms and Armijo directional derivatives use the normalized
product-Grassmann inner product

.. math::

    \\langle X, Y \\rangle_{\\mathrm{avg}}
    = \\frac{1}{N_k} \\sum_{\\mathbf{k}} \\operatorname{Re}\\operatorname{Tr}(X_k^\\dagger Y_k)

so the Riemannian gradient is :math:`G_k = -2 (I - V_k V_k^\\dagger) M_k^{\\mathrm{tot}} V_k`
with no implicit :math:`1/N_k` scaling distortion.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, TypedDict

import numpy as np
import torch

from .geometries.transport import (
    BoundGeometryTransport,
    GeometryTransport,
    OrbitalEmbedding,
    PeriodicTransport,
    ProjectedTransport,
    TransportSpec,
    resolve_transport,
)
from ._stencil import (
    NeighborStencil as NeighborStencil,
    _as_square_matrix as _as_square_matrix,
    _freeze_array as _freeze_array,
    _gram_components as _gram_components,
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
from .linalg._parallel import batched_cpu_linalg
from .linalg._numerics import div_real_scalar as _div_real_scalar
from .linalg._validation import require_finite_batch as _require_finite_batch
from .linalg.complement import orthogonal_complement
from .linalg.tensors import Tensor
from .symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    same_rays,
)

_ARMIJO_C = 1e-4
_RETRACT_MIN_EIG = 1e-14
_BACKTRACK_GROWTH = 1.25
_BACKTRACK_SHRINK = 0.5
_ROLLBACK_REL_TOL = 1e-12

StopReason = Literal[
    "grad_tol",
    "relative_drop",
    "stalled",
    "max_iters",
    "line_search_failed",
    "no_free_dimensions",
    "preconditioner_null",
    "non_descent_direction",
]


class DisentangleResult(TypedDict):
    """Structured result returned by :func:`disentangle_subspace`."""

    subspace: Tensor
    omega_i_before: float
    omega_i_after: float
    omega_i_history: tuple[float, ...]
    changed: bool
    converged: bool
    rolled_back: bool
    stop_reason: StopReason
    attempted_steps: int
    accepted_steps: int
    last_accepted_step: float | None
    preconditioner_scale: float | None
    normalized_last_accepted_step: float | None
    final_grad_norm: float
    preconditioned_grad_norm: float | None
    directional_derivative: float | None
    normalized_preconditioned_grad_norm: float
    normalized_directional_derivative: float
    preconditioner_null: bool
    encountered_preconditioner_null: bool
    representation: Literal["primal", "complement"]
    max_orth_error: float
    max_outer_leakage: float
    max_frozen_leakage: float


def _validate_positive_int(val: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}.")
    low = 0 if allow_zero else 1
    if val < low:
        raise ValueError(f"{name} must be >= {low}, got {val}.")
    return int(val)


def _validate_real_scalar(
    val: Any,
    name: str,
    *,
    allow_zero: bool = False,
    upper: float | None = None,
    inclusive_upper: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{name} must be >= 0, got {val!r}.")
    elif fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}.")
    if upper is not None:
        if inclusive_upper and fval > upper:
            raise ValueError(f"{name} must be <= {upper}, got {val!r}.")
        if not inclusive_upper and fval >= upper:
            raise ValueError(f"{name} must be < {upper}, got {val!r}.")
    return fval


def _transport_intrinsic_dtype(transport: GeometryTransport | None) -> torch.dtype | None:
    if isinstance(transport, ProjectedTransport):
        cur = transport.isometry.data.dtype
        parent_dt = _transport_intrinsic_dtype(transport.parent)
        if parent_dt is not None:
            return torch.promote_types(cur, parent_dt)
        return cur
    return None


def _resolve_output_dtype(
    promoted: torch.dtype,
    *,
    need_complex: bool,
) -> torch.dtype:
    if need_complex:
        if promoted in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
            return torch.complex64
        return torch.complex128
    if promoted.is_floating_point:
        return promoted
    return torch.float64


def _change_tolerance(out_dtype: torch.dtype) -> float:
    if out_dtype in (torch.float16, torch.bfloat16):
        return 1e-3
    if out_dtype in (torch.float32, torch.complex64):
        return 1e-5
    return 1e-12


def _finite_or_none(val: float) -> float | None:
    """Return finite float (normalizing -0.0 to 0.0), or None if non-finite."""
    if not math.isfinite(val):
        return None
    return 0.0 if val == 0.0 else float(val)


def _scatter_add_0(buf: torch.Tensor, idx: torch.Tensor, vals: torch.Tensor) -> None:
    """Accumulate ``vals[m]`` into ``buf[idx[m]]`` safely for real and complex dtypes."""
    if buf.is_complex():
        v = vals if vals.stride(-1) == 1 else vals.contiguous()
        torch.view_as_real(buf).index_add_(0, idx, torch.view_as_real(v))
    else:
        buf.index_add_(0, idx, vals)


def _transport_overlap(
    bound_transport: BoundGeometryTransport | None,
    eb_b: torch.Tensor | None,
    left: torch.Tensor,
    right: torch.Tensor,
    b_vec: np.ndarray,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute ``left^H T(src, b) right`` using bound transport or legacy phase array."""
    if bound_transport is not None:
        return bound_transport.overlap(
            left,
            right,
            b_vec,
            src_indices=src_idx,
            dst_indices=dst_idx,
        )
    if eb_b is not None:
        right = right * eb_b.unsqueeze(0).unsqueeze(-1)
    return torch.matmul(left.mH, right)


def _chunk_ranges(n_k: int, chunk_k: int | None) -> range:
    step = n_k if chunk_k is None else chunk_k
    return range(0, n_k, step)


def _check_batch_finite(data: torch.Tensor, label: str, chunk_k: int | None) -> None:
    _require_finite_batch(data, label, chunk_k=chunk_k)


def _max_gram_orth_error(
    data: torch.Tensor,
    work_dtype: torch.dtype,
    chunk_k: int | None,
) -> float:
    n_k, _n_orb, n_col = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
    if n_k == 0 or n_col == 0:
        return 0.0
    ident = torch.eye(n_col, dtype=work_dtype, device=data.device)
    step = n_k if chunk_k is None else chunk_k
    max_err = 0.0
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        x = data[k0:k1].to(dtype=work_dtype)
        diff = torch.matmul(x.mH, x) - ident
        errs = torch.linalg.matrix_norm(diff, ord="fro")
        cur = float(errs.amax().item())
        if not math.isfinite(cur):
            return float("inf")
        if cur > max_err:
            max_err = cur
    return max_err


def _max_containment_leakage(
    sub: torch.Tensor,
    ambient: torch.Tensor,
    work_dtype: torch.dtype,
    chunk_k: int | None,
) -> float:
    """Return ``max_k ||sub - ambient (ambient^H sub)||_F`` in ``work_dtype``."""
    n_k, _n_orb, n_sub = int(sub.shape[0]), int(sub.shape[1]), int(sub.shape[2])
    if n_k == 0 or n_sub == 0:
        return 0.0
    step = n_k if chunk_k is None else chunk_k
    max_err = 0.0
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        s_c = sub[k0:k1].to(dtype=work_dtype)
        a_c = ambient[k0:k1].to(dtype=work_dtype)
        resid = s_c - torch.matmul(a_c, torch.matmul(a_c.mH, s_c))
        errs = torch.linalg.matrix_norm(resid, ord="fro")
        cur = float(errs.amax().item())
        if not math.isfinite(cur):
            return float("inf")
        if cur > max_err:
            max_err = cur
    return max_err


def _max_projector_distance(
    q_a: torch.Tensor,
    q_b: torch.Tensor,
    work_dtype: torch.dtype,
    chunk_k: int | None,
) -> float:
    """Return ``max_k ||P_a - P_b||_F`` for equal-rank orthonormal frames without forming ``P``."""
    # For equal-rank orthonormal frames Q_a, Q_b:
    # ||Q_a Q_a^H - Q_b Q_b^H||_F^2 = 2 ||(I - Q_b Q_b^H) Q_a||_F^2
    return math.sqrt(2.0) * _max_containment_leakage(q_a, q_b, work_dtype, chunk_k)


def _rms_projector_displacement(
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    chunk_k: int | None,
) -> float:
    """Return ``sqrt(mean_k ||P_a - P_b||_F^2)`` without forming ``(m, m)`` projectors."""
    n_k, _n_row, n_col = int(y_a.shape[0]), int(y_a.shape[1]), int(y_a.shape[2])
    if n_k == 0 or n_col == 0:
        return 0.0
    step = n_k if chunk_k is None else chunk_k
    acc = torch.zeros((), dtype=torch.float64, device=y_a.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        a_c = y_a[k0:k1]
        b_c = y_b[k0:k1]
        resid = a_c - torch.matmul(b_c, torch.matmul(b_c.mH, a_c))
        acc = acc + _frob_sq(resid)
    return math.sqrt(2.0 * float(acc.item()) / float(n_k))


def _eval_frame_spread(
    frame_work: torch.Tensor,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
) -> float:
    """Evaluate ``Omega_I`` directly on a full ``(N_k, N_orb, r)`` frame."""
    n_k = int(frame_work.shape[0])
    step = n_k if chunk_k is None else chunk_k
    ov_total = torch.zeros((), dtype=torch.float64, device=frame_work.device)
    for b_idx in range(int(weights.shape[0])):
        w_b = float(weights[b_idx])
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=frame_work.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            ov = _transport_overlap(
                bound_transport,
                eb_b,
                frame_work[src_idx],
                frame_work[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
            )
            ov_total = ov_total + w_b * _frob_sq(ov)
    return float(weight_sum * float(total_rank) - ov_total.item() / float(n_k))


def _grassmann_retract_polar(
    y: torch.Tensor,
    direction: torch.Tensor | None,
    step_size: float,
    chunk_k: int | None,
) -> torch.Tensor | None:
    """Polar (Lowdin) retraction on the product Grassmannian.

    Preserves exact column-gauge covariance ``polar(A R) = polar(A) R`` for any
    unitary ``R(k)``. Returns ``None`` when any Gram matrix becomes singular or
    non-finite (signaling backtracking line search to halve the step).
    """
    n_k, n_row, n_col = int(y.shape[0]), int(y.shape[1]), int(y.shape[2])
    if n_k == 0 or n_col == 0:
        return y.clone()
    out = torch.empty((n_k, n_row, n_col), dtype=y.dtype, device=y.device)
    step = n_k if chunk_k is None else chunk_k
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        trial = (
            y[k0:k1]
            if direction is None
            else (y[k0:k1] + step_size * direction[k0:k1])
        )
        gram = torch.matmul(trial.mH, trial)
        gram = 0.5 * (gram + gram.mH)
        if not bool(torch.isfinite(gram).all().item()):
            return None
        ev, vec = batched_cpu_linalg(torch.linalg.eigh, gram)
        if not bool(torch.isfinite(ev).all().item()):
            return None
        if float(ev[..., 0].amin().item()) <= _RETRACT_MIN_EIG:
            return None
        tv = torch.matmul(trial, vec)
        tv.mul_(torch.rsqrt(ev).unsqueeze(-2))
        out[k0:k1] = torch.matmul(tv, vec.mH)
    return out


def _frob_sq(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_complex():
        return tensor.real.square().sum() + tensor.imag.square().sum()
    return tensor.square().sum()


def _precompute_frozen_frozen_overlap(
    f_frz: torch.Tensor,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    chunk_k: int | None,
) -> float:
    n_k = int(f_frz.shape[0])
    step = n_k if chunk_k is None else chunk_k
    acc = torch.zeros((), dtype=torch.float64, device=f_frz.device)
    for b_idx in range(int(weights.shape[0])):
        w_b = float(weights[b_idx])
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=f_frz.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            ov = _transport_overlap(
                bound_transport,
                eb_b,
                f_frz[src_idx],
                f_frz[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
            )
            acc = acc + w_b * _frob_sq(ov)
    return float(acc.item())


def _precompute_frozen_operator(
    f_free: torch.Tensor,
    f_frz: torch.Tensor,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    chunk_k: int | None,
) -> torch.Tensor:
    """Precompute Hermitian ``B_frz(k)`` from frozen-free directed edges."""
    n_k, m_free = int(f_free.shape[0]), int(f_free.shape[2])
    step = n_k if chunk_k is None else chunk_k
    b_frz = torch.zeros((n_k, m_free, m_free), dtype=f_free.dtype, device=f_free.device)
    for b_idx in range(int(weights.shape[0])):
        w_b = float(weights[b_idx])
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=f_free.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            a_of = _transport_overlap(
                bound_transport,
                eb_b,
                f_free[src_idx],
                f_frz[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
            )
            b_frz[k0:k1].add_(torch.matmul(a_of, a_of.mH), alpha=w_b)
            a_fo = _transport_overlap(
                bound_transport,
                eb_b,
                f_frz[src_idx],
                f_free[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
            )
            _scatter_add_0(b_frz, dst_idx, w_b * torch.matmul(a_fo.mH, a_fo))
    b_frz = 0.5 * (b_frz + b_frz.mH)
    return b_frz


def _eval_omega_only(
    y: torch.Tensor,
    f_free: torch.Tensor,
    f_frz: torch.Tensor | None,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
) -> float:
    """Evaluate ``Omega_I`` for a feasible free frame ``y`` with minimal memory."""
    n_k = int(y.shape[0])
    step = n_k if chunk_k is None else chunk_k
    ov_total = torch.zeros((), dtype=torch.float64, device=y.device)
    for b_idx in range(int(weights.shape[0])):
        w_b = float(weights[b_idx])
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=y.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            x_src = torch.matmul(f_free[src_idx], y[src_idx])
            x_dst = torch.matmul(f_free[dst_idx], y[dst_idx])
            if f_frz is not None:
                q_src = torch.cat((f_frz[src_idx], x_src), dim=-1)
                q_dst = torch.cat((f_frz[dst_idx], x_dst), dim=-1)
            else:
                q_src = x_src
                q_dst = x_dst
            ov = _transport_overlap(
                bound_transport,
                eb_b,
                q_src,
                q_dst,
                b_vec,
                src_idx,
                dst_idx,
            )
            ov_total = ov_total + w_b * _frob_sq(ov)
    return float(weight_sum * float(total_rank) - ov_total.item() / float(n_k))


def _eval_omega_and_grad(
    y: torch.Tensor,
    f_free: torch.Tensor,
    f_frz: torch.Tensor | None,
    e_ff: float,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
) -> tuple[float, torch.Tensor, float]:
    """Evaluate exact ``(omega_i, grad_g, grad_norm)`` using directed two-sided links.

    Computes ``M_tot @ Y`` directly without allocating ``(N_k, m_free, m_free)``
    matrices, using every directed edge ``i -> j`` independently (safe for
    non-centrosymmetric stencils, self-loops, ``N_mu = 2`` duplicate targets,
    and non-unitary projected transports).
    """
    n_k = int(y.shape[0])
    step = n_k if chunk_k is None else chunk_k
    mv = torch.zeros_like(y)
    ov_free_quad = torch.zeros((), dtype=torch.float64, device=y.device)
    ov_lin = torch.zeros((), dtype=torch.float64, device=y.device)

    for b_idx in range(int(weights.shape[0])):
        w_b = float(weights[b_idx])
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=y.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            ff_src = f_free[src_idx]
            ff_dst = f_free[dst_idx]
            y_src = y[src_idx]
            y_dst = y[dst_idx]
            x_src = torch.matmul(ff_src, y_src)
            x_dst = torch.matmul(ff_dst, y_dst)

            # Outgoing free-free edge i -> j: S_ij C_j S_ij^H Y_i
            a_out = _transport_overlap(
                bound_transport, eb_b, ff_src, x_dst, b_vec, src_idx, dst_idx
            )
            ov_blk = torch.matmul(y_src.mH, a_out)
            ov_free_quad = ov_free_quad + w_b * _frob_sq(ov_blk)
            mv[k0:k1].add_(torch.matmul(a_out, ov_blk.mH), alpha=w_b)

            # Incoming free-free edge i -> j: S_ij^H C_i S_ij Y_j
            a_in = _transport_overlap(
                bound_transport, eb_b, x_src, ff_dst, b_vec, src_idx, dst_idx
            ).mH
            _scatter_add_0(
                mv,
                dst_idx,
                w_b * torch.matmul(a_in, torch.matmul(a_in.mH, y_dst)),
            )

            if f_frz is not None:
                # Outgoing free-frozen: A_of A_of^H Y_i
                a_of = _transport_overlap(
                    bound_transport,
                    eb_b,
                    ff_src,
                    f_frz[dst_idx],
                    b_vec,
                    src_idx,
                    dst_idx,
                )
                t_of = torch.matmul(a_of.mH, y_src)
                ov_lin = ov_lin + w_b * _frob_sq(t_of)
                mv[k0:k1].add_(torch.matmul(a_of, t_of), alpha=w_b)

                # Incoming frozen-free: A_fo^H A_fo Y_j
                a_fo = _transport_overlap(
                    bound_transport,
                    eb_b,
                    f_frz[src_idx],
                    ff_dst,
                    b_vec,
                    src_idx,
                    dst_idx,
                )
                t_fo = torch.matmul(a_fo, y_dst)
                ov_lin = ov_lin + w_b * _frob_sq(t_fo)
                _scatter_add_0(mv, dst_idx, w_b * torch.matmul(a_fo.mH, t_fo))

    omega_i = float(
        weight_sum * float(total_rank)
        - (e_ff + float(ov_lin.item()) + float(ov_free_quad.item())) / float(n_k)
    )
    grad = torch.empty_like(y)
    gn_sq = torch.zeros((), dtype=torch.float64, device=y.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        y_c = y[k0:k1]
        mv_c = mv[k0:k1]
        g_c = -2.0 * (mv_c - torch.matmul(y_c, torch.matmul(y_c.mH, mv_c)))
        grad[k0:k1] = g_c
        gn_sq = gn_sq + _frob_sq(g_c)
    grad_norm = math.sqrt(float(gn_sq.item()) / float(n_k))
    return omega_i, grad, grad_norm


def _eval_m_tot_and_omega(
    y: torch.Tensor,
    f_free: torch.Tensor,
    b_frz: torch.Tensor | None,
    e_ff: float,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
) -> tuple[torch.Tensor, float, float]:
    """Assemble full Hermitian ``M_tot(k)`` for fixed-point updates and exact metrics."""
    n_k, m_free = int(y.shape[0]), int(y.shape[1])
    step = n_k if chunk_k is None else chunk_k
    m_free_op = torch.zeros((n_k, m_free, m_free), dtype=y.dtype, device=y.device)

    for b_idx in range(int(weights.shape[0])):
        w_b = float(weights[b_idx])
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=y.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            ff_src = f_free[src_idx]
            ff_dst = f_free[dst_idx]
            x_src = torch.matmul(ff_src, y[src_idx])
            x_dst = torch.matmul(ff_dst, y[dst_idx])

            a_out = _transport_overlap(
                bound_transport, eb_b, ff_src, x_dst, b_vec, src_idx, dst_idx
            )
            m_free_op[k0:k1].add_(torch.matmul(a_out, a_out.mH), alpha=w_b)

            a_in = _transport_overlap(
                bound_transport, eb_b, x_src, ff_dst, b_vec, src_idx, dst_idx
            ).mH
            _scatter_add_0(m_free_op, dst_idx, w_b * torch.matmul(a_in, a_in.mH))

    m_free_op = 0.5 * (m_free_op + m_free_op.mH)

    ov_free_quad = torch.zeros((), dtype=torch.float64, device=y.device)
    ov_lin = torch.zeros((), dtype=torch.float64, device=y.device)
    gn_sq = torch.zeros((), dtype=torch.float64, device=y.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        y_c = y[k0:k1]
        mf_c = torch.matmul(m_free_op[k0:k1], y_c)
        ov_free_quad = ov_free_quad + (y_c.conj() * mf_c).real.sum()
        if b_frz is not None:
            bf_c = torch.matmul(b_frz[k0:k1], y_c)
            ov_lin = ov_lin + (y_c.conj() * bf_c).real.sum()
            mv_c = mf_c + bf_c
        else:
            mv_c = mf_c
        g_c = -2.0 * (mv_c - torch.matmul(y_c, torch.matmul(y_c.mH, mv_c)))
        gn_sq = gn_sq + _frob_sq(g_c)

    if b_frz is not None:
        m_free_op.add_(b_frz)
        m_tot = 0.5 * (m_free_op + m_free_op.mH)
    else:
        m_tot = m_free_op

    # Note: m_free_op sums outgoing + incoming so sum_k Tr(C M_free_op) = 2 * ov_free_quad_edges
    omega_i = float(
        weight_sum * float(total_rank)
        - (e_ff + float(ov_lin.item()) + 0.5 * float(ov_free_quad.item())) / float(n_k)
    )
    grad_norm = math.sqrt(float(gn_sq.item()) / float(n_k))
    return m_tot, omega_i, grad_norm


def _resolve_stencil_and_transport(
    outer_frame: Tensor,
    initial_frame: Tensor,
    frozen_frame: Tensor | None,
    *,
    stencil: NeighborStencil | None,
    transport: TransportSpec,
    scheme: Literal["marzari_vanderbilt", "shortest_shell"],
) -> tuple[
    Tensor,
    Tensor,
    Tensor | None,
    NeighborStencil,
    GeometryTransport | None,
    bool,
    Any,
    Any,
    Any,
]:
    """Align frames and resolve stencil/transport matching ``gauge_invariant_spread``."""
    _NeighborStencil = NeighborStencil

    orig_k_dim = outer_frame.dims[0]
    orig_orb_dim = outer_frame.dims[1]
    orig_init_col_dim = initial_frame.dims[2]

    if not isinstance(orig_orb_dim, (HilbertSpace, IndexSpace)):
        raise TypeError(
            "disentangle_subspace requires a HilbertSpace or IndexSpace on axis 1, "
            f"got {type(orig_orb_dim).__name__}."
        )

    outer_al = outer_frame
    init_al = initial_frame
    frz_al = frozen_frame
    for axis, target in ((0, orig_k_dim), (1, orig_orb_dim)):
        if init_al.dims[axis] is not target and init_al.dims[axis] != target:
            init_al = init_al.align(axis, target)
        if frz_al is not None and frz_al.dims[axis] is not target and frz_al.dims[axis] != target:
            frz_al = frz_al.align(axis, target)

    if stencil is None:
        eff_stencil = build_neighbor_stencil(
            outer_al,
            orig_orb_dim,
            scheme=scheme,
            transport=transport,
        )
    else:
        if not isinstance(stencil, _NeighborStencil):
            raise TypeError(
                f"stencil must be a NeighborStencil or None, got {type(stencil).__name__}."
            )
        eff_stencil = stencil
        if transport is not None:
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
        k_target = outer_al.dims[0]
        k_stencil = eff_stencil.momentum_space
        if not (type(k_target) is type(k_stencil) and k_target == k_stencil):
            if not isinstance(k_target, (MomentumSpace, MomentumBlockSpace)):
                raise ValueError(
                    "disentangle_subspace: outer_frame axis 0 does not match stencil momentum_space."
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
                    "disentangle_subspace: outer_frame momentum space does not match "
                    "stencil momentum_space."
                )

    eff_transport: GeometryTransport | None
    use_legacy_phases = False
    if stencil is not None and transport is not None:
        eff_transport = resolve_transport(
            transport,
            outer_al.dims[1] if isinstance(outer_al.dims[1], HilbertSpace) else None,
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
        and outer_al.dims[1] != eff_stencil.orbital_space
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
        if not same_rays(outer_al.dims[1], eff_stencil.orbital_space):
            raise ValueError(
                "disentangle_subspace: orbital axis does not match stencil orbital_space."
            )
        outer_al = outer_al.align(1, eff_stencil.orbital_space)
        init_al = init_al.align(1, eff_stencil.orbital_space)
        if frz_al is not None:
            frz_al = frz_al.align(1, eff_stencil.orbital_space)

    return (
        outer_al,
        init_al,
        frz_al,
        eff_stencil,
        eff_transport,
        use_legacy_phases,
        orig_k_dim,
        orig_orb_dim,
        orig_init_col_dim,
    )


def _bind_transport_and_phases(
    outer_al: Tensor,
    eff_stencil: NeighborStencil,
    eff_transport: GeometryTransport | None,
    use_legacy_phases: bool,
    *,
    device: torch.device,
    work_dtype: torch.dtype,
) -> tuple[BoundGeometryTransport | None, torch.Tensor | None]:
    if eff_transport is not None:
        if not isinstance(outer_al.dims[0], (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                "disentangle_subspace requires a MomentumSpace or MomentumBlockSpace "
                f"on axis 0, got {type(outer_al.dims[0]).__name__}."
            )
        if isinstance(eff_transport, OrbitalEmbedding):
            bound_emb = eff_transport.bind(
                outer_al.dims[0],
                outer_al.dims[1],
                device=device,
                dtype=work_dtype,
            )
            eb_tensor = bound_emb.phases_for(
                eff_stencil.b_vectors, dtype=work_dtype, device=device
            )
            return None, eb_tensor
        bound_t = eff_transport.bind(
            outer_al.dims[0],
            outer_al.dims[1],
            device=device,
            dtype=work_dtype,
        )
        return bound_t, None
    if use_legacy_phases and eff_stencil.orbital_phases is not None:
        eb_tensor = torch.from_numpy(
            np.array(eff_stencil.orbital_phases, dtype=np.complex128, copy=True)
        ).to(dtype=work_dtype, device=device)
        return None, eb_tensor
    return None, None


def _unmixed_fixed_point_residual(
    y: torch.Tensor,
    m_feas: torch.Tensor,
    chunk_k: int | None,
) -> float:
    """Degenerate-safe RMS residual ``sqrt(mean_k ||P_k - Pi_r(M_k)||_F^2)``."""
    n_k, m_free, r_free = int(y.shape[0]), int(y.shape[1]), int(y.shape[2])
    if n_k == 0 or r_free == 0 or r_free == m_free:
        return 0.0
    step = n_k if chunk_k is None else chunk_k
    cut_idx = m_free - r_free
    res_sq = torch.zeros((), dtype=torch.float64, device=y.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        ev, vec = batched_cpu_linalg(torch.linalg.eigh, m_feas[k0:k1])
        scale = torch.maximum(
            torch.maximum(ev[:, 0].abs(), ev[:, -1].abs()),
            torch.ones((k1 - k0,), dtype=ev.dtype, device=ev.device),
        )
        tol_deg = (1e-11 * scale).unsqueeze(-1)
        cut = ev[:, cut_idx : cut_idx + 1]
        z = torch.matmul(vec.mH, y[k0:k1])
        w = _frob_sq_last(z)
        low_mask = ev < (cut - tol_deg)
        high_mask = ev > (cut + tol_deg)
        leak_low = torch.where(low_mask, w, torch.zeros_like(w)).sum(dim=-1)
        miss_high = torch.where(
            high_mask, (1.0 - w).clamp_min(0.0), torch.zeros_like(w)
        ).sum(dim=-1)
        res_sq = res_sq + (leak_low + miss_high).sum()
    return math.sqrt(float(res_sq.item()) / float(n_k))


def _frob_sq_last(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_complex():
        return (tensor.real.square() + tensor.imag.square()).sum(dim=-1)
    return tensor.square().sum(dim=-1)


def _spaces_match(a: Any, b: Any) -> bool:
    if a is b or a == b:
        return True
    try:
        return bool(same_rays(a, b))
    except Exception:
        return False


def _validate_preconditioner_structure(
    preconditioner: Tensor,
    outer_al: Tensor,
    *,
    work_dtype: torch.dtype,
    preconditioner_tol: float,
    preconditioner_basis: Literal["auto", "orbital", "outer"],
    chunk_k: int | None,
) -> tuple[int, bool, torch.Tensor | None, torch.Tensor | None, float, float]:
    """Validate preconditioner rank, basis, shape, finiteness, and Hermiticity/nonnegativity.

    Scales by the element-wise ``L_inf`` norm ``s_inf`` prior to any Frobenius
    norm, Hermiticity check, or projection so extreme scales (e.g. ``1e-170`` or
    ``8e153``) cannot underflow or overflow. Returns
    ``(rank_p, is_orb, d_unit_diag, d_unit_raw, s_inf, raw_norm_u)``.
    """
    n_k, n_orb, m_outer = (
        int(outer_al.data.shape[0]),
        int(outer_al.data.shape[1]),
        int(outer_al.data.shape[2]),
    )
    step = n_k if chunk_k is None else chunk_k

    p_al = preconditioner
    if p_al.dims[0] is not outer_al.dims[0] and p_al.dims[0] != outer_al.dims[0]:
        p_al = p_al.align(0, outer_al.dims[0])

    rank_p = p_al.rank()
    if rank_p == 2:
        if preconditioner_basis == "orbital":
            raise ValueError(
                "Rank-2 diagonal preconditioner acts on outer_frame columns (dims[2]), "
                "so preconditioner_basis='orbital' is invalid."
            )
        if p_al.data.dtype.is_complex:
            raise TypeError(
                f"Rank-2 diagonal preconditioner must be real, got {p_al.data.dtype}."
            )
        if p_al.dims[1] is not outer_al.dims[2] and p_al.dims[1] != outer_al.dims[2]:
            p_al = p_al.align(1, outer_al.dims[2])
        if tuple(int(s) for s in p_al.data.shape) != (n_k, m_outer):
            raise ValueError(
                f"Rank-2 preconditioner shape {tuple(p_al.data.shape)} does not match "
                f"(N_k, M)=({n_k}, {m_outer})."
            )
        d_diag = p_al.data.detach().to(dtype=torch.float64)
        _check_batch_finite(d_diag, "preconditioner", chunk_k)
        s_inf = float(d_diag.abs().amax().item())
        if s_inf == 0.0:
            return 2, False, torch.zeros_like(d_diag), None, 0.0, 0.0
        d_unit = d_diag / s_inf
        u_max = max(0.0, float(d_unit.amax().item()))
        u_min = float(d_unit.amin().item())
        psd_tol_u = preconditioner_tol * u_max
        if u_min < -psd_tol_u:
            raise ValueError(
                f"Rank-2 preconditioner must be nonnegative (min={u_min * s_inf:.3e} "
                f"< -tol={-psd_tol_u * s_inf:.3e})."
            )
        if u_min < 0.0:
            d_unit = d_unit.clamp_min(0.0)
        return 2, False, d_unit, None, s_inf, u_max

    if rank_p == 3:
        orb_match = _spaces_match(p_al.dims[1], outer_al.dims[1]) and _spaces_match(
            p_al.dims[2], outer_al.dims[1]
        )
        col_match = _spaces_match(p_al.dims[1], outer_al.dims[2]) and _spaces_match(
            p_al.dims[2], outer_al.dims[2]
        )
        if preconditioner_basis == "auto":
            if orb_match and col_match:
                raise ValueError(
                    "Rank-3 preconditioner basis is ambiguous because both outer_frame "
                    "orbital space (dims[1]) and column space (dims[2]) match; specify "
                    "preconditioner_basis='orbital' or preconditioner_basis='outer'."
                )
            if not orb_match and not col_match:
                raise ValueError(
                    "Rank-3 preconditioner matrix axes must match either outer_frame's "
                    "orbital space (dims[1]) or column space (dims[2])."
                )
            is_orb = orb_match
        elif preconditioner_basis == "orbital":
            if not orb_match:
                raise ValueError(
                    "Rank-3 preconditioner matrix axes do not match outer_frame's "
                    "orbital space (dims[1]) for preconditioner_basis='orbital'."
                )
            is_orb = True
        else:
            if not col_match:
                raise ValueError(
                    "Rank-3 preconditioner matrix axes do not match outer_frame's "
                    "column space (dims[2]) for preconditioner_basis='outer'."
                )
            is_orb = False

        target_axis = outer_al.dims[1] if is_orb else outer_al.dims[2]
        target_dim = n_orb if is_orb else m_outer
        if p_al.dims[1] is not target_axis and p_al.dims[1] != target_axis:
            p_al = p_al.align(1, target_axis)
        if p_al.dims[2] is not target_axis and p_al.dims[2] != target_axis:
            p_al = p_al.align(2, target_axis)
        if tuple(int(s) for s in p_al.data.shape) != (n_k, target_dim, target_dim):
            raise ValueError(
                f"Rank-3 preconditioner shape {tuple(p_al.data.shape)} does not match "
                f"expected ({n_k}, {target_dim}, {target_dim})."
            )
        d_raw = p_al.data.detach().to(dtype=work_dtype)
        _check_batch_finite(d_raw, "preconditioner", chunk_k)
        # Pre-normalize by max(|re|, |im|) so Frobenius norms never overflow/underflow
        s_inf = 0.0
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            blk = d_raw[k0:k1]
            if blk.is_complex():
                blk_max = max(
                    float(blk.real.abs().amax().item()),
                    float(blk.imag.abs().amax().item()),
                )
            else:
                blk_max = float(blk.abs().amax().item())
            if blk_max > s_inf:
                s_inf = blk_max
        if s_inf == 0.0:
            return 3, is_orb, None, torch.zeros_like(d_raw), 0.0, 0.0
        d_unit = torch.empty_like(d_raw)
        max_herm_u = 0.0
        max_norm_u = 0.0
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            d_c = _div_real_scalar(d_raw[k0:k1], s_inf)
            d_unit[k0:k1] = d_c
            h_err = float(torch.linalg.matrix_norm(d_c - d_c.mH, ord="fro").amax().item())
            d_nrm = float(torch.linalg.matrix_norm(d_c, ord="fro").amax().item())
            max_herm_u = max(max_herm_u, h_err)
            max_norm_u = max(max_norm_u, d_nrm)
        herm_tol_u = max(preconditioner_tol, 1e-10) * max_norm_u
        if max_herm_u > herm_tol_u:
            raise ValueError(
                f"preconditioner must be Hermitian (max ||D - D^H||_F = {max_herm_u * s_inf:.3e} "
                f"> tol={herm_tol_u * s_inf:.3e})."
            )
        return 3, is_orb, None, d_unit, s_inf, max_norm_u

    raise ValueError(
        f"preconditioner must be rank-2 (k, M) or rank-3 (k, N, N)/(k, M, M), got rank {rank_p}."
    )


def _pair_adjoint_edges(
    weights: np.ndarray,
    nb_np: np.ndarray,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
) -> list[tuple[int, float]]:
    """Merge exact adjoint edge pairs ``(i->j, j->i)`` when transport is diagonal/phase."""
    n_b = int(weights.shape[0])
    if bound_transport is not None:
        return [(b_idx, float(weights[b_idx])) for b_idx in range(n_b)]
    n_k = int(nb_np.shape[1])
    arange_k = np.arange(n_k, dtype=np.int64)
    eb_np = None if eb_tensor is None else eb_tensor.detach().cpu().numpy()
    used = [False] * n_b
    edges: list[tuple[int, float]] = []
    for b_pos in range(n_b):
        if used[b_pos]:
            continue
        w_eff = float(weights[b_pos])
        for b_neg in range(b_pos + 1, n_b):
            if used[b_neg]:
                continue
            if not np.array_equal(nb_np[b_neg, nb_np[b_pos]], arange_k):
                continue
            if not np.array_equal(nb_np[b_pos, nb_np[b_neg]], arange_k):
                continue
            if eb_np is not None and float(
                np.max(np.abs(eb_np[b_neg] - eb_np[b_pos].conj()))
            ) > 1e-13:
                continue
            used[b_neg] = True
            w_eff += float(weights[b_neg])
            break
        used[b_pos] = True
        edges.append((b_pos, w_eff))
    return edges


def _lift_free_frame(
    f_free: torch.Tensor,
    z: torch.Tensor,
    chunk_k: int | None,
) -> torch.Tensor:
    """Compute ``X = F_free @ Z`` chunked along momentum."""
    n_k, n_orb, r_col = int(z.shape[0]), int(f_free.shape[1]), int(z.shape[2])
    step = n_k if chunk_k is None else chunk_k
    out = torch.empty((n_k, n_orb, r_col), dtype=z.dtype, device=z.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        out[k0:k1] = torch.matmul(f_free[k0:k1], z[k0:k1])
    return out


def _hermitize_chunked_(mat: torch.Tensor, chunk_k: int | None) -> None:
    """Symmetrize a Hermitian batch matrix ``(N_k, m, m)`` chunkwise."""
    n_k = int(mat.shape[0])
    step = n_k if chunk_k is None else chunk_k
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        blk = mat[k0:k1]
        mat[k0:k1] = 0.5 * (blk + blk.mH)


def _svd_thin(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.linalg.svd(mat, full_matrices=False)


def _transport_primal_step(
    y_cur: torch.Tensor,
    z_new: torch.Tensor,
    chunk_k: int | None,
) -> torch.Tensor:
    """Transport primal frame via exact polar projection ``polar((I - Z_new Z_new^H) Y_cur)``.

    Algebraically equals the primal Grassmann polar retraction on every accepted
    complement step while preserving exact ``U(r)`` column-gauge covariance even
    if the final subspace approaches orthogonality to ``Y_0``.
    """
    n_k, m_free, r_free = int(y_cur.shape[0]), int(y_cur.shape[1]), int(y_cur.shape[2])
    step = n_k if chunk_k is None else chunk_k
    out = torch.empty_like(y_cur)
    eye_m = torch.eye(m_free, dtype=y_cur.dtype, device=y_cur.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        y_c = y_cur[k0:k1]
        z_c = z_new[k0:k1]
        a = torch.matmul(z_c.mH, y_c)
        u_a, s_a, vh_a = batched_cpu_linalg(_svd_thin, a)
        fast = s_a[..., 0] <= 0.99
        if bool(fast.any().item()):
            cos_a = torch.sqrt((1.0 - s_a * s_a).clamp_min(1e-12))
            c1 = ((s_a * s_a) / (cos_a * (1.0 + cos_a))).to(dtype=y_c.dtype).unsqueeze(-2)
            c2 = (s_a / cos_a).to(dtype=y_c.dtype).unsqueeze(-2)
            yv = torch.matmul(y_c, vh_a.mH)
            zu = torch.matmul(z_c, u_a)
            y_fast = y_c + torch.matmul(yv * c1 - zu * c2, vh_a)
        else:
            y_fast = y_c
        if bool(fast.all().item()):
            out[k0:k1] = y_fast
            continue
        bad_idx = torch.nonzero(~fast, as_tuple=False).reshape(-1)
        z_bad = z_c[bad_idx]
        y_bad = y_c[bad_idx]
        p_bad = eye_m - torch.matmul(z_bad, z_bad.mH)
        p_bad = 0.5 * (p_bad + p_bad.mH)
        _ev_p, vec_p = batched_cpu_linalg(torch.linalg.eigh, p_bad)
        y_tilde = vec_p[..., -r_free:]
        u_o, _s_o, vh_o = batched_cpu_linalg(_svd_thin, torch.matmul(y_tilde.mH, y_bad))
        y_slow = torch.matmul(y_tilde, torch.matmul(u_o, vh_o))
        if bool(fast.any().item()):
            merged = y_fast.clone()
            merged[bad_idx] = y_slow
            out[k0:k1] = merged
        else:
            out[k0:k1] = y_slow
    return out


def _polar_align_frame(
    y_tilde: torch.Tensor,
    y_ref: torch.Tensor,
    chunk_k: int | None,
) -> torch.Tensor:
    """Polar-align ``y_tilde`` to ``y_ref`` using ``eigh`` when well-conditioned and SVD otherwise."""
    n_k = int(y_tilde.shape[0])
    step = n_k if chunk_k is None else chunk_k
    out = torch.empty_like(y_tilde)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        yt = y_tilde[k0:k1]
        yr = y_ref[k0:k1]
        ov = torch.matmul(yt.mH, yr)
        gram = torch.matmul(ov.mH, ov)
        gram = 0.5 * (gram + gram.mH)
        ev, vec = batched_cpu_linalg(torch.linalg.eigh, gram)
        fast = ev[..., 0] > 1e-4
        if bool(fast.any().item()):
            ov_v = torch.matmul(ov, vec)
            ov_v.mul_(torch.rsqrt(ev.clamp_min(1e-4)).unsqueeze(-2))
            aligned_fast = torch.matmul(yt, torch.matmul(ov_v, vec.mH))
        else:
            aligned_fast = yt
        if bool(fast.all().item()):
            out[k0:k1] = aligned_fast
            continue
        bad_idx = torch.nonzero(~fast, as_tuple=False).reshape(-1)
        u_s, _s_s, vh_s = batched_cpu_linalg(_svd_thin, ov[bad_idx])
        aligned_slow = torch.matmul(yt[bad_idx], torch.matmul(u_s, vh_s))
        if bool(fast.any().item()):
            merged = aligned_fast.clone()
            merged[bad_idx] = aligned_slow
            out[k0:k1] = merged
        else:
            out[k0:k1] = aligned_slow
    return out


def _precompute_complement_bias(
    f_free: torch.Tensor,
    f_frz: torch.Tensor | None,
    e_ff: float,
    edge_list: list[tuple[int, float]],
    b_vectors: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    chunk_k: int | None,
) -> tuple[torch.Tensor, float]:
    """Precompute ``(M_bias, E_const)`` for complement dual ``C = I - Q``."""
    n_k, m_free = int(f_free.shape[0]), int(f_free.shape[2])
    step = n_k if chunk_k is None else chunk_k
    m_full = torch.zeros((n_k, m_free, m_free), dtype=f_free.dtype, device=f_free.device)
    e_full = torch.zeros((), dtype=torch.float64, device=f_free.device)

    for b_idx, w_eff in edge_list:
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=f_free.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            s_e = _transport_overlap(
                bound_transport, eb_b, f_free[src_idx], f_free[dst_idx], b_vec, src_idx, dst_idx
            )
            e_full = e_full + w_eff * _frob_sq(s_e)
            m_full[k0:k1].add_(torch.matmul(s_e, s_e.mH), alpha=w_eff)
            _scatter_add_0(m_full, dst_idx, w_eff * torch.matmul(s_e.mH, s_e))

    _hermitize_chunked_(m_full, chunk_k)
    e_const = e_ff + float(e_full.item())
    if f_frz is not None:
        b_frz = torch.zeros((n_k, m_free, m_free), dtype=f_free.dtype, device=f_free.device)
        for b_idx, w_eff in edge_list:
            b_vec = b_vectors[b_idx]
            eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
            for k0 in range(0, n_k, step):
                k1 = min(k0 + step, n_k)
                src_idx = torch.arange(k0, k1, dtype=torch.long, device=f_free.device)
                dst_idx = nb_tensor[b_idx, k0:k1]
                a_of = _transport_overlap(
                    bound_transport, eb_b, f_free[src_idx], f_frz[dst_idx], b_vec, src_idx, dst_idx
                )
                b_frz[k0:k1].add_(torch.matmul(a_of, a_of.mH), alpha=w_eff)
                a_fo = _transport_overlap(
                    bound_transport, eb_b, f_frz[src_idx], f_free[dst_idx], b_vec, src_idx, dst_idx
                )
                _scatter_add_0(b_frz, dst_idx, w_eff * torch.matmul(a_fo.mH, a_fo))
        _hermitize_chunked_(b_frz, chunk_k)
        tr_b = float(b_frz.diagonal(dim1=-2, dim2=-1).real.sum().item())
        e_const += tr_b
        m_full.add_(b_frz)
        _hermitize_chunked_(m_full, chunk_k)
    return m_full, e_const


def _eval_omega_only_comp(
    z: torch.Tensor,
    f_free: torch.Tensor,
    m_bias: torch.Tensor,
    e_const: float,
    edge_list: list[tuple[int, float]],
    b_vectors: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
) -> float:
    """Evaluate ``Omega_I`` from complement frame ``z`` using ``C = I - Z Z^H``."""
    n_k = int(z.shape[0])
    step = n_k if chunk_k is None else chunk_k
    x_z = _lift_free_frame(f_free, z, chunk_k)

    tr_qb = torch.zeros((), dtype=torch.float64, device=z.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        z_c = z[k0:k1]
        tr_qb = tr_qb + (z_c.conj() * torch.matmul(m_bias[k0:k1], z_c)).real.sum()

    ov_qq = torch.zeros((), dtype=torch.float64, device=z.device)
    for b_idx, w_eff in edge_list:
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=z.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            ov = _transport_overlap(
                bound_transport, eb_b, x_z[src_idx], x_z[dst_idx], b_vec, src_idx, dst_idx
            )
            ov_qq = ov_qq + w_eff * _frob_sq(ov)

    ov_tot = e_const - float(tr_qb.item()) + float(ov_qq.item())
    return float(weight_sum * float(total_rank) - ov_tot / float(n_k))


def _eval_omega_and_grad_comp(
    z: torch.Tensor,
    f_free: torch.Tensor,
    m_bias: torch.Tensor,
    e_const: float,
    edge_list: list[tuple[int, float]],
    b_vectors: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
) -> tuple[float, torch.Tensor, float]:
    """Evaluate exact ``(omega_i, grad_z, grad_norm)`` in the complement dual."""
    n_k = int(z.shape[0])
    step = n_k if chunk_k is None else chunk_k
    x_z = _lift_free_frame(f_free, z, chunk_k)
    mz_q = torch.zeros_like(z)
    ov_qq = torch.zeros((), dtype=torch.float64, device=z.device)

    for b_idx, w_eff in edge_list:
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=z.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            ff_src = f_free[src_idx]
            ff_dst = f_free[dst_idx]
            z_src = z[src_idx]
            z_dst = z[dst_idx]

            a_out = _transport_overlap(
                bound_transport, eb_b, ff_src, x_z[dst_idx], b_vec, src_idx, dst_idx
            )
            ov_blk = torch.matmul(z_src.mH, a_out)
            ov_qq = ov_qq + w_eff * _frob_sq(ov_blk)
            mz_q[k0:k1].add_(torch.matmul(a_out, ov_blk.mH), alpha=w_eff)

            a_in = _transport_overlap(
                bound_transport, eb_b, x_z[src_idx], ff_dst, b_vec, src_idx, dst_idx
            ).mH
            _scatter_add_0(
                mz_q,
                dst_idx,
                w_eff * torch.matmul(a_in, torch.matmul(a_in.mH, z_dst)),
            )

    tr_qb = torch.zeros((), dtype=torch.float64, device=z.device)
    grad = torch.empty_like(z)
    gn_sq = torch.zeros((), dtype=torch.float64, device=z.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        z_c = z[k0:k1]
        mb_z = torch.matmul(m_bias[k0:k1], z_c)
        tr_qb = tr_qb + (z_c.conj() * mb_z).real.sum()
        mtot_z = mb_z - mz_q[k0:k1]
        g_c = 2.0 * (mtot_z - torch.matmul(z_c, torch.matmul(z_c.mH, mtot_z)))
        grad[k0:k1] = g_c
        gn_sq = gn_sq + _frob_sq(g_c)

    ov_tot = e_const - float(tr_qb.item()) + float(ov_qq.item())
    omega_i = float(weight_sum * float(total_rank) - ov_tot / float(n_k))
    grad_norm = math.sqrt(float(gn_sq.item()) / float(n_k))
    return omega_i, grad, grad_norm


def _eval_m_tot_and_omega_comp(
    z: torch.Tensor,
    f_free: torch.Tensor,
    m_bias: torch.Tensor,
    e_const: float,
    edge_list: list[tuple[int, float]],
    b_vectors: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
) -> tuple[torch.Tensor, float, float]:
    """Assemble ``M_tot = M_bias - M_Q`` and exact ``(omega_i, grad_norm)`` in complement mode."""
    n_k, m_free = int(z.shape[0]), int(z.shape[1])
    step = n_k if chunk_k is None else chunk_k
    x_z = _lift_free_frame(f_free, z, chunk_k)
    m_q_op = torch.zeros((n_k, m_free, m_free), dtype=z.dtype, device=z.device)

    for b_idx, w_eff in edge_list:
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=z.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            a_out = _transport_overlap(
                bound_transport, eb_b, f_free[src_idx], x_z[dst_idx], b_vec, src_idx, dst_idx
            )
            m_q_op[k0:k1].add_(torch.matmul(a_out, a_out.mH), alpha=w_eff)

            a_in = _transport_overlap(
                bound_transport, eb_b, x_z[src_idx], f_free[dst_idx], b_vec, src_idx, dst_idx
            ).mH
            _scatter_add_0(m_q_op, dst_idx, w_eff * torch.matmul(a_in, a_in.mH))

    _hermitize_chunked_(m_q_op, chunk_k)
    tr_qb = torch.zeros((), dtype=torch.float64, device=z.device)
    ov_qq_twice = torch.zeros((), dtype=torch.float64, device=z.device)
    gn_sq = torch.zeros((), dtype=torch.float64, device=z.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        z_c = z[k0:k1]
        mb_z = torch.matmul(m_bias[k0:k1], z_c)
        mq_z = torch.matmul(m_q_op[k0:k1], z_c)
        tr_qb = tr_qb + (z_c.conj() * mb_z).real.sum()
        ov_qq_twice = ov_qq_twice + (z_c.conj() * mq_z).real.sum()
        mtot_z = mb_z - mq_z
        g_c = 2.0 * (mtot_z - torch.matmul(z_c, torch.matmul(z_c.mH, mtot_z)))
        gn_sq = gn_sq + _frob_sq(g_c)

    m_q_op.neg_().add_(m_bias)
    _hermitize_chunked_(m_q_op, chunk_k)
    ov_tot = e_const - float(tr_qb.item()) + 0.5 * float(ov_qq_twice.item())
    omega_i = float(weight_sum * float(total_rank) - ov_tot / float(n_k))
    grad_norm = math.sqrt(float(gn_sq.item()) / float(n_k))
    return m_q_op, omega_i, grad_norm


def _finalize_diag_preconditioner(
    d_diag: torch.Tensor,
    d_max_raw: float,
    y0: torch.Tensor,
    *,
    preconditioner_tol: float,
    orth_tol_val: float,
    check_kernel_compatibility: bool,
    kernel_mode: Literal["exact", "threshold"],
    chunk_k: int | None,
) -> tuple[torch.Tensor, bool, float]:
    """Normalize an exact diagonal PSD preconditioner and validate kernel compatibility."""
    if d_max_raw == 0.0:
        return torch.zeros_like(d_diag), True, 0.0
    n_k = int(d_diag.shape[0])
    step = n_k if chunk_k is None else chunk_k
    d_hat = d_diag / d_max_raw
    d_max = d_max_raw
    if kernel_mode == "threshold":
        d_hat = torch.where(
            d_hat <= preconditioner_tol,
            torch.zeros_like(d_hat),
            d_hat,
        )
        if float(d_hat.amax().item()) == 0.0:
            return d_hat, True, 0.0
    if check_kernel_compatibility:
        max_comm = 0.0
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            is_ker = d_hat[k0:k1] == 0.0
            if not bool(is_ker.any().item()):
                continue
            y_c = y0[k0:k1]
            a_c = is_ker.to(dtype=y_c.dtype).unsqueeze(-1) * y_c
            resid = a_c - torch.matmul(y_c, torch.matmul(y_c.mH, a_c))
            comm = math.sqrt(2.0) * float(
                torch.linalg.matrix_norm(resid, ord="fro").amax().item()
            )
            max_comm = max(max_comm, comm)
        if max_comm > max(orth_tol_val, 1e-6):
            raise ValueError(
                "initial_frame is incompatible with preconditioner kernel "
                f"(max ||[P_0, Pi_ker]||_F = {max_comm:.3e} > tol={max(orth_tol_val, 1e-6):.3e})."
            )
    return d_hat, True, d_max


def _prepare_psd_preconditioner(
    preconditioner: Tensor,
    outer_al: Tensor,
    outer_work: torch.Tensor,
    f_free: torch.Tensor,
    y0: torch.Tensor,
    *,
    n_frozen: int,
    work_dtype: torch.dtype,
    preconditioner_tol: float,
    orth_tol_val: float,
    check_kernel_compatibility: bool,
    kernel_mode: Literal["exact", "threshold"] = "exact",
    preconditioner_basis: Literal["auto", "orbital", "outer"] = "auto",
    chunk_k: int | None,
    _validated: (
        tuple[int, bool, torch.Tensor | None, torch.Tensor | None, float, float] | None
    ) = None,
) -> tuple[torch.Tensor, bool, float]:
    """Validate, project, normalize to ``D / d_max``, and check kernel compatibility.

    Returns ``(d_hat, d_is_diag, d_max)`` where ``d_hat`` is dimensionless with
    global maximum eigenvalue ``1.0`` (or exact zeros with ``d_max == 0.0``).
    """
    n_k = int(outer_work.shape[0])
    m_free = int(f_free.shape[2])
    step = n_k if chunk_k is None else chunk_k

    if _validated is None:
        rank_p, is_orb, d_unit_diag, d_unit_raw, s_inf, raw_norm_u = (
            _validate_preconditioner_structure(
                preconditioner,
                outer_al,
                work_dtype=work_dtype,
                preconditioner_tol=preconditioner_tol,
                preconditioner_basis=preconditioner_basis,
                chunk_k=chunk_k,
            )
        )
    else:
        rank_p, is_orb, d_unit_diag, d_unit_raw, s_inf, raw_norm_u = _validated

    d_free: torch.Tensor
    if rank_p == 2:
        assert d_unit_diag is not None
        if n_frozen == 0:
            if s_inf == 0.0:
                return torch.zeros_like(d_unit_diag), True, 0.0
            d_hat, is_d, d_max_u = _finalize_diag_preconditioner(
                d_unit_diag,
                raw_norm_u,
                y0,
                preconditioner_tol=preconditioner_tol,
                orth_tol_val=orth_tol_val,
                check_kernel_compatibility=check_kernel_compatibility,
                kernel_mode=kernel_mode,
                chunk_k=chunk_k,
            )
            return d_hat, is_d, (d_max_u * s_inf)

        if s_inf == 0.0:
            return (
                torch.zeros((n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device),
                False,
                0.0,
            )
        d_free = torch.empty((n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device)
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            w_c = torch.matmul(outer_work[k0:k1].mH, f_free[k0:k1])
            dw_c = d_unit_diag[k0:k1].to(dtype=work_dtype).unsqueeze(-1) * w_c
            d_free[k0:k1] = torch.matmul(w_c.mH, dw_c)
        is_projected = True
    else:
        assert d_unit_raw is not None
        if s_inf == 0.0:
            return (
                torch.zeros((n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device),
                False,
                0.0,
            )
        if is_orb:
            d_free = torch.empty((n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device)
            for k0 in range(0, n_k, step):
                k1 = min(k0 + step, n_k)
                d_c = 0.5 * (d_unit_raw[k0:k1] + d_unit_raw[k0:k1].mH)
                f_c = f_free[k0:k1]
                d_free[k0:k1] = torch.matmul(f_c.mH, torch.matmul(d_c, f_c))
            is_projected = True
        elif n_frozen == 0:
            d_free = 0.5 * (d_unit_raw + d_unit_raw.mH)
            is_projected = False
            # Unprojected exact-diagonal rank-3 matrices share exact-zero kernel semantics
            is_exact_diag = True
            for k0 in range(0, n_k, step):
                k1 = min(k0 + step, n_k)
                d_c = d_free[k0:k1]
                off_c = d_c - torch.diag_embed(d_c.diagonal(dim1=-2, dim2=-1))
                if bool((off_c != 0).any().item()):
                    is_exact_diag = False
                    break
            if is_exact_diag:
                d_diag_ext = (
                    d_free.diagonal(dim1=-2, dim2=-1).real.to(dtype=torch.float64).contiguous()
                )
                d_max_ext = max(0.0, float(d_diag_ext.amax().item()))
                d_min_ext = float(d_diag_ext.amin().item())
                psd_tol_ext = preconditioner_tol * d_max_ext
                if d_min_ext < -psd_tol_ext:
                    raise ValueError(
                        f"preconditioner must be positive semidefinite (min eig={d_min_ext * s_inf:.3e} "
                        f"< -tol={-psd_tol_ext * s_inf:.3e})."
                    )
                if d_min_ext < 0.0:
                    d_diag_ext = d_diag_ext.clamp_min(0.0)
                d_hat, is_d, d_max_u = _finalize_diag_preconditioner(
                    d_diag_ext,
                    d_max_ext,
                    y0,
                    preconditioner_tol=preconditioner_tol,
                    orth_tol_val=orth_tol_val,
                    check_kernel_compatibility=check_kernel_compatibility,
                    kernel_mode=kernel_mode,
                    chunk_k=chunk_k,
                )
                return d_hat, is_d, (d_max_u * s_inf)
        else:
            d_free = torch.empty((n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device)
            for k0 in range(0, n_k, step):
                k1 = min(k0 + step, n_k)
                d_c = 0.5 * (d_unit_raw[k0:k1] + d_unit_raw[k0:k1].mH)
                w_c = torch.matmul(outer_work[k0:k1].mH, f_free[k0:k1])
                d_free[k0:k1] = torch.matmul(w_c.mH, torch.matmul(d_c, w_c))
            is_projected = True

    # Validate PSD spectrum in dimensionless coordinates and normalize d_hat = d_free / d_max_u
    _hermitize_chunked_(d_free, chunk_k)
    d_max_ev = -float("inf")
    d_min_ev = float("inf")
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        ev, _vec = batched_cpu_linalg(torch.linalg.eigh, d_free[k0:k1])
        d_max_ev = max(d_max_ev, float(ev.amax().item()))
        d_min_ev = min(d_min_ev, float(ev.amin().item()))
    d_max_u = max(0.0, d_max_ev)
    eps_f64 = float(torch.finfo(torch.float64).eps)
    proj_floor_u = (16.0 * eps_f64 * raw_norm_u) if is_projected else 0.0
    psd_tol_u = max(preconditioner_tol * d_max_u, proj_floor_u)
    if d_min_ev < -psd_tol_u:
        raise ValueError(
            f"preconditioner must be positive semidefinite (min eig={d_min_ev * s_inf:.3e} "
            f"< -tol={-psd_tol_u * s_inf:.3e})."
        )
    if d_max_u <= proj_floor_u:
        return torch.zeros_like(d_free), False, 0.0

    d_hat = _div_real_scalar(d_free, d_max_u)
    ker_thresh = preconditioner_tol if kernel_mode == "threshold" else (64.0 * eps_f64)
    d_max_phys = d_max_u * s_inf
    if d_min_ev <= ker_thresh * d_max_u:
        max_comm = 0.0
        any_pos = False
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            ev_hat, vec = batched_cpu_linalg(torch.linalg.eigh, d_hat[k0:k1])
            is_ker = ev_hat <= ker_thresh
            ev_clean = torch.where(
                is_ker,
                torch.zeros_like(ev_hat),
                ev_hat.clamp_min(0.0),
            ).to(dtype=work_dtype)
            d_hat[k0:k1] = torch.matmul(vec * ev_clean.unsqueeze(-2), vec.mH)
            if bool((~is_ker).any().item()):
                any_pos = True
            if check_kernel_compatibility and bool(is_ker.any().item()):
                y_c = y0[k0:k1]
                vy = torch.matmul(vec.mH, y_c)
                a_c = torch.matmul(vec, is_ker.to(dtype=work_dtype).unsqueeze(-1) * vy)
                resid = a_c - torch.matmul(y_c, torch.matmul(y_c.mH, a_c))
                comm = math.sqrt(2.0) * float(
                    torch.linalg.matrix_norm(resid, ord="fro").amax().item()
                )
                max_comm = max(max_comm, comm)
        _hermitize_chunked_(d_hat, chunk_k)
        if not any_pos:
            d_max_phys = 0.0
        if check_kernel_compatibility and max_comm > max(orth_tol_val, 1e-6):
            raise ValueError(
                "initial_frame is incompatible with preconditioner kernel "
                f"(max ||[P_0, Pi_ker]||_F = {max_comm:.3e} > tol={max(orth_tol_val, 1e-6):.3e})."
            )
    return d_hat, False, d_max_phys


def _apply_psd_preconditioner(
    y: torch.Tensor,
    grad: torch.Tensor,
    d_free: torch.Tensor | None,
    d_is_diag: bool,
    chunk_k: int | None,
) -> tuple[torch.Tensor, float, float]:
    """Compute horizontal descent step ``xi = -P_perp D P_perp G (Y^H D Y)``."""
    n_k = int(y.shape[0])
    if d_free is None:
        gn_sq = float(_frob_sq(grad).item()) / float(n_k)
        return -grad, math.sqrt(gn_sq), -gn_sq

    step = n_k if chunk_k is None else chunk_k
    xi = torch.empty_like(grad)
    p_gn_sq = torch.zeros((), dtype=torch.float64, device=y.device)
    dd_sum = torch.zeros((), dtype=torch.float64, device=y.device)
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        y_c = y[k0:k1]
        g_c = grad[k0:k1]
        d_c = d_free[k0:k1]
        if d_is_diag:
            d_cast = d_c.to(dtype=y_c.dtype).unsqueeze(-1)
            dy = d_cast * y_c
            dg = d_cast * g_c
        else:
            dy = torch.matmul(d_c, y_c)
            dg = torch.matmul(d_c, g_c)
        vdv = torch.matmul(y_c.mH, dy)
        vdv = 0.5 * (vdv + vdv.mH)
        raw = torch.matmul(dg, vdv)
        xi_c = -(raw - torch.matmul(y_c, torch.matmul(y_c.mH, raw)))
        xi[k0:k1] = xi_c
        p_gn_sq = p_gn_sq + _frob_sq(xi_c)
        dd_sum = dd_sum + (g_c.conj() * xi_c).real.sum()
    return xi, math.sqrt(float(p_gn_sq.item()) / float(n_k)), float(dd_sum.item()) / float(n_k)


def _post_cast_gate_ok(
    *,
    omega_before: float,
    omega_after: float,
    grad_norm_after: float,
    orth_err: float,
    outer_leak: float,
    frz_leak: float,
    has_frozen: bool,
    output_omega_tol: float,
    output_orth_tol: float,
    output_constraint_tol: float,
) -> bool:
    """Return True iff the cast returned subspace satisfies all acceptance bounds."""
    all_finite = all(
        math.isfinite(val)
        for val in (omega_after, grad_norm_after, orth_err, outer_leak, frz_leak)
    )
    return (
        all_finite
        and omega_after <= omega_before + output_omega_tol
        and orth_err <= output_orth_tol
        and outer_leak <= output_constraint_tol
        and ((not has_frozen) or frz_leak <= output_constraint_tol)
    )


def _eval_returned_metrics(
    subspace_work: torch.Tensor,
    outer_work: torch.Tensor,
    frozen_work: torch.Tensor | None,
    orig_init_work: torch.Tensor,
    f_free: torch.Tensor | None,
    f_frz: torch.Tensor | None,
    e_ff: float,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    nb_tensor: torch.Tensor,
    bound_transport: BoundGeometryTransport | None,
    eb_tensor: torch.Tensor | None,
    *,
    d_free: torch.Tensor | None = None,
    d_is_diag: bool = False,
    d_max: float = 1.0,
    grad_tol_val: float = 0.0,
    weight_sum: float,
    total_rank: int,
    chunk_k: int | None,
    out_dtype: torch.dtype,
    force_unchanged: bool,
) -> tuple[float, float, float | None, float | None, float, float, bool, float, float, float, bool]:
    """Re-evaluate spread, gradient/preconditioner metrics, leakages, and ``changed`` post-cast."""
    cast_check = subspace_work.to(dtype=out_dtype).to(dtype=subspace_work.dtype)
    orth_err = _max_gram_orth_error(cast_check, subspace_work.dtype, chunk_k)
    outer_leak = _max_containment_leakage(cast_check, outer_work, subspace_work.dtype, chunk_k)
    frz_leak = (
        0.0
        if frozen_work is None
        else _max_containment_leakage(frozen_work, cast_check, subspace_work.dtype, chunk_k)
    )

    # Evaluate omega_i directly on cast_check matching gauge_invariant_spread
    n_k = int(cast_check.shape[0])
    omega_after = _eval_frame_spread(
        cast_check,
        b_vectors,
        weights,
        nb_tensor,
        bound_transport,
        eb_tensor,
        weight_sum=weight_sum,
        total_rank=total_rank,
        chunk_k=chunk_k,
    )

    p_grad_norm_after: float | None
    dir_deriv_after: float | None
    if f_free is None:
        grad_norm_after = 0.0
        p_grad_norm_after = 0.0
        dir_deriv_after = 0.0
        p_grad_norm_hat_clean = 0.0
        dir_deriv_hat_clean = 0.0
        precond_null_after = False
    else:
        if f_frz is not None:
            x_cast = cast_check - torch.matmul(f_frz, torch.matmul(f_frz.mH, cast_check))
            y_proj = torch.matmul(f_free.mH, x_cast)
            r_free = int(total_rank - f_frz.shape[-1])
            x_raw_t = Tensor(
                data=cast_check,
                dims=(IndexSpace.linear(n_k), IndexSpace.linear(int(cast_check.shape[1])), IndexSpace.linear(total_rank)),
            )
            f_frz_t = Tensor(
                data=f_frz,
                dims=(IndexSpace.linear(n_k), IndexSpace.linear(int(f_frz.shape[1])), IndexSpace.linear(int(f_frz.shape[2]))),
            )
            if frz_leak <= 1e-4:
                x_free_t = orthogonal_complement(
                    f_frz_t,
                    ambient=x_raw_t,
                    rank=r_free,
                    method="eigh",
                    check_orthonormal=False,
                    projector_tol=max(1e-2, 10.0 * max(orth_err, frz_leak)),
                    chunk_size=chunk_k,
                )
                y_cast = torch.matmul(f_free.mH, x_free_t.data)
            else:
                y_cast = y_proj[..., -r_free:]
        else:
            y_cast = torch.matmul(f_free.mH, cast_check)
        y_pol = _grassmann_retract_polar(y_cast, None, 0.0, chunk_k)
        y_eval = y_cast if y_pol is None else y_pol
        _om_g, g_after, grad_norm_after = _eval_omega_and_grad(
            y_eval,
            f_free,
            f_frz,
            e_ff,
            b_vectors,
            weights,
            nb_tensor,
            bound_transport,
            eb_tensor,
            weight_sum=weight_sum,
            total_rank=total_rank,
            chunk_k=chunk_k,
        )
        _xi_after, p_grad_norm_hat, dir_deriv_hat = _apply_psd_preconditioner(
            y_eval, g_after, d_free, d_is_diag, chunk_k
        )
        precond_null_after = bool(
            d_free is not None
            and grad_norm_after > grad_tol_val
            and (
                d_max == 0.0
                or p_grad_norm_hat <= grad_tol_val
                or (-dir_deriv_hat) <= grad_tol_val * grad_tol_val
            )
        )
        p_grad_norm_hat_clean = 0.0 if p_grad_norm_hat == 0.0 else float(p_grad_norm_hat)
        dir_deriv_hat_clean = 0.0 if dir_deriv_hat == 0.0 else float(dir_deriv_hat)
        if d_free is not None:
            if d_max == 0.0:
                p_grad_norm_after = 0.0
                dir_deriv_after = 0.0
            else:
                p_grad_norm_after = _finite_or_none((p_grad_norm_hat * d_max) * d_max)
                dir_deriv_after = _finite_or_none((dir_deriv_hat * d_max) * d_max)
        else:
            p_grad_norm_after = _finite_or_none(p_grad_norm_hat_clean)
            dir_deriv_after = _finite_or_none(dir_deriv_hat_clean)

    if force_unchanged:
        changed = False
    else:
        proj_diff = _max_projector_distance(
            cast_check, orig_init_work, subspace_work.dtype, chunk_k
        )
        changed = proj_diff > _change_tolerance(out_dtype)

    return (
        omega_after,
        grad_norm_after,
        p_grad_norm_after,
        dir_deriv_after,
        p_grad_norm_hat_clean,
        dir_deriv_hat_clean,
        precond_null_after,
        orth_err,
        outer_leak,
        frz_leak,
        changed,
    )


def disentangle_subspace(
    outer_frame: Tensor,
    *,
    initial_frame: Tensor,
    frozen_frame: Tensor | None = None,
    stencil: NeighborStencil | None = None,
    transport: TransportSpec = None,
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    method: Literal["grassmann", "fixed_point"] = "grassmann",
    representation: Literal["auto", "primal", "complement"] = "auto",
    preconditioner: Tensor | None = None,
    preconditioner_tol: float = 1e-10,
    check_kernel_compatibility: bool = True,
    kernel_mode: Literal["exact", "threshold"] = "exact",
    preconditioner_basis: Literal["auto", "orbital", "outer"] = "auto",
    mix: float = 0.5,
    step_size: float | None = None,
    max_backtrack: int = 12,
    max_iter: int = 500,
    grad_tol: float = 1e-8,
    relative_drop_tol: float = 1e-12,
    stall_steps: int = 3,
    orthonormality_tol: float = 1e-6,
    chunk_k: int | None = None,
) -> DisentangleResult:
    """Minimize gauge-invariant spread ``Omega_I`` inside ``outer_frame``.

    Supports hard-subspace constrained optimization with an optional uniform-rank
    ``frozen_frame`` using either:

    - ``method="grassmann"`` (default): normalized product-Grassmann gradient
      descent with polar retraction and Armijo backtracking line search.
      Guarantees monotone descent on every accepted step and exact ``U(r)``
      column-gauge covariance when ``frozen_frame is None``.
    - ``method="fixed_point"``: classical SMV projector-mixing iteration with
      projector-displacement cycle/stall detection and final rollback if the
      feasible endpoint spread worsens relative to ``initial_frame``. Does not
      perform line search (``last_accepted_step`` is always ``None``).

    Subspace representation:

    - ``representation="auto"`` (default) selects the low-rank complement dual
      ``C = I - Z Z^H`` when ``0 < r_comp < r_free`` (with ``r_free = r - p`` and
      ``r_comp = M - r``), ``max_iter >= 2``, and the primary ``M_bias`` buffer
      ``N_k * m_free^2 * itemsize(work_dtype)`` fits within ``2 GiB`` (this does
      not cap total process RAM); otherwise uses ``"primal"``. Both
      representations optimize the exact same objective including non-unitary
      linear terms via ``M(C) = M(I) - M(Q)``.
    - ``representation="primal"`` always evolves the free subspace of rank ``r_free``.
    - ``representation="complement"`` evolves the free complement of rank ``r_comp``.
      In Grassmann mode, the primal frame is parallel-transported step-by-step
      via exact polar projection to preserve ``U(r)`` column-gauge covariance
      even across near-singular endpoint overlaps; in fixed-point mode, the
      reconstructed frame is polar-aligned back to the initial frame using an
      ``eigh``/SVD fallback.

    Additional PSD operator storage by path (``chunk_k`` bounds temporary
    contractions and eigensolver workspaces):

    - ``method="grassmann"``, ``representation="primal"``, ``preconditioner=None``:
      no ``(N_k, m_free, m_free)`` operator allocation (peak work scales with
      ``chunk_k`` and ``N_k * m_free * r_free``).
    - ``method="grassmann"``, rank-2 diagonal preconditioner, ``p = 0``: ``O(N_k * M)``.
    - ``method="grassmann"``, rank-2 diagonal preconditioner, ``p > 0``: ``O(N_k * m_free^2)``.
    - ``method="grassmann"``, rank-3 dense orbital/outer preconditioner: ``O(N_k * m_free^2)``.
    - ``representation="complement"`` or ``method="fixed_point"``: ``O(N_k * m_free^2)``
      Hermitian operator storage.

    Preconditioner contract:

    - Positive scaling invariance is enforced internally by normalizing to the
      dimensionless operator ``D_hat = D_free / d_max`` (with ``D = 0`` handled
      separately). Explicit ``step_size`` and returned ``last_accepted_step``,
      ``preconditioned_grad_norm``, and ``directional_derivative`` are expressed
      in the original unnormalized scale of ``preconditioner`` (returning ``None``
      when physical rescaling overflows ``float64`` so telemetry remains strictly
      JSON-finite). Scale-invariant normalized equivalents are always returned in
      ``preconditioner_scale``, ``normalized_last_accepted_step``,
      ``normalized_preconditioned_grad_norm``, and
      ``normalized_directional_derivative``.
    - ``kernel_mode="exact"`` (default) treats only exact ``0.0`` entries as
      kernel on exact diagonal preconditioners (rank-2 with ``p = 0``, or
      unprojected exact-diagonal rank-3), preserving arbitrarily small positive
      soft-window weights. On projected or non-diagonal dense operators,
      ``kernel_mode="exact"`` applies a ``64 * eps_float64`` (``~1.42e-14``)
      numerical zero floor on the normalized spectrum.
    - ``kernel_mode="threshold"`` classifies normalized eigenvalues
      ``<= preconditioner_tol`` as kernel and synchronously zeros them in updates.
    - ``preconditioner_null`` reports whether the returned subspace has a
      numerically suppressed descent direction (either an algebraic kernel or
      tiny positive weights along the gradient); ``encountered_preconditioner_null``
      tracks whether suppression occurred at any point before a potential rollback.
    - ``preconditioner_basis="auto"`` (default) infers whether a rank-3 operator
      acts on ``outer_frame.dims[1]`` (orbital space) or ``outer_frame.dims[2]``
      (column space), raising ``ValueError`` if both spaces match. Pass
      ``"orbital"`` or ``"outer"`` explicitly to disambiguate.
    - Rank-3 preconditioners require global Hermiticity on the supplied operator
      and positive semidefiniteness on the reduced free subspace. Structure,
      finiteness, Hermiticity, and rank-2 nonnegativity are validated even on
      the ``no_free_dimensions`` (``p == r`` or ``r == M``) fast path.

    ``omega_i_before`` is measured directly on the raw ``initial_frame`` and
    ``omega_i_after`` is measured directly on the cast returned ``subspace``
    using the same physical spread evaluator as
    :func:`~qten.wannier.gauge_invariant_spread`.

    When ``transport=None`` and ``stencil=None``, follows the exact
    :func:`~qten.wannier.build_neighbor_stencil` /
    :func:`~qten.wannier.gauge_invariant_spread` default (orbital embedding when
    ``outer_frame.dims[1]`` is a :class:`HilbertSpace`).
    """
    return _disentangle_subspace_core(
        outer_frame,
        initial_frame=initial_frame,
        frozen_frame=frozen_frame,
        stencil=stencil,
        transport=transport,
        scheme=scheme,
        method=method,
        representation=representation,
        preconditioner=preconditioner,
        preconditioner_tol=preconditioner_tol,
        check_kernel_compatibility=check_kernel_compatibility,
        kernel_mode=kernel_mode,
        preconditioner_basis=preconditioner_basis,
        mix=mix,
        step_size=step_size,
        max_backtrack=max_backtrack,
        max_iter=max_iter,
        grad_tol=grad_tol,
        relative_drop_tol=relative_drop_tol,
        stall_steps=stall_steps,
        orthonormality_tol=orthonormality_tol,
        chunk_k=chunk_k,
        _step_observer=None,
    )


def _disentangle_subspace_core(
    outer_frame: Tensor,
    *,
    initial_frame: Tensor,
    frozen_frame: Tensor | None = None,
    stencil: NeighborStencil | None = None,
    transport: TransportSpec = None,
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    method: Literal["grassmann", "fixed_point"] = "grassmann",
    representation: Literal["auto", "primal", "complement"] = "auto",
    preconditioner: Tensor | None = None,
    preconditioner_tol: float = 1e-10,
    check_kernel_compatibility: bool = True,
    kernel_mode: Literal["exact", "threshold"] = "exact",
    preconditioner_basis: Literal["auto", "orbital", "outer"] = "auto",
    mix: float = 0.5,
    step_size: float | None = None,
    max_backtrack: int = 12,
    max_iter: int = 500,
    grad_tol: float = 1e-8,
    relative_drop_tol: float = 1e-12,
    stall_steps: int = 3,
    orthonormality_tol: float = 1e-6,
    chunk_k: int | None = None,
    _step_observer: Callable[[int, float, torch.Tensor, bool, float, int], None] | None = None,
) -> DisentangleResult:
    if not isinstance(outer_frame, Tensor):
        raise TypeError(f"outer_frame must be a Tensor, got {type(outer_frame).__name__}.")
    if not isinstance(initial_frame, Tensor):
        raise TypeError(f"initial_frame must be a Tensor, got {type(initial_frame).__name__}.")
    if frozen_frame is not None and not isinstance(frozen_frame, Tensor):
        raise TypeError(
            f"frozen_frame must be a Tensor or None, got {type(frozen_frame).__name__}."
        )
    if preconditioner is not None and not isinstance(preconditioner, Tensor):
        raise TypeError(
            f"preconditioner must be a Tensor or None, got {type(preconditioner).__name__}."
        )
    if not isinstance(check_kernel_compatibility, bool):
        raise TypeError(
            "check_kernel_compatibility must be a bool, "
            f"got {type(check_kernel_compatibility).__name__}."
        )
    if outer_frame.rank() != 3:
        raise ValueError(
            f"outer_frame must be rank-3 (k, orb, m), got rank {outer_frame.rank()}."
        )
    if initial_frame.rank() != 3:
        raise ValueError(
            f"initial_frame must be rank-3 (k, orb, r), got rank {initial_frame.rank()}."
        )
    if frozen_frame is not None and frozen_frame.rank() != 3:
        raise ValueError(
            f"frozen_frame must be rank-3 (k, orb, p), got rank {frozen_frame.rank()}."
        )
    if scheme not in ("marzari_vanderbilt", "shortest_shell"):
        raise ValueError(
            f"scheme must be 'marzari_vanderbilt' or 'shortest_shell', got {scheme!r}."
        )
    if method not in ("grassmann", "fixed_point"):
        raise ValueError(
            f"method must be 'grassmann' or 'fixed_point', got {method!r}."
        )
    if representation not in ("auto", "primal", "complement"):
        raise ValueError(
            f"representation must be 'auto', 'primal', or 'complement', got {representation!r}."
        )
    if kernel_mode not in ("exact", "threshold"):
        raise ValueError(
            f"kernel_mode must be 'exact' or 'threshold', got {kernel_mode!r}."
        )
    if preconditioner_basis not in ("auto", "orbital", "outer"):
        raise ValueError(
            "preconditioner_basis must be 'auto', 'orbital', or 'outer', "
            f"got {preconditioner_basis!r}."
        )
    if preconditioner is not None and method != "grassmann":
        raise ValueError("preconditioner is only supported with method='grassmann'.")

    precond_tol_val = _validate_real_scalar(
        preconditioner_tol, "preconditioner_tol", allow_zero=False
    )
    mix_val = _validate_real_scalar(mix, "mix", allow_zero=False, upper=1.0)
    step_val = (
        None
        if step_size is None
        else _validate_real_scalar(step_size, "step_size", allow_zero=False)
    )
    max_bt = _validate_positive_int(max_backtrack, "max_backtrack")
    n_iter = _validate_positive_int(max_iter, "max_iter", allow_zero=True)
    grad_tol_val = _validate_real_scalar(grad_tol, "grad_tol", allow_zero=True)
    rel_drop_val = _validate_real_scalar(
        relative_drop_tol, "relative_drop_tol", allow_zero=True
    )
    stall_val = _validate_positive_int(stall_steps, "stall_steps")
    orth_tol_val = _validate_real_scalar(
        orthonormality_tol, "orthonormality_tol", allow_zero=False
    )
    chunk_val = (
        None if chunk_k is None else _validate_positive_int(chunk_k, "chunk_k")
    )

    for label, tensor in (
        ("outer_frame", outer_frame),
        ("initial_frame", initial_frame),
        ("frozen_frame", frozen_frame),
        ("preconditioner", preconditioner),
    ):
        if tensor is None:
            continue
        dt = tensor.data.dtype
        if dt == torch.bool or (not dt.is_floating_point and not dt.is_complex):
            raise TypeError(
                f"{label} must have floating or complex dtype, got {dt}."
            )
    device = outer_frame.data.device
    for label, tensor in (
        ("initial_frame", initial_frame),
        ("frozen_frame", frozen_frame),
        ("preconditioner", preconditioner),
    ):
        if tensor is not None and tensor.data.device != device:
            raise ValueError(
                f"{label} device ({tensor.data.device}) does not match "
                f"outer_frame device ({device})."
            )

    (
        outer_al,
        init_al,
        frz_al,
        eff_stencil,
        eff_transport,
        use_legacy_phases,
        orig_k_dim,
        orig_orb_dim,
        orig_init_col_dim,
    ) = _resolve_stencil_and_transport(
        outer_frame,
        initial_frame,
        frozen_frame,
        stencil=stencil,
        transport=transport,
        scheme=scheme,
    )

    n_k, n_orb, m_outer = (
        int(outer_al.data.shape[0]),
        int(outer_al.data.shape[1]),
        int(outer_al.data.shape[2]),
    )
    total_rank = int(init_al.data.shape[2])
    n_frozen = 0 if frz_al is None else int(frz_al.data.shape[2])

    if n_k <= 0 or n_orb <= 0:
        raise ValueError("Momentum and orbital dimensions must be positive.")
    if m_outer <= 0 or m_outer > n_orb:
        raise ValueError(
            f"outer_frame column count ({m_outer}) must be in [1, {n_orb}]."
        )
    if total_rank <= 0 or total_rank > m_outer:
        raise ValueError(
            f"initial_frame rank ({total_rank}) must be in [1, {m_outer}]."
        )
    if n_frozen < 0 or n_frozen > total_rank:
        raise ValueError(
            f"frozen_frame rank ({n_frozen}) must be in [0, {total_rank}]."
        )
    _validate_stencil_arrays(
        eff_stencil,
        n_k=n_k,
        n_orb=n_orb,
        check_orbital_phases=use_legacy_phases,
    )

    promoted = torch.promote_types(outer_al.data.dtype, init_al.data.dtype)
    if frz_al is not None:
        promoted = torch.promote_types(promoted, frz_al.data.dtype)
    if preconditioner is not None:
        promoted = torch.promote_types(promoted, preconditioner.data.dtype)
    t_dt = _transport_intrinsic_dtype(eff_transport)
    if t_dt is not None:
        promoted = torch.promote_types(promoted, t_dt)
    need_complex = promoted.is_complex or (
        eff_transport.requires_complex
        if eff_transport is not None
        else (eff_stencil.orbital_phases is not None)
    )
    work_dtype = torch.complex128 if need_complex else torch.float64
    out_dtype = _resolve_output_dtype(promoted, need_complex=need_complex)

    with torch.no_grad():
        outer_work = outer_al.data.detach().to(dtype=work_dtype)
        init_work = init_al.data.detach().to(dtype=work_dtype)
        frz_work = (
            None if frz_al is None else frz_al.data.detach().to(dtype=work_dtype)
        )

        _check_batch_finite(outer_work, "outer_frame", chunk_val)
        _check_batch_finite(init_work, "initial_frame", chunk_val)
        if frz_work is not None:
            _check_batch_finite(frz_work, "frozen_frame", chunk_val)

        err_outer = _max_gram_orth_error(outer_work, work_dtype, chunk_val)
        if err_outer > orth_tol_val:
            raise ValueError(
                f"outer_frame failed orthonormality check "
                f"(max ||F^H F - I||_F = {err_outer:.3e} > tol={orth_tol_val:.3e})."
            )
        err_init = _max_gram_orth_error(init_work, work_dtype, chunk_val)
        if err_init > orth_tol_val:
            raise ValueError(
                f"initial_frame failed orthonormality check "
                f"(max ||Q0^H Q0 - I||_F = {err_init:.3e} > tol={orth_tol_val:.3e})."
            )
        leak_init_outer = _max_containment_leakage(
            init_work, outer_work, work_dtype, chunk_val
        )
        if leak_init_outer > orth_tol_val:
            raise ValueError(
                f"initial_frame is not contained in outer_frame "
                f"(max leakage = {leak_init_outer:.3e} > tol={orth_tol_val:.3e})."
            )
        if frz_work is not None and n_frozen > 0:
            err_frz = _max_gram_orth_error(frz_work, work_dtype, chunk_val)
            if err_frz > orth_tol_val:
                raise ValueError(
                    f"frozen_frame failed orthonormality check "
                    f"(max ||Ff^H Ff - I||_F = {err_frz:.3e} > tol={orth_tol_val:.3e})."
                )
            leak_frz_init = _max_containment_leakage(
                frz_work, init_work, work_dtype, chunk_val
            )
            if leak_frz_init > orth_tol_val:
                raise ValueError(
                    f"frozen_frame is not contained in initial_frame "
                    f"(max leakage = {leak_frz_init:.3e} > tol={orth_tol_val:.3e})."
                )
            leak_frz_outer = _max_containment_leakage(
                frz_work, outer_work, work_dtype, chunk_val
            )
            if leak_frz_outer > orth_tol_val:
                raise ValueError(
                    f"frozen_frame is not contained in outer_frame "
                    f"(max leakage = {leak_frz_outer:.3e} > tol={orth_tol_val:.3e})."
                )

        bound_transport, eb_tensor = _bind_transport_and_phases(
            outer_al,
            eff_stencil,
            eff_transport,
            use_legacy_phases,
            device=device,
            work_dtype=work_dtype,
        )
        nb_tensor = torch.from_numpy(
            np.array(eff_stencil.neighbors, dtype=np.int64, copy=True)
        ).to(device=device)
        b_vectors = eff_stencil.b_vectors
        weights = eff_stencil.weights
        weight_sum = float(np.sum(weights))

        def _wrap_output(data_work: torch.Tensor, *, keep_init_cols: bool) -> Tensor:
            col_dim = orig_init_col_dim if keep_init_cols else IndexSpace.linear(total_rank)
            out_t = Tensor(
                data=data_work.to(dtype=out_dtype),
                dims=(outer_al.dims[0], outer_al.dims[1], col_dim),
            )
            if out_t.dims[0] is not orig_k_dim and out_t.dims[0] != orig_k_dim:
                out_t = out_t.align(0, orig_k_dim)
            if out_t.dims[1] is not orig_orb_dim and out_t.dims[1] != orig_orb_dim:
                out_t = out_t.align(1, orig_orb_dim)
            return out_t

        # Physical baseline spread measured directly on raw initial_frame
        omega_i_before = _eval_frame_spread(
            init_work,
            b_vectors,
            weights,
            nb_tensor,
            bound_transport,
            eb_tensor,
            weight_sum=weight_sum,
            total_rank=total_rank,
            chunk_k=chunk_val,
        )

        # Validate preconditioner structure even on the zero-free-dimensions fast path
        validated_precond = (
            None
            if preconditioner is None
            else _validate_preconditioner_structure(
                preconditioner,
                outer_al,
                work_dtype=work_dtype,
                preconditioner_tol=precond_tol_val,
                preconditioner_basis=preconditioner_basis,
                chunk_k=chunk_val,
            )
        )

        # Zero-free-dimensions fast path: avoid passing 0-column arrays to eigh/SVD
        if n_frozen == total_rank or total_rank == m_outer:
            precond_scale_nf: float | None = 1.0 if preconditioner is None else 0.0
            om_after, _gn_b, _pgn_b, _dd_b, _pgn_hb, _dd_hb, _pn_b, orth_e, outer_l, frz_l, _chg = (
                _eval_returned_metrics(
                    init_work,
                    outer_work,
                    frz_work if n_frozen > 0 else None,
                    init_work,
                    None,
                    None,
                    0.0,
                    b_vectors,
                    weights,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                    out_dtype=out_dtype,
                    force_unchanged=True,
                )
            )
            return {
                "subspace": _wrap_output(init_work, keep_init_cols=True),
                "omega_i_before": omega_i_before,
                "omega_i_after": om_after,
                "omega_i_history": (omega_i_before,),
                "changed": False,
                "converged": True,
                "rolled_back": False,
                "stop_reason": "no_free_dimensions",
                "attempted_steps": 0,
                "accepted_steps": 0,
                "final_grad_norm": 0.0,
                "preconditioned_grad_norm": 0.0,
                "directional_derivative": 0.0,
                "preconditioner_scale": precond_scale_nf,
                "normalized_last_accepted_step": None,
                "normalized_preconditioned_grad_norm": 0.0,
                "normalized_directional_derivative": 0.0,
                "preconditioner_null": False,
                "encountered_preconditioner_null": False,
                "representation": "primal",
                "last_accepted_step": None,
                "max_orth_error": orth_e,
                "max_outer_leakage": outer_l,
                "max_frozen_leakage": frz_l,
            }

        # Two-step complement reduction for uniform-rank frozen_frame
        if frz_work is not None and n_frozen > 0:
            m_free = m_outer - n_frozen
            r_free = total_rank - n_frozen
            proj_tol = max(1e-4, 10.0 * orth_tol_val)
            frz_t = Tensor(
                data=frz_work,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(n_frozen)),
            )
            outer_t = Tensor(
                data=outer_work,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(m_outer)),
            )
            init_t = Tensor(
                data=init_work,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(total_rank)),
            )
            f_free_t = orthogonal_complement(
                frz_t,
                ambient=outer_t,
                rank=m_free,
                method="eigh",
                orthonormality_tol=orth_tol_val,
                containment_tol=orth_tol_val,
                projector_tol=proj_tol,
                chunk_size=chunk_val,
            )
            x0_t = orthogonal_complement(
                frz_t,
                ambient=init_t,
                rank=r_free,
                method="eigh",
                orthonormality_tol=orth_tol_val,
                containment_tol=orth_tol_val,
                projector_tol=proj_tol,
                chunk_size=chunk_val,
            )
            f_free = f_free_t.data
            f_frz: torch.Tensor | None = frz_work
            y0_raw = torch.matmul(f_free.mH, x0_t.data)
            e_ff = _precompute_frozen_frozen_overlap(
                frz_work,
                b_vectors,
                weights,
                nb_tensor,
                bound_transport,
                eb_tensor,
                chunk_val,
            )
        else:
            f_free = outer_work
            f_frz = None
            e_ff = 0.0
            y0_raw = torch.matmul(f_free.mH, init_work)

        y0_pol = _grassmann_retract_polar(y0_raw, None, 0.0, chunk_val)
        if y0_pol is None:
            raise ValueError("Initial reduced frame is rank-deficient inside outer_frame.")
        y_cur = y0_pol

        d_free: torch.Tensor | None = None
        d_is_diag = False
        d_max = 1.0
        if preconditioner is not None:
            d_free, d_is_diag, d_max = _prepare_psd_preconditioner(
                preconditioner,
                outer_al,
                outer_work,
                f_free,
                y_cur,
                n_frozen=n_frozen,
                work_dtype=work_dtype,
                preconditioner_tol=precond_tol_val,
                orth_tol_val=orth_tol_val,
                check_kernel_compatibility=check_kernel_compatibility,
                kernel_mode=kernel_mode,
                preconditioner_basis=preconditioner_basis,
                chunk_k=chunk_val,
                _validated=validated_precond,
            )

        def _is_precond_null(gn: float, p_gn_hat: float, dd_hat: float) -> bool:
            if d_free is None or gn <= grad_tol_val:
                return False
            return (
                d_max == 0.0
                or p_gn_hat <= grad_tol_val
                or (-dd_hat) <= grad_tol_val * grad_tol_val
            )

        m_free = m_outer - n_frozen
        r_free = total_rank - n_frozen
        r_comp = m_free - r_free
        if representation == "primal":
            use_complement = False
        elif representation == "complement":
            use_complement = True
        else:
            m_bias_bytes = (
                n_k * m_free * m_free * torch.empty((), dtype=work_dtype).element_size()
            )
            use_complement = (
                (0 < r_comp < r_free)
                and (n_iter >= 2)
                and (m_bias_bytes <= 2 * 1024**3)
            )
        rep_used: Literal["primal", "complement"] = (
            "complement" if use_complement else "primal"
        )

        z_cur: torch.Tensor | None = None
        m_bias: torch.Tensor | None = None
        e_const = 0.0
        edge_list: list[tuple[int, float]] = []
        if use_complement:
            y0_t = Tensor(
                data=y0_pol,
                dims=(
                    outer_al.dims[0],
                    IndexSpace.linear(m_free),
                    IndexSpace.linear(r_free),
                ),
            )
            z0_t = orthogonal_complement(
                y0_t,
                rank=r_comp,
                method="eigh",
                orthonormality_tol=orth_tol_val,
                projector_tol=max(1e-4, 10.0 * orth_tol_val),
                chunk_size=chunk_val,
            )
            z_cur = z0_t.data
            nb_np = np.asarray(eff_stencil.neighbors, dtype=np.int64)
            edge_list = _pair_adjoint_edges(weights, nb_np, bound_transport, eb_tensor)
            m_bias, e_const = _precompute_complement_bias(
                f_free,
                f_frz,
                e_ff,
                edge_list,
                b_vectors,
                nb_tensor,
                bound_transport,
                eb_tensor,
                chunk_val,
            )

        attempted_steps = 0
        accepted_steps = 0
        converged = False
        rolled_back = False
        precond_null = False
        stop_reason: StopReason = "max_iters"
        last_accepted_step: float | None = None
        normalized_last_accepted_step: float | None = None
        w_abs = float(np.sum(np.abs(weights)))
        eta_ref_hat = 0.25 / max(w_abs, 1e-15)
        history: list[float] = [omega_i_before]

        if method == "grassmann":
            if use_complement:
                assert z_cur is not None and m_bias is not None
                omega_internal_init, g_cur, grad_norm = _eval_omega_and_grad_comp(
                    z_cur,
                    f_free,
                    m_bias,
                    e_const,
                    edge_list,
                    b_vectors,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                )
                xi_cur, p_grad_norm_hat, dir_deriv_hat = _apply_psd_preconditioner(
                    z_cur, g_cur, d_free, d_is_diag, chunk_val
                )
            else:
                omega_internal_init, g_cur, grad_norm = _eval_omega_and_grad(
                    y_cur,
                    f_free,
                    f_frz,
                    e_ff,
                    b_vectors,
                    weights,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                )
                xi_cur, p_grad_norm_hat, dir_deriv_hat = _apply_psd_preconditioner(
                    y_cur, g_cur, d_free, d_is_diag, chunk_val
                )
            omega_cur = omega_internal_init

            if grad_norm <= grad_tol_val:
                converged = True
                stop_reason = "grad_tol"
            elif dir_deriv_hat > 1e-14 * max(grad_norm * p_grad_norm_hat, 1.0):
                converged = False
                stop_reason = "non_descent_direction"
            elif _is_precond_null(grad_norm, p_grad_norm_hat, dir_deriv_hat):
                converged = False
                precond_null = True
                stop_reason = "preconditioner_null"
            elif n_iter == 0:
                converged = False
                stop_reason = "max_iters"
            else:
                if step_val is None:
                    eta_hat_init = eta_ref_hat
                    eta_hat_max = 4.0 * eta_ref_hat
                else:
                    if d_free is not None and d_max > 0.0:
                        eta_hat_user = (step_val * d_max) * d_max
                        if not math.isfinite(eta_hat_user) or eta_hat_user <= 0.0:
                            raise ValueError(
                                "Scaled step_size * d_max^2 must be finite and positive "
                                f"(got {eta_hat_user!r} for step_size={step_val!r}, d_max={d_max:.3e})."
                            )
                    else:
                        eta_hat_user = step_val
                    eta_hat_init = eta_hat_user
                    eta_hat_max = eta_hat_user
                eta_hat = eta_hat_init
                stall_streak = 0
                tiny_stall_streak = 0

                for _it in range(n_iter):
                    attempted_steps += 1
                    direction = xi_cur
                    moved = False
                    prev_omega = omega_cur
                    eta_hat_used = 0.0

                    bt_used = 0
                    for _bt in range(max_bt):
                        if use_complement:
                            assert z_cur is not None and m_bias is not None
                            state_cand = _grassmann_retract_polar(
                                z_cur, direction, eta_hat, chunk_val
                            )
                            if state_cand is not None:
                                omega_cand = _eval_omega_only_comp(
                                    state_cand,
                                    f_free,
                                    m_bias,
                                    e_const,
                                    edge_list,
                                    b_vectors,
                                    nb_tensor,
                                    bound_transport,
                                    eb_tensor,
                                    weight_sum=weight_sum,
                                    total_rank=total_rank,
                                    chunk_k=chunk_val,
                                )
                            else:
                                omega_cand = float("nan")
                        else:
                            state_cand = _grassmann_retract_polar(
                                y_cur, direction, eta_hat, chunk_val
                            )
                            if state_cand is not None:
                                omega_cand = _eval_omega_only(
                                    state_cand,
                                    f_free,
                                    f_frz,
                                    b_vectors,
                                    weights,
                                    nb_tensor,
                                    bound_transport,
                                    eb_tensor,
                                    weight_sum=weight_sum,
                                    total_rank=total_rank,
                                    chunk_k=chunk_val,
                                )
                            else:
                                omega_cand = float("nan")
                        if state_cand is not None:
                            armijo_ok = (
                                math.isfinite(omega_cand)
                                and omega_cand <= prev_omega + _ARMIJO_C * eta_hat * dir_deriv_hat
                                and (omega_cand < prev_omega or dir_deriv_hat == 0.0)
                            )
                            if armijo_ok:
                                if use_complement:
                                    z_cur = state_cand
                                    y_cur = _transport_primal_step(y_cur, z_cur, chunk_val)
                                else:
                                    y_cur = state_cand
                                omega_cur = omega_cand
                                accepted_steps += 1
                                bt_used = int(_bt)
                                eta_hat_used = float(eta_hat)
                                normalized_last_accepted_step = eta_hat_used
                                raw_step = (
                                    (eta_hat_used / d_max) / d_max
                                    if (d_free is not None and d_max > 0.0)
                                    else eta_hat_used
                                )
                                last_accepted_step = _finite_or_none(raw_step)
                                eta_hat = min(eta_hat * _BACKTRACK_GROWTH, eta_hat_max)
                                moved = True
                                break
                        eta_hat *= _BACKTRACK_SHRINK

                    if not moved:
                        converged = False
                        stop_reason = "line_search_failed"
                        break

                    if use_complement:
                        assert z_cur is not None and m_bias is not None
                        omega_cur, g_cur, grad_norm = _eval_omega_and_grad_comp(
                            z_cur,
                            f_free,
                            m_bias,
                            e_const,
                            edge_list,
                            b_vectors,
                            nb_tensor,
                            bound_transport,
                            eb_tensor,
                            weight_sum=weight_sum,
                            total_rank=total_rank,
                            chunk_k=chunk_val,
                        )
                        xi_cur, p_grad_norm_hat, dir_deriv_hat = _apply_psd_preconditioner(
                            z_cur, g_cur, d_free, d_is_diag, chunk_val
                        )
                    else:
                        omega_cur, g_cur, grad_norm = _eval_omega_and_grad(
                            y_cur,
                            f_free,
                            f_frz,
                            e_ff,
                            b_vectors,
                            weights,
                            nb_tensor,
                            bound_transport,
                            eb_tensor,
                            weight_sum=weight_sum,
                            total_rank=total_rank,
                            chunk_k=chunk_val,
                        )
                        xi_cur, p_grad_norm_hat, dir_deriv_hat = _apply_psd_preconditioner(
                            y_cur, g_cur, d_free, d_is_diag, chunk_val
                        )
                    history.append(omega_cur)
                    if _step_observer is not None:
                        ext_eta_used = (
                            0.0 if last_accepted_step is None else float(last_accepted_step)
                        )
                        if use_complement:
                            assert z_cur is not None
                            _step_observer(
                                accepted_steps, omega_cur, z_cur, True, ext_eta_used, bt_used
                            )
                        else:
                            _step_observer(
                                accepted_steps, omega_cur, y_cur, False, ext_eta_used, bt_used
                            )
                    drop = prev_omega - omega_cur

                    if grad_norm <= grad_tol_val:
                        converged = True
                        stop_reason = "grad_tol"
                        break
                    if dir_deriv_hat > 1e-14 * max(grad_norm * p_grad_norm_hat, 1.0):
                        converged = False
                        stop_reason = "non_descent_direction"
                        break
                    if _is_precond_null(grad_norm, p_grad_norm_hat, dir_deriv_hat):
                        converged = False
                        precond_null = True
                        stop_reason = "preconditioner_null"
                        break
                    drop_thresh = rel_drop_val * max(abs(prev_omega), 1.0)
                    if drop <= drop_thresh:
                        tiny_step_limited = (eta_hat_used < 1e-4 * eta_ref_hat) and (
                            eta_ref_hat * (-dir_deriv_hat) > drop_thresh
                        )
                        if tiny_step_limited:
                            tiny_stall_streak += 1
                            stall_streak = 0
                            if tiny_stall_streak >= stall_val:
                                converged = False
                                stop_reason = "stalled"
                                break
                        else:
                            stall_streak += 1
                            tiny_stall_streak = 0
                            if stall_streak >= stall_val:
                                converged = True
                                stop_reason = "relative_drop"
                                break
                    else:
                        stall_streak = 0
                        tiny_stall_streak = 0
        else:
            b_frz = None
            if use_complement:
                assert z_cur is not None and m_bias is not None
                m_feas, omega_internal_init, grad_norm = _eval_m_tot_and_omega_comp(
                    z_cur,
                    f_free,
                    m_bias,
                    e_const,
                    edge_list,
                    b_vectors,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                )
            else:
                b_frz = (
                    None
                    if f_frz is None
                    else _precompute_frozen_operator(
                        f_free,
                        f_frz,
                        b_vectors,
                        weights,
                        nb_tensor,
                        bound_transport,
                        eb_tensor,
                        chunk_val,
                    )
                )
                m_feas, omega_internal_init, grad_norm = _eval_m_tot_and_omega(
                    y_cur,
                    f_free,
                    b_frz,
                    e_ff,
                    b_vectors,
                    weights,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                )
            omega_cur = omega_internal_init

            if grad_norm <= grad_tol_val:
                converged = True
                stop_reason = "grad_tol"
            elif n_iter == 0:
                converged = False
                stop_reason = "max_iters"
            else:
                # Reuse m_feas directly as m_mix to avoid holding an extra (N_k, m, m) copy
                m_mix = m_feas
                del m_feas
                conv_drop_streak = 0
                osc_stall_streak = 0
                proj_stable_tol = max(1e-8, 10.0 * math.sqrt(max(rel_drop_val, 0.0)))
                step_k = n_k if chunk_val is None else chunk_val

                for _it in range(n_iter):
                    attempted_steps += 1
                    prev_omega = omega_cur
                    if use_complement:
                        assert z_cur is not None and m_bias is not None
                        z_new = torch.empty_like(z_cur)
                        for k0 in range(0, n_k, step_k):
                            k1 = min(k0 + step_k, n_k)
                            _ev, vec = batched_cpu_linalg(torch.linalg.eigh, m_mix[k0:k1])
                            z_new[k0:k1] = vec[..., :r_comp]
                        d_proj = _rms_projector_displacement(z_new, z_cur, chunk_val)
                        m_feas_new, omega_new, grad_norm_new = _eval_m_tot_and_omega_comp(
                            z_new,
                            f_free,
                            m_bias,
                            e_const,
                            edge_list,
                            b_vectors,
                            nb_tensor,
                            bound_transport,
                            eb_tensor,
                            weight_sum=weight_sum,
                            total_rank=total_rank,
                            chunk_k=chunk_val,
                        )
                        z_cur = z_new
                    else:
                        y_new = torch.empty_like(y_cur)
                        for k0 in range(0, n_k, step_k):
                            k1 = min(k0 + step_k, n_k)
                            _ev, vec = batched_cpu_linalg(torch.linalg.eigh, m_mix[k0:k1])
                            y_new[k0:k1] = vec[..., -r_free:]
                        d_proj = _rms_projector_displacement(y_new, y_cur, chunk_val)
                        m_feas_new, omega_new, grad_norm_new = _eval_m_tot_and_omega(
                            y_new,
                            f_free,
                            b_frz,
                            e_ff,
                            b_vectors,
                            weights,
                            nb_tensor,
                            bound_transport,
                            eb_tensor,
                            weight_sum=weight_sum,
                            total_rank=total_rank,
                            chunk_k=chunk_val,
                        )
                        y_cur = y_new

                    history.append(omega_new)
                    accepted_steps += 1
                    if _step_observer is not None:
                        if use_complement:
                            assert z_cur is not None
                            _step_observer(accepted_steps, omega_new, z_cur, True, mix_val, 0)
                        else:
                            _step_observer(accepted_steps, omega_new, y_cur, False, mix_val, 0)
                    m_mix.mul_(1.0 - mix_val).add_(m_feas_new, alpha=mix_val)
                    m_mix = 0.5 * (m_mix + m_mix.mH)

                    omega_cur = omega_new
                    grad_norm = grad_norm_new

                    if grad_norm_new <= grad_tol_val:
                        del m_feas_new
                        converged = True
                        stop_reason = "grad_tol"
                        break
                    drop = prev_omega - omega_new
                    if 0.0 <= drop <= rel_drop_val * max(abs(prev_omega), 1.0):
                        if d_proj <= proj_stable_tol:
                            conv_drop_streak += 1
                            osc_stall_streak = 0
                            if conv_drop_streak >= stall_val:
                                if use_complement:
                                    assert z_cur is not None
                                    r_fp = _unmixed_fixed_point_residual(
                                        z_cur, -m_feas_new, chunk_val
                                    )
                                else:
                                    r_fp = _unmixed_fixed_point_residual(
                                        y_cur, m_feas_new, chunk_val
                                    )
                                del m_feas_new
                                if r_fp <= proj_stable_tol:
                                    converged = True
                                    stop_reason = "relative_drop"
                                else:
                                    converged = False
                                    stop_reason = "stalled"
                                break
                        else:
                            osc_stall_streak += 1
                            conv_drop_streak = 0
                            if osc_stall_streak >= stall_val:
                                del m_feas_new
                                converged = False
                                stop_reason = "stalled"
                                break
                    else:
                        conv_drop_streak = 0
                        osc_stall_streak = 0
                    del m_feas_new

                if not math.isfinite(omega_cur) or omega_cur > (
                    omega_internal_init + _ROLLBACK_REL_TOL * max(abs(omega_internal_init), 1.0)
                ):
                    rolled_back = True
                    converged = False
                    stop_reason = "stalled"

        use_initial = rolled_back or accepted_steps == 0
        if use_initial:
            subspace_work = init_work
            keep_init_cols = True
        else:
            if use_complement:
                assert z_cur is not None
                if method == "grassmann":
                    y_trans = _transport_primal_step(y_cur, z_cur, chunk_val)
                    y_pol = _grassmann_retract_polar(y_trans, None, 0.0, chunk_val)
                    y_cur = y_trans if y_pol is None else y_pol
                else:
                    z_cur_t = Tensor(
                        data=z_cur,
                        dims=(
                            outer_al.dims[0],
                            IndexSpace.linear(m_free),
                            IndexSpace.linear(r_comp),
                        ),
                    )
                    y_tilde_t = orthogonal_complement(
                        z_cur_t,
                        rank=r_free,
                        method="eigh",
                        orthonormality_tol=orth_tol_val,
                        projector_tol=max(1e-4, 10.0 * orth_tol_val),
                        chunk_size=chunk_val,
                    )
                    y_cur = _polar_align_frame(y_tilde_t.data, y0_pol, chunk_val)
            if f_frz is not None:
                x_fin = torch.matmul(f_free, y_cur)
                subspace_work = torch.cat((f_frz, x_fin), dim=-1)
                keep_init_cols = False
            else:
                subspace_work = torch.matmul(f_free, y_cur)
                keep_init_cols = True

        (
            omega_after,
            grad_norm_after,
            p_grad_norm_after,
            dir_deriv_after,
            p_grad_norm_hat_after,
            dir_deriv_hat_after,
            precond_null_after,
            orth_e,
            outer_l,
            frz_l,
            changed,
        ) = _eval_returned_metrics(
            subspace_work,
            outer_work,
            f_frz,
            init_work,
            f_free,
            f_frz,
            e_ff,
            b_vectors,
            weights,
            nb_tensor,
            bound_transport,
            eb_tensor,
            d_free=d_free,
            d_is_diag=d_is_diag,
            d_max=d_max,
            grad_tol_val=grad_tol_val,
            weight_sum=weight_sum,
            total_rank=total_rank,
            chunk_k=chunk_val,
            out_dtype=out_dtype,
            force_unchanged=use_initial,
        )

        # Shared post-cast final acceptance gate (protects against dtype-rounding regressions)
        if not use_initial:
            eps_out = float(torch.finfo(out_dtype).eps)
            omega_scale = max(abs(omega_i_before), w_abs * float(total_rank), 1.0)
            output_omega_tol = max(_ROLLBACK_REL_TOL, 64.0 * eps_out) * omega_scale
            output_orth_tol = max(orth_tol_val, 32.0 * eps_out * math.sqrt(float(total_rank)))
            output_constraint_tol = max(
                orth_tol_val,
                32.0 * eps_out * math.sqrt(float(max(total_rank, n_frozen))),
            )
            if not _post_cast_gate_ok(
                omega_before=omega_i_before,
                omega_after=omega_after,
                grad_norm_after=grad_norm_after,
                orth_err=orth_e,
                outer_leak=outer_l,
                frz_leak=frz_l,
                has_frozen=f_frz is not None,
                output_omega_tol=output_omega_tol,
                output_orth_tol=output_orth_tol,
                output_constraint_tol=output_constraint_tol,
            ):
                rolled_back = True
                converged = False
                stop_reason = "stalled"
                subspace_work = init_work
                keep_init_cols = True
                (
                    omega_after,
                    grad_norm_after,
                    p_grad_norm_after,
                    dir_deriv_after,
                    p_grad_norm_hat_after,
                    dir_deriv_hat_after,
                    precond_null_after,
                    orth_e,
                    outer_l,
                    frz_l,
                    changed,
                ) = _eval_returned_metrics(
                    subspace_work,
                    outer_work,
                    f_frz,
                    init_work,
                    f_free,
                    f_frz,
                    e_ff,
                    b_vectors,
                    weights,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    d_free=d_free,
                    d_is_diag=d_is_diag,
                    d_max=d_max,
                    grad_tol_val=grad_tol_val,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                    out_dtype=out_dtype,
                    force_unchanged=True,
                )

        if stop_reason == "grad_tol" and (
            not math.isfinite(grad_norm_after) or grad_norm_after > grad_tol_val
        ):
            converged = False
            stop_reason = "stalled"

        return {
            "subspace": _wrap_output(subspace_work, keep_init_cols=keep_init_cols),
            "omega_i_before": omega_i_before,
            "omega_i_after": omega_after,
            "omega_i_history": tuple(history),
            "changed": changed,
            "converged": converged,
            "rolled_back": rolled_back,
            "stop_reason": stop_reason,
            "attempted_steps": attempted_steps,
            "accepted_steps": accepted_steps,
            "final_grad_norm": grad_norm_after,
            "preconditioned_grad_norm": p_grad_norm_after,
            "directional_derivative": dir_deriv_after,
            "preconditioner_scale": 1.0 if d_free is None else _finite_or_none(d_max),
            "normalized_last_accepted_step": normalized_last_accepted_step,
            "normalized_preconditioned_grad_norm": p_grad_norm_hat_after,
            "normalized_directional_derivative": dir_deriv_hat_after,
            "preconditioner_null": bool(precond_null_after),
            "encountered_preconditioner_null": bool(precond_null or precond_null_after),
            "representation": rep_used,
            "last_accepted_step": last_accepted_step,
            "max_orth_error": orth_e,
            "max_outer_leakage": outer_l,
            "max_frozen_leakage": frz_l,
        }
