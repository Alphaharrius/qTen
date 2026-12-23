"""Primal and low-rank complement SMV objectives, gradients, polar retractions, and telemetry.

Layer 2 of :mod:`qten.wannier` (depends on :mod:`qten.wannier._constraints` and
:mod:`qten.wannier._preconditioner`). Preserves all specialized fast Polar
retractions and primal parallel-transport paths verbatim.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..geometries.transport import BoundGeometryTransport
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.complement import orthogonal_complement
from ..linalg.tensors import Tensor
from ..symbolics import IndexSpace
from ._constraints import (
    _change_tolerance,
    _finite_or_none,
    _frob_sq,
    _frob_sq_last,
    _max_containment_leakage,
    _max_gram_orth_error,
    _max_projector_distance,
)
from ._preconditioner import _apply_psd_preconditioner

_RETRACT_MIN_EIG = 1e-14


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
            y[k0:k1] if direction is None else (y[k0:k1] + step_size * direction[k0:k1])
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
            if (
                eb_np is not None
                and float(np.max(np.abs(eb_np[b_neg] - eb_np[b_pos].conj()))) > 1e-13
            ):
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
            c1 = (
                ((s_a * s_a) / (cos_a * (1.0 + cos_a)))
                .to(dtype=y_c.dtype)
                .unsqueeze(-2)
            )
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
    m_full = torch.zeros(
        (n_k, m_free, m_free), dtype=f_free.dtype, device=f_free.device
    )
    e_full = torch.zeros((), dtype=torch.float64, device=f_free.device)

    for b_idx, w_eff in edge_list:
        b_vec = b_vectors[b_idx]
        eb_b = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            src_idx = torch.arange(k0, k1, dtype=torch.long, device=f_free.device)
            dst_idx = nb_tensor[b_idx, k0:k1]
            s_e = _transport_overlap(
                bound_transport,
                eb_b,
                f_free[src_idx],
                f_free[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
            )
            e_full = e_full + w_eff * _frob_sq(s_e)
            m_full[k0:k1].add_(torch.matmul(s_e, s_e.mH), alpha=w_eff)
            _scatter_add_0(m_full, dst_idx, w_eff * torch.matmul(s_e.mH, s_e))

    _hermitize_chunked_(m_full, chunk_k)
    e_const = e_ff + float(e_full.item())
    if f_frz is not None:
        b_frz = torch.zeros(
            (n_k, m_free, m_free), dtype=f_free.dtype, device=f_free.device
        )
        for b_idx, w_eff in edge_list:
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
                b_frz[k0:k1].add_(torch.matmul(a_of, a_of.mH), alpha=w_eff)
                a_fo = _transport_overlap(
                    bound_transport,
                    eb_b,
                    f_frz[src_idx],
                    f_free[dst_idx],
                    b_vec,
                    src_idx,
                    dst_idx,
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
                bound_transport,
                eb_b,
                x_z[src_idx],
                x_z[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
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
                bound_transport,
                eb_b,
                f_free[src_idx],
                x_z[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
            )
            m_q_op[k0:k1].add_(torch.matmul(a_out, a_out.mH), alpha=w_eff)

            a_in = _transport_overlap(
                bound_transport,
                eb_b,
                x_z[src_idx],
                f_free[dst_idx],
                b_vec,
                src_idx,
                dst_idx,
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
) -> tuple[
    float,
    float,
    float | None,
    float | None,
    float,
    float,
    bool,
    float,
    float,
    float,
    bool,
]:
    """Re-evaluate spread, gradient/preconditioner metrics, leakages, and ``changed`` post-cast."""
    cast_check = subspace_work.to(dtype=out_dtype).to(dtype=subspace_work.dtype)
    orth_err = _max_gram_orth_error(cast_check, subspace_work.dtype, chunk_k)
    outer_leak = _max_containment_leakage(
        cast_check, outer_work, subspace_work.dtype, chunk_k
    )
    frz_leak = (
        0.0
        if frozen_work is None
        else _max_containment_leakage(
            frozen_work, cast_check, subspace_work.dtype, chunk_k
        )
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
            x_cast = cast_check - torch.matmul(
                f_frz, torch.matmul(f_frz.mH, cast_check)
            )
            y_proj = torch.matmul(f_free.mH, x_cast)
            r_free = int(total_rank - f_frz.shape[-1])
            x_raw_t = Tensor(
                data=cast_check,
                dims=(
                    IndexSpace.linear(n_k),
                    IndexSpace.linear(int(cast_check.shape[1])),
                    IndexSpace.linear(total_rank),
                ),
            )
            f_frz_t = Tensor(
                data=f_frz,
                dims=(
                    IndexSpace.linear(n_k),
                    IndexSpace.linear(int(f_frz.shape[1])),
                    IndexSpace.linear(int(f_frz.shape[2])),
                ),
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
        p_grad_norm_hat_clean = (
            0.0 if p_grad_norm_hat == 0.0 else float(p_grad_norm_hat)
        )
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
