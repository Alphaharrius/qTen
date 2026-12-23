"""PSD preconditioner validation, spectral scaling, and kernel-mode projection.

Layer 2 of :mod:`qten.wannier` (depends only on :mod:`qten.wannier._constraints`).
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from ..linalg._numerics import div_real_scalar as _div_real_scalar
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.tensors import Tensor
from ._constraints import (
    _check_batch_finite,
    _frob_sq,
    _hermitize_chunked_,
    _spaces_match,
)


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
            h_err = float(
                torch.linalg.matrix_norm(d_c - d_c.mH, ord="fro").amax().item()
            )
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
                torch.zeros(
                    (n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device
                ),
                False,
                0.0,
            )
        d_free = torch.empty(
            (n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device
        )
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
                torch.zeros(
                    (n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device
                ),
                False,
                0.0,
            )
        if is_orb:
            d_free = torch.empty(
                (n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device
            )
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
                    d_free.diagonal(dim1=-2, dim2=-1)
                    .real.to(dtype=torch.float64)
                    .contiguous()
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
            d_free = torch.empty(
                (n_k, m_free, m_free), dtype=work_dtype, device=outer_work.device
            )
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
    return (
        xi,
        math.sqrt(float(p_gn_sq.item()) / float(n_k)),
        float(dd_sum.item()) / float(n_k),
    )
