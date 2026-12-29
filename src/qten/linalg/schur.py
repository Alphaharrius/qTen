"""
Batched block Schur-complement solver for QTen tensors.

Computes :math:`S = A - B D^{-1} C` along the final two matrix axes via
direct linear solves without assuming Hermiticity or inverting ``D`` explicitly.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import torch

from ..symbolics import MomentumBlockSpace, MomentumSpace, same_rays
from ..symbolics.state_space import lazy_momentum_block
from ._parallel import batched_cpu_linalg
from .ops import (
    _batch_axis_matches,
    _batch_matrix_norm,
    _common_torch_device,
    _safe_vector_norm,
)
from .tensors import Tensor


def _is_lattice_bridged_schur_axis(a_ax: Any, b_ax: Any, c_ax: Any, d_ax: Any) -> bool:
    """Return True if ``(a, b, c, d)`` form a valid diagonal lattice-inference Schur bridge.

    Specifically: ``a`` lives on ``MomentumSpace(A)``, ``d`` lives on ``MomentumSpace(D)``
    with the same reciprocal basis, periodic boundaries, and fractional k-ordering as ``A``,
    ``b`` lives on ``MomentumBlockSpace(left=A, right=D)``, and ``c`` lives on
    ``MomentumBlockSpace(left=D, right=A)``.
    """
    if not (
        isinstance(a_ax, MomentumSpace)
        and isinstance(d_ax, MomentumSpace)
        and isinstance(b_ax, MomentumBlockSpace)
        and isinstance(c_ax, MomentumBlockSpace)
    ):
        return False
    if not _batch_axis_matches(a_ax, d_ax):
        return False
    if not (_batch_axis_matches(a_ax, b_ax) and _batch_axis_matches(a_ax, c_ax)):
        return False
    bb = lazy_momentum_block(b_ax)
    cb = lazy_momentum_block(c_ax)
    if bb is not None and cb is not None:
        n_k = int(a_ax.dim)
        id_idx = np.arange(n_k, dtype=bb.left_idx.dtype)
        return (
            (bb.left_space is a_ax or bb.left_space == a_ax)
            and (bb.right_space is d_ax or bb.right_space == d_ax)
            and (cb.left_space is d_ax or cb.left_space == d_ax)
            and (cb.right_space is a_ax or cb.right_space == a_ax)
            and bool(np.array_equal(bb.left_idx, id_idx))
            and bool(np.array_equal(bb.right_idx, id_idx))
            and bool(np.array_equal(cb.left_idx, id_idx))
            and bool(np.array_equal(cb.right_idx, id_idx))
        )
    return (
        (b_ax.left() is a_ax or b_ax.left() == a_ax)
        and (b_ax.right() is d_ax or b_ax.right() == d_ax)
        and (c_ax.left() is d_ax or c_ax.left() == d_ax)
        and (c_ax.right() is a_ax or c_ax.right() == a_ax)
    )


def schur_complement(
    a: Tensor,
    b: Tensor,
    c: Tensor,
    d: Tensor,
    *,
    solver: Literal["solve"] = "solve",
    hermitian_d: bool = False,
    assume_hermitian_d: bool = False,
    min_singular_value_tol: float | None = None,
    rel_singular_value_tol: float | None = None,
    chunk_size: int | None = None,
    stats: dict[str, Any] | None = None,
    compute_residual: bool = True,
) -> Tensor:
    r"""Evaluate the general block Schur complement :math:`S = A - B D^{-1} C`.

    Solves :math:`D X = C` over all leading batch axes using linear solves and
    subtracts :math:`B X` from :math:`A`, preserving exact non-Hermitian and
    anti-Hermitian structure (e.g., complex Green's-function shifts). Singular
    blocks raise an error rather than falling back silently to a pseudoinverse.

    Parameters
    ----------
    a, b, c, d : Tensor
        Block tensors of equal rank :math:`(\ge 2)` acting on matrix axes
        ``(m, n)``, ``(m, p)``, ``(p, n)``, and ``(p, p)`` respectively.
    solver : {"solve"}, default="solve"
        Linear solver backend used for :math:`D X = C`.
    hermitian_d : bool, default=False
        When ``True``, verifies that ``d`` is Hermitian within relative
        tolerance ``1e-10`` (after aligning its final two Hilbert axes) and
        uses ``eigvalsh`` for singular-value monitoring with exact ``svdvals``
        consistency checks when small anti-Hermitian drift could alter the
        conditioning outcome.
    assume_hermitian_d : bool, default=False
        Requires ``hermitian_d=True``. When ``True``, trusts that ``d`` is
        already Hermitian by construction and skips per-chunk Hermiticity checks
        and ``svdvals`` ambiguity fallback.
    min_singular_value_tol : float or None, optional
        If provided, raises ``RuntimeError`` when
        :math:`\min_k \sigma_{\min}(D_k) \le \text{min\_singular\_value\_tol}`.
    rel_singular_value_tol : float or None, optional
        If provided, raises ``RuntimeError`` when scale-invariant
        :math:`\min_k (\sigma_{\min}(D_k) / \sigma_{\max}(D_k)) \le \text{rel\_singular\_value\_tol}`.
    chunk_size : int or None, optional
        Optional batch chunk size to bound intermediate solver memory.
    stats : dict[str, Any] or None, optional
        If provided, populated in place with full-precision conditioning and
        residual diagnostics: ``min_singular_value``, ``max_singular_value``,
        ``rel_min_singular_value``, ``solve_residual``, ``rel_solve_residual``,
        ``base_norm``, and ``correction_norm``.
    compute_residual : bool, default=True
        When ``False`` and ``stats`` is provided, skips computing
        ``solve_residual`` and ``rel_solve_residual`` (leaving them ``None``)
        while retaining all conditioning guards and singular-value metadata.

    Returns
    -------
    Tensor
        Tensor with ``dims == a.dims`` representing :math:`A - B D^{-1} C`.
    """
    if solver != "solve":
        raise ValueError(f"Unknown Schur solver {solver!r}; expected 'solve'.")
    if assume_hermitian_d and not hermitian_d:
        raise ValueError("assume_hermitian_d=True requires hermitian_d=True.")
    for name, tol_val in (
        ("min_singular_value_tol", min_singular_value_tol),
        ("rel_singular_value_tol", rel_singular_value_tol),
    ):
        if tol_val is not None:
            if (
                isinstance(tol_val, bool)
                or not math.isfinite(float(tol_val))
                or float(tol_val) < 0.0
            ):
                raise ValueError(
                    f"{name} must be finite and non-negative, got {tol_val!r}."
                )
    if chunk_size is not None and (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ValueError(
            f"chunk_size must be a positive integer or None, got {chunk_size!r}."
        )

    rank_ = a.rank()
    if rank_ < 2 or b.rank() != rank_ or c.rank() != rank_ or d.rank() != rank_:
        raise ValueError(
            "schur_complement expects four tensors of equal rank >= 2, got "
            f"{(a.rank(), b.rank(), c.rank(), d.rank())}."
        )
    if int(d.dims[-2].dim) != int(d.dims[-1].dim):
        raise ValueError(
            "Block D must be square on its last two axes, got "
            f"({d.dims[-2].dim}, {d.dims[-1].dim})."
        )

    for axis in range(rank_ - 2):
        target = a.dims[axis]
        if _is_lattice_bridged_schur_axis(
            target, b.dims[axis], c.dims[axis], d.dims[axis]
        ):
            continue
        if b.dims[axis] is not target and b.dims[axis] != target:
            b = b.align(axis, target)
        if c.dims[axis] is not target and c.dims[axis] != target:
            c = c.align(axis, target)
        if d.dims[axis] is not target and d.dims[axis] != target:
            d = d.align(axis, target)

    if hermitian_d:
        if not same_rays(d.dims[-2], d.dims[-1]):
            raise ValueError(
                "hermitian_d=True requires D's last two dimensions to span the same Hilbert space."
            )
        if d.dims[-2] is not d.dims[-1] and d.dims[-2] != d.dims[-1]:
            d = d.align(rank_ - 1, d.dims[-2])

    if b.dims[-2] is not a.dims[-2] and b.dims[-2] != a.dims[-2]:
        b = b.align(rank_ - 2, a.dims[-2])
    if b.dims[-1] is not d.dims[-1] and b.dims[-1] != d.dims[-1]:
        b = b.align(rank_ - 1, d.dims[-1])
    if c.dims[-2] is not d.dims[-2] and c.dims[-2] != d.dims[-2]:
        c = c.align(rank_ - 2, d.dims[-2])
    if c.dims[-1] is not a.dims[-1] and c.dims[-1] != a.dims[-1]:
        c = c.align(rank_ - 1, a.dims[-1])

    target_device = _common_torch_device(a, b, c, d)
    a_data = a.data if a.data.device == target_device else a.data.to(target_device)
    b_data = b.data if b.data.device == target_device else b.data.to(target_device)
    c_data = c.data if c.data.device == target_device else c.data.to(target_device)
    d_data = d.data if d.data.device == target_device else d.data.to(target_device)

    out_dtype = torch.promote_types(
        torch.promote_types(a_data.dtype, b_data.dtype),
        torch.promote_types(c_data.dtype, d_data.dtype),
    )
    if not (out_dtype.is_floating_point or out_dtype.is_complex):
        out_dtype = torch.float64
    any_complex = (
        a_data.is_complex()
        or b_data.is_complex()
        or c_data.is_complex()
        or d_data.is_complex()
    )
    work_dtype = torch.complex128 if any_complex else torch.float64

    batch_shape = a_data.shape[:-2]
    n_batch = math.prod(batch_shape) if batch_shape else 1
    m = int(a_data.shape[-2])
    n = int(a_data.shape[-1])
    p = int(d_data.shape[-1])

    if n_batch == 0 or p == 0:
        if n_batch > 0 and not bool(torch.isfinite(a_data).all().item()):
            raise RuntimeError("Schur complement input contains non-finite values.")
        out_data = a_data.to(dtype=out_dtype).clone()
        if n_batch > 0 and not bool(torch.isfinite(out_data).all().item()):
            raise RuntimeError(
                f"Schur complement output overflowed target dtype {out_dtype}."
            )
        if stats is not None:
            base_norm = 0.0 if n_batch == 0 else _safe_vector_norm(a_data)
            stats.clear()
            stats.update(
                {
                    "min_singular_value": float("inf"),
                    "max_singular_value": 0.0,
                    "rel_min_singular_value": float("inf"),
                    "solve_residual": 0.0 if compute_residual else None,
                    "rel_solve_residual": 0.0 if compute_residual else None,
                    "base_norm": base_norm,
                    "correction_norm": 0.0,
                }
            )
        return Tensor(data=out_data, dims=a.dims)

    a_flat = a_data.reshape(n_batch, m, n)
    b_flat = b_data.reshape(n_batch, m, p)
    c_flat = c_data.reshape(n_batch, p, n)
    d_flat = d_data.reshape(n_batch, p, p)
    out = torch.empty((n_batch, m, n), dtype=out_dtype, device=target_device)

    if chunk_size is None:
        elem_bytes = 16 if any_complex else 8
        mat_bytes = max(1, p * p * elem_bytes)
        target_bytes = 64 * 1024 * 1024
        step = (
            n_batch
            if (n_batch * mat_bytes) <= target_bytes
            else max(1, target_bytes // mat_bytes)
        )
    else:
        step = int(chunk_size)
    check_cond = (
        min_singular_value_tol is not None
        or rel_singular_value_tol is not None
        or stats is not None
    )

    min_sv = float("inf")
    max_sv = 0.0
    rel_min_sv = float("inf")
    solve_res = 0.0
    rel_solve_res = 0.0
    base_norm = 0.0
    corr_norm = 0.0

    for st in range(0, n_batch, step):
        en = min(n_batch, st + step)
        a_c = a_flat[st:en].to(dtype=work_dtype)
        b_c = b_flat[st:en].to(dtype=work_dtype)
        c_c = c_flat[st:en].to(dtype=work_dtype)
        d_c = d_flat[st:en].to(dtype=work_dtype)
        if not all(bool(torch.isfinite(x).all().item()) for x in (a_c, b_c, c_c, d_c)):
            raise RuntimeError("Schur complement input contains non-finite values.")

        d_scale = d_c.abs().amax(dim=(-2, -1))
        safe_d_scale = torch.where(d_scale > 0.0, d_scale, torch.ones_like(d_scale))
        d_scaled = d_c / safe_d_scale.unsqueeze(-1).unsqueeze(-1)

        skew_norm_s: torch.Tensor | None = None
        if hermitian_d and not assume_hermitian_d:
            skew_scaled = 0.5 * (d_scaled - d_scaled.mH)
            skew_norm_s = torch.linalg.matrix_norm(skew_scaled, ord="fro", dim=(-2, -1))
            d_norm_s = torch.linalg.matrix_norm(d_scaled, ord="fro", dim=(-2, -1))
            safe_d_norm_s = torch.where(
                d_norm_s > 0.0, d_norm_s, torch.ones_like(d_norm_s)
            )
            ratios = torch.where(
                d_scale > 0.0,
                (2.0 * skew_norm_s) / safe_d_norm_s,
                torch.zeros_like(d_scale),
            )
            max_ratio = float(ratios.amax().item())
            if not math.isfinite(max_ratio) or max_ratio > 1e-10:
                raise ValueError(
                    "hermitian_d=True requires D to be Hermitian within relative "
                    f"tolerance 1e-10 (got max residual ratio {max_ratio:.3e})."
                )

        if check_cond:
            if hermitian_d:
                d_herm_s = 0.5 * d_scaled + 0.5 * d_scaled.mH
                svals_s = batched_cpu_linalg(torch.linalg.eigvalsh, d_herm_s).abs()
                s_min_s = svals_s.amin(dim=-1)
                s_max_s = svals_s.amax(dim=-1)
                if skew_norm_s is not None and bool((skew_norm_s > 0.0).any().item()):
                    upper = s_max_s + skew_norm_s
                    safe_upper = torch.where(upper > 0.0, upper, torch.ones_like(upper))
                    lower_s = (s_min_s - skew_norm_s).clamp_min(0.0)
                    ambig = skew_norm_s > 1e-6 * s_min_s
                    if min_singular_value_tol is not None:
                        ambig = ambig | (
                            (d_scale * lower_s) <= float(min_singular_value_tol)
                        )
                    if rel_singular_value_tol is not None:
                        ambig = ambig | (
                            (lower_s / safe_upper) <= float(rel_singular_value_tol)
                        )
                    if bool(ambig.any().item()):
                        exact_svals = batched_cpu_linalg(
                            torch.linalg.svdvals, d_scaled[ambig]
                        )
                        s_min_s = s_min_s.clone()
                        s_max_s = s_max_s.clone()
                        s_min_s[ambig] = exact_svals.amin(dim=-1)
                        s_max_s[ambig] = exact_svals.amax(dim=-1)
            else:
                svals_s = batched_cpu_linalg(torch.linalg.svdvals, d_scaled)
                s_min_s = svals_s.amin(dim=-1)
                s_max_s = svals_s.amax(dim=-1)

            s_min_k = d_scale * s_min_s
            s_max_k = d_scale * s_max_s
            cur_min_sv = float(s_min_k.amin().item())
            cur_max_sv = float(s_max_k.amax().item())
            safe_s_max_s = torch.where(s_max_s > 0.0, s_max_s, torch.ones_like(s_max_s))
            rel_sv_k = torch.where(
                s_max_s > 0.0,
                s_min_s / safe_s_max_s,
                torch.zeros_like(s_min_s),
            )
            cur_rel_min_sv = float(rel_sv_k.amin().item())

            if min_singular_value_tol is not None and cur_min_sv <= float(
                min_singular_value_tol
            ):
                raise RuntimeError(
                    "Schur complement D block violated min_singular_value_tol: "
                    f"min_sv={cur_min_sv:.6e} <= {float(min_singular_value_tol):.6e}."
                )
            if rel_singular_value_tol is not None and cur_rel_min_sv <= float(
                rel_singular_value_tol
            ):
                raise RuntimeError(
                    "Schur complement D block violated rel_singular_value_tol: "
                    f"rel_min_sv={cur_rel_min_sv:.6e} <= "
                    f"{float(rel_singular_value_tol):.6e}."
                )

            min_sv = min(min_sv, cur_min_sv)
            max_sv = max(max_sv, cur_max_sv)
            rel_min_sv = min(rel_min_sv, cur_rel_min_sv)

        if bool(
            ((d_scale > 0.0) & ((d_scale < 1e-100) | (d_scale > 1e100))).any().item()
        ):
            c_scale = c_c.abs().amax(dim=(-2, -1))
            safe_c_scale = torch.where(c_scale > 0.0, c_scale, torch.ones_like(c_scale))
            x_s = torch.linalg.solve(
                d_scaled, c_c / safe_c_scale.unsqueeze(-1).unsqueeze(-1)
            )
            x_c = x_s * (c_scale / safe_d_scale).unsqueeze(-1).unsqueeze(-1)
        else:
            x_c = torch.linalg.solve(d_c, c_c)
        if not bool(torch.isfinite(x_c).all().item()):
            raise RuntimeError(
                "Schur complement linear solve produced non-finite values."
            )

        if stats is not None and compute_residual:
            r_c = torch.matmul(d_c, x_c) - c_c
            d_max = d_scale
            x_max = x_c.abs().amax(dim=(-2, -1))
            c_max = c_c.abs().amax(dim=(-2, -1))
            scale_k = torch.maximum(d_max * x_max, c_max)
            safe_s = torch.where(scale_k > 0.0, scale_k, torch.ones_like(scale_k))
            r_norm_scaled = _batch_matrix_norm(r_c / safe_s.unsqueeze(-1).unsqueeze(-1))
            res_k = torch.where(
                scale_k > 0.0,
                scale_k * r_norm_scaled,
                torch.zeros_like(scale_k),
            )
            d_norm = _batch_matrix_norm(d_c)
            x_norm = _batch_matrix_norm(x_c)
            c_norm = _batch_matrix_norm(c_c)
            denom_raw = (d_norm / safe_s) * x_norm + (c_norm / safe_s)
            safe_denom_s = torch.where(
                denom_raw > 0.0, denom_raw, torch.ones_like(denom_raw)
            )
            rel_k = torch.where(
                scale_k > 0.0,
                r_norm_scaled / safe_denom_s,
                torch.zeros_like(scale_k),
            )
            solve_res = max(solve_res, float(res_k.amax().item()))
            rel_solve_res = max(rel_solve_res, float(rel_k.amax().item()))

        corr_c = torch.matmul(b_c, x_c)
        out_c = a_c - corr_c
        if not bool(torch.isfinite(out_c).all().item()):
            raise RuntimeError("Schur complement output contains non-finite values.")
        out_cast = out_c.to(dtype=out_dtype)
        if not bool(torch.isfinite(out_cast).all().item()):
            raise RuntimeError(
                f"Schur complement output overflowed target dtype {out_dtype}."
            )

        if stats is not None:
            base_norm = math.hypot(base_norm, _safe_vector_norm(a_c))
            corr_norm = math.hypot(corr_norm, _safe_vector_norm(corr_c))

        out[st:en] = out_cast

    if stats is not None:
        stats.clear()
        stats.update(
            {
                "min_singular_value": min_sv,
                "max_singular_value": max_sv,
                "rel_min_singular_value": rel_min_sv,
                "solve_residual": solve_res if compute_residual else None,
                "rel_solve_residual": rel_solve_res if compute_residual else None,
                "base_norm": base_norm,
                "correction_norm": corr_norm,
            }
        )

    return Tensor(data=out.reshape(a_data.shape), dims=a.dims)
