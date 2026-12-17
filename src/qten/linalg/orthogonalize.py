"""
Tensor-aware matrix orthogonalization routines for QTen.

This module provides orthogonalization algorithms that operate on
[`Tensor`][qten.linalg.tensors.Tensor] objects while preserving symbolic
dimension metadata.

Public orthogonalizations
-------------------------
- [`lowdin_orthonormalize`][qten.linalg.orthogonalize.lowdin_orthonormalize]
  Symmetric orthonormalization of matrix columns using the positive-definite
  inverse square root of their Gram matrix (via ``"svd"`` or chunked
  ``"eigh"``).
- [`lowdin_join`][qten.linalg.orthogonalize.lowdin_join]
  Fast joint Lowdin orthonormalization of a near-orthogonal block pair
  ``[left, right]`` using a block binomial expansion with per-item Hermitian
  ``eigh`` fallback.

Conventions
-----------
All orthogonalizations act on the last two tensor dimensions as matrix axes.
The penultimate axis labels the ambient row space, the final axis labels the
columns to orthonormalize, and any leading dimensions are treated as batch
axes. The input dimensions and their ordering are preserved in the result.

The routines require every matrix in the batch to have full column rank at
the requested numerical tolerance. Consequently, the number of columns
cannot exceed the dimension of the row space. A rank-deficient input raises
an error rather than silently dropping columns or changing symbolic spaces.

Unlike the routines in [`qten.linalg.decompose`][qten.linalg.decompose], these
functions return a transformed tensor rather than decomposition factors.
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal, cast

import torch

from ..symbolics import IndexSpace
from ._parallel import batched_cpu_linalg
from .decompose import svd
from .tensors import Tensor, cat

_MAX_FAST_BLOCK_TOL = 0.03
_MAX_FAST_DIAG_TOL = 1e-12


def _lowdin_eigh_flat(
    flat: torch.Tensor,
    *,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
    rank_tolerance: float,
    chunk_size: int | None,
) -> torch.Tensor:
    """Chunked Hermitian ``eigh(X^H X)^{-1/2}`` on ``(n_batch, n_row, n_col)``."""
    n_batch, n_row, n_col = int(flat.shape[0]), int(flat.shape[1]), int(flat.shape[2])
    if n_batch == 0 or n_col == 0:
        return flat.to(dtype=out_dtype).clone()
    out = torch.empty((n_batch, n_row, n_col), dtype=out_dtype, device=flat.device)
    step = n_batch if chunk_size is None else int(chunk_size)
    for st in range(0, n_batch, step):
        en = min(n_batch, st + step)
        x = flat[st:en].to(dtype=work_dtype)
        gram = torch.matmul(x.mH, x)
        gram = 0.5 * (gram + gram.mH)
        ev, vec = batched_cpu_linalg(torch.linalg.eigh, gram)
        cur_min = float(ev[..., 0].amin().item())
        if cur_min <= rank_tolerance:
            raise RuntimeError(
                "Lowdin orthonormalization encountered linearly dependent columns: "
                f"minimum Gram eigenvalue={cur_min:.6e}."
            )
        xv = torch.matmul(x, vec)
        xv.mul_(torch.rsqrt(ev).unsqueeze(-2))
        out[st:en] = torch.matmul(xv, vec.mH).to(dtype=out_dtype)
    return out


def _apply_block_binomial(
    a_f: torch.Tensor,
    b_f: torch.Tensor,
    d1_f: torch.Tensor,
    d2_f: torch.Tensor,
    c_f: torch.Tensor,
    *,
    order: Literal[0, 2, 4],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate block binomial inverse square root of ``[[I+D1, C], [C^H, I+D2]]``."""
    if order == 0:
        return a_f, b_f
    m1 = torch.matmul(c_f, c_f.mH)
    m2 = torch.matmul(c_f.mH, c_f)
    if order == 2:
        delta1 = -0.5 * d1_f + (3.0 / 8.0) * m1
        delta2 = -0.5 * d2_f + (3.0 / 8.0) * m2
        c12 = -0.5 * (c_f + (5.0 / 8.0) * torch.matmul(c_f, m2))
    else:
        m1_2 = torch.matmul(m1, m1)
        m2_2 = torch.matmul(m2, m2)
        m1_3 = torch.matmul(m1_2, m1)
        m2_3 = torch.matmul(m2_2, m2)
        m1_4 = torch.matmul(m1_2, m1_2)
        m2_4 = torch.matmul(m2_2, m2_2)
        delta1 = (
            -0.5 * d1_f
            + (3.0 / 8.0) * m1
            + (35.0 / 128.0) * m1_2
            + (231.0 / 1024.0) * m1_3
            + (6435.0 / 32768.0) * m1_4
        )
        delta2 = (
            -0.5 * d2_f
            + (3.0 / 8.0) * m2
            + (35.0 / 128.0) * m2_2
            + (231.0 / 1024.0) * m2_3
            + (6435.0 / 32768.0) * m2_4
        )
        odd_poly = (
            (5.0 / 8.0) * m2
            + (63.0 / 128.0) * m2_2
            + (429.0 / 1024.0) * m2_3
            + (12155.0 / 32768.0) * m2_4
        )
        c12 = -0.5 * (c_f + torch.matmul(c_f, odd_poly))
    w1_f = a_f + torch.matmul(a_f, delta1) + torch.matmul(b_f, c12.mH)
    w2_f = b_f + torch.matmul(b_f, delta2) + torch.matmul(a_f, c12)
    return w1_f, w2_f


def lowdin_orthonormalize(
    tensor: Tensor,
    rank_tolerance: float = 1e-10,
    *,
    method: Literal["svd", "eigh"] = "svd",
    chunk_size: int | None = None,
) -> Tensor:
    r"""Symmetrically orthonormalize the columns of a tensor.

    Applies the Lowdin transformation
    \(A \mapsto A(A^\dagger A)^{-1/2}\) independently to every matrix in the
    leading batch dimensions. The input dimensions are preserved.

    Parameters
    ----------
    tensor : Tensor
        Input whose last two dimensions are the row and column matrix axes.
    rank_tolerance : float, default=1e-10
        Minimum allowed eigenvalue of the column Gram matrix. A non-positive
        value or one at or below this threshold indicates linearly dependent
        columns.
    method : {"svd", "eigh"}, default="svd"
        Backend factorization. ``"svd"`` runs a batched thin SVD. ``"eigh"``
        computes chunked Hermitian eigendecompositions of the smaller Gram
        matrix \(A^\dagger A\).
    chunk_size : int or None, default=None
        Optional batch chunk size used by ``method="eigh"`` to bound memory.

    Returns
    -------
    Tensor
        A tensor with the same dimensions and orthonormal columns.

    Raises
    ------
    ValueError
        If the input has fewer than two dimensions, ``rank_tolerance`` is
        negative, ``method`` is unknown, or ``chunk_size`` is not positive.
    RuntimeError
        If any matrix in the batch has linearly dependent columns at the
        requested tolerance.
    """
    if tensor.rank() < 2:
        raise ValueError(
            "Input tensor must have at least two dimensions for Lowdin "
            "orthonormalization."
        )
    if rank_tolerance < 0:
        raise ValueError("rank_tolerance must be non-negative.")
    if method not in ("svd", "eigh"):
        raise ValueError(
            f"Unknown Lowdin method {method!r}; expected 'svd' or 'eigh'."
        )
    if chunk_size is not None and (
        isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1
    ):
        raise ValueError(
            f"chunk_size must be a positive integer or None, got {chunk_size!r}."
        )

    if tensor.dims[-1].dim > tensor.dims[-2].dim:
        minimum_gram_eigenvalue = 0.0
        raise RuntimeError(
            "Lowdin orthonormalization encountered linearly dependent columns: "
            f"minimum Gram eigenvalue={minimum_gram_eigenvalue:.6e}."
        )

    if method == "eigh":
        data = tensor.data
        batch_shape = data.shape[:-2]
        n_batch = math.prod(batch_shape) if batch_shape else 1
        n_row, n_col = int(data.shape[-2]), int(data.shape[-1])
        work_dtype = torch.complex128 if data.is_complex() else torch.float64
        out_flat = _lowdin_eigh_flat(
            data.reshape(n_batch, n_row, n_col),
            work_dtype=work_dtype,
            out_dtype=data.dtype,
            rank_tolerance=float(rank_tolerance),
            chunk_size=chunk_size,
        )
        return Tensor(data=out_flat.reshape(data.shape), dims=tensor.dims)

    decomposition = svd(tensor, full_matrices=False)
    minimum_singular_value = cast(float, decomposition.S.amin().item())
    minimum_gram_eigenvalue = minimum_singular_value**2
    if minimum_gram_eigenvalue <= rank_tolerance:
        raise RuntimeError(
            "Lowdin orthonormalization encountered linearly dependent columns: "
            f"minimum Gram eigenvalue={minimum_gram_eigenvalue:.6e}."
        )

    return decomposition.U @ decomposition.Vh


def lowdin_join(
    left: Tensor,
    right: Tensor,
    *,
    rank_tolerance: float = 1e-12,
    chunk_size: int = 512,
    block_tol: float = 0.03,
    diag_tol: float = 1e-12,
    stats: dict[str, Any] | None = None,
) -> Tensor:
    r"""Jointly Lowdin-orthonormalize concatenated blocks ``[left, right]``.

    When each block is individually near-orthonormal
    (\(\|D_1\|_F, \|D_2\|_F \le \min(\text{diag\_tol}, 10^{-12})\) for
    \(D_1 = A^\dagger A - I, D_2 = B^\dagger B - I\)), their cross-overlap is
    small (\(\|A^\dagger B\|_F < \min(\text{block\_tol}, 0.03)\)), and the
    conservative Weyl eigenvalue lower bound
    \(1 - \max(\|D_1\|_F, \|D_2\|_F) - \|A^\dagger B\|_F > \text{rank\_tolerance}\)
    holds, a block binomial series (orders 0, 2, or 4) evaluates
    \([A, B](G)^{-1/2}\) without full-matrix eigendecomposition or full-tensor
    concatenation copies. Any batch element outside the validated fast regime
    falls back independently to exact Hermitian ``eigh`` on the assembled Gram
    matrix.

    Parameters
    ----------
    left, right : Tensor
        Input tensors of equal rank \((\ge 2)\) matching on all axes except the
        column axis (last dimension).
    rank_tolerance : float, default=1e-12
        Minimum allowed Gram eigenvalue enforced on both the fast path (via
        the conservative Weyl lower bound) and the exact ``eigh`` fallback.
    chunk_size : int, default=512
        Batch chunk size for processing flattened leading axes.
    block_tol : float, default=0.03
        Requested maximum Frobenius norm of \(A^\dagger B\) for the block
        binomial fast path (capped internally at ``0.03``).
    diag_tol : float, default=1e-12
        Requested maximum Frobenius departure from \(I\) on each diagonal
        Gram block for the fast path (capped internally at ``1e-12``).
    stats : dict[str, Any] or None, optional
        If provided, populated in place with path counts (``total``, ``fast``,
        ``fallback``), ``max_series_order``, ``max_cross_fro``,
        ``max_diag_fro``, and ``elapsed_s``.

    Returns
    -------
    Tensor
        Jointly orthonormalized tensor with columns concatenated along the last
        axis.
    """
    t0 = time.perf_counter()
    rank_ = left.rank()
    if rank_ < 2 or right.rank() != rank_:
        raise ValueError(
            "lowdin_join expects two tensors of identical rank >= 2, "
            f"got ranks {rank_} and {right.rank()}."
        )
    if rank_tolerance < 0:
        raise ValueError("rank_tolerance must be non-negative.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(
            f"chunk_size must be a positive integer, got {chunk_size!r}."
        )
    if block_tol <= 0:
        raise ValueError("block_tol must be positive.")
    if diag_tol < 0:
        raise ValueError("diag_tol must be non-negative.")

    for axis in range(rank_ - 1):
        if (
            left.dims[axis] is not right.dims[axis]
            and left.dims[axis] != right.dims[axis]
        ):
            right = right.align(axis, left.dims[axis])

    left_data = left.data
    right_data = right.data.to(device=left_data.device)
    out_dtype = torch.promote_types(left_data.dtype, right_data.dtype)
    work_dtype = (
        torch.complex128
        if (left_data.is_complex() or right_data.is_complex())
        else torch.float64
    )

    batch_shape = left_data.shape[:-2]
    n_batch = math.prod(batch_shape) if batch_shape else 1
    n_row = int(left_data.shape[-2])
    n1 = int(left_data.shape[-1])
    n2 = int(right_data.shape[-1])
    n_tot = n1 + n2

    lead_dims = tuple(IndexSpace.linear(1) for _ in range(rank_ - 1))
    lead_shape = (1,) * (rank_ - 1)
    tiny_left = Tensor(
        data=torch.empty((*lead_shape, n1), dtype=out_dtype, device=left_data.device),
        dims=(*lead_dims, left.dims[-1]),
    )
    tiny_right = Tensor(
        data=torch.empty((*lead_shape, n2), dtype=out_dtype, device=left_data.device),
        dims=(*lead_dims, right.dims[-1]),
    )
    out_col_dim = cat((tiny_left, tiny_right), dim=-1).dims[-1]
    out_dims = (*left.dims[:-1], out_col_dim)

    if n_tot > n_row:
        raise RuntimeError(
            "Lowdin orthonormalization encountered linearly dependent columns: "
            "minimum Gram eigenvalue=0.000000e+00."
        )

    out_shape = (*batch_shape, n_row, n_tot)
    if n_batch == 0 or n_tot == 0:
        if stats is not None:
            stats.clear()
            stats.update(
                {
                    "total": n_batch,
                    "fast": 0,
                    "fallback": 0,
                    "max_series_order": None,
                    "max_cross_fro": 0.0,
                    "max_diag_fro": 0.0,
                    "elapsed_s": time.perf_counter() - t0,
                }
            )
        return Tensor(
            data=torch.empty(out_shape, dtype=out_dtype, device=left_data.device),
            dims=out_dims,
        )

    if n1 == 0 or n2 == 0:
        nonempty = right_data if n1 == 0 else left_data
        out_flat = _lowdin_eigh_flat(
            nonempty.reshape(n_batch, n_row, n_tot),
            work_dtype=work_dtype,
            out_dtype=out_dtype,
            rank_tolerance=float(rank_tolerance),
            chunk_size=chunk_size,
        )
        if stats is not None:
            stats.clear()
            stats.update(
                {
                    "total": n_batch,
                    "fast": 0,
                    "fallback": n_batch,
                    "max_series_order": None,
                    "max_cross_fro": 0.0,
                    "max_diag_fro": 0.0,
                    "elapsed_s": time.perf_counter() - t0,
                }
            )
        return Tensor(data=out_flat.reshape(out_shape), dims=out_dims)

    left_flat = left_data.reshape(n_batch, n_row, n1)
    right_flat = right_data.reshape(n_batch, n_row, n2)
    out = torch.empty((n_batch, n_row, n_tot), dtype=out_dtype, device=left_data.device)
    eye1 = torch.eye(n1, dtype=work_dtype, device=left_data.device)
    eye2 = torch.eye(n2, dtype=work_dtype, device=left_data.device)

    eff_block_tol = min(float(block_tol), _MAX_FAST_BLOCK_TOL)
    eff_diag_tol = min(float(diag_tol), _MAX_FAST_DIAG_TOL)
    eff_rank_tol = float(rank_tolerance)

    fast_count = 0
    fallback_count = 0
    max_order: int | None = None
    max_c_fro = 0.0
    max_diag_fro = 0.0

    for st in range(0, n_batch, int(chunk_size)):
        en = min(n_batch, st + int(chunk_size))
        chunk_len = en - st
        a = left_flat[st:en].to(dtype=work_dtype)
        b = right_flat[st:en].to(dtype=work_dtype)

        g11 = torch.matmul(a.mH, a)
        g11 = 0.5 * (g11 + g11.mH)
        g22 = torch.matmul(b.mH, b)
        g22 = 0.5 * (g22 + g22.mH)
        c_mat = torch.matmul(a.mH, b)

        d1 = g11 - eye1
        d2 = g22 - eye2
        d1_fro = torch.linalg.matrix_norm(d1, ord="fro", dim=(-2, -1))
        d2_fro = torch.linalg.matrix_norm(d2, ord="fro", dim=(-2, -1))
        c_fro = torch.linalg.matrix_norm(c_mat, ord="fro", dim=(-2, -1))

        diag_max = torch.maximum(d1_fro, d2_fro)
        max_c_fro = max(max_c_fro, float(c_fro.amax().item()))
        max_diag_fro = max(max_diag_fro, float(diag_max.amax().item()))

        rank_lower_bound = 1.0 - diag_max - c_fro
        fast_mask = (
            (c_fro < eff_block_tol)
            & (diag_max <= eff_diag_tol)
            & (rank_lower_bound > eff_rank_tol)
        )
        n_fast = int(fast_mask.sum().item())
        if n_fast > 0:
            if n_fast == chunk_len:
                a_f, b_f = a, b
                d1_f, d2_f, c_f = d1, d2, c_mat
                c_fro_f, d1_fro_f, d2_fro_f = c_fro, d1_fro, d2_fro
            else:
                a_f = a[fast_mask]
                b_f = b[fast_mask]
                d1_f = d1[fast_mask]
                d2_f = d2[fast_mask]
                c_f = c_mat[fast_mask]
                c_fro_f = c_fro[fast_mask]
                d1_fro_f = d1_fro[fast_mask]
                d2_fro_f = d2_fro[fast_mask]

            c_max = float(c_fro_f.amax().item())
            d_max = float(torch.maximum(d1_fro_f, d2_fro_f).amax().item())
            order_used: Literal[0, 2, 4]
            if c_max <= 1e-15 and d_max <= 1e-15:
                order_used = 0
            elif c_max < 2e-4:
                order_used = 2
            else:
                order_used = 4

            w1_f, w2_f = _apply_block_binomial(
                a_f, b_f, d1_f, d2_f, c_f, order=order_used
            )
            if n_fast == chunk_len:
                out[st:en, :, :n1] = w1_f.to(dtype=out_dtype)
                out[st:en, :, n1:] = w2_f.to(dtype=out_dtype)
            else:
                out[st:en][fast_mask] = torch.cat((w1_f, w2_f), dim=-1).to(
                    dtype=out_dtype
                )
            fast_count += n_fast
            max_order = (
                int(order_used)
                if max_order is None
                else max(max_order, int(order_used))
            )

        n_fb = chunk_len - n_fast
        if n_fb > 0:
            if n_fb == chunk_len:
                g11_fb, g22_fb, c_fb = g11, g22, c_mat
                x_fb = torch.cat((a, b), dim=-1)
            else:
                fb_mask = ~fast_mask
                g11_fb = g11[fb_mask]
                g22_fb = g22[fb_mask]
                c_fb = c_mat[fb_mask]
                x_fb = torch.cat((a[fb_mask], b[fb_mask]), dim=-1)

            gram_fb = torch.empty(
                (n_fb, n_tot, n_tot), dtype=work_dtype, device=left_data.device
            )
            gram_fb[:, :n1, :n1] = g11_fb
            gram_fb[:, :n1, n1:] = c_fb
            gram_fb[:, n1:, :n1] = c_fb.mH
            gram_fb[:, n1:, n1:] = g22_fb
            gram_fb = 0.5 * (gram_fb + gram_fb.mH)
            ev, vec = batched_cpu_linalg(torch.linalg.eigh, gram_fb)
            cur_min = float(ev[..., 0].amin().item())
            if cur_min <= float(rank_tolerance):
                raise RuntimeError(
                    "Lowdin orthonormalization encountered linearly dependent columns: "
                    f"minimum Gram eigenvalue={cur_min:.6e}."
                )
            xv = torch.matmul(x_fb, vec)
            xv.mul_(torch.rsqrt(ev).unsqueeze(-2))
            w_fb = torch.matmul(xv, vec.mH).to(dtype=out_dtype)
            if n_fb == chunk_len:
                out[st:en] = w_fb
            else:
                out[st:en][fb_mask] = w_fb
            fallback_count += n_fb

    if stats is not None:
        stats.clear()
        stats.update(
            {
                "total": n_batch,
                "fast": fast_count,
                "fallback": fallback_count,
                "max_series_order": max_order,
                "max_cross_fro": max_c_fro,
                "max_diag_fro": max_diag_fro,
                "elapsed_s": time.perf_counter() - t0,
            }
        )
    return Tensor(data=out.reshape(out_shape), dims=out_dims)
