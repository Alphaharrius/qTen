r"""
StateSpace-aware linear-algebra tensor operations for QTen.

This module provides reusable matrix/operator primitives acting on
[`Tensor`][qten.linalg.tensors.Tensor] objects without unnecessary copies or
``MomentumSpace`` materialization:

- [`isfinite`][qten.linalg.ops.isfinite]
  Element-wise finiteness predicate preserving symbolic dimensions.
- [`hermitize`][qten.linalg.ops.hermitize]
  Symmetrize a square operator as :math:`\frac{1}{2}(A + A^\dagger)`.
- [`diagonal_shift`][qten.linalg.ops.diagonal_shift]
  Add a scalar multiple of the identity along the final two matrix axes.
- [`trace`][qten.linalg.ops.trace]
  Sum the main diagonal over the final two square matrix axes.
- [`traceless`][qten.linalg.ops.traceless]
  Subtract the scalar trace :math:`\frac{\operatorname{Tr} A}{N} I`.
- [`solve`][qten.linalg.ops.solve]
  Batched linear solver :math:`A X = B` with dtype promotion and overflow checks.
- [`project`][qten.linalg.ops.project]
  Sandwiched operator projection :math:`L^\dagger H R` with dtype/device promotion
  and a materialization-free fast path for matching momentum spaces.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from ..symbolics import (
    BroadcastSpace,
    MomentumBlockSpace,
    MomentumSpace,
    StateSpace,
    same_rays,
)
from ..symbolics.state_space import lazy_momentum_block
from .tensors import Tensor


def _common_torch_device(*tensors: Tensor[Any]) -> torch.device:
    """Return a common execution device without unnecessary copies."""
    devices = [tensor.data.device for tensor in tensors]
    first = devices[0]
    if all(dev == first for dev in devices[1:]):
        return first
    non_cpu = {dev for dev in devices if dev.type != "cpu"}
    if len(non_cpu) > 1:
        names = sorted(str(dev) for dev in non_cpu)
        raise ValueError(f"Tensors reside on incompatible non-CPU devices: {names}.")
    return next(iter(non_cpu)) if non_cpu else first


def _batch_matrix_norm(data: torch.Tensor) -> torch.Tensor:
    """Scale-safe Frobenius norm along ``(-2, -1)`` without squaring underflow/overflow."""
    m_max = data.abs().amax(dim=(-2, -1))
    safe = torch.where(m_max > 0.0, m_max, torch.ones_like(m_max))
    scaled = data / safe.unsqueeze(-1).unsqueeze(-1)
    norm_scaled = torch.linalg.matrix_norm(scaled, ord="fro", dim=(-2, -1))
    return torch.where(m_max > 0.0, m_max * norm_scaled, torch.zeros_like(m_max))


def _safe_vector_norm(data: torch.Tensor) -> float:
    """Compute Frobenius/L2 vector norm without underflow/overflow at extreme scales."""
    if int(data.numel()) == 0:
        return 0.0
    work_dtype = torch.complex128 if data.is_complex() else torch.float64
    work = data.to(dtype=work_dtype)
    if not bool(torch.isfinite(work).all().item()):
        return float("inf")
    max_abs = float(work.abs().amax().item())
    if max_abs == 0.0:
        return 0.0
    scaled = work / max_abs
    return max_abs * float(torch.linalg.vector_norm(scaled).item())


def _pair_hermitian_max_ratio(left: torch.Tensor, right: torch.Tensor) -> float:
    """Return max_k ||left_k - right_k^H||_F / max(||left_k||_F, ||right_k||_F)."""
    if int(left.numel()) == 0:
        return 0.0
    if not (
        bool(torch.isfinite(left).all().item())
        and bool(torch.isfinite(right).all().item())
    ):
        return float("inf")
    work_dtype = (
        torch.complex128 if (left.is_complex() or right.is_complex()) else torch.float64
    )
    l_w = left.to(dtype=work_dtype)
    r_w = right.to(dtype=work_dtype)
    entry_scale = torch.maximum(l_w.abs().amax(dim=(-2, -1)), r_w.abs().amax(dim=(-2, -1)))
    safe_scale = torch.where(
        entry_scale > 0.0, entry_scale, torch.ones_like(entry_scale)
    )
    l_s = l_w / safe_scale.unsqueeze(-1).unsqueeze(-1)
    r_s = r_w / safe_scale.unsqueeze(-1).unsqueeze(-1)
    diff = torch.linalg.matrix_norm(l_s - r_s.mH, ord="fro", dim=(-2, -1))
    denom = torch.maximum(
        torch.linalg.matrix_norm(l_s, ord="fro", dim=(-2, -1)),
        torch.linalg.matrix_norm(r_s, ord="fro", dim=(-2, -1)),
    )
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    ratios = torch.where(
        entry_scale > 0.0,
        diff / safe_denom,
        torch.zeros_like(diff),
    )
    return float(ratios.amax().item())


def _align_square_operator(tensor: Tensor[Any], fn_name: str) -> Tensor[Any]:
    """Validate rank >= 2 and align the last two Hilbert axes without unnecessary work."""
    if tensor.rank() < 2:
        raise ValueError(
            f"{fn_name} requires a tensor of rank >= 2, got {tensor.rank()}."
        )
    dim0, dim1 = tensor.dims[-2], tensor.dims[-1]
    if not same_rays(dim0, dim1):
        raise ValueError(
            f"{fn_name} requires the last two dimensions to span the same Hilbert space."
        )
    if dim0 is dim1:
        return tensor
    return tensor.align(-1, dim0)


def _batch_axis_matches(op_ax: StateSpace[Any], iso_ax: StateSpace[Any]) -> bool:
    """Return True if batch axes align without reordering or MomentumSpace materialization."""
    if iso_ax is op_ax:
        return True
    if isinstance(iso_ax, MomentumSpace) and isinstance(op_ax, MomentumSpace):
        if int(iso_ax.dim) != int(op_ax.dim):
            return False
        try:
            iso_coords = np.asarray(iso_ax.fractional_coords(), dtype=float)
            op_coords = np.asarray(op_ax.fractional_coords(), dtype=float)
        except (AttributeError, TypeError, ValueError):
            return False
        return iso_coords.shape == op_coords.shape and bool(
            np.allclose(iso_coords, op_coords, atol=1e-12)
        )
    if isinstance(iso_ax, MomentumBlockSpace) and isinstance(op_ax, MomentumSpace):
        block = lazy_momentum_block(iso_ax)
        if block is not None:
            if (
                int(block.left_idx.shape[0]) != int(op_ax.dim)
                or int(block.right_idx.shape[0]) != int(op_ax.dim)
            ):
                return False
            if block.left_space is op_ax and block.right_space is op_ax:
                target_idx = np.arange(int(op_ax.dim), dtype=block.left_idx.dtype)
                return bool(
                    np.array_equal(block.left_idx, target_idx)
                    and np.array_equal(block.right_idx, target_idx)
                )
            try:
                l_coords = np.asarray(block.left_space.fractional_coords(), dtype=float)[
                    block.left_idx
                ]
                r_coords = np.asarray(block.right_space.fractional_coords(), dtype=float)[
                    block.right_idx
                ]
                op_coords = np.asarray(op_ax.fractional_coords(), dtype=float)
            except (AttributeError, TypeError, ValueError, IndexError):
                return False
            return (
                l_coords.shape == op_coords.shape
                and r_coords.shape == op_coords.shape
                and bool(np.allclose(l_coords, op_coords, atol=1e-12))
                and bool(np.allclose(r_coords, op_coords, atol=1e-12))
            )
        if int(iso_ax.dim) != int(op_ax.dim):
            return False
        try:
            left_coords = np.asarray(iso_ax.left().fractional_coords(), dtype=float)
            right_coords = np.asarray(iso_ax.right().fractional_coords(), dtype=float)
            op_coords = np.asarray(op_ax.fractional_coords(), dtype=float)
        except (AttributeError, TypeError, ValueError):
            return False
        return (
            left_coords.shape == op_coords.shape
            and right_coords.shape == op_coords.shape
            and bool(np.allclose(left_coords, op_coords, atol=1e-12))
            and bool(np.allclose(right_coords, op_coords, atol=1e-12))
        )
    if isinstance(iso_ax, MomentumSpace) or isinstance(op_ax, MomentumSpace):
        return False
    return iso_ax == op_ax and list(iso_ax.elements()) == list(op_ax.elements())


def _hilbert_order_matches(op_ax: StateSpace[Any], iso_ax: StateSpace[Any]) -> bool:
    if iso_ax is op_ax:
        return True
    if isinstance(iso_ax, MomentumSpace) or isinstance(op_ax, MomentumSpace):
        return False
    return iso_ax == op_ax and list(iso_ax.elements()) == list(op_ax.elements())


def _fast_project_aligned(
    operator: Tensor[Any], left: Tensor[Any], right: Tensor[Any]
) -> tuple[Tensor[Any], Tensor[Any]] | None:
    """Align non-momentum contraction axes when batch axes match without K materialization."""
    rank_ = operator.rank()
    if left.rank() != rank_ or right.rank() != rank_:
        return None
    for axis in range(rank_ - 2):
        if not (
            _batch_axis_matches(operator.dims[axis], left.dims[axis])
            and _batch_axis_matches(operator.dims[axis], right.dims[axis])
        ):
            return None

    op_left, op_right = operator.dims[-2], operator.dims[-1]
    l_in, r_in = left.dims[-2], right.dims[-2]
    if isinstance(op_left, MomentumSpace) or isinstance(l_in, MomentumSpace):
        return None
    if isinstance(op_right, MomentumSpace) or isinstance(r_in, MomentumSpace):
        return None

    left_al = (
        left
        if _hilbert_order_matches(op_left, l_in)
        else left.align(-2, op_left)
    )
    if right is left and op_right is op_left:
        right_al = left_al
    else:
        right_al = (
            right
            if _hilbert_order_matches(op_right, r_in)
            else right.align(-2, op_right)
        )

    if (
        int(operator.data.shape[-2]) != int(left_al.data.shape[-2])
        or int(operator.data.shape[-1]) != int(right_al.data.shape[-2])
    ):
        return None
    return left_al, right_al


def isfinite(tensor: Tensor[Any]) -> Tensor[Any]:
    """Return a boolean :class:`Tensor` indicating element-wise finiteness."""
    return Tensor(data=torch.isfinite(tensor.data), dims=tensor.dims)


def hermitize(tensor: Tensor[Any]) -> Tensor[Any]:
    r"""Return :math:`\frac{1}{2}(A + A^\dagger)` along the last two axes."""
    target = _align_square_operator(tensor, "hermitize")
    data = target.data
    input_finite = bool(torch.isfinite(data).all().item())
    out_dtype = (
        data.dtype if (data.is_floating_point() or data.is_complex()) else torch.float64
    )
    work_dtype = torch.complex128 if data.is_complex() else torch.float64
    work = data if data.dtype == work_dtype else data.to(dtype=work_dtype)
    res_w = 0.5 * work + 0.5 * work.mH
    out = res_w if out_dtype == work_dtype else res_w.to(dtype=out_dtype)
    if input_finite and not bool(torch.isfinite(out).all().item()):
        raise RuntimeError(f"hermitize output overflowed target dtype {out_dtype}.")
    return Tensor(data=out, dims=target.dims)


def diagonal_shift(
    tensor: Tensor[Any], shift: int | float | complex
) -> Tensor[Any]:
    """Return ``tensor + shift * I`` on the last two square matrix axes.

    Integer inputs shifted by an exact integer remain integer-typed and raise
    ``OverflowError`` if any shifted diagonal entry falls outside
    ``torch.iinfo(dtype)``. Floating-point or complex shifts promote integer
    inputs to ``float64`` or ``complex128``.
    """
    target = _align_square_operator(tensor, "diagonal_shift")
    if isinstance(shift, bool):
        raise ValueError(f"shift must be numeric, got bool {shift!r}.")
    shift_val = complex(shift)
    if not (math.isfinite(shift_val.real) and math.isfinite(shift_val.imag)):
        raise ValueError(f"shift must be finite, got {shift!r}.")

    data = target.data
    src_dtype = data.dtype
    is_complex_shift = shift_val.imag != 0.0
    is_exact_int_arg = isinstance(shift, int)
    is_int_tensor = (
        (not data.is_floating_point())
        and (not data.is_complex())
        and (src_dtype != torch.bool)
    )

    if is_complex_shift:
        if data.is_complex():
            target_dtype = src_dtype
        elif src_dtype in (torch.float32, torch.float16, torch.bfloat16):
            target_dtype = torch.complex64
        else:
            target_dtype = torch.complex128
        add_val: int | float | complex = shift_val
    else:
        real_shift = float(shift_val.real)
        if real_shift == 0.0:
            if (
                data.is_floating_point()
                or data.is_complex()
                or (is_int_tensor and is_exact_int_arg)
            ):
                return target
            return Tensor(data=data.to(dtype=torch.float64).clone(), dims=target.dims)
        if data.is_floating_point() or data.is_complex():
            target_dtype = src_dtype
            add_val = real_shift
        elif is_int_tensor and is_exact_int_arg:
            target_dtype = src_dtype
            int_add = int(shift)  # type: ignore[arg-type]
            n_diag = int(data.shape[-1])
            if n_diag > 0 and int(data.numel()) > 0:
                info = torch.iinfo(src_dtype)
                diag = torch.diagonal(data, offset=0, dim1=-2, dim2=-1)
                if (
                    int(diag.amin().item()) + int_add < info.min
                    or int(diag.amax().item()) + int_add > info.max
                ):
                    raise OverflowError(
                        f"diagonal_shift overflowed integer dtype {src_dtype} "
                        f"(range [{info.min}, {info.max}])."
                    )
            add_val = int_add
        else:
            target_dtype = torch.float64
            add_val = real_shift

    input_finite = bool(torch.isfinite(data).all().item())
    out = data.to(dtype=target_dtype).clone()
    n = int(out.shape[-1])
    if n > 0:
        idx = torch.arange(n, device=out.device)
        out[..., idx, idx] = out[..., idx, idx] + add_val
    if input_finite and (out.is_floating_point() or out.is_complex()):
        if not bool(torch.isfinite(out).all().item()):
            raise RuntimeError(
                f"diagonal_shift output overflowed target dtype {target_dtype}."
            )
    return Tensor(data=out, dims=target.dims)


def trace(tensor: Tensor[Any]) -> Tensor[Any]:
    """Compute the matrix trace over the final two square axes."""
    target = _align_square_operator(tensor, "trace")
    tr = torch.diagonal(target.data, offset=0, dim1=-2, dim2=-1).sum(dim=-1)
    return Tensor(data=tr, dims=target.dims[:-2])


def traceless(tensor: Tensor[Any], *, hermitize: bool = False) -> Tensor[Any]:
    r"""Subtract :math:`\frac{\operatorname{Tr} A}{N} I` along the final two square axes."""
    target = _align_square_operator(tensor, "traceless")
    data = target.data
    n = int(data.shape[-1])
    if n == 0:
        raise ValueError("traceless requires non-empty square final axes.")
    input_finite = bool(torch.isfinite(data).all().item())
    out_dtype = (
        data.dtype if (data.is_floating_point() or data.is_complex()) else torch.float64
    )
    work_dtype = torch.complex128 if data.is_complex() else torch.float64
    work = data if data.dtype == work_dtype else data.to(dtype=work_dtype)
    tr_mean = (
        torch.diagonal(work, offset=0, dim1=-2, dim2=-1) / float(n)
    ).sum(dim=-1)
    out_w = work.clone()
    idx = torch.arange(n, device=out_w.device)
    out_w[..., idx, idx] = out_w[..., idx, idx] - tr_mean.unsqueeze(-1)
    if hermitize:
        out_w = 0.5 * out_w + 0.5 * out_w.mH
    out = out_w if out_dtype == work_dtype else out_w.to(dtype=out_dtype)
    if input_finite and not bool(torch.isfinite(out).all().item()):
        raise RuntimeError(f"traceless output overflowed target dtype {out_dtype}.")
    return Tensor(data=out, dims=target.dims)


def solve(
    a: Tensor[Any],
    b: Tensor[Any],
    *,
    chunk_size: int | None = None,
) -> Tensor[Any]:
    r"""Solve :math:`A X = B` along the final matrix axes, supporting matrix and vector RHS."""
    if chunk_size is not None and (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ValueError(
            f"chunk_size must be a positive integer or None, got {chunk_size!r}."
        )
    rank_a = a.rank()
    rank_b = b.rank()
    if rank_a < 2:
        raise ValueError(f"solve requires rank(a) >= 2, got {rank_a}.")
    if rank_b not in (rank_a, rank_a - 1):
        raise ValueError(
            "solve expects rank(b) == rank(a) (matrix RHS) or rank(a) - 1 "
            f"(vector RHS), got rank(a)={rank_a}, rank(b)={rank_b}."
        )
    if int(a.dims[-2].dim) != int(a.dims[-1].dim):
        raise ValueError(
            "solve requires square final axes on A, got "
            f"({a.dims[-2].dim}, {a.dims[-1].dim})."
        )

    is_vec = rank_b == rank_a - 1
    for axis in range(rank_a - 2):
        ad, bd = a.dims[axis], b.dims[axis]
        if ad is bd or ad == bd:
            continue
        if isinstance(ad, BroadcastSpace):
            a = a.align(axis, bd)
        else:
            b = b.align(axis, ad)

    b_row_axis = rank_b - 1 if is_vec else rank_b - 2
    if b.dims[b_row_axis] is not a.dims[-2] and b.dims[b_row_axis] != a.dims[-2]:
        b = b.align(b_row_axis, a.dims[-2])

    out_dims = (
        a.dims[:-2] + (a.dims[-1],)
        if is_vec
        else a.dims[:-2] + (a.dims[-1], b.dims[-1])
    )

    target_device = _common_torch_device(a, b)
    a_data = a.data if a.data.device == target_device else a.data.to(target_device)
    b_data = b.data if b.data.device == target_device else b.data.to(target_device)

    if not (
        bool(torch.isfinite(a_data).all().item())
        and bool(torch.isfinite(b_data).all().item())
    ):
        raise RuntimeError("solve input contains non-finite values.")

    out_dtype = torch.promote_types(a_data.dtype, b_data.dtype)
    if not (out_dtype.is_floating_point or out_dtype.is_complex):
        out_dtype = torch.float64
    work_dtype = (
        torch.complex128
        if (a_data.is_complex() or b_data.is_complex())
        else torch.float64
    )

    b_mat = b_data.unsqueeze(-1) if is_vec else b_data
    batch_shape = a_data.shape[:-2]
    n_batch = math.prod(batch_shape) if batch_shape else 1
    p = int(a_data.shape[-1])
    n_rhs = int(b_mat.shape[-1])

    if n_batch == 0 or p == 0:
        out_mat = b_mat.to(dtype=out_dtype).clone()
        if n_batch > 0 and not bool(torch.isfinite(out_mat).all().item()):
            raise RuntimeError(f"solve output overflowed target dtype {out_dtype}.")
        out_data = out_mat.squeeze(-1) if is_vec else out_mat
        return Tensor(data=out_data, dims=out_dims)

    a_flat = a_data.reshape(n_batch, p, p)
    b_flat = b_mat.reshape(n_batch, p, n_rhs)
    out = torch.empty((n_batch, p, n_rhs), dtype=out_dtype, device=target_device)
    step = n_batch if chunk_size is None else int(chunk_size)

    for st in range(0, n_batch, step):
        en = min(n_batch, st + step)
        a_c = a_flat[st:en].to(dtype=work_dtype)
        b_c = b_flat[st:en].to(dtype=work_dtype)
        x_c = torch.linalg.solve(a_c, b_c)
        if not bool(torch.isfinite(x_c).all().item()):
            raise RuntimeError("solve linear system produced non-finite values.")
        x_cast = x_c.to(dtype=out_dtype)
        if not bool(torch.isfinite(x_cast).all().item()):
            raise RuntimeError(f"solve output overflowed target dtype {out_dtype}.")
        out[st:en] = x_cast

    out_reshaped = out.reshape(*batch_shape, p, n_rhs)
    out_data = out_reshaped.squeeze(-1) if is_vec else out_reshaped
    return Tensor(data=out_data, dims=out_dims)


def project(
    operator: Tensor[Any],
    left: Tensor[Any],
    right: Tensor[Any] | None = None,
) -> Tensor[Any]:
    r"""Project an operator onto left/right frames: :math:`L^\dagger H R`."""
    right_op = left if right is None else right
    if operator.rank() < 2 or left.rank() < 2 or right_op.rank() < 2:
        raise ValueError(
            "project requires tensors of rank >= 2, got "
            f"{(operator.rank(), left.rank(), right_op.rank())}."
        )

    target_device = _common_torch_device(operator, left, right_op)
    common_dtype = torch.promote_types(
        torch.promote_types(operator.data.dtype, left.data.dtype),
        right_op.data.dtype,
    )

    aligned = _fast_project_aligned(operator, left, right_op)
    if aligned is not None:
        left_al, right_al = aligned
        m = int(operator.data.shape[-2])
        n = int(operator.data.shape[-1])
        p = int(left_al.data.shape[-1])
        q = int(right_al.data.shape[-1])
        left_first = p * n * (m + q) <= q * m * (n + p)
        op_d = (
            operator.data
            if (
                operator.data.device == target_device
                and operator.data.dtype == common_dtype
            )
            else operator.data.to(device=target_device, dtype=common_dtype)
        )
        l_d = (
            left_al.data
            if (
                left_al.data.device == target_device
                and left_al.data.dtype == common_dtype
            )
            else left_al.data.to(device=target_device, dtype=common_dtype)
        )
        if right_al is left_al:
            r_d = l_d
        else:
            r_d = (
                right_al.data
                if (
                    right_al.data.device == target_device
                    and right_al.data.dtype == common_dtype
                )
                else right_al.data.to(device=target_device, dtype=common_dtype)
            )
        data = (l_d.mH @ op_d) @ r_d if left_first else l_d.mH @ (op_d @ r_d)
        return Tensor(
            data=data,
            dims=operator.dims[:-2] + (left_al.dims[-1], right_al.dims[-1]),
        )

    m = int(operator.data.shape[-2])
    n = int(operator.data.shape[-1])
    p = int(left.data.shape[-1])
    q = int(right_op.data.shape[-1])
    left_first = p * n * (m + q) <= q * m * (n + p)

    def _convert(t: Tensor[Any]) -> Tensor[Any]:
        if t.data.device == target_device and t.data.dtype == common_dtype:
            return t
        return replace(t, data=t.data.to(device=target_device, dtype=common_dtype))

    op_c = _convert(operator)
    left_c = _convert(left)
    right_c = left_c if right is None else _convert(right_op)

    if operator.rank() == left.rank() == right_op.rank() and not left_first:
        return left_c.h(-2, -1) @ (op_c @ right_c)
    return (left_c.h(-2, -1) @ op_c) @ right_c
