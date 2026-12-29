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
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

import numpy as np
import torch

from ..geometries import ReciprocalLattice
from ..symbolics import (
    BroadcastSpace,
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    StateSpace,
    same_rays,
)
from ..symbolics.state_space import lazy_momentum_block
from ._mb_tensor import MomentumBlockTensor
from ._validation import require_finite_tensor as _require_finite_tensor
from ._numerics import (
    coarsest_precision_dtype,
    default_frobenius_orthonormality_tol,
    stable_polar_orthonormalize,
    validate_nonneg_finite,
)
from ._parallel import batched_cpu_linalg
from .decompose import eigh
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
    entry_scale = torch.maximum(
        l_w.abs().amax(dim=(-2, -1)), r_w.abs().amax(dim=(-2, -1))
    )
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


def _same_reciprocal_mesh_meta(left_sp: MomentumSpace, right_sp: MomentumSpace) -> bool:
    """Return True if two MomentumSpaces share reciprocal basis and boundaries."""
    if left_sp is right_sp:
        return True
    try:
        r_l = left_sp.extract(ReciprocalLattice)
        r_r = right_sp.extract(ReciprocalLattice)
    except (AttributeError, KeyError, NotImplementedError, TypeError, ValueError):
        return True
    return bool(
        r_l.basis == r_r.basis and r_l.lattice.boundaries == r_r.lattice.boundaries
    )


def _momentum_space_pair_matches(a: MomentumSpace, b: MomentumSpace) -> bool:
    if a is b:
        return True
    if int(a.dim) != int(b.dim):
        return False
    if not _same_reciprocal_mesh_meta(a, b):
        return False
    try:
        a_coords = np.asarray(a.fractional_coords(), dtype=float)
        b_coords = np.asarray(b.fractional_coords(), dtype=float)
    except (AttributeError, TypeError, ValueError):
        return False
    return a_coords.shape == b_coords.shape and bool(
        np.allclose(a_coords, b_coords, atol=1e-12)
    )


def _block_coords_and_left_space(
    block_ax: MomentumBlockSpace,
) -> tuple[MomentumSpace, np.ndarray, np.ndarray] | None:
    """Extract ``(left_space, left_coords, right_coords)`` without materialization."""
    block = lazy_momentum_block(block_ax)
    if block is not None:
        try:
            l_coords = np.asarray(block.left_space.fractional_coords(), dtype=float)[
                block.left_idx
            ]
            r_coords = np.asarray(block.right_space.fractional_coords(), dtype=float)[
                block.right_idx
            ]
        except (AttributeError, TypeError, ValueError, IndexError):
            return None
        return block.left_space, l_coords, r_coords
    try:
        left_sp = block_ax.left()
        right_sp = block_ax.right()
        l_coords = np.asarray(left_sp.fractional_coords(), dtype=float)
        r_coords = np.asarray(right_sp.fractional_coords(), dtype=float)
    except (AttributeError, TypeError, ValueError):
        return None
    return left_sp, l_coords, r_coords


def _batch_axis_matches(op_ax: StateSpace[Any], iso_ax: StateSpace[Any]) -> bool:
    """Return True if batch axes align without reordering or MomentumSpace materialization."""
    if iso_ax is op_ax:
        return True
    if isinstance(iso_ax, MomentumSpace) and isinstance(op_ax, MomentumSpace):
        return _momentum_space_pair_matches(op_ax, iso_ax)
    if isinstance(iso_ax, MomentumBlockSpace) and isinstance(op_ax, MomentumSpace):
        info = _block_coords_and_left_space(iso_ax)
        if info is None:
            return False
        left_sp, l_coords, r_coords = info
        if int(l_coords.shape[0]) != int(op_ax.dim) or not _same_reciprocal_mesh_meta(
            left_sp, op_ax
        ):
            return False
        try:
            op_coords = np.asarray(op_ax.fractional_coords(), dtype=float)
        except (AttributeError, TypeError, ValueError):
            return False
        return (
            l_coords.shape == op_coords.shape
            and r_coords.shape == op_coords.shape
            and bool(np.allclose(l_coords, op_coords, atol=1e-12))
            and bool(np.allclose(r_coords, op_coords, atol=1e-12))
        )
    if isinstance(op_ax, MomentumBlockSpace) and isinstance(iso_ax, MomentumSpace):
        return _batch_axis_matches(iso_ax, op_ax)
    if isinstance(op_ax, MomentumBlockSpace) and isinstance(iso_ax, MomentumBlockSpace):
        info_a = _block_coords_and_left_space(op_ax)
        info_b = _block_coords_and_left_space(iso_ax)
        if info_a is None or info_b is None:
            return False
        la_sp, la_c, ra_c = info_a
        lb_sp, lb_c, rb_c = info_b
        if not _same_reciprocal_mesh_meta(la_sp, lb_sp):
            return False
        return (
            la_c.shape == lb_c.shape
            and ra_c.shape == rb_c.shape
            and bool(np.allclose(la_c, lb_c, atol=1e-12))
            and bool(np.allclose(ra_c, rb_c, atol=1e-12))
        )
    if isinstance(iso_ax, (MomentumSpace, MomentumBlockSpace)) or isinstance(
        op_ax, (MomentumSpace, MomentumBlockSpace)
    ):
        return False
    return iso_ax == op_ax and list(iso_ax.elements()) == list(op_ax.elements())


def _hilbert_order_matches(op_ax: StateSpace[Any], iso_ax: StateSpace[Any]) -> bool:
    if iso_ax is op_ax:
        return True
    if isinstance(iso_ax, (MomentumSpace, MomentumBlockSpace)) or isinstance(
        op_ax, (MomentumSpace, MomentumBlockSpace)
    ):
        return False
    return iso_ax == op_ax and list(iso_ax.elements()) == list(op_ax.elements())


def _resolve_project_batch_axis(
    op_ax: StateSpace[Any],
    left_ax: StateSpace[Any],
    right_ax: StateSpace[Any],
) -> StateSpace[Any] | None:
    """Return output batch axis for ``L^H O R`` without materializing momenta, or ``None``."""
    l_is_block = isinstance(left_ax, MomentumBlockSpace)
    r_is_block = isinstance(right_ax, MomentumBlockSpace)
    if not l_is_block and not r_is_block:
        if _batch_axis_matches(op_ax, left_ax) and _batch_axis_matches(op_ax, right_ax):
            return op_ax
        return None
    if not isinstance(op_ax, MomentumSpace):
        return None
    if not _batch_axis_matches(op_ax, left_ax) or not _batch_axis_matches(
        op_ax, right_ax
    ):
        return None
    n_k = int(op_ax.dim)

    if isinstance(left_ax, MomentumBlockSpace) and isinstance(
        right_ax, MomentumBlockSpace
    ):
        lb = lazy_momentum_block(left_ax)
        rb = lazy_momentum_block(right_ax)
        if lb is None or rb is None:
            return None
        if int(lb.right_space.dim) != n_k or int(rb.right_space.dim) != n_k:
            return None
        id_idx = np.arange(n_k, dtype=lb.right_idx.dtype)
        if not (
            np.array_equal(lb.right_idx, id_idx)
            and np.array_equal(rb.right_idx, id_idx)
        ):
            return None
        if lb.right_space is rb.right_space or lb.right_space == rb.right_space:
            return lb.right_space
        return MomentumBlockSpace.from_indexed_pairs(
            lb.right_space, rb.right_space, lb.right_idx, rb.right_idx
        )

    if isinstance(left_ax, MomentumBlockSpace):
        lb = lazy_momentum_block(left_ax)
        if lb is None or int(lb.right_space.dim) != n_k:
            return None
        id_idx = np.arange(n_k, dtype=lb.right_idx.dtype)
        if not np.array_equal(lb.right_idx, id_idx):
            return None
        if lb.right_space is op_ax or lb.right_space == op_ax:
            return op_ax
        return left_ax.transposed()

    if isinstance(right_ax, MomentumBlockSpace):
        rb = lazy_momentum_block(right_ax)
        if rb is None or int(rb.right_space.dim) != n_k:
            return None
        id_idx = np.arange(n_k, dtype=rb.right_idx.dtype)
        if not np.array_equal(rb.right_idx, id_idx):
            return None
        if rb.right_space is op_ax or rb.right_space == op_ax:
            return op_ax
        return right_ax

    return None


def _fast_project_aligned(
    operator: Tensor[Any], left: Tensor[Any], right: Tensor[Any]
) -> tuple[Tensor[Any], Tensor[Any], tuple[StateSpace[Any], ...]] | None:
    """Align non-momentum contraction axes when batch axes match without K materialization."""
    rank_ = operator.rank()
    if left.rank() != rank_ or right.rank() != rank_:
        return None
    out_batch_dims: list[StateSpace[Any]] = []
    for axis in range(rank_ - 2):
        resolved = _resolve_project_batch_axis(
            operator.dims[axis], left.dims[axis], right.dims[axis]
        )
        if resolved is None:
            return None
        out_batch_dims.append(resolved)

    op_left, op_right = operator.dims[-2], operator.dims[-1]
    l_in, r_in = left.dims[-2], right.dims[-2]
    if isinstance(op_left, MomentumSpace) or isinstance(l_in, MomentumSpace):
        return None
    if isinstance(op_right, MomentumSpace) or isinstance(r_in, MomentumSpace):
        return None

    left_al = left if _hilbert_order_matches(op_left, l_in) else left.align(-2, op_left)
    if right is left and op_right is op_left:
        right_al = left_al
    else:
        right_al = (
            right
            if _hilbert_order_matches(op_right, r_in)
            else right.align(-2, op_right)
        )

    if int(operator.data.shape[-2]) != int(left_al.data.shape[-2]) or int(
        operator.data.shape[-1]
    ) != int(right_al.data.shape[-2]):
        return None
    return left_al, right_al, tuple(out_batch_dims)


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
    if torch.is_grad_enabled() and work.requires_grad:
        res_w = 0.5 * work + 0.5 * work.mH
    else:
        res_w = work * 0.5
        res_w.add_(work.mH, alpha=0.5)
    out = res_w if out_dtype == work_dtype else res_w.to(dtype=out_dtype)
    if input_finite and not bool(torch.isfinite(out).all().item()):
        raise RuntimeError(f"hermitize output overflowed target dtype {out_dtype}.")
    return Tensor(data=out, dims=target.dims)


def spectral_projector(
    operator: Tensor[Any],
    *,
    n_occ: int | None = None,
    threshold: float | None = None,
    zero_tol: float = 1e-11,
    require_gap: bool = False,
    gap_tol: float = 1e-12,
) -> Tensor[Any]:
    r"""Build a Hermitian spectral projector ``P = W diag(f(E)) W†`` in aligned dims.

    Aligns the last two Hilbert axes to a common row basis before computing
    :func:`~qten.linalg.decompose.eigh`, guaranteeing strict Hermiticity
    (``P† = P``) and idempotency (``P² = P``).

    Uniqueness & symbolic basis covariance
    --------------------------------------
    - In ``threshold`` / default ``zero_tol`` mode, whenever the cutoff avoids
      the spectrum, the occupied spectral subspace is uniquely determined by
      ``operator`` and strictly covariant under independent row/column symbolic
      basis permutations.
    - In fixed-rank ``n_occ`` mode (``0 < n_occ < n_orb``), the rank-``n_occ``
      lowest-energy spectral projector is unique (and basis-permutation
      covariant) **only** when a nonzero spectral gap separates the occupied
      and unoccupied manifolds, :math:`E_{n_{\mathrm{occ}}} - E_{n_{\mathrm{occ}}-1} > 0`.
      When ``n_occ`` cuts inside a degenerate eigenspace, ``eigh`` returns a
      valid Hermitian idempotent projector onto *one* lowest-energy subspace of
      rank ``n_occ``, whose gauge within the degenerate manifold is not uniquely
      fixed by ``operator``. Pass ``require_gap=True`` to reject degenerate
      ``n_occ`` cuts explicitly.

    Selection modes (mutually exclusive):
    - ``n_occ is not None``: occupy the lowest ``n_occ`` eigenstates at every
      leading batch index (``0 <= n_occ <= n_orb``).
    - ``threshold is not None``: occupy eigenstates satisfying ``E < threshold``.
    - Default (both ``None``): occupy strictly negative eigenstates
      ``E < -zero_tol``.
    """
    if n_occ is not None and threshold is not None:
        raise ValueError("Provide at most one of n_occ or threshold.")
    if not isinstance(require_gap, bool):
        raise ValueError(f"require_gap must be a bool, got {require_gap!r}.")
    tol = validate_nonneg_finite(zero_tol, "zero_tol")
    g_tol = validate_nonneg_finite(gap_tol, "gap_tol")
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError(f"threshold must be a finite number, got {threshold!r}.")
        thresh_val = float(threshold)
        if not math.isfinite(thresh_val):
            raise ValueError(f"threshold must be finite, got {threshold!r}.")
    else:
        thresh_val = -tol

    aligned = _align_square_operator(operator, "spectral_projector")
    _require_finite_tensor(aligned.data, "operator")
    n_orb = int(aligned.shape[-1])
    if n_occ is not None:
        if (
            isinstance(n_occ, bool)
            or not isinstance(n_occ, int)
            or not (0 <= n_occ <= n_orb)
        ):
            raise ValueError(f"n_occ must be an int in [0, {n_orb}], got {n_occ!r}.")

    evals_t, evecs_t = eigh(aligned)
    if n_occ is not None:
        if require_gap and 0 < n_occ < n_orb:
            gaps = evals_t.data.real[..., n_occ] - evals_t.data.real[..., n_occ - 1]
            min_gap = float(gaps.amin().item()) if gaps.numel() else float("inf")
            if min_gap <= g_tol:
                raise ValueError(
                    f"spectral_projector(n_occ={n_occ}, require_gap=True) cuts through a "
                    f"degenerate or near-degenerate subspace: min gap = {min_gap:.3e} <= "
                    f"gap_tol = {g_tol:.3e}."
                )
        if n_occ == 0:
            out_dtype = (
                aligned.data.dtype
                if (aligned.data.is_floating_point() or aligned.data.is_complex())
                else torch.float64
            )
            return Tensor(
                data=torch.zeros(
                    aligned.data.shape, dtype=out_dtype, device=aligned.data.device
                ),
                dims=aligned.dims,
            )
        occ_vecs = evecs_t[..., :n_occ]
        return hermitize(occ_vecs @ occ_vecs.h(-2, -1))

    evals_real = evals_t.data.real
    occ_mask = (evals_real < thresh_val).to(dtype=evecs_t.data.dtype)
    weighted = Tensor(data=evecs_t.data * occ_mask.unsqueeze(-2), dims=evecs_t.dims)
    return hermitize(weighted @ evecs_t.h(-2, -1))


def diagonal_shift(tensor: Tensor[Any], shift: int | float | complex) -> Tensor[Any]:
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
    tr_mean = (torch.diagonal(work, offset=0, dim1=-2, dim2=-1) / float(n)).sum(dim=-1)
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
    step = n_batch if chunk_size is None else int(chunk_size)
    chunks: list[torch.Tensor] = []

    extreme_lo = 1e-250
    extreme_hi = 1e250

    def _pow2_exponents(scale: torch.Tensor) -> torch.Tensor:
        """Exact power-of-two exponent shift only for extreme nonzero scales.

        Normal-range scales (``[1e-250, 1e250]``) and exact zeros receive
        exponent ``0`` so normal solves incur zero scaling overhead/rounding
        and zero RHS entries preserve exact autograd derivatives ``dX/dB``.
        """
        need = (scale > 0) & ((scale < extreme_lo) | (scale > extreme_hi))
        if not bool(need.any().item()):
            return torch.zeros(scale.shape, dtype=torch.int32, device=scale.device)
        safe = torch.where(need, scale, torch.ones_like(scale))
        _, exp2 = torch.frexp(safe)
        return torch.where(
            need,
            -exp2.to(dtype=torch.int32),
            torch.zeros_like(exp2, dtype=torch.int32),
        )

    def _apply_pow2_scale(x: torch.Tensor, exp_shift: torch.Tensor) -> torch.Tensor:
        """Multiply ``x`` by exact ``2 ** exp_shift`` in overflow-safe steps."""
        if x.numel() == 0 or not bool((exp_shift != 0).any().item()):
            return x
        out_x = x
        rem = exp_shift
        while bool((rem != 0).any().item()):
            cur = rem.clamp(-512, 512)
            factor = torch.pow(2.0, cur.to(dtype=torch.float64))
            out_x = out_x * factor
            rem = rem - cur
        return out_x

    for st in range(0, n_batch, step):
        en = min(n_batch, st + step)
        a_c = a_flat[st:en].to(dtype=work_dtype)
        b_c = b_flat[st:en].to(dtype=work_dtype)
        with torch.no_grad():
            if a_c.is_complex():
                s_a = torch.maximum(a_c.real.abs(), a_c.imag.abs()).amax(dim=(-2, -1))
                s_b = (
                    torch.maximum(b_c.real.abs(), b_c.imag.abs()).amax(dim=-2)
                    if n_rhs > 0
                    else torch.zeros(
                        (en - st, 0), dtype=torch.float64, device=a_c.device
                    )
                )
            else:
                s_a = a_c.abs().amax(dim=(-2, -1))
                s_b = (
                    b_c.abs().amax(dim=-2)
                    if n_rhs > 0
                    else torch.zeros(
                        (en - st, 0), dtype=torch.float64, device=a_c.device
                    )
                )
            k_a = _pow2_exponents(s_a)  # (B,)
            k_b = _pow2_exponents(s_b)  # (B, n_rhs)
            k_out = k_a[:, None] - k_b  # (B, n_rhs)

        a_norm = _apply_pow2_scale(a_c, k_a[:, None, None])
        b_norm = _apply_pow2_scale(b_c, k_b[:, None, :])
        x_norm = torch.linalg.solve(a_norm, b_norm)
        x_c = _apply_pow2_scale(x_norm, k_out[:, None, :])
        if not bool(torch.isfinite(x_c).all().item()):
            raise RuntimeError("solve linear system produced non-finite values.")
        x_cast = x_c.to(dtype=out_dtype)
        if not bool(torch.isfinite(x_cast).all().item()):
            raise RuntimeError(f"solve output overflowed target dtype {out_dtype}.")
        chunks.append(x_cast)

    out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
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
        left_al, right_al, out_batch_dims = aligned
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
        no_grad_needed = not (
            torch.is_grad_enabled()
            and (op_d.requires_grad or l_d.requires_grad or r_d.requires_grad)
        )
        inter_elems = p * n if left_first else m * q
        elem_bytes = int(op_d.element_size())
        batch_shape = op_d.shape[:-2]
        n_batch = math.prod(batch_shape) if batch_shape else 1
        target_bytes = 64 * 1024 * 1024
        if (
            op_d.ndim > 2
            and no_grad_needed
            and n_batch > 1
            and n_batch * inter_elems * elem_bytes > target_bytes
        ):
            step = max(1, target_bytes // max(1, inter_elems * elem_bytes))
            op_f = op_d.reshape(n_batch, m, n)
            l_f = l_d.reshape(n_batch, m, p)
            r_f = l_f if right_al is left_al else r_d.reshape(n_batch, n, q)
            out_flat = torch.empty(
                (n_batch, p, q), dtype=common_dtype, device=target_device
            )
            for st in range(0, n_batch, step):
                en = min(n_batch, st + step)
                if left_first:
                    out_flat[st:en] = (l_f[st:en].mH @ op_f[st:en]) @ r_f[st:en]
                else:
                    out_flat[st:en] = l_f[st:en].mH @ (op_f[st:en] @ r_f[st:en])
            data = out_flat.reshape(*batch_shape, p, q)
        else:
            data = (l_d.mH @ op_d) @ r_d if left_first else l_d.mH @ (op_d @ r_d)
        out_dims = out_batch_dims + (left_al.dims[-1], right_al.dims[-1])
        if len(out_batch_dims) == 1 and isinstance(
            out_batch_dims[0], MomentumBlockSpace
        ):
            return MomentumBlockTensor(data=data, dims=out_dims)
        return Tensor(data=data, dims=out_dims)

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


def matrix_norm(
    tensor: Tensor[Any],
    ord: int | float | str = "fro",
    dim: tuple[int, int] = (-2, -1),
    keepdim: bool = False,
) -> Tensor[Any]:
    """Compute a batched matrix norm along two distinct symbolic axes.

    When ``keepdim=True``, reduced axes are replaced by :class:`BroadcastSpace`
    (matching :func:`qten.all`). When ``keepdim=False``, reduced axes are dropped.
    """
    ndim = tensor.rank()
    if ndim < 2:
        raise ValueError(f"matrix_norm requires rank >= 2, got {ndim}.")
    if not isinstance(dim, tuple) or len(dim) != 2:
        raise ValueError(f"dim must be a 2-tuple of axis indices, got {dim!r}.")
    axes: list[int] = []
    for raw_ax in dim:
        if isinstance(raw_ax, bool) or not isinstance(raw_ax, int):
            raise TypeError(f"dim entries must be int, got {type(raw_ax).__name__}.")
        ax = raw_ax + ndim if raw_ax < 0 else raw_ax
        if ax < 0 or ax >= ndim:
            raise IndexError(f"Axis {raw_ax} is out of range for rank {ndim}.")
        axes.append(ax)
    if axes[0] == axes[1]:
        raise ValueError(f"dim axes must be distinct, got {dim!r}.")
    reduced = torch.linalg.matrix_norm(
        tensor.data, ord=ord, dim=(axes[0], axes[1]), keepdim=keepdim
    )
    reduced_set = set(axes)
    if keepdim:
        new_dims = tuple(
            BroadcastSpace() if idx in reduced_set else d  # type: ignore[call-arg]
            for idx, d in enumerate(tensor.dims)
        )
    else:
        new_dims = tuple(
            d for idx, d in enumerate(tensor.dims) if idx not in reduced_set
        )
    return Tensor(data=reduced, dims=new_dims)


def _validate_optional_chunk(chunk_k: int | None) -> int | None:
    if chunk_k is None:
        return None
    if isinstance(chunk_k, bool) or not isinstance(chunk_k, int):
        raise TypeError(
            f"chunk_k must be an int or None, got {type(chunk_k).__name__}."
        )
    if chunk_k < 1:
        raise ValueError(f"chunk_k must be >= 1, got {chunk_k}.")
    return int(chunk_k)


def _align_frame_pair(
    a: Tensor[Any], b: Tensor[Any], fn_name: str
) -> tuple[Tensor[Any], Tensor[Any]]:
    """Align leading batch axes and row orbital axis of ``b`` to ``a``."""
    if a.rank() < 2 or b.rank() < 2:
        raise ValueError(
            f"{fn_name} requires rank >= 2 frames, got {a.rank()} and {b.rank()}."
        )
    if a.rank() != b.rank():
        raise ValueError(
            f"{fn_name} requires matching ranks, got {a.rank()} and {b.rank()}."
        )
    b_al = b
    for axis in range(a.rank() - 2):
        if not _batch_axis_matches(a.dims[axis], b_al.dims[axis]):
            b_al = b_al.align(axis, a.dims[axis])
    if not _hilbert_order_matches(a.dims[-2], b_al.dims[-2]):
        b_al = b_al.align(-2, a.dims[-2])
    if int(a.data.shape[-2]) != int(b_al.data.shape[-2]):
        raise ValueError(
            f"{fn_name} requires matching row dimensions, got "
            f"{a.data.shape[-2]} and {b_al.data.shape[-2]}."
        )
    target_device = _common_torch_device(a, b_al)
    a_out = (
        a
        if a.data.device == target_device
        else Tensor(data=a.data.to(device=target_device), dims=a.dims)
    )
    b_out = (
        b_al
        if b_al.data.device == target_device
        else Tensor(data=b_al.data.to(device=target_device), dims=b_al.dims)
    )
    return a_out, b_out


def _polar_orthonormalize_chunk(
    mat: torch.Tensor,
    eye_r: torch.Tensor,
    gram_err: float,
    skip_tol: float,
) -> torch.Tensor:
    """Return the polar factor ``mat (mat^H mat)^{-1/2}`` for a chunk of frames.

    Leaves already float64-orthonormal chunks untouched when autograd is not
    active. When autograd is active, applies at least one differentiable
    Newton–Schulz step so the first-order Jacobian matches the exact polar
    projection differential even at exact orthonormal points (ensuring
    scale-invariant gradients). Uses differentiable Newton–Schulz iterations
    when ``||mat^H mat - I||_F < 0.5``, and falls back to
    :func:`stable_polar_orthonormalize` (SVD polar with exact Sylvester Fréchet
    backward) otherwise while rejecting wide or numerically rank-deficient
    frames.
    """
    if int(mat.shape[-1]) > int(mat.shape[-2]):
        raise ValueError(
            f"Frame has more columns ({mat.shape[-1]}) than rows ({mat.shape[-2]}) "
            "and cannot have full column rank."
        )
    needs_grad = torch.is_grad_enabled() and mat.requires_grad
    if gram_err <= skip_tol:
        if not needs_grad:
            return mat
        gram = torch.matmul(mat.mH, mat)
        return 0.5 * torch.matmul(mat, 3.0 * eye_r - gram)
    if gram_err < 0.5:
        y = mat
        cur_err = gram_err
        for _ in range(8):
            gram = torch.matmul(y.mH, y)
            with torch.no_grad():
                cur_err = float(
                    torch.linalg.matrix_norm(gram - eye_r, ord="fro").amax().item()
                )
            if not math.isfinite(cur_err):
                break
            if cur_err <= skip_tol:
                if needs_grad:
                    return 0.5 * torch.matmul(y, 3.0 * eye_r - gram)
                return y
            y = 0.5 * torch.matmul(y, 3.0 * eye_r - gram)
        gram_final = torch.matmul(y.mH, y)
        with torch.no_grad():
            cur_err = float(
                torch.linalg.matrix_norm(gram_final - eye_r, ord="fro").amax().item()
            )
        if math.isfinite(cur_err) and cur_err <= skip_tol:
            if needs_grad:
                return 0.5 * torch.matmul(y, 3.0 * eye_r - gram_final)
            return y

    return stable_polar_orthonormalize(mat, min_sv=1e-7, rel_min_sv=1e-7, label="Frame")


def projector_distance(
    a: Tensor[Any],
    b: Tensor[Any],
    *,
    reduction: Literal["none", "max", "mean", "rms"] = "none",
    chunk_k: int | None = None,
    check_orthonormal: bool = True,
    orthonormality_tol: float | None = None,
) -> Tensor[Any] | float:
    """Cancellation-free Frobenius projector distance ``||P_col(A) - P_col(B)||_F``.

    Avoids materializing ``N_orb x N_orb`` projectors and avoids the catastrophic
    cancellation of ``sqrt(r_A + r_B - 2 ||A^H B||_F^2)`` when subspaces are
    nearly identical:

    - Equal rank ``r_A == r_B``: ``sqrt(2) * ||B_hat - A_hat (A_hat^H B_hat)||_F``.
    - Unequal rank ``r_A != r_B``: ``sqrt(||(I - P_A) B_hat||_F^2 + ||(I - P_B) A_hat||_F^2)``.

    When ``check_orthonormal=True`` (default), this computes the distance
    between the exact column-space orthogonal projectors ``P_col(A)`` and
    ``P_col(B)``: each frame must have full column rank (``r <= N_orb``) and
    satisfy ``||X^H X - I||_F <= orthonormality_tol``, and any chunk whose Gram
    residual exceeds float64 roundoff is polar-corrected via
    ``X (X^H X)^{-1/2}`` so metric symmetry ``d(A, B) == d(B, A)`` and
    ``d(B, B) == 0`` hold across the accepted tolerance window. When
    ``orthonormality_tol=None``, a conservative dtype- and rank-aware default
    is selected from the coarsest input dtype. When autograd is enabled, a
    differentiable Newton–Schulz polar step is applied near orthonormal points
    and the fallback uses exact Sylvester Fréchet backward (immune to
    degenerate singular values; double backward through the SVD polar fallback
    raises ``NotImplementedError``). Already float64-orthonormal chunks bypass
    polar correction when autograd is off.

    When ``check_orthonormal=False`` (trusted mode), callers assert that both
    inputs are already orthonormal to working precision; no Gram validation or
    polar correction is applied.
    """
    if reduction not in ("none", "max", "mean", "rms"):
        raise ValueError(
            f"Unknown reduction {reduction!r}; expected 'none', 'max', 'mean', or 'rms'."
        )
    chunk = _validate_optional_chunk(chunk_k)
    explicit_tol = (
        None
        if orthonormality_tol is None
        else validate_nonneg_finite(orthonormality_tol, "orthonormality_tol")
    )
    a_al, b_al = _align_frame_pair(a, b, "projector_distance")
    work_dtype = (
        torch.complex128
        if (a_al.data.is_complex() or b_al.data.is_complex())
        else torch.float64
    )
    a_w = a_al.data.to(dtype=work_dtype)
    b_w = b_al.data.to(dtype=work_dtype)
    batch_shape = a_w.shape[:-2]
    batch_dims = a_al.dims[:-2]
    n_batch = math.prod(batch_shape) if batch_shape else 1
    n_orb = int(a_w.shape[-2])
    r_a = int(a_w.shape[-1])
    r_b = int(b_w.shape[-1])
    tol = 0.0
    if check_orthonormal:
        if r_a > n_orb:
            raise ValueError(
                f"Frame 'a' has more columns ({r_a}) than rows ({n_orb}) and cannot be orthonormal."
            )
        if r_b > n_orb:
            raise ValueError(
                f"Frame 'b' has more columns ({r_b}) than rows ({n_orb}) and cannot be orthonormal."
            )
        tol = (
            explicit_tol
            if explicit_tol is not None
            else default_frobenius_orthonormality_tol(
                coarsest_precision_dtype([a_al.data.dtype, b_al.data.dtype]),
                rank=max(r_a, r_b),
            )
        )

    if n_batch == 0:
        empty = torch.empty(batch_shape, dtype=torch.float64, device=a_w.device)
        return Tensor(data=empty, dims=batch_dims) if reduction == "none" else 0.0

    a_flat = a_w.reshape(n_batch, n_orb, r_a)
    b_flat = b_w.reshape(n_batch, n_orb, r_b)
    step = n_batch if chunk is None else chunk
    eps_f64 = float(torch.finfo(torch.float64).eps)
    skip_tol_a = 32.0 * eps_f64 * math.sqrt(max(r_a, 1))
    skip_tol_b = 32.0 * eps_f64 * math.sqrt(max(r_b, 1))
    eye_a = (
        torch.eye(r_a, dtype=work_dtype, device=a_w.device).unsqueeze(0)
        if (check_orthonormal and r_a > 0)
        else None
    )
    eye_b = (
        torch.eye(r_b, dtype=work_dtype, device=b_w.device).unsqueeze(0)
        if (check_orthonormal and r_b > 0)
        else None
    )

    parts: list[torch.Tensor] = []
    for k0 in range(0, n_batch, step):
        k1 = min(k0 + step, n_batch)
        ac = a_flat[k0:k1]
        bc = b_flat[k0:k1]
        if check_orthonormal:
            err_a = 0.0
            err_b = 0.0
            with torch.no_grad():
                if not (
                    bool(torch.isfinite(ac).all().item())
                    and bool(torch.isfinite(bc).all().item())
                ):
                    raise ValueError(
                        "projector_distance received non-finite frame entries."
                    )
                if eye_a is not None:
                    err_a = float(
                        torch.linalg.matrix_norm(ac.mH @ ac - eye_a, ord="fro")
                        .amax()
                        .item()
                    )
                    if err_a > tol:
                        raise ValueError(
                            f"Frame 'a' failed orthonormality check "
                            f"(max ||A^H A - I||_F = {err_a:.3e} > tol={tol:.3e})."
                        )
                if eye_b is not None:
                    err_b = float(
                        torch.linalg.matrix_norm(bc.mH @ bc - eye_b, ord="fro")
                        .amax()
                        .item()
                    )
                    if err_b > tol:
                        raise ValueError(
                            f"Frame 'b' failed orthonormality check "
                            f"(max ||B^H B - I||_F = {err_b:.3e} > tol={tol:.3e})."
                        )
            if eye_a is not None:
                ac = _polar_orthonormalize_chunk(ac, eye_a, err_a, skip_tol_a)
            if eye_b is not None:
                bc = _polar_orthonormalize_chunk(bc, eye_b, err_b, skip_tol_b)
        if r_a == 0 and r_b == 0:
            parts.append(
                torch.zeros((k1 - k0,), dtype=torch.float64, device=a_w.device)
            )
        elif r_a == r_b:
            ov = torch.matmul(ac.mH, bc)
            res = bc - torch.matmul(ac, ov)
            sq = (
                (res.real.square() + res.imag.square()).sum(dim=(-2, -1))
                if res.is_complex()
                else res.square().sum(dim=(-2, -1))
            )
            parts.append(torch.sqrt(2.0 * sq))
        else:
            sq = torch.zeros((k1 - k0,), dtype=torch.float64, device=a_w.device)
            if r_b > 0:
                res_b = (
                    bc if r_a == 0 else (bc - torch.matmul(ac, torch.matmul(ac.mH, bc)))
                )
                sq_b = (
                    (res_b.real.square() + res_b.imag.square()).sum(dim=(-2, -1))
                    if res_b.is_complex()
                    else res_b.square().sum(dim=(-2, -1))
                )
                sq = sq + sq_b
            if r_a > 0:
                res_a = (
                    ac if r_b == 0 else (ac - torch.matmul(bc, torch.matmul(bc.mH, ac)))
                )
                sq_a = (
                    (res_a.real.square() + res_a.imag.square()).sum(dim=(-2, -1))
                    if res_a.is_complex()
                    else res_a.square().sum(dim=(-2, -1))
                )
                sq = sq + sq_a
            parts.append(torch.sqrt(sq))

    dists = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    dists = dists.reshape(batch_shape)
    if reduction == "none":
        return Tensor(data=dists, dims=batch_dims)
    if reduction == "max":
        return float(dists.amax().item())
    if reduction == "mean":
        return float(dists.mean().item())
    return math.sqrt(float(dists.square().mean().item()))


def subspace_overlap_svdvals(
    a: Tensor[Any],
    b: Tensor[Any],
    *,
    chunk_k: int | None = None,
) -> Tensor[Any]:
    """Compute raw singular values of the frame overlap ``A^H B`` in chunks.

    These singular values equal the cosines of the principal angles between
    ``col(A)`` and ``col(B)`` only when both ``a`` and ``b`` have orthonormal
    columns. This function does **not** implicitly orthonormalize its inputs.
    """
    chunk = _validate_optional_chunk(chunk_k)
    a_al, b_al = _align_frame_pair(a, b, "subspace_overlap_svdvals")
    promoted = torch.promote_types(a_al.data.dtype, b_al.data.dtype)
    if not (promoted.is_floating_point or promoted.is_complex):
        promoted = torch.float64
    a_w = a_al.data.to(dtype=promoted)
    b_w = b_al.data.to(dtype=promoted)
    real_dtype = torch.empty((), dtype=promoted).real.dtype
    batch_shape = a_w.shape[:-2]
    batch_dims = a_al.dims[:-2]
    n_batch = math.prod(batch_shape) if batch_shape else 1
    n_orb = int(a_w.shape[-2])
    r_a = int(a_w.shape[-1])
    r_b = int(b_w.shape[-1])
    k_sv = min(r_a, r_b)
    out_dims = batch_dims + (IndexSpace.linear(k_sv),)

    if n_batch == 0 or k_sv == 0:
        empty = torch.empty((*batch_shape, k_sv), dtype=real_dtype, device=a_w.device)
        return Tensor(data=empty, dims=out_dims)

    a_flat = a_w.reshape(n_batch, n_orb, r_a)
    b_flat = b_w.reshape(n_batch, n_orb, r_b)
    step = n_batch if chunk is None else chunk
    parts: list[torch.Tensor] = []
    for k0 in range(0, n_batch, step):
        k1 = min(k0 + step, n_batch)
        ov = torch.matmul(a_flat[k0:k1].mH, b_flat[k0:k1])
        parts.append(batched_cpu_linalg(torch.linalg.svdvals, ov))
    svals = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    return Tensor(data=svals.reshape(*batch_shape, k_sv), dims=out_dims)


def _check_frame_finite(tensor: Tensor[Any], label: str) -> None:
    _require_finite_tensor(tensor, label)


def concat_frames(
    frames: Sequence[Tensor[Any]],
    *,
    align_to: int = 0,
    check_orthogonality: bool = False,
    tol: float = 1e-8,
    chunk_k: int | None = None,
) -> Tensor[Any]:
    """Symbolically align and concatenate rank >= 2 frames along their column axis ``-1``.

    Every frame is symbolically aligned to ``frames[align_to]`` across all
    leading batch axes (such as ``MomentumSpace``) and the row axis
    (``HilbertSpace``) before concatenation, preventing silent basis-ordering
    corruption when combining multiple subspace sectors.
    """
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("concat_frames requires at least one frame.")
    if align_to < 0:
        align_to += len(frame_list)
    if align_to < 0 or align_to >= len(frame_list):
        raise IndexError(
            f"align_to={align_to} out of range for {len(frame_list)} frames."
        )

    ref = frame_list[align_to]
    if ref.rank() < 2:
        raise ValueError(
            f"concat_frames requires rank >= 2 frames, got rank {ref.rank()}."
        )
    _check_frame_finite(ref, f"frames[{align_to}]")

    aligned: list[Tensor[Any]] = []
    promoted_dtype = ref.data.dtype
    for idx, frame in enumerate(frame_list):
        _check_frame_finite(frame, f"frames[{idx}]")
        if idx == align_to:
            aligned.append(ref)
        else:
            ref_cur, f_al = _align_frame_pair(ref, frame, "concat_frames")
            ref = ref_cur
            aligned.append(f_al)
        promoted_dtype = torch.promote_types(promoted_dtype, aligned[-1].data.dtype)

    target_device = ref.data.device
    aligned_norm = [
        f
        if (f.data.dtype == promoted_dtype and f.data.device == target_device)
        else Tensor(
            data=f.data.to(dtype=promoted_dtype, device=target_device), dims=f.dims
        )
        for f in aligned
    ]

    if check_orthogonality:
        verify_sector_decomposition(
            aligned_norm,
            tol=tol,
            require_complete=False,
            chunk_k=chunk_k,
        )

    if len(aligned_norm) == 1:
        return aligned_norm[0]

    cat_data = torch.cat([f.data for f in aligned_norm], dim=-1)
    total_cols = int(cat_data.shape[-1])
    col_dim: StateSpace = IndexSpace.linear(total_cols)
    if all(isinstance(f.dims[-1], HilbertSpace) for f in aligned_norm):
        merged_elems = [elem for f in aligned_norm for elem in f.dims[-1].elements()]
        try:
            col_dim = HilbertSpace.new(merged_elems)
        except Exception:
            col_dim = IndexSpace.linear(total_cols)

    return Tensor(data=cat_data, dims=(*ref.dims[:-1], col_dim))


def verify_sector_decomposition(
    frames: Sequence[Tensor[Any]],
    *,
    tol: float = 1e-8,
    require_complete: bool | None = None,
    chunk_k: int | None = None,
) -> dict[str, Any]:
    """Verify finiteness, symbolic alignment, orthonormality, and completeness in chunks.

    All frames are symbolically aligned to ``frames[0]`` across batch and row
    axes before checking. Completeness is evaluated chunk-by-chunk along the
    flattened batch dimension so peak memory stays ``O(chunk_k * n_orb^2)``
    rather than materializing a full dense ``(N_k, n_orb, n_orb)`` projector.

    Parameters
    ----------
    frames : sequence of Tensor
        Sector basis frames of rank >= 2.
    tol : float, default=1e-8
        Maximum tolerated orthonormality, cross-orthogonality, and completeness error.
    require_complete : bool or None, default=None
        - ``True``: require ``sum(ranks) == n_orb`` and completeness residual <= ``tol``.
        - ``False``: treat as partial decomposition; skip completeness check
          (returns ``completeness_err=None``).
        - ``None``: check completeness automatically when ``sum(ranks) == n_orb``;
          otherwise return ``completeness_err=None`` and ``is_complete=False``.
    chunk_k : int or None, default=None
        Batch chunk size for verification (defaults to ``min(n_batch, 512)``).
    """
    tol_val = validate_nonneg_finite(tol, "tol")
    chunk = _validate_optional_chunk(chunk_k)
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("verify_sector_decomposition requires at least one frame.")

    ref = frame_list[0]
    if ref.rank() < 2:
        raise ValueError(
            f"verify_sector_decomposition requires rank >= 2 frames, got rank {ref.rank()}."
        )
    _check_frame_finite(ref, "frames[0]")

    aligned: list[Tensor[Any]] = [ref]
    need_complex = ref.data.is_complex()
    for idx, frame in enumerate(frame_list[1:], start=1):
        _check_frame_finite(frame, f"frames[{idx}]")
        ref_cur, f_al = _align_frame_pair(ref, frame, "verify_sector_decomposition")
        ref = ref_cur
        aligned.append(f_al)
        need_complex = need_complex or f_al.data.is_complex()
    aligned[0] = ref

    work_dtype = torch.complex128 if need_complex else torch.float64
    batch_shape = ref.data.shape[:-2]
    n_batch = math.prod(batch_shape) if batch_shape else 1
    n_orb = int(ref.data.shape[-2])
    ranks = [int(f.data.shape[-1]) for f in aligned]
    total_rank = sum(ranks)

    if total_rank > n_orb:
        raise ValueError(
            f"Total sector rank ({total_rank}) exceeds orbital dimension ({n_orb})."
        )
    if require_complete is True and total_rank != n_orb:
        raise ValueError(
            f"Complete sector decomposition requires total rank {n_orb}, got {total_rank}."
        )

    if chunk is not None and (
        isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0
    ):
        raise ValueError(f"chunk_k must be a positive int, got {chunk!r}.")

    flats = [
        f.data.detach().to(dtype=work_dtype).reshape(n_batch, n_orb, r)
        for f, r in zip(aligned, ranks, strict=True)
    ]
    device = ref.data.device

    max_orth = 0.0
    check_comp = (require_complete is True) or (
        require_complete is None and total_rank == n_orb
    )
    if n_batch == 0:
        return {
            "orthogonality_err": 0.0,
            "completeness_err": 0.0 if check_comp else None,
            "total_rank": int(total_rank),
            "is_complete": bool(total_rank == n_orb),
        }

    step = min(n_batch, 512) if chunk is None else min(n_batch, chunk)
    comp_sq_sum = 0.0
    eye_n = (
        torch.eye(n_orb, dtype=work_dtype, device=device).unsqueeze(0)
        if check_comp
        else None
    )
    eye_r_cache = {
        r: torch.eye(r, dtype=work_dtype, device=device).unsqueeze(0)
        for r in set(ranks)
    }

    with torch.no_grad():
        for k0 in range(0, n_batch, step):
            k1 = min(k0 + step, n_batch)
            for i, fi in enumerate(flats):
                ci = fi[k0:k1]
                r_i = ranks[i]
                if r_i > 0:
                    gram = torch.matmul(ci.mH, ci)
                    diff = (gram - eye_r_cache[r_i]).abs().amax().item()
                    if not math.isfinite(float(diff)):
                        raise ValueError(
                            f"Non-finite Gram matrix encountered for sector {i}."
                        )
                    max_orth = max(max_orth, float(diff))
                for j in range(i + 1, len(flats)):
                    cj = flats[j][k0:k1]
                    if r_i > 0 and ranks[j] > 0:
                        cross = torch.matmul(ci.mH, cj).abs().amax().item()
                        if not math.isfinite(float(cross)):
                            raise ValueError(
                                f"Non-finite overlap encountered between sectors {i} and {j}."
                            )
                        max_orth = max(max_orth, float(cross))
            if check_comp and eye_n is not None:
                p_chunk = torch.zeros(
                    (k1 - k0, n_orb, n_orb), dtype=work_dtype, device=device
                )
                for fi in flats:
                    ci = fi[k0:k1]
                    p_chunk = p_chunk + torch.matmul(ci, ci.mH)
                res_chunk = p_chunk - eye_n
                sq = float(
                    (res_chunk.real.square() + res_chunk.imag.square()).sum().item()
                    if res_chunk.is_complex()
                    else res_chunk.square().sum().item()
                )
                if not math.isfinite(sq):
                    raise ValueError("Non-finite completeness residual encountered.")
                comp_sq_sum += sq

    if not math.isfinite(max_orth) or max_orth > tol_val:
        raise ValueError(
            f"Sector frames failed orthogonality check: "
            f"max_err={max_orth:.3e} > tol={tol_val:.3e}."
        )

    completeness_err: float | None = None
    if check_comp:
        denom = math.sqrt(float(max(n_batch * n_orb, 1)))
        completeness_err = math.sqrt(comp_sq_sum) / denom
        if not math.isfinite(completeness_err) or completeness_err > tol_val:
            raise ValueError(
                f"Sector frames failed completeness check: "
                f"completeness_err={completeness_err:.3e} > tol={tol_val:.3e}."
            )

    return {
        "orthogonality_err": max_orth,
        "completeness_err": completeness_err,
        "total_rank": int(total_rank),
        "is_complete": bool(total_rank == n_orb),
    }


def select_spectral_subspace(
    operator: Tensor[Any],
    *,
    mode: Literal[
        "outer_high", "inner_low", "energy_window", "band_indices"
    ] = "band_indices",
    cutoff: float | None = None,
    energy_window: tuple[float, float] | None = None,
    band_indices: Sequence[int] | None = None,
    rank: int | None = None,
    cutoff_scale: Literal["absolute", "bandwidth", "quantile"] = "absolute",
    selection: Literal["strict", "nearest_rank"] = "strict",
) -> tuple[Tensor[Any], dict[str, Any]]:
    """Select an orthonormal spectral subspace frame from a Hermitian Bloch operator.

    Parameters
    ----------
    operator : Tensor
        Hermitian rank-3 Bloch operator ``(k, orb, orb)``.
    mode : {"outer_high", "inner_low", "energy_window", "band_indices"}
        Spectral selection rule.
    selection : {"strict", "nearest_rank"}, default="strict"
        - ``"strict"``: every selected eigenstate must satisfy the energy window
          or cutoff; rejects empty, non-uniform, or under-populated windows.
        - ``"nearest_rank"``: requires explicit ``rank`` and picks the ``rank``
          bands closest to the target criterion at each momentum.
    """
    from .decompose import eigh as _eigh

    if operator.rank() != 3 or int(operator.data.shape[-2]) != int(
        operator.data.shape[-1]
    ):
        raise ValueError(
            f"select_spectral_subspace requires a square rank-3 operator, "
            f"got shape {tuple(operator.data.shape)}."
        )
    if selection not in ("strict", "nearest_rank"):
        raise ValueError(
            f"selection must be 'strict' or 'nearest_rank', got {selection!r}."
        )
    if mode not in ("outer_high", "inner_low", "energy_window", "band_indices"):
        raise ValueError(f"Unknown spectral filter mode {mode!r}.")
    if cutoff_scale not in ("absolute", "bandwidth", "quantile"):
        raise ValueError(f"Unknown cutoff_scale {cutoff_scale!r}.")
    _check_frame_finite(operator, "operator")

    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError(f"rank must be a positive int, got {rank!r}.")
    if cutoff is not None:
        if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
            raise TypeError(
                f"cutoff must be a finite non-negative real number, got {cutoff!r}."
            )
        c_check = float(cutoff)
        if not math.isfinite(c_check) or c_check < 0.0:
            raise ValueError(f"cutoff must be finite and >= 0, got {cutoff!r}.")
    if energy_window is not None:
        if (
            not isinstance(energy_window, (tuple, list))
            or len(energy_window) != 2
            or isinstance(energy_window[0], bool)
            or isinstance(energy_window[1], bool)
        ):
            raise TypeError(
                f"energy_window must be a pair of finite real numbers, got {energy_window!r}."
            )
        lo_w, hi_w = float(energy_window[0]), float(energy_window[1])
        if not (math.isfinite(lo_w) and math.isfinite(hi_w)) or lo_w > hi_w:
            raise ValueError(f"Invalid energy_window {(lo_w, hi_w)!r}.")

    if int(operator.data.shape[0]) == 0:
        raise ValueError("select_spectral_subspace requires a non-empty momentum axis.")

    evals_t, evecs_t = _eigh(operator)
    evals = evals_t.data.real
    evecs = evecs_t.data
    n_k, n_orb = int(evals.shape[0]), int(evals.shape[1])

    if mode == "band_indices":
        if not band_indices:
            raise ValueError("mode='band_indices' requires non-empty band_indices.")
        idx_list: list[int] = []
        for raw_i in band_indices:
            if isinstance(raw_i, bool) or not isinstance(raw_i, int):
                raise TypeError(
                    f"band_indices must contain ints, got {type(raw_i).__name__}."
                )
            norm_i = raw_i if raw_i >= 0 else n_orb + raw_i
            if norm_i < 0 or norm_i >= n_orb:
                raise ValueError(
                    f"band index {raw_i} (normalized {norm_i}) out of range for {n_orb} bands."
                )
            idx_list.append(norm_i)
        if len(set(idx_list)) != len(idx_list):
            raise ValueError(
                f"band_indices {tuple(band_indices)} contains duplicate bands after "
                f"normalization to {tuple(idx_list)}."
            )
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=evecs.device)
        selected = evecs[:, :, idx_t]
        return Tensor(
            data=selected,
            dims=(operator.dims[0], operator.dims[1], IndexSpace.linear(len(idx_list))),
        ), {
            "filter_mode": "band_indices",
            "selection": selection,
            "band_indices": tuple(idx_list),
            "outer_rank": len(idx_list),
        }

    if mode == "energy_window":
        if energy_window is None:
            raise ValueError("mode='energy_window' requires energy_window=(lo, hi).")
        lo, hi = float(energy_window[0]), float(energy_window[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"Invalid energy_window {(lo, hi)!r}.")
        mask = (evals >= lo) & (evals <= hi)
        counts = mask.sum(dim=-1)
        min_c, max_c = int(counts.min().item()), int(counts.max().item())
        center = 0.5 * (lo + hi)
        dist = (evals - center).abs()

        if selection == "strict":
            if rank is None:
                if min_c == 0 or min_c != max_c:
                    raise ValueError(
                        f"Strict energy_window {(lo, hi)} selected non-uniform or empty band "
                        f"counts [{min_c}, {max_c}] across k; pass selection='nearest_rank' "
                        "with rank=... to pick closest bands instead."
                    )
                target_rank = min_c
            else:
                if rank > n_orb or min_c < rank:
                    raise ValueError(
                        f"Strict energy_window {(lo, hi)} has only {min_c} bands at some k "
                        f"(requested rank={rank}). Pass selection='nearest_rank' to allow "
                        "bands outside the window."
                    )
                target_rank = rank
            masked_dist = torch.where(mask, dist, torch.full_like(dist, float("inf")))
            order = torch.argsort(masked_dist, dim=-1)[:, :target_rank]
            all_within = True
        else:
            if rank is None:
                raise ValueError(
                    "selection='nearest_rank' requires an explicit rank=..."
                )
            if rank > n_orb:
                raise ValueError(f"Requested rank {rank} exceeds n_orb={n_orb}.")
            target_rank = rank
            order = torch.argsort(dist, dim=-1)[:, :target_rank]
            sel_e = torch.gather(evals, dim=1, index=order)
            all_within = bool(((sel_e >= lo) & (sel_e <= hi)).all().item())

        gather_idx = order.unsqueeze(1).expand(n_k, n_orb, target_rank)
        selected = torch.gather(evecs, dim=2, index=gather_idx)
        return Tensor(
            data=selected,
            dims=(operator.dims[0], operator.dims[1], IndexSpace.linear(target_rank)),
        ), {
            "filter_mode": "energy_window",
            "selection": selection,
            "energy_window": (lo, hi),
            "outer_rank": int(target_rank),
            "all_within_window": all_within,
        }

    # outer_high / inner_low based on |E|
    abs_e = evals.abs()
    bw = float((evals.max() - evals.min()).item())
    descending = mode == "outer_high"
    thresh: float | None = None
    if cutoff is not None:
        c_val = float(cutoff)
        if not math.isfinite(c_val):
            raise ValueError(f"cutoff must be finite, got {cutoff!r}.")
        if cutoff_scale == "absolute":
            thresh = c_val
        elif cutoff_scale == "bandwidth":
            thresh = c_val * bw
        else:
            if c_val < 0.0 or c_val > 1.0:
                raise ValueError(f"quantile cutoff must be in [0, 1], got {c_val!r}.")
            thresh = float(torch.quantile(abs_e.reshape(-1), c_val).item())

    if selection == "nearest_rank":
        if rank is None:
            raise ValueError("selection='nearest_rank' requires an explicit rank=...")
        if rank > n_orb:
            raise ValueError(f"Requested rank {rank} exceeds n_orb={n_orb}.")
        target_rank = rank
        order = torch.argsort(abs_e, dim=-1, descending=descending)[:, :target_rank]
    else:
        if thresh is None:
            if rank is None:
                raise ValueError(f"mode={mode!r} requires cutoff=... or rank=...")
            if rank > n_orb:
                raise ValueError(f"Requested rank {rank} exceeds n_orb={n_orb}.")
            target_rank = rank
            order = torch.argsort(abs_e, dim=-1, descending=descending)[:, :target_rank]
        else:
            mask = (abs_e >= thresh) if descending else (abs_e <= thresh)
            counts = mask.sum(dim=-1)
            min_c, max_c = int(counts.min().item()), int(counts.max().item())
            if rank is None:
                if min_c == 0 or min_c != max_c:
                    raise ValueError(
                        f"Strict {mode} cutoff={cutoff!r} (threshold={thresh:.6g}) selected "
                        f"band counts [{min_c}, {max_c}] across k; pass rank=... with "
                        "selection='nearest_rank' if fixed-rank approximation is intended."
                    )
                target_rank = min_c
            else:
                if rank > n_orb or min_c < rank:
                    raise ValueError(
                        f"Strict {mode} cutoff={cutoff!r} (threshold={thresh:.6g}) has only "
                        f"{min_c} qualifying bands at some k (requested rank={rank})."
                    )
                target_rank = rank
            score = torch.where(
                mask,
                -abs_e if descending else abs_e,
                torch.full_like(abs_e, float("inf")),
            )
            order = torch.argsort(score, dim=-1)[:, :target_rank]

    gather_idx = order.unsqueeze(1).expand(n_k, n_orb, target_rank)
    selected = torch.gather(evecs, dim=2, index=gather_idx)
    return Tensor(
        data=selected,
        dims=(operator.dims[0], operator.dims[1], IndexSpace.linear(target_rank)),
    ), {
        "filter_mode": mode,
        "selection": selection,
        "cutoff": cutoff,
        "cutoff_scale": cutoff_scale,
        "threshold": thresh,
        "bandwidth": bw,
        "outer_rank": int(target_rank),
    }


def orbital_basis_frame(
    operator: Tensor[Any],
    indices: Sequence[int],
) -> Tensor[Any]:
    """Construct a localized orbital-selection Bloch frame ``(k, orb, r)``."""
    if operator.rank() != 3:
        raise ValueError(
            f"orbital_basis_frame requires a rank-3 operator, got rank {operator.rank()}."
        )
    if not indices:
        raise ValueError("orbital_basis_frame requires non-empty indices.")
    n_k = int(operator.data.shape[0])
    n_orb = int(operator.data.shape[1])
    idx_list: list[int] = []
    for raw_i in indices:
        if isinstance(raw_i, bool) or not isinstance(raw_i, int):
            raise TypeError(
                f"orbital indices must be ints, got {type(raw_i).__name__}."
            )
        norm_i = raw_i if raw_i >= 0 else n_orb + raw_i
        if norm_i < 0 or norm_i >= n_orb:
            raise ValueError(
                f"orbital index {raw_i} (normalized {norm_i}) out of range for {n_orb} orbitals."
            )
        idx_list.append(norm_i)
    if len(set(idx_list)) != len(idx_list):
        raise ValueError(
            f"orbital indices {tuple(indices)} contain duplicates after normalization."
        )
    r = len(idx_list)
    buf = torch.zeros(
        (n_k, n_orb, r),
        dtype=operator.data.dtype,
        device=operator.data.device,
    )
    for col, orb_i in enumerate(idx_list):
        buf[:, orb_i, col] = 1.0
    col_space: StateSpace
    if isinstance(operator.dims[1], HilbertSpace):
        elems = list(operator.dims[1].elements())
        col_space = HilbertSpace.new([elems[i] for i in idx_list])
    else:
        col_space = IndexSpace.linear(r)
    return Tensor(data=buf, dims=(operator.dims[0], operator.dims[1], col_space))


def identity_frame(
    operator: Tensor[Any], *, dtype: torch.dtype | None = None
) -> Tensor[Any]:
    """Construct an identity Bloch frame ``(k, orb, orb)`` matching ``operator``."""
    if operator.rank() != 3:
        raise ValueError(
            f"identity_frame requires a rank-3 operator, got rank {operator.rank()}."
        )
    n_k = int(operator.data.shape[0])
    n_orb = int(operator.data.shape[1])
    eff_dtype = operator.data.dtype if dtype is None else dtype
    eye_data = (
        torch.eye(n_orb, dtype=eff_dtype, device=operator.data.device)
        .unsqueeze(0)
        .expand(n_k, n_orb, n_orb)
        .clone()
    )
    return Tensor(
        data=eye_data,
        dims=(operator.dims[0], operator.dims[1], IndexSpace.linear(n_orb)),
    )
