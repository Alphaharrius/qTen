"""Internal shared numerical primitives for QTen routines.

Provides scalar/tensor validation, subnormal- and overflow-safe scaling,
dtype-aware default tolerances, and differentiable, degeneracy-safe polar
orthonormalization backed by the exact Sylvester Fréchet derivative.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import torch

from ._parallel import batched_cpu_linalg


def validate_nonneg_finite(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number ``>= 0`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number >= 0, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return out


def validate_pos_finite(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number ``> 0`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number > 0, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    return out


def require_finite_tensor(data: torch.Tensor, label: str) -> None:
    """Raise ``ValueError`` if any element of ``data`` is NaN or infinite."""
    if data.numel() == 0:
        return
    with torch.no_grad():
        all_finite = bool(torch.isfinite(data).all().item())
    if not all_finite:
        raise ValueError(f"{label} contains non-finite entries.")


def cast_and_require_finite(
    data: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    label: str,
) -> torch.Tensor:
    """Cast ``data`` to ``(device, dtype)`` and reject any non-finite output."""
    out = data.to(device=device, dtype=dtype)
    require_finite_tensor(out, f"{label} (after casting to {dtype})")
    return out


def safe_max_float(current: float, value: float, label: str = "residual") -> float:
    """Return ``max(current, value)`` while rejecting NaN or infinite inputs."""
    if not math.isfinite(value):
        raise ValueError(f"{label} is non-finite ({value!r}).")
    if not math.isfinite(current):
        raise ValueError(f"{label} is non-finite ({current!r}).")
    return current if current >= value else value


def div_real_scalar(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    """Divide a real or complex tensor by a positive real scalar safely for subnormals."""
    scale_f = validate_pos_finite(scale, "scale")
    if tensor.is_complex():
        src = tensor.resolve_conj().resolve_neg()
        if src.ndim > 0 and src.stride(-1) != 1:
            src = src.contiguous()
        return torch.view_as_complex((torch.view_as_real(src) / scale_f).contiguous())
    return tensor / scale_f


def max_component_abs(tensor: torch.Tensor) -> float:
    """Return max absolute real/imaginary component without ``hypot`` overflow or underflow."""
    if tensor.numel() == 0:
        return 0.0
    with torch.no_grad():
        if tensor.is_complex():
            return float(
                torch.maximum(tensor.real.abs(), tensor.imag.abs()).amax().item()
            )
        return float(tensor.abs().amax().item())


def real_dtype_for(dtype: torch.dtype) -> torch.dtype:
    """Return the corresponding floating-point dtype for ``dtype``."""
    if dtype == torch.complex128:
        return torch.float64
    if dtype == torch.complex64:
        return torch.float32
    if dtype == getattr(torch, "complex32", None):
        return torch.float16
    if dtype.is_floating_point:
        return dtype
    return torch.float64


def coarsest_precision_dtype(dtypes: Sequence[torch.dtype]) -> torch.dtype:
    """Return the dtype with the largest machine epsilon among ``dtypes``."""
    if not dtypes:
        return torch.float64
    best = dtypes[0]
    best_eps = float(torch.finfo(real_dtype_for(best)).eps)
    for dt in dtypes[1:]:
        cur_eps = float(torch.finfo(real_dtype_for(dt)).eps)
        if cur_eps > best_eps:
            best = dt
            best_eps = cur_eps
    return best


_MAX_DEFAULT_TOL = 0.25


def validate_unit_interval_tol(
    value: float, name: str, *, upper_exclusive: float = 1.0
) -> float:
    """Validate a finite tolerance strictly below ``upper_exclusive`` (default ``1.0``)."""
    out = validate_nonneg_finite(value, name)
    if out >= upper_exclusive:
        raise ValueError(
            f"{name} must be strictly less than {upper_exclusive:g}, got {value!r}."
        )
    return out


def default_normalized_symmetry_tol(
    dtype: torch.dtype,
    *,
    rank: int = 1,
    max_tol: float = _MAX_DEFAULT_TOL,
) -> float:
    """Return a dtype- and rank-aware default for normalized residuals ``||E||_F / sqrt(rank)``.

    Raises ``ValueError`` when the input dtype lacks sufficient precision at
    ``rank`` to keep the automatic tolerance within ``max_tol`` (strictly ``< 1.0``),
    preventing overlapping classification regions or vacuous unitarity checks.
    """
    max_f = validate_unit_interval_tol(max_tol, "max_tol", upper_exclusive=1.0)
    rdt = real_dtype_for(dtype)
    eps = float(torch.finfo(rdt).eps)
    scale = 32.0 * eps * math.sqrt(float(max(rank, 1)))
    if rdt == torch.bfloat16:
        base = 5e-2
    elif rdt == torch.float16:
        base = 1e-2
    elif rdt == torch.float32:
        base = 1e-5
    else:
        base = 1e-8
    tol = max(base, scale)
    if tol > max_f:
        raise ValueError(
            f"Precision {dtype} at rank {rank} cannot support a reliable automatic "
            f"normalized symmetry tolerance (computed {tol:.3g} > max {max_f:.3g}); "
            "promote inputs to float32/complex64 or higher precision, or supply an "
            "explicit tolerance < 1.0."
        )
    return tol


def default_frobenius_orthonormality_tol(
    dtype: torch.dtype,
    *,
    rank: int = 1,
    max_tol: float = _MAX_DEFAULT_TOL,
) -> float:
    """Return a dtype- and rank-aware default for absolute Frobenius ``||W^H W - I||_F``.

    Raises ``ValueError`` when the computed absolute tolerance exceeds
    ``max_tol`` (strictly ``< 1.0``), guaranteeing that frames passing the
    default check remain full column rank.
    """
    max_f = validate_unit_interval_tol(max_tol, "max_tol", upper_exclusive=1.0)
    rdt = real_dtype_for(dtype)
    eps = float(torch.finfo(rdt).eps)
    scale = 64.0 * eps * math.sqrt(float(max(rank, 1)))
    if rdt == torch.bfloat16:
        base = 5e-2
    elif rdt == torch.float16:
        base = 1e-2
    elif rdt == torch.float32:
        base = 1e-4
    else:
        base = 1e-6
    tol = max(base, scale)
    if tol > max_f:
        raise ValueError(
            f"Precision {dtype} at rank {rank} cannot support a reliable automatic "
            f"Frobenius orthonormality tolerance (computed {tol:.3g} > max {max_f:.3g}); "
            "promote inputs to float32/complex64 or higher precision, or supply an "
            "explicit orthonormality_tol."
        )
    return tol


def default_polish_target_residual(out_dtype: torch.dtype) -> float:
    """Return a dtype-aware default post-polish residual target."""
    rdt = real_dtype_for(out_dtype)
    if rdt == torch.bfloat16:
        return 5e-2
    if rdt == torch.float16:
        return 1e-2
    if rdt == torch.float32:
        return 1e-5
    return 1e-13


def default_polish_max_raw_residual(in_dtype: torch.dtype) -> float:
    """Return a dtype-aware default pre-polish symmetry gate."""
    rdt = real_dtype_for(in_dtype)
    if rdt == torch.bfloat16:
        return 5e-2
    if rdt == torch.float16:
        return 1e-2
    return 1e-5


class _StablePolarOrthonormalize(torch.autograd.Function):
    """SVD-based polar factor with exact Sylvester Fréchet backward.

    Unlike differentiating through ``torch.linalg.eigh`` or ``svd`` eigenvectors
    directly, the polar Fréchet derivative only divides by ``s_a + s_b > 0``,
    remaining exact and finite even when singular values are completely
    degenerate (e.g., at the identity or uniformly scaled orthonormal frames).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        mat_w: torch.Tensor,
        sv_thresh: float,
        rel_thresh: float,
        label: str,
    ) -> torch.Tensor:
        u, svals, vh = batched_cpu_linalg(
            lambda x: torch.linalg.svd(x, full_matrices=False), mat_w
        )
        with torch.no_grad():
            if svals.numel():
                s_min_per = svals.amin(dim=-1)
                s_max_per = svals.amax(dim=-1)
                s_min = float(s_min_per.amin().item())
                s_max = float(s_max_per.amax().item())
                bad_rel = bool(
                    rel_thresh > 0.0
                    and (s_min_per <= rel_thresh * s_max_per).any().item()
                )
            else:
                s_min = 0.0
                s_max = 0.0
                bad_rel = False
        if (
            not math.isfinite(s_min)
            or not math.isfinite(s_max)
            or s_min <= sv_thresh
            or bad_rel
        ):
            raise ValueError(
                f"{label} became numerically rank-deficient during polar orthonormalization "
                f"(min singular value {s_min:.3e}, max {s_max:.3e}, "
                f"abs threshold {sv_thresh:.3e}, rel threshold {rel_thresh:.3e})."
            )
        q = torch.matmul(u, vh)
        ctx.save_for_backward(q, vh, svals)
        return q

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_q: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None, None, None]:
        if torch.is_grad_enabled():
            raise NotImplementedError(
                "Higher-order differentiation (double backward) through polar "
                "orthonormalization is not supported."
            )
        if grad_q is None:
            return None, None, None, None
        q, vh, svals = ctx.saved_tensors
        g = grad_q.to(device=q.device, dtype=q.dtype)
        s_scale = svals.amax(dim=-1, keepdim=True)
        s_norm = svals / s_scale
        v = vh.mH
        qg = torch.matmul(q.mH, g)
        g_perp = g - torch.matmul(q, qg)
        inv_s = s_norm.reciprocal().to(dtype=v.dtype)
        h_inv_scaled = torch.matmul(v * inv_s.unsqueeze(-2), vh)
        term_perp = torch.matmul(g_perp, h_inv_scaled)
        k_twice = qg - qg.mH
        k_eig = torch.matmul(torch.matmul(vh, k_twice), v)
        denom = (s_norm.unsqueeze(-1) + s_norm.unsqueeze(-2)).to(dtype=k_eig.dtype)
        y = torch.matmul(torch.matmul(v, k_eig / denom), vh)
        num = term_perp + torch.matmul(q, y)
        if num.is_complex():
            src = num.resolve_conj().resolve_neg()
            if src.ndim > 0 and src.stride(-1) != 1:
                src = src.contiguous()
            grad_x = torch.view_as_complex(
                (
                    torch.view_as_real(src) / s_scale.unsqueeze(-1).unsqueeze(-1)
                ).contiguous()
            )
        else:
            grad_x = num / s_scale.unsqueeze(-1)
        return grad_x, None, None, None


def stable_polar_orthonormalize(
    mat: torch.Tensor,
    *,
    min_sv: float = 1e-12,
    rel_min_sv: float = 1e-12,
    label: str = "frame",
) -> torch.Tensor:
    """Compute the polar factor ``mat (mat^H mat)^{-1/2}`` with full-column-rank checking.

    First-order autograd uses the exact Sylvester Fréchet derivative, which
    remains finite and exact at degenerate singular values. Double backward
    raises ``NotImplementedError``.
    """
    min_sv_f = validate_nonneg_finite(min_sv, "min_sv")
    rel_sv_f = validate_nonneg_finite(rel_min_sv, "rel_min_sv")
    if mat.ndim < 2:
        raise ValueError(f"{label} must have at least 2 dimensions, got {mat.ndim}.")
    m, r = int(mat.shape[-2]), int(mat.shape[-1])
    if r > m:
        raise ValueError(
            f"{label} has more columns ({r}) than rows ({m}) and cannot have full column rank."
        )
    require_finite_tensor(mat, label)
    if r == 0 or mat.numel() == 0:
        return mat
    work_dtype = torch.complex128 if mat.is_complex() else torch.float64
    mat_w = mat if mat.dtype == work_dtype else mat.to(dtype=work_dtype)
    q = cast(
        torch.Tensor,
        _StablePolarOrthonormalize.apply(mat_w, max(min_sv_f, 1e-12), rel_sv_f, label),
    )
    if mat.dtype != work_dtype:
        return cast_and_require_finite(
            q, device=mat.device, dtype=mat.dtype, label=label
        )
    return q
