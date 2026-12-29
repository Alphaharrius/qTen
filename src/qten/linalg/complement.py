"""
Tensor-aware orthogonal complement routines for QTen.

Computes an orthonormal basis :math:`Q` for the orthogonal complement of a
given column frame :math:`X` inside either the full ambient space
:math:`\\mathbb{C}^N` or an orthonormal ambient subspace :math:`U`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
import torch

from ..geometries import ReciprocalLattice
from ..symbolics import (
    BroadcastSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    StateSpace,
)
from ..symbolics.state_space import lazy_momentum_block
from ._parallel import batched_cpu_linalg
from .ops import _batch_matrix_norm, _common_torch_device
from .tensors import Tensor

_VALID_METHODS = ("auto", "eigh", "qr")


def _qr_complete(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``torch.linalg.qr(..., mode='complete')`` and return a plain tuple."""
    q_mat, r_mat = torch.linalg.qr(data, mode="complete")
    return q_mat, r_mat


def _dtype_base_orthonormality_tol(dtype: torch.dtype) -> float:
    """Return conservative default per-element orthonormality scale for ``dtype``."""
    if dtype == torch.bfloat16:
        return 5e-2
    if dtype == torch.float16:
        return 1e-2
    if dtype in (torch.float32, torch.complex64):
        return 1e-4
    return 1e-10


def _validate_tol(
    name: str,
    value: float | None,
    *,
    allow_none: bool,
    strict_positive: bool = False,
    upper_bound: float | None = None,
    upper_inclusive: bool = True,
) -> float | None:
    """Validate scalar tolerance hyperparameters without allowing booleans."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real float, got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strict_positive:
        if val <= 0.0:
            raise ValueError(f"{name} must be positive, got {value!r}.")
    elif val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    if upper_bound is not None:
        too_high = val > upper_bound if upper_inclusive else val >= upper_bound
        if too_high:
            op = "<=" if upper_inclusive else "<"
            raise ValueError(
                f"{name} must satisfy {name} {op} {upper_bound}, got {value!r}."
            )
    return val


def _check_batch_finite(data: torch.Tensor, label: str) -> torch.Tensor | None:
    """Return column L2 norms and raise ``ValueError`` if any entry is non-finite."""
    if int(data.numel()) == 0:
        return None
    col_norms = torch.linalg.vector_norm(data, ord=2, dim=-2)
    if not bool(torch.isfinite(col_norms).all().item()):
        if not bool(torch.isfinite(data).all().item()):
            raise ValueError(
                f"orthogonal_complement {label} contains non-finite values."
            )
    return col_norms


def _gram_fro_vector(
    cols: torch.Tensor, eye_cols: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Hermitian Gram matrices ``C^H C`` and per-item ``||C^H C - I||_F``."""
    gram = torch.matmul(cols.mH, cols)
    gram_herm = 0.5 * (gram + gram.mH)
    fro_vec = _batch_matrix_norm(gram_herm - eye_cols)
    return gram_herm, fro_vec


def _gram_orthonormality_error(cols: torch.Tensor, eye_cols: torch.Tensor) -> float:
    """Return max Frobenius departure ``max_k ||C_k^H C_k - I||_F``."""
    _gram_herm, fro_vec = _gram_fro_vector(cols, eye_cols)
    return float(fro_vec.amax().item())


def _validate_gram_spectral_tol(
    gram_herm: torch.Tensor,
    fro_vec: torch.Tensor,
    *,
    projector_tol: float,
    label: str,
    exact_stat: bool,
) -> float:
    """Enforce ``||G - I||_2 <= projector_tol`` using Frobenius gating with ``eigvalsh`` refinement."""
    suspect = (~torch.isfinite(fro_vec)) | (fro_vec > projector_tol)
    n_suspect = int(suspect.sum().item())
    n_total = int(fro_vec.shape[0])
    spec_err_suspect = 0.0
    if n_suspect > 0:
        g_sub = gram_herm[suspect]
        if not bool(torch.isfinite(g_sub).all().item()):
            raise RuntimeError(
                f"{label} failed spectral projector validation (non-finite Gram matrix)."
            )
        ev_sub = batched_cpu_linalg(torch.linalg.eigvalsh, g_sub)
        spec_err_suspect = float((ev_sub - 1.0).abs().amax().item())
        if not math.isfinite(spec_err_suspect) or spec_err_suspect > projector_tol:
            raise RuntimeError(
                f"{label} failed projector eigenvalue validation "
                f"(max_spec_err={spec_err_suspect:.3e} > projector_tol={projector_tol:.3e})."
            )
    if n_suspect == n_total:
        return spec_err_suspect
    max_fro = float(fro_vec.amax().item())
    if not exact_stat:
        return max_fro
    if max_fro == 0.0:
        return 0.0
    ev_all = batched_cpu_linalg(torch.linalg.eigvalsh, gram_herm)
    return float((ev_all - 1.0).abs().amax().item())


def _check_column_norm_spectral_tol(
    col_norms: torch.Tensor,
    *,
    projector_tol: float,
    label: str,
) -> None:
    """O(N * p) Rayleigh-Ritz guard rejecting non-unit or zero columns against ``projector_tol``."""
    err = float(((col_norms - 1.0) * (col_norms + 1.0)).abs().amax().item())
    if not math.isfinite(err) or err > projector_tol:
        raise RuntimeError(
            f"{label} failed column-norm projector validation "
            f"(max_col_sq_err={err:.3e} > projector_tol={projector_tol:.3e})."
        )


def _complement_eigh_chunk(
    *,
    x: torch.Tensor,
    u: torch.Tensor | None,
    v: torch.Tensor | None,
    eye_sub: torch.Tensor,
    n_frame: int,
    n_comp: int,
    projector_tol: float,
) -> tuple[torch.Tensor, float]:
    """Compute exact complement columns on one batch chunk via Hermitian ``eigh``."""
    sub_frame = x if u is None else v
    assert sub_frame is not None
    proj = eye_sub - torch.matmul(sub_frame, sub_frame.mH)
    proj = 0.5 * (proj + proj.mH)
    ev, vec = batched_cpu_linalg(torch.linalg.eigh, proj)

    err_bot = float(ev[:, :n_frame].abs().amax().item()) if n_frame > 0 else 0.0
    err_top = float((ev[:, n_frame:] - 1.0).abs().amax().item()) if n_comp > 0 else 0.0
    max_spec_err = max(err_bot, err_top)
    if not math.isfinite(max_spec_err) or max_spec_err > projector_tol:
        raise RuntimeError(
            "Complement projector failed two-sided eigenvalue validation "
            f"(max_spec_err={max_spec_err:.3e} > projector_tol={projector_tol:.3e})."
        )

    sub_comp = vec[:, :, n_frame:]
    if u is None:
        return sub_comp, max_spec_err
    return torch.matmul(u, sub_comp), max_spec_err


def _complement_qr_chunk(
    *,
    x: torch.Tensor,
    u: torch.Tensor | None,
    v: torch.Tensor | None,
    n_frame: int,
    projector_tol: float,
    compute_exact_err: bool,
) -> tuple[torch.Tensor, float]:
    """Compute complement columns on one batch chunk via complete QR."""
    sub_frame = x if u is None else v
    assert sub_frame is not None
    q_full, r_mat = batched_cpu_linalg(_qr_complete, sub_frame)
    r_top = r_mat[:, :n_frame, :n_frame]

    diag_r = torch.diagonal(r_top, offset=0, dim1=-2, dim2=-1)
    diag_abs = diag_r.abs()
    diag_sq_err = (diag_abs * diag_abs - 1.0).abs().amax(dim=-1)
    diag_max = diag_abs.amax(dim=-1)
    off_r = r_top - torch.diag_embed(diag_r)
    off_fro = _batch_matrix_norm(off_r)
    upper_err = diag_sq_err + 2.0 * diag_max * off_fro + off_fro * off_fro
    max_upper = float(upper_err.amax().item())

    need_exact = (~torch.isfinite(upper_err)) | (upper_err > projector_tol)
    if bool(need_exact.any().item()):
        r_chk = r_top[need_exact]
        gram_r = torch.matmul(r_chk.mH, r_chk)
        gram_r = 0.5 * (gram_r + gram_r.mH)
        ev_r = batched_cpu_linalg(torch.linalg.eigvalsh, gram_r)
        exact_err = float((ev_r - 1.0).abs().amax().item())
        if not math.isfinite(exact_err) or exact_err > projector_tol:
            raise RuntimeError(
                "QR complement failed projector eigenvalue validation "
                f"(max_spec_err={exact_err:.3e} > projector_tol={projector_tol:.3e})."
            )
        max_spec_err = exact_err
    elif compute_exact_err:
        gram_r = torch.matmul(r_top.mH, r_top)
        gram_r = 0.5 * (gram_r + gram_r.mH)
        ev_r = batched_cpu_linalg(torch.linalg.eigvalsh, gram_r)
        max_spec_err = float((ev_r - 1.0).abs().amax().item())
    else:
        max_spec_err = max_upper

    sub_comp = q_full[:, :, n_frame:]
    if u is None:
        return sub_comp, max_spec_err
    return torch.matmul(u, sub_comp), max_spec_err


def _complement_probe_chunk(
    *,
    x: torch.Tensor,
    u: torch.Tensor | None,
    v: torch.Tensor | None,
    b: torch.Tensor,
    eye_sub: torch.Tensor,
    eye_comp: torch.Tensor,
    n_frame: int,
    n_comp: int,
    n_probe: int,
    projector_tol: float,
    probe_gram_tol: float,
    probe_upper_bound: float,
    collect_stats: bool,
) -> tuple[
    torch.Tensor, int, int, float | None, float | None, float | None, float | None
]:
    """Try projected-probe orthonormalization with per-item lifted validation and ``eigh`` fallback."""
    cur_batch = int(x.shape[0])
    if n_probe < n_comp:
        out_fb, err_fb = _complement_eigh_chunk(
            x=x,
            u=u,
            v=v,
            eye_sub=eye_sub,
            n_frame=n_frame,
            n_comp=n_comp,
            projector_tol=projector_tol,
        )
        return out_fb, 0, cur_batch, err_fb, None, None, 0.0

    if u is None:
        x_sub = x
        b_sub = b
    else:
        assert v is not None
        x_sub = v
        b_sub = torch.matmul(u.mH, b)

    y = b_sub - torch.matmul(x_sub, torch.matmul(x_sub.mH, b_sub))
    gram = torch.matmul(y.mH, y)
    gram = 0.5 * (gram + gram.mH)
    ev1, vec1 = batched_cpu_linalg(torch.linalg.eigh, gram)
    min_probe_eig = float(ev1[:, -n_comp].amin().item())

    ok1 = (
        torch.isfinite(ev1[:, -n_comp])
        & torch.isfinite(ev1[:, -1])
        & (ev1[:, -n_comp] >= probe_gram_tol)
        & (ev1[:, -1] <= probe_upper_bound)
    )

    n_row = int(x.shape[-2])
    out_w = torch.empty((cur_batch, n_row, n_comp), dtype=x.dtype, device=x.device)
    accepted_mask = torch.zeros(cur_batch, dtype=torch.bool, device=x.device)
    max_spec_fb: float | None = None
    max_out_orth_ok: float | None = None
    max_out_cross_ok: float | None = None

    n_ok1 = int(ok1.sum().item())
    if n_ok1 > 0:
        all_ok1 = n_ok1 == cur_batch
        y_sel = y if all_ok1 else y[ok1]
        x_sel = x_sub if all_ok1 else x_sub[ok1]
        ev_top = ev1[:, -n_comp:] if all_ok1 else ev1[ok1, -n_comp:]
        vec_top = vec1[:, :, -n_comp:] if all_ok1 else vec1[ok1, :, -n_comp:]

        y1 = torch.matmul(y_sel, vec_top) * torch.rsqrt(ev_top).unsqueeze(-2)
        # Re-orthogonalize once against x_sub to remove overlap amplified by ev_top^{-1/2}.
        y2 = y1 - torch.matmul(x_sel, torch.matmul(x_sel.mH, y1))
        g2 = torch.matmul(y2.mH, y2)
        g2 = 0.5 * (g2 + g2.mH)
        ev2, vec2 = batched_cpu_linalg(torch.linalg.eigh, g2)
        ok2 = (
            torch.isfinite(ev2[:, 0])
            & torch.isfinite(ev2[:, -1])
            & (ev2[:, 0] > 0.5)
            & (ev2[:, -1] <= 1.5)
        )
        n_ok2 = int(ok2.sum().item())
        if n_ok2 > 0:
            all_ok2 = n_ok2 == n_ok1
            y2_good = y2 if all_ok2 else y2[ok2]
            ev2_good = ev2 if all_ok2 else ev2[ok2]
            vec2_good = vec2 if all_ok2 else vec2[ok2]
            w_good = torch.matmul(y2_good, vec2_good) * torch.rsqrt(ev2_good).unsqueeze(
                -2
            )

            if u is None:
                q_good = w_good
            else:
                u_sel = u if all_ok1 else u[ok1]
                u_good = u_sel if all_ok2 else u_sel[ok2]
                q_good = torch.matmul(u_good, w_good)

            x_sel_full = x if all_ok1 else x[ok1]
            x_full_good = x_sel_full if all_ok2 else x_sel_full[ok2]

            # Validate lifted output Q = U W (or Q when U=I) for ||Q^H Q - I|| and ||X^H Q||.
            g_q, q_orth_fro = _gram_fro_vector(q_good, eye_comp)
            orth_ok = torch.isfinite(q_orth_fro) & (q_orth_fro <= projector_tol)
            need_q_spec = (~orth_ok) & torch.isfinite(q_orth_fro)
            if bool(need_q_spec.any().item()):
                g_q_sub = g_q[need_q_spec]
                if bool(torch.isfinite(g_q_sub).all().item()):
                    ev_q = batched_cpu_linalg(torch.linalg.eigvalsh, g_q_sub)
                    orth_ok[need_q_spec] = (ev_q - 1.0).abs().amax(
                        dim=-1
                    ) <= projector_tol

            cross_mat = torch.matmul(x_full_good.mH, q_good)
            cross_fro = _batch_matrix_norm(cross_mat)
            cross_ok = torch.isfinite(cross_fro) & (cross_fro <= projector_tol)
            need_c_spec = (~cross_ok) & torch.isfinite(cross_fro)
            if bool(need_c_spec.any().item()):
                c_sub = cross_mat[need_c_spec]
                if bool(torch.isfinite(c_sub).all().item()):
                    sv_c = batched_cpu_linalg(torch.linalg.svdvals, c_sub)
                    cross_ok[need_c_spec] = sv_c.amax(dim=-1) <= projector_tol

            ok3 = orth_ok & cross_ok
            n_ok3 = int(ok3.sum().item())
            if n_ok3 > 0:
                all_ok3 = n_ok3 == n_ok2
                q_accept = q_good if all_ok3 else q_good[ok3]
                if all_ok1 and all_ok2 and all_ok3:
                    out_w = q_accept
                    accepted_mask.fill_(True)
                else:
                    idx12 = (
                        torch.arange(cur_batch, device=x.device)[ok1][ok2]
                        if not (all_ok1 and all_ok2)
                        else torch.arange(cur_batch, device=x.device)
                    )
                    accept_idx = idx12 if all_ok3 else idx12[ok3]
                    out_w[accept_idx] = q_accept
                    accepted_mask[accept_idx] = True

                if collect_stats:
                    orth_sel = q_orth_fro if all_ok3 else q_orth_fro[ok3]
                    cross_sel = cross_fro if all_ok3 else cross_fro[ok3]
                    max_out_orth_ok = float(orth_sel.amax().item())
                    max_out_cross_ok = float(cross_sel.amax().item())

    n_success = int(accepted_mask.sum().item())
    n_fallback = cur_batch - n_success
    if n_fallback > 0:
        fb_mask = ~accepted_mask
        out_fb, err_fb = _complement_eigh_chunk(
            x=x[fb_mask],
            u=None if u is None else u[fb_mask],
            v=None if v is None else v[fb_mask],
            eye_sub=eye_sub,
            n_frame=n_frame,
            n_comp=n_comp,
            projector_tol=projector_tol,
        )
        out_w[fb_mask] = out_fb
        max_spec_fb = err_fb

    return (
        out_w,
        n_success,
        n_fallback,
        max_spec_fb,
        max_out_orth_ok,
        max_out_cross_ok,
        min_probe_eig,
    )


def orthogonal_complement(
    frame: Tensor,
    *,
    ambient: Tensor | None = None,
    probe: Tensor | None = None,
    rank: int | None = None,
    method: Literal["auto", "eigh", "qr"] = "auto",
    orthonormality_tol: float | None = None,
    containment_tol: float | None = None,
    projector_tol: float = 1e-4,
    probe_gram_tol: float = 0.05,
    check_orthonormal: bool = True,
    chunk_size: int | None = None,
    stats: dict[str, Any] | None = None,
) -> Tensor:
    r"""Construct an orthonormal basis for the orthogonal complement of ``frame``.

    Given an orthonormal column frame :math:`X \in \mathbb{C}^{\dots \times N \times p}`
    contained in an orthonormal ambient subspace :math:`U \in \mathbb{C}^{\dots \times N \times m}`
    (or :math:`U = I_N` when ``ambient is None``), returns
    :math:`Q \in \mathbb{C}^{\dots \times N \times (m - p)}` satisfying

    .. math::

        Q^\dagger Q = I_{m-p}, \qquad
        X^\dagger Q = 0, \qquad
        Q Q^\dagger = U U^\dagger - X X^\dagger.

    Parameters
    ----------
    frame : Tensor
        Orthonormal input frame along the last two matrix axes
        ``(..., rows, p)``.
    ambient : Tensor or None, optional
        Optional orthonormal ambient subspace ``(..., rows, m)`` containing
        ``col(frame)``. When ``None``, the full :math:`N`-dimensional row
        space is used (:math:`m = N`).
    probe : Tensor or None, optional
        Optional orthonormal probe frame ``(..., rows, q)`` used only with
        ``method="auto"``. Each batch element projects ``probe`` into
        :math:`U U^\dagger - X X^\dagger` and accepts the fast subspace when the
        ``r``-th largest Gram eigenvalue is at least ``probe_gram_tol`` and the
        lifted output passes ``Q^H Q - I_r`` and ``X^H Q`` checks within
        ``projector_tol``; any element failing those checks falls back
        independently to exact ``eigh``.
    rank : int or None, optional
        Expected complement dimension ``m - p``. Asserted (never used to
        truncate a larger complement).
    method : {"auto", "eigh", "qr"}, default="auto"
        Backend algorithm. ``"auto"`` uses ``probe`` with per-item ``eigh``
        fallback when provided, else ``"eigh"``. ``"eigh"`` uses Hermitian
        eigendecomposition of the complement projector. ``"qr"`` uses opt-in
        complete QR factorization.
    orthonormality_tol : float or None, optional
        Maximum allowed Frobenius deviation :math:`\|C^\dagger C - I\|_F`
        when ``check_orthonormal=True``. When ``None``, each tensor (``frame``,
        ``ambient``, ``probe``) resolves its own threshold independently from
        its original dtype scaled by :math:`\max(1, \sqrt{\text{cols}})`.
    containment_tol : float or None, optional
        Maximum allowed Frobenius leakage
        :math:`\|(I - U U^\dagger) X\|_F` when ``ambient`` is provided.
        Defaults to the shared precision bound of ``frame`` and ``ambient``
        alone (independent of ``probe`` dtype).
    projector_tol : float, default=1e-4
        Two-sided eigenvalue tolerance for complement projector validation
        (enforces both :math:`|\lambda_{\text{bot}}| \le \text{projector\_tol}`
        and :math:`|\lambda_{\text{top}} - 1| \le \text{projector\_tol}`), as
        well as ambient output lifting checks when ``ambient`` is given.
    probe_gram_tol : float, default=0.05
        Minimum accepted ``r``-th largest Gram eigenvalue of the projected
        ``probe`` on ``method="auto"`` before falling back to exact ``eigh``.
    check_orthonormal : bool, default=True
        Verify :math:`X^\dagger X = I_p` (and :math:`U^\dagger U = I_m`,
        :math:`B^\dagger B = I_q` when provided) within ``orthonormality_tol``
        and enforce the full Gram spectrum against ``projector_tol`` across all
        backends. Setting ``check_orthonormal=False`` opts into trusted-input
        mode on the ``probe`` fast path: it skips the :math:`O(N p^2)` input
        Gram matrix on probe-accepted items while still running :math:`O(N p)`
        column-norm guards (catching zero or mis-scaled columns) and verifying
        output ``Q^H Q - I_r`` and ``X^H Q`` residuals.
    chunk_size : int or None, optional
        Optional batch chunk size over flattened leading dimensions to bound
        peak memory. When ``None``, chunking is chosen automatically to cap
        per-chunk working buffers to 64 MiB while keeping smaller batches
        single-chunk.
    stats : dict[str, Any] or None, optional
        Optional dict populated in place with unified telemetry:
        ``n_items``, ``n_probe_success``, ``n_probe_fallback``,
        ``max_input_orthonormality_error``, ``max_containment_error``,
        ``max_projector_spectral_error``, ``max_output_orthonormality_error``,
        ``max_output_cross_error``, ``max_cast_output_orthonormality_error``,
        ``min_probe_gram_eig``, and ``elapsed_s``. Unmeasured optional
        diagnostics are reported as ``None`` rather than ``0.0``. Note that
        ``max_projector_spectral_error`` summarizes the worst checked Gram /
        reduced-projector spectral deviation from ``{0, 1}``, which can differ
        from the full operator residual :math:`\|U U^\dagger - X X^\dagger - Q Q^\dagger\|_F`
        when input errors partially cancel in reduced coordinates.

    Returns
    -------
    Tensor
        Orthonormal complement basis ``Q`` with leading and row axes aligned to
        ``frame`` and final axis ``IndexSpace.linear(m - p)``.

    Notes
    -----
    This operation is intentionally forward-only: because any complement basis
    ``Q`` carries a non-unique :math:`U(m - p)` gauge ambiguity, backward
    passes are rejected while PyTorch gradient tracking is active and an input
    has ``requires_grad=True``. Run inside ``torch.no_grad()`` /
    ``torch.inference_mode()``, or differentiate through the gauge-invariant
    projector :math:`U U^\dagger - X X^\dagger` instead.
    """
    t0 = time.perf_counter()

    if not isinstance(frame, Tensor):
        raise TypeError(f"frame must be a Tensor, got {type(frame)!r}.")
    if ambient is not None and not isinstance(ambient, Tensor):
        raise TypeError(f"ambient must be a Tensor or None, got {type(ambient)!r}.")
    if probe is not None and not isinstance(probe, Tensor):
        raise TypeError(f"probe must be a Tensor or None, got {type(probe)!r}.")
    if stats is not None and not isinstance(stats, dict):
        raise TypeError(f"stats must be a dict or None, got {type(stats)!r}.")

    for label, tensor in (("frame", frame), ("ambient", ambient), ("probe", probe)):
        if tensor is not None and tensor.data.dtype == torch.bool:
            raise TypeError(
                f"Boolean tensors are not supported by orthogonal_complement ({label})."
            )

    if method not in _VALID_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; expected one of {_VALID_METHODS}."
        )
    if probe is not None and method != "auto":
        raise ValueError("probe is only supported with method='auto'.")
    if rank is not None and (
        isinstance(rank, bool) or not isinstance(rank, int) or rank < 0
    ):
        raise ValueError(f"rank must be a non-negative integer or None, got {rank!r}.")
    if chunk_size is not None and (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ValueError(
            f"chunk_size must be a positive integer or None, got {chunk_size!r}."
        )
    if not isinstance(check_orthonormal, bool):
        raise ValueError(
            f"check_orthonormal must be a bool, got {check_orthonormal!r}."
        )

    orth_tol_req = _validate_tol(
        "orthonormality_tol", orthonormality_tol, allow_none=True
    )
    contain_tol_req = _validate_tol("containment_tol", containment_tol, allow_none=True)
    proj_tol = _validate_tol(
        "projector_tol",
        projector_tol,
        allow_none=False,
        upper_bound=0.5,
        upper_inclusive=False,
    )
    assert proj_tol is not None
    p_gram_tol = _validate_tol(
        "probe_gram_tol",
        probe_gram_tol,
        allow_none=False,
        strict_positive=True,
        upper_bound=1.0,
        upper_inclusive=True,
    )
    assert p_gram_tol is not None

    if torch.is_grad_enabled() and any(
        t is not None and bool(t.data.requires_grad) for t in (frame, ambient, probe)
    ):
        raise RuntimeError(
            "orthogonal_complement is forward-only because the complement frame Q "
            "carries an intrinsic U(r) gauge ambiguity and singular eigenspace "
            "derivatives. Run under torch.no_grad() / torch.inference_mode(), or "
            "differentiate through the gauge-invariant projector (U U^H - X X^H)."
        )

    rank_ = frame.rank()
    if rank_ < 2:
        raise ValueError(
            f"orthogonal_complement requires tensor rank >= 2, got {rank_}."
        )
    if ambient is not None and ambient.rank() != rank_:
        raise ValueError(
            "frame and ambient must have equal rank >= 2, got "
            f"{rank_} and {ambient.rank()}."
        )
    if probe is not None and probe.rank() != rank_:
        raise ValueError(
            "frame and probe must have equal rank >= 2, got "
            f"{rank_} and {probe.rank()}."
        )

    def _unwrap_left_momentum(dim: StateSpace[Any]) -> MomentumSpace | None:
        if isinstance(dim, MomentumSpace):
            return dim
        if isinstance(dim, MomentumBlockSpace):
            block = lazy_momentum_block(dim)
            if block is not None:
                if int(block.left_idx.shape[0]) == int(
                    block.left_space.dim
                ) and np.array_equal(
                    block.left_idx,
                    np.arange(int(block.left_space.dim), dtype=block.left_idx.dtype),
                ):
                    return block.left_space
                return None
            return dim.left()
        return None

    def _align_operand_axis(
        tensor: Tensor[Any], axis: int, target: StateSpace[Any], *, is_batch: bool
    ) -> Tensor[Any]:
        cur = tensor.dims[axis]
        if cur is target or cur == target:
            return tensor
        if (
            is_batch
            and isinstance(cur, MomentumBlockSpace)
            and isinstance(target, MomentumSpace)
        ):
            left_sp = _unwrap_left_momentum(cur)
            if left_sp is not None:
                same_meta = True
                if left_sp is not target:
                    try:
                        rl = left_sp.extract(ReciprocalLattice)
                        rt = target.extract(ReciprocalLattice)
                        same_meta = bool(
                            rl.basis == rt.basis
                            and rl.lattice.boundaries == rt.lattice.boundaries
                        )
                    except (
                        AttributeError,
                        KeyError,
                        NotImplementedError,
                        TypeError,
                        ValueError,
                    ):
                        same_meta = True
                if (
                    same_meta
                    and int(left_sp.dim) == int(target.dim)
                    and bool(
                        np.allclose(
                            np.asarray(left_sp.fractional_coords(), dtype=float),
                            np.asarray(target.fractional_coords(), dtype=float),
                            atol=1e-12,
                        )
                    )
                ):
                    return Tensor(
                        data=tensor.data,
                        dims=tensor.dims[:axis] + (target,) + tensor.dims[axis + 1 :],
                    )
                rewrapped = Tensor(
                    data=tensor.data,
                    dims=tensor.dims[:axis] + (left_sp,) + tensor.dims[axis + 1 :],
                )
                return rewrapped.align(axis, target)
        return tensor.align(axis, target)

    with torch.no_grad():
        for axis in range(rank_ - 1):
            is_batch = axis < rank_ - 2
            candidates: list[StateSpace[Any]] = [frame.dims[axis]]
            if ambient is not None:
                candidates.append(ambient.dims[axis])
            if probe is not None:
                candidates.append(probe.dims[axis])
            target: StateSpace[Any]
            if is_batch and any(isinstance(dim, MomentumSpace) for dim in candidates):
                target = next(
                    dim for dim in candidates if isinstance(dim, MomentumSpace)
                )
            else:
                target = next(
                    (dim for dim in candidates if not isinstance(dim, BroadcastSpace)),
                    frame.dims[axis],
                )
            frame = _align_operand_axis(frame, axis, target, is_batch=is_batch)
            if ambient is not None:
                ambient = _align_operand_axis(ambient, axis, target, is_batch=is_batch)
            if probe is not None:
                probe = _align_operand_axis(probe, axis, target, is_batch=is_batch)

        n_row = int(frame.data.shape[-2])
        n_frame = int(frame.data.shape[-1])
        n_amb = n_row if ambient is None else int(ambient.data.shape[-1])
        n_probe = 0 if probe is None else int(probe.data.shape[-1])

        if n_amb > n_row:
            raise RuntimeError(
                "ambient subspace cannot have orthonormal columns when "
                f"ambient columns ({n_amb}) exceed row dimension ({n_row})."
            )
        if n_frame > n_amb:
            raise ValueError(
                f"frame column count ({n_frame}) exceeds ambient dimension ({n_amb})."
            )
        n_comp = n_amb - n_frame
        if rank is not None and rank != n_comp:
            raise ValueError(
                f"Requested rank={rank} does not match expected complement rank "
                f"m - p = {n_amb} - {n_frame} = {n_comp}."
            )

        out_dims = (*frame.dims[:-1], IndexSpace.linear(n_comp))
        present = [frame]
        if ambient is not None:
            present.append(ambient)
        if probe is not None:
            present.append(probe)

        target_device = _common_torch_device(*present)
        x_raw = (
            frame.data
            if frame.data.device == target_device
            else frame.data.to(target_device)
        )
        u_raw = (
            None
            if ambient is None
            else (
                ambient.data
                if ambient.data.device == target_device
                else ambient.data.to(target_device)
            )
        )
        b_raw = (
            None
            if probe is None
            else (
                probe.data
                if probe.data.device == target_device
                else probe.data.to(target_device)
            )
        )

        raw_datas = [x_raw]
        if u_raw is not None:
            raw_datas.append(u_raw)
        if b_raw is not None:
            raw_datas.append(b_raw)

        promoted = raw_datas[0].dtype
        for extra in raw_datas[1:]:
            promoted = torch.promote_types(promoted, extra.dtype)
        out_dtype = (
            promoted
            if (promoted.is_floating_point or promoted.is_complex)
            else torch.float64
        )
        work_dtype = (
            torch.complex128
            if any(d.is_complex() for d in raw_datas)
            else torch.float64
        )

        if orth_tol_req is None:
            tol_x = _dtype_base_orthonormality_tol(x_raw.dtype) * math.sqrt(
                max(1, n_frame)
            )
            tol_u = (
                _dtype_base_orthonormality_tol(u_raw.dtype) * math.sqrt(max(1, n_amb))
                if u_raw is not None
                else 0.0
            )
            tol_b = (
                _dtype_base_orthonormality_tol(b_raw.dtype) * math.sqrt(max(1, n_probe))
                if b_raw is not None
                else 0.0
            )
        else:
            tol_x = orth_tol_req
            tol_u = orth_tol_req
            tol_b = orth_tol_req

        if contain_tol_req is not None:
            tol_contain = contain_tol_req
        elif orth_tol_req is not None:
            tol_contain = orth_tol_req
        elif u_raw is not None:
            contain_base = max(
                _dtype_base_orthonormality_tol(x_raw.dtype),
                _dtype_base_orthonormality_tol(u_raw.dtype),
            )
            tol_contain = contain_base * math.sqrt(max(1, n_frame))
        else:
            tol_contain = tol_x

        batch_shape = x_raw.shape[:-2]
        n_batch = math.prod(batch_shape) if batch_shape else 1
        out_shape = (*batch_shape, n_row, n_comp)

        if n_batch == 0:
            if stats is not None:
                stats.clear()
                stats.update(
                    {
                        "n_items": 0,
                        "n_probe_success": 0,
                        "n_probe_fallback": 0,
                        "max_input_orthonormality_error": None,
                        "max_containment_error": None,
                        "max_projector_spectral_error": None,
                        "max_output_orthonormality_error": None,
                        "max_output_cross_error": None,
                        "max_cast_output_orthonormality_error": None,
                        "min_probe_gram_eig": None,
                        "elapsed_s": time.perf_counter() - t0,
                    }
                )
            return Tensor(
                data=torch.empty(out_shape, dtype=out_dtype, device=target_device),
                dims=out_dims,
            )

        max_orth_err: float | None = None
        max_contain_err: float | None = None
        max_spec_err: float | None = None
        max_out_orth_err: float | None = None
        max_out_cross_err: float | None = None
        max_cast_orth_err: float | None = None
        n_probe_success = 0
        n_probe_fallback = 0
        min_probe_eig: float | None = None
        sub_dim = n_row if u_raw is None else n_amb
        if chunk_size is None:
            elem_bytes = 16 if work_dtype.is_complex else 8
            mat_bytes = max(
                1,
                sub_dim * sub_dim * elem_bytes,
                n_row * max(n_frame, n_amb, n_probe, 1) * elem_bytes,
            )
            target_bytes = 64 * 1024 * 1024
            step = (
                n_batch
                if (n_batch * mat_bytes) <= target_bytes
                else max(1, target_bytes // mat_bytes)
            )
        else:
            step = int(chunk_size)

        def _upd_max(acc: float | None, val: float | None) -> float | None:
            if val is None:
                return acc
            return val if acc is None else max(acc, val)

        eye_comp = (
            torch.eye(n_comp, dtype=work_dtype, device=target_device)
            if n_comp > 0
            else None
        )

        if n_frame == 0:
            u_flat = None if u_raw is None else u_raw.reshape(n_batch, n_row, n_amb)
            b_flat = None if b_raw is None else b_raw.reshape(n_batch, n_row, n_probe)
            eye_amb = (
                torch.eye(n_amb, dtype=work_dtype, device=target_device)
                if n_amb > 0
                else None
            )
            eye_probe = (
                torch.eye(n_probe, dtype=work_dtype, device=target_device)
                if n_probe > 0
                else None
            )
            for st in range(0, n_batch, step):
                en = min(n_batch, st + step)
                if u_flat is not None and n_amb > 0:
                    u_c = u_flat[st:en].to(dtype=work_dtype)
                    u_col_norms_p0 = _check_batch_finite(u_c, "ambient")
                    assert eye_amb is not None
                    if check_orthonormal:
                        g_u_p0, fro_u_p0 = _gram_fro_vector(u_c, eye_amb)
                        max_orth_err = _upd_max(
                            max_orth_err, float(fro_u_p0.amax().item())
                        )
                        cur_u_orth = float(fro_u_p0.amax().item())
                        if not math.isfinite(cur_u_orth) or cur_u_orth > tol_u:
                            raise RuntimeError(
                                "ambient failed orthonormality check "
                                f"(error={cur_u_orth:.3e} > tol={tol_u:.3e})."
                            )
                    else:
                        assert u_col_norms_p0 is not None
                        _check_column_norm_spectral_tol(
                            u_col_norms_p0, projector_tol=proj_tol, label="ambient"
                        )
                        g_u_p0, fro_u_p0 = _gram_fro_vector(u_c, eye_amb)
                    cur_spec = _validate_gram_spectral_tol(
                        g_u_p0,
                        fro_u_p0,
                        projector_tol=proj_tol,
                        label="ambient",
                        exact_stat=(stats is not None),
                    )
                    max_spec_err = _upd_max(max_spec_err, cur_spec)
                    if stats is not None:
                        max_out_orth_err = _upd_max(
                            max_out_orth_err, float(fro_u_p0.amax().item())
                        )
                        if out_dtype == u_c.dtype:
                            cur_cast = float(fro_u_p0.amax().item())
                        else:
                            cur_cast = _gram_orthonormality_error(
                                u_c.to(dtype=out_dtype).to(dtype=work_dtype), eye_amb
                            )
                        max_cast_orth_err = _upd_max(max_cast_orth_err, cur_cast)
                if b_flat is not None and n_probe > 0:
                    b_c = b_flat[st:en].to(dtype=work_dtype)
                    _check_batch_finite(b_c, "probe")
                    if check_orthonormal:
                        assert eye_probe is not None
                        err_b = _gram_orthonormality_error(b_c, eye_probe)
                        max_orth_err = _upd_max(max_orth_err, err_b)
                        if not math.isfinite(err_b) or err_b > tol_b:
                            raise RuntimeError(
                                "probe failed orthonormality check "
                                f"(error={err_b:.3e} > tol={tol_b:.3e})."
                            )
            if u_raw is not None:
                out_data = u_raw.to(dtype=out_dtype).clone()
            else:
                eye_out = torch.eye(n_row, dtype=out_dtype, device=target_device)
                out_data = (
                    eye_out.reshape((1,) * len(batch_shape) + (n_row, n_row))
                    .expand(out_shape)
                    .contiguous()
                )
                if stats is not None:
                    max_spec_err = 0.0
                    if n_comp > 0:
                        assert eye_comp is not None
                        max_out_orth_err = 0.0
                        if out_dtype == work_dtype:
                            max_cast_orth_err = 0.0
                        else:
                            max_cast_orth_err = _gram_orthonormality_error(
                                eye_out.unsqueeze(0).to(dtype=work_dtype), eye_comp
                            )

            if stats is not None:
                stats.clear()
                stats.update(
                    {
                        "n_items": n_batch,
                        "n_probe_success": 0,
                        "n_probe_fallback": 0,
                        "max_input_orthonormality_error": max_orth_err,
                        "max_containment_error": None,
                        "max_projector_spectral_error": max_spec_err,
                        "max_output_orthonormality_error": max_out_orth_err,
                        "max_output_cross_error": None,
                        "max_cast_output_orthonormality_error": max_cast_orth_err,
                        "min_probe_gram_eig": None,
                        "elapsed_s": time.perf_counter() - t0,
                    }
                )
            return Tensor(data=out_data, dims=out_dims)

        eye_sub = torch.eye(sub_dim, dtype=work_dtype, device=target_device)
        eye_frame = torch.eye(n_frame, dtype=work_dtype, device=target_device)
        eye_amb = (
            torch.eye(n_amb, dtype=work_dtype, device=target_device)
            if u_raw is not None
            else None
        )
        eye_probe = (
            torch.eye(n_probe, dtype=work_dtype, device=target_device)
            if (b_raw is not None and n_probe > 0)
            else None
        )

        x_flat = x_raw.reshape(n_batch, n_row, n_frame)
        u_flat = None if u_raw is None else u_raw.reshape(n_batch, n_row, n_amb)
        b_flat = None if b_raw is None else b_raw.reshape(n_batch, n_row, n_probe)
        out = torch.empty(
            (n_batch, n_row, n_comp), dtype=out_dtype, device=target_device
        )

        probe_upper_bound = 1.0 + 2.0 * max(proj_tol, tol_b, tol_u, 1e-6)
        unmeasured_spectral = False

        for st in range(0, n_batch, step):
            en = min(n_batch, st + step)
            x_c = x_flat[st:en].to(dtype=work_dtype)
            x_col_norms = _check_batch_finite(x_c, "frame")

            u_c = None
            u_col_norms: torch.Tensor | None = None
            if u_flat is not None:
                u_c = u_flat[st:en].to(dtype=work_dtype)
                u_col_norms = _check_batch_finite(u_c, "ambient")

            b_c = None
            if b_flat is not None:
                b_c = b_flat[st:en].to(dtype=work_dtype)
                if n_probe > 0:
                    _check_batch_finite(b_c, "probe")

            g_x: torch.Tensor | None = None
            fro_x: torch.Tensor | None = None
            g_u: torch.Tensor | None = None
            fro_u: torch.Tensor | None = None

            if check_orthonormal:
                g_x, fro_x = _gram_fro_vector(x_c, eye_frame)
                err_x = float(fro_x.amax().item())
                max_orth_err = _upd_max(max_orth_err, err_x)
                if not math.isfinite(err_x) or err_x > tol_x:
                    raise RuntimeError(
                        "frame failed orthonormality check "
                        f"(error={err_x:.3e} > tol={tol_x:.3e})."
                    )
                if u_c is not None:
                    assert eye_amb is not None
                    g_u, fro_u = _gram_fro_vector(u_c, eye_amb)
                    err_u = float(fro_u.amax().item())
                    max_orth_err = _upd_max(max_orth_err, err_u)
                    if not math.isfinite(err_u) or err_u > tol_u:
                        raise RuntimeError(
                            "ambient failed orthonormality check "
                            f"(error={err_u:.3e} > tol={tol_u:.3e})."
                        )
                if b_c is not None and n_probe > 0:
                    assert eye_probe is not None
                    err_b = _gram_orthonormality_error(b_c, eye_probe)
                    max_orth_err = _upd_max(max_orth_err, err_b)
                    if not math.isfinite(err_b) or err_b > tol_b:
                        raise RuntimeError(
                            "probe failed orthonormality check "
                            f"(error={err_b:.3e} > tol={tol_b:.3e})."
                        )
            elif u_c is not None:
                assert u_col_norms is not None
                _check_column_norm_spectral_tol(
                    u_col_norms, projector_tol=proj_tol, label="ambient"
                )

            v_c: torch.Tensor | None = None
            if u_c is not None:
                v_c = torch.matmul(u_c.mH, x_c)
                leak = x_c - torch.matmul(u_c, v_c)
                contain_err = float(_batch_matrix_norm(leak).amax().item())
                max_contain_err = _upd_max(max_contain_err, contain_err)
                if not math.isfinite(contain_err) or contain_err > tol_contain:
                    raise RuntimeError(
                        "frame is not contained within ambient subspace "
                        f"(containment_error={contain_err:.3e} > "
                        f"tol={tol_contain:.3e})."
                    )

            chunk_spec_err: float | None = None
            probe_orth_only_ok: float | None = None
            probe_cross_only_ok: float | None = None
            fb_cnt = 0
            used_probe_success = False

            if check_orthonormal and u_c is not None:
                assert g_x is not None and fro_x is not None
                assert g_u is not None and fro_u is not None
                spec_x = _validate_gram_spectral_tol(
                    g_x,
                    fro_x,
                    projector_tol=proj_tol,
                    label="frame",
                    exact_stat=(stats is not None),
                )
                spec_u = _validate_gram_spectral_tol(
                    g_u,
                    fro_u,
                    projector_tol=proj_tol,
                    label="ambient",
                    exact_stat=(stats is not None),
                )
                chunk_spec_err = _upd_max(chunk_spec_err, max(spec_x, spec_u))

            if b_c is not None and n_comp > 0:
                assert eye_comp is not None
                if check_orthonormal:
                    if u_c is None:
                        assert g_x is not None and fro_x is not None
                        spec_x = _validate_gram_spectral_tol(
                            g_x,
                            fro_x,
                            projector_tol=proj_tol,
                            label="frame",
                            exact_stat=(stats is not None),
                        )
                        chunk_spec_err = _upd_max(chunk_spec_err, spec_x)
                    else:
                        assert v_c is not None
                        g_v, fro_v = _gram_fro_vector(v_c, eye_frame)
                        spec_v = _validate_gram_spectral_tol(
                            g_v,
                            fro_v,
                            projector_tol=proj_tol,
                            label="ambient-projected frame",
                            exact_stat=(stats is not None),
                        )
                        chunk_spec_err = _upd_max(chunk_spec_err, spec_v)
                else:
                    assert x_col_norms is not None
                    _check_column_norm_spectral_tol(
                        x_col_norms, projector_tol=proj_tol, label="frame"
                    )

                (
                    out_w,
                    ok_cnt,
                    fb_cnt,
                    cur_fb_spec,
                    probe_orth_only_ok,
                    probe_cross_only_ok,
                    cur_min_eig,
                ) = _complement_probe_chunk(
                    x=x_c,
                    u=u_c,
                    v=v_c,
                    b=b_c,
                    eye_sub=eye_sub,
                    eye_comp=eye_comp,
                    n_frame=n_frame,
                    n_comp=n_comp,
                    n_probe=n_probe,
                    projector_tol=proj_tol,
                    probe_gram_tol=p_gram_tol,
                    probe_upper_bound=probe_upper_bound,
                    collect_stats=(stats is not None),
                )
                n_probe_success += ok_cnt
                n_probe_fallback += fb_cnt
                used_probe_success = ok_cnt > 0
                if cur_fb_spec is not None:
                    chunk_spec_err = _upd_max(chunk_spec_err, cur_fb_spec)
                if cur_min_eig is not None:
                    min_probe_eig = (
                        cur_min_eig
                        if min_probe_eig is None
                        else min(min_probe_eig, cur_min_eig)
                    )
                if not check_orthonormal and used_probe_success:
                    unmeasured_spectral = True
            elif method == "qr":
                out_w, qr_spec = _complement_qr_chunk(
                    x=x_c,
                    u=u_c,
                    v=v_c,
                    n_frame=n_frame,
                    projector_tol=proj_tol,
                    compute_exact_err=(stats is not None),
                )
                chunk_spec_err = _upd_max(chunk_spec_err, qr_spec)
            else:
                out_w, eigh_spec = _complement_eigh_chunk(
                    x=x_c,
                    u=u_c,
                    v=v_c,
                    eye_sub=eye_sub,
                    n_frame=n_frame,
                    n_comp=n_comp,
                    projector_tol=proj_tol,
                )
                chunk_spec_err = _upd_max(chunk_spec_err, eigh_spec)

            # Enforce lifted output Q = U W orthogonality & X^H Q orthogonality when ambient is present.
            out_orth_cached: float | None = None
            out_cross_cached: float | None = None
            if (
                u_c is not None
                and n_comp > 0
                and (
                    not used_probe_success
                    or fb_cnt > 0
                    or method != "auto"
                    or b_c is None
                )
            ):
                assert eye_comp is not None
                g_out, fro_out = _gram_fro_vector(out_w, eye_comp)
                _validate_gram_spectral_tol(
                    g_out,
                    fro_out,
                    projector_tol=proj_tol,
                    label="lifted ambient complement output",
                    exact_stat=False,
                )
                out_orth_cached = float(fro_out.amax().item())
                cross_fro_all = _batch_matrix_norm(torch.matmul(x_c.mH, out_w))
                cross_max = float(cross_fro_all.amax().item())
                if not math.isfinite(cross_max) or cross_max > proj_tol:
                    cross_mat = torch.matmul(x_c.mH, out_w)
                    if not bool(torch.isfinite(cross_mat).all().item()):
                        raise RuntimeError(
                            "lifted ambient complement output produced non-finite overlap."
                        )
                    sv_cross = float(
                        batched_cpu_linalg(torch.linalg.svdvals, cross_mat)
                        .amax()
                        .item()
                    )
                    if not math.isfinite(sv_cross) or sv_cross > proj_tol:
                        raise RuntimeError(
                            "lifted ambient complement output failed cross-orthogonality check "
                            f"(max_cross_sv={sv_cross:.3e} > projector_tol={proj_tol:.3e})."
                        )
                out_cross_cached = cross_max

            max_spec_err = _upd_max(max_spec_err, chunk_spec_err)
            out_cast = out_w.to(dtype=out_dtype)

            if stats is not None and n_comp > 0:
                assert eye_comp is not None
                if out_orth_cached is not None:
                    cur_out_orth = out_orth_cached
                elif fb_cnt == 0 and probe_orth_only_ok is not None:
                    cur_out_orth = probe_orth_only_ok
                else:
                    cur_out_orth = _gram_orthonormality_error(out_w, eye_comp)
                max_out_orth_err = _upd_max(max_out_orth_err, cur_out_orth)

                if out_cross_cached is not None:
                    cur_out_cross = out_cross_cached
                elif fb_cnt == 0 and probe_cross_only_ok is not None:
                    cur_out_cross = probe_cross_only_ok
                else:
                    cur_out_cross = float(
                        _batch_matrix_norm(torch.matmul(x_c.mH, out_w)).amax().item()
                    )
                max_out_cross_err = _upd_max(max_out_cross_err, cur_out_cross)

                if out_dtype == work_dtype:
                    cur_cast_orth = cur_out_orth
                else:
                    cur_cast_orth = _gram_orthonormality_error(
                        out_cast.to(dtype=work_dtype), eye_comp
                    )
                max_cast_orth_err = _upd_max(max_cast_orth_err, cur_cast_orth)

            out[st:en] = out_cast

        if stats is not None:
            stats.clear()
            stats.update(
                {
                    "n_items": n_batch,
                    "n_probe_success": n_probe_success,
                    "n_probe_fallback": n_probe_fallback,
                    "max_input_orthonormality_error": (
                        max_orth_err if check_orthonormal else None
                    ),
                    "max_containment_error": max_contain_err,
                    "max_projector_spectral_error": (
                        None if unmeasured_spectral else max_spec_err
                    ),
                    "max_output_orthonormality_error": (
                        max_out_orth_err if n_comp > 0 else None
                    ),
                    "max_output_cross_error": (
                        max_out_cross_err if n_comp > 0 else None
                    ),
                    "max_cast_output_orthonormality_error": (
                        max_cast_orth_err if n_comp > 0 else None
                    ),
                    "min_probe_gram_eig": min_probe_eig,
                    "elapsed_s": time.perf_counter() - t0,
                }
            )
        return Tensor(data=out.reshape(out_shape), dims=out_dims)
