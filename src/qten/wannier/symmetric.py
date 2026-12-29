"""Symmetry-preserving Souza-Marzari-Vanderbilt (SMV) subspace disentanglement.

Layer 5 of :mod:`qten.wannier` (depends on :mod:`qten.wannier.stencil`,
:mod:`qten.wannier._constraints`, :mod:`qten.wannier._objective`, and
:mod:`qten.wannier.disentangle`). Shares the exact frame validation, frozen
inclusion checks, transport binding, and reduced-space :math:`\\Omega_I`
objective/gradient engine with :func:`qten.wannier.disentangle.disentangle_subspace`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, TypedDict

import numpy as np
import torch

from ..geometries.transport import TransportSpec
from ..linalg._numerics import stable_polar_orthonormalize, validate_nonneg_finite
from ..linalg._parallel import batched_cpu_linalg
from ..linalg._validation import (
    align_bloch_frame as _align_bloch_frame_spaces,
    scalar_residual as _scalar_residual,
)
from ..linalg.symmetry import symmetry_preserving_complement
from ..linalg.tensors import Tensor
from ..pointgroups.action import BoundMagneticAction
from ..symbolics.state_space import IndexSpace
from ._constraints import (
    _bind_transport_and_phases,
    _max_containment_leakage,
    _max_gram_orth_error,
    _resolve_stencil_and_transport,
    _validate_frame_inclusions,
)
from ._objective import (
    _eval_frame_spread,
    _eval_omega_and_grad,
    _precompute_frozen_frozen_overlap,
)
from .disentangle import DisentangleStep, SnapshotMode, _emit_step_event
from .stencil import NeighborStencil


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        return torch.complex64
    return torch.complex128


class SymmetricDisentangleResult(TypedDict):
    """Structured result returned by :func:`disentangle_subspace_symmetric`."""

    subspace: Tensor[Any]
    omega_i_before: float
    omega_i_after: float
    omega_i_history: tuple[float, ...]
    changed: bool
    converged: bool
    accepted_steps: int
    final_grad_norm: float
    max_orth_error: float
    max_outer_leakage: float
    max_frozen_leakage: float
    max_symmetry_residual: float


def _average_reduced_tangent(
    y: torch.Tensor,
    grad_y: torch.Tensor,
    b_free: list[torch.Tensor],
    action: BoundMagneticAction,
) -> torch.Tensor:
    """Project reduced-space Grassmann tangent ``grad_y`` onto the G-equivariant subspace."""
    order = action.order
    device = y.device
    acc = torch.zeros_like(grad_y)
    for g in range(order):
        eps_g = action.operations[g].antiunitary
        inv_g = int(action.inverse_table[g])
        kp_inv = torch.from_numpy(action.k_permutation(inv_g).copy()).to(
            device=device, dtype=torch.long
        )
        b_at_src = b_free[g].index_select(0, kp_inv)
        y_src = y.index_select(0, kp_inv)
        y_src_act = y_src.conj() if eps_g else y_src
        s_g = torch.matmul(y.mH, torch.matmul(b_at_src, y_src_act))
        g_src = grad_y.index_select(0, kp_inv)
        g_src_act = g_src.conj() if eps_g else g_src
        term = torch.matmul(torch.matmul(b_at_src, g_src_act), s_g.mH)
        acc = acc + term
    acc = acc / float(order)
    # Re-orthogonalize against Y to maintain strict horizontal Grassmann tangency.
    return acc - torch.matmul(y, torch.matmul(y.mH, acc))


def disentangle_subspace_symmetric(
    outer_frame: Tensor[Any],
    initial_frame: Tensor[Any],
    action: BoundMagneticAction,
    *,
    frozen_frame: Tensor[Any] | None = None,
    stencil: NeighborStencil | None = None,
    transport: TransportSpec = None,
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    max_iter: int = 100,
    step_size: float = 0.5,
    grad_tol: float = 1e-6,
    orthonormality_tol: float = 1e-6,
    sym_tol: float = 1e-6,
    chunk_k: int | None = None,
    on_step: Callable[[DisentangleStep], None] | None = None,
    snapshot_frame: SnapshotMode = False,
) -> SymmetricDisentangleResult:
    r"""Symmetry-preserving Souza-Marzari-Vanderbilt (SMV) subspace disentanglement.

    Reuses the shared validation, reduced-space :math:`\Omega_I` objective,
    and Riemannian gradient engine from :mod:`qten.wannier._constraints` and
    :mod:`qten.wannier._objective` while strictly constraining every iterate to
    the :math:`G`-equivariant Grassmann manifold defined by ``action``
    (Types I-IV magnetic space groups). Strictly validates orthonormality, rank
    ordering, and subspace inclusions
    :math:`\operatorname{col}(F_{\mathrm{frozen}}) \subseteq \operatorname{col}(Q_0) \subseteq \operatorname{col}(F_{\mathrm{outer}})`
    before any early return, and recomputes all reported telemetry directly from
    the cast returned subspace.
    """
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError(f"max_iter must be a non-negative int, got {max_iter!r}.")
    step_val = float(step_size)
    if not math.isfinite(step_val) or step_val <= 0.0:
        raise ValueError(f"step_size must be positive finite, got {step_size!r}.")
    grad_tol_val = validate_nonneg_finite(grad_tol, "grad_tol")
    orth_tol_val = validate_nonneg_finite(orthonormality_tol, "orthonormality_tol")
    tol_sym = validate_nonneg_finite(sym_tol, "sym_tol")
    if on_step is not None and not callable(on_step):
        raise TypeError(
            f"on_step must be callable or None, got {type(on_step).__name__}."
        )
    if not (isinstance(snapshot_frame, bool) or snapshot_frame in ("reduced", "full")):
        raise ValueError(
            f"snapshot_frame must be bool, 'reduced', or 'full', got {snapshot_frame!r}."
        )

    outer_al = _align_bloch_frame_spaces(
        outer_frame, action.momentum_space, action.orbital_space, "outer_frame"
    )
    init_al = _align_bloch_frame_spaces(
        initial_frame, action.momentum_space, action.orbital_space, "initial_frame"
    )
    frz_al = (
        _align_bloch_frame_spaces(
            frozen_frame, action.momentum_space, action.orbital_space, "frozen_frame"
        )
        if frozen_frame is not None
        else None
    )

    (
        outer_s,
        init_s,
        frz_s,
        eff_stencil,
        eff_transport,
        use_legacy_phases,
        _orig_k,
        _orig_orb,
        orig_init_col,
    ) = _resolve_stencil_and_transport(
        outer_al,
        init_al,
        frz_al,
        stencil=stencil,
        transport=transport,
        scheme=scheme,
    )
    out_dtype = _complex_dtype(init_al.data.dtype)
    device = action._device
    n_k = int(outer_s.data.shape[0])
    n_orb = int(outer_s.data.shape[1])
    m_outer = int(outer_s.data.shape[2])
    total_rank = int(init_s.data.shape[2])
    n_frozen = 0 if frz_s is None else int(frz_s.data.shape[2])
    if m_outer > n_orb:
        raise ValueError(
            f"outer_frame rank {m_outer} exceeds orbital dimension {n_orb}."
        )
    if total_rank > m_outer:
        raise ValueError(
            f"initial_frame rank {total_rank} exceeds outer_frame rank {m_outer}."
        )
    if n_frozen > total_rank:
        raise ValueError(
            f"frozen_frame rank {n_frozen} exceeds initial_frame rank {total_rank}."
        )
    r_free = total_rank - n_frozen

    with torch.no_grad():
        work_dtype = torch.complex128
        outer_raw = outer_s.data.detach().to(device=device, dtype=work_dtype)
        init_raw = init_s.data.detach().to(device=device, dtype=work_dtype)
        frz_raw = (
            frz_s.data.detach().to(device=device, dtype=work_dtype)
            if frz_s is not None and n_frozen > 0
            else None
        )

        # Shared strict validation BEFORE any early return.
        _validate_frame_inclusions(
            outer_raw,
            init_raw,
            frz_raw,
            work_dtype=work_dtype,
            orth_tol=orth_tol_val,
            chunk_k=chunk_k,
        )

        out_sym = _scalar_residual(action.subspace_residual(outer_al))
        if out_sym > tol_sym:
            raise ValueError(
                f"outer_frame is not symmetry-equivariant "
                f"(residual={out_sym:.3e} > sym_tol={tol_sym:.3e})."
            )
        init_sym = _scalar_residual(action.subspace_residual(init_al))
        if init_sym > tol_sym:
            raise ValueError(
                f"initial_frame is not symmetry-equivariant "
                f"(residual={init_sym:.3e} > sym_tol={tol_sym:.3e})."
            )
        if frz_al is not None and n_frozen > 0:
            frz_sym = _scalar_residual(action.subspace_residual(frz_al))
            if frz_sym > tol_sym:
                raise ValueError(
                    f"frozen_frame is not symmetry-equivariant "
                    f"(residual={frz_sym:.3e} > sym_tol={tol_sym:.3e})."
                )

        bound_transport, eb_tensor = _bind_transport_and_phases(
            outer_s,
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

        omega_before = _eval_frame_spread(
            init_raw,
            b_vectors,
            weights,
            nb_tensor,
            bound_transport,
            eb_tensor,
            weight_sum=weight_sum,
            total_rank=total_rank,
            chunk_k=chunk_k,
        )

        def _measure_returned_telemetry(
            sub_t: Tensor[Any],
        ) -> tuple[float, float, float, float, float]:
            sub_d = sub_t.data.detach().to(device=device, dtype=work_dtype)
            om_a = _eval_frame_spread(
                sub_d,
                b_vectors,
                weights,
                nb_tensor,
                bound_transport,
                eb_tensor,
                weight_sum=weight_sum,
                total_rank=total_rank,
                chunk_k=chunk_k,
            )
            orth_a = _max_gram_orth_error(sub_d, work_dtype, chunk_k)
            outer_a = _max_containment_leakage(sub_d, outer_raw, work_dtype, chunk_k)
            frz_a = (
                _max_containment_leakage(frz_raw, sub_d, work_dtype, chunk_k)
                if frz_raw is not None
                else 0.0
            )
            sym_a = _scalar_residual(action.subspace_residual(sub_t))
            return om_a, orth_a, outer_a, frz_a, sym_a

        if r_free == 0 or total_rank == m_outer:
            sub_out = Tensor(
                data=init_raw.to(dtype=out_dtype),
                dims=(action.momentum_space, action.orbital_space, orig_init_col),
            )
            om_a, orth_a, outer_a, frz_a, sym_a = _measure_returned_telemetry(sub_out)
            return {
                "subspace": sub_out,
                "omega_i_before": omega_before,
                "omega_i_after": om_a,
                "omega_i_history": (omega_before,),
                "changed": False,
                "converged": True,
                "accepted_steps": 0,
                "final_grad_norm": 0.0,
                "max_orth_error": orth_a,
                "max_outer_leakage": outer_a,
                "max_frozen_leakage": frz_a,
                "max_symmetry_residual": sym_a,
            }

        outer_work = stable_polar_orthonormalize(
            outer_raw, min_sv=1e-12, label="outer_frame"
        )
        init_work = stable_polar_orthonormalize(
            init_raw, min_sv=1e-12, label="initial_frame"
        )
        frz_work = (
            stable_polar_orthonormalize(frz_raw, min_sv=1e-12, label="frozen_frame")
            if frz_raw is not None
            else None
        )

        # Build G-equivariant free ambient basis F_free = complement of F_frz inside outer.
        if frz_work is not None:
            f_free_t = symmetry_preserving_complement(
                Tensor(
                    data=frz_work,
                    dims=(
                        action.momentum_space,
                        action.orbital_space,
                        IndexSpace.linear(n_frozen),
                    ),
                ),
                action,
                outer=Tensor(
                    data=outer_work,
                    dims=(
                        action.momentum_space,
                        action.orbital_space,
                        IndexSpace.linear(m_outer),
                    ),
                ),
                sym_tol=max(tol_sym, 1e-6),
                chunk_size=chunk_k,
            )
            f_free = f_free_t.data.to(device=device, dtype=work_dtype)
            x0_proj = init_work - torch.matmul(
                frz_work, torch.matmul(frz_work.mH, init_work)
            )
            u_x, s_x, _vh = batched_cpu_linalg(
                lambda x: torch.linalg.svd(x, full_matrices=False), x0_proj
            )
            if float(torch.min(s_x[:, :r_free]).item()) < 1e-8:
                raise ValueError(
                    "initial_frame does not span r_free independent directions outside frozen_frame."
                )
            x0_free = u_x[:, :, :r_free]
            y_cur = stable_polar_orthonormalize(
                torch.matmul(f_free.mH, x0_free), min_sv=1e-12, label="y_init"
            )
        else:
            f_free = outer_work
            f_free_t = Tensor(
                data=f_free,
                dims=(
                    action.momentum_space,
                    action.orbital_space,
                    IndexSpace.linear(m_outer),
                ),
            )
            y_cur = stable_polar_orthonormalize(
                torch.matmul(f_free.mH, init_work), min_sv=1e-12, label="y_init"
            )

        e_ff = (
            _precompute_frozen_frozen_overlap(
                frz_work,
                b_vectors,
                weights,
                nb_tensor,
                bound_transport,
                eb_tensor,
                chunk_k=chunk_k,
            )
            if frz_work is not None
            else 0.0
        )

        # Precompute induced sewing B_free_g(q) on F_free once.
        b_free = [
            action.induced_sewing(f_free_t, g).data.to(device=device, dtype=work_dtype)
            for g in range(action.order)
        ]

        omega_cur, grad_raw, _ = _eval_omega_and_grad(
            y_cur,
            f_free,
            frz_work,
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
        grad_sym = _average_reduced_tangent(y_cur, grad_raw, b_free, action)
        grad_norm = math.sqrt(
            float((grad_sym.conj() * grad_sym).real.sum().item()) / float(n_k)
        )

        history: list[float] = [omega_before]
        alpha = step_val
        accepted_steps = 0
        converged = grad_norm <= grad_tol_val

        for _it in range(max_iter):
            if converged:
                break
            gn_sq = float((grad_sym.conj() * grad_sym).real.sum().item()) / float(n_k)
            step_ok = False
            cur_alpha = alpha
            bt_used = 0
            for bt_idx in range(16):
                y_try = stable_polar_orthonormalize(
                    y_cur - cur_alpha * grad_sym, min_sv=1e-12, label="smv_sym_retract"
                )
                om_try, g_try_raw, _ = _eval_omega_and_grad(
                    y_try,
                    f_free,
                    frz_work,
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
                if (
                    math.isfinite(om_try)
                    and om_try <= omega_cur - 1e-4 * cur_alpha * gn_sq
                ):
                    y_cur = y_try
                    omega_cur = om_try
                    grad_sym = _average_reduced_tangent(
                        y_cur, g_try_raw, b_free, action
                    )
                    grad_norm = math.sqrt(
                        float((grad_sym.conj() * grad_sym).real.sum().item())
                        / float(n_k)
                    )
                    history.append(omega_cur)
                    accepted_steps += 1
                    bt_used = bt_idx
                    if on_step is not None:
                        _emit_step_event(
                            on_step,
                            iteration=accepted_steps,
                            omega_i=omega_cur,
                            method="symmetric_grassmann",
                            step_size=cur_alpha,
                            normalized_step_size=cur_alpha,
                            mixing=None,
                            backtracks=bt_used,
                            use_complement=False,
                            snapshot_frame=snapshot_frame,
                            state_raw=y_cur,
                            y_primal=y_cur,
                            f_free=f_free,
                            f_frz=frz_work,
                            orig_k_dim=action.momentum_space,
                            orig_orb_dim=action.orbital_space,
                            orig_init_col_dim=orig_init_col,
                            out_dtype=out_dtype,
                            chunk_k=chunk_k,
                        )
                    alpha = min(2.0, cur_alpha * 1.25)
                    step_ok = True
                    break
                cur_alpha *= 0.5

            if not step_ok:
                break
            if grad_norm <= grad_tol_val:
                converged = True
                break

        if accepted_steps == 0:
            sub_out = Tensor(
                data=init_raw.to(dtype=out_dtype),
                dims=(action.momentum_space, action.orbital_space, orig_init_col),
            )
        else:
            x_fin = torch.matmul(f_free, y_cur)
            q_fin = (
                torch.cat((frz_work, x_fin), dim=-1) if frz_work is not None else x_fin
            )
            col_dim = (
                orig_init_col if frz_work is None else IndexSpace.linear(total_rank)
            )
            sub_out = Tensor(
                data=q_fin.to(dtype=out_dtype),
                dims=(action.momentum_space, action.orbital_space, col_dim),
            )

        omega_after, orth_e, outer_leak, frz_leak, sym_res = (
            _measure_returned_telemetry(sub_out)
        )
        sub_ret = sub_out.data.detach().to(device=device, dtype=work_dtype)
        if frz_work is not None:
            y_proj_ret = torch.matmul(f_free.mH, sub_ret)
            u_ret, _s_ret, _vh_ret = batched_cpu_linalg(
                lambda x: torch.linalg.svd(x, full_matrices=False), y_proj_ret
            )
            y_eval = u_ret[:, :, :r_free]
        else:
            y_eval = stable_polar_orthonormalize(
                torch.matmul(f_free.mH, sub_ret), min_sv=1e-12, label="y_ret"
            )
        _om_ret, g_ret_raw, _ = _eval_omega_and_grad(
            y_eval,
            f_free,
            frz_work,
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
        g_ret_sym = _average_reduced_tangent(y_eval, g_ret_raw, b_free, action)
        grad_norm_after = math.sqrt(
            float((g_ret_sym.conj() * g_ret_sym).real.sum().item()) / float(n_k)
        )
        converged_after = bool(
            converged
            and math.isfinite(grad_norm_after)
            and grad_norm_after <= grad_tol_val
        )
        return {
            "subspace": sub_out,
            "omega_i_before": omega_before,
            "omega_i_after": omega_after,
            "omega_i_history": tuple(history),
            "changed": accepted_steps > 0,
            "converged": converged_after,
            "accepted_steps": accepted_steps,
            "final_grad_norm": grad_norm_after,
            "max_orth_error": orth_e,
            "max_outer_leakage": outer_leak,
            "max_frozen_leakage": frz_leak,
            "max_symmetry_residual": sym_res,
        }


__all__ = [
    "SymmetricDisentangleResult",
    "disentangle_subspace_symmetric",
]
