"""Shared frame validation, inclusion constraints, and transport binding for Wannier SMV.

Layer 1 of :mod:`qten.wannier` (depends only on :mod:`qten.wannier.stencil`).
Shared by both :mod:`qten.wannier.disentangle` and :mod:`qten.wannier.symmetric`
so both solvers enforce the exact same rank, orthonormality, containment, and
post-cast validation contracts.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import torch

from ..geometries.transport import (
    BoundGeometryTransport,
    GeometryTransport,
    OrbitalEmbedding,
    PeriodicTransport,
    ProjectedTransport,
    TransportSpec,
    resolve_transport,
)
from ..linalg._validation import require_finite_batch as _require_finite_batch
from ..linalg.tensors import Tensor
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    same_rays,
)
from .stencil import (
    NeighborStencil,
    _space_mesh,
    build_neighbor_stencil,
)

_ROLLBACK_REL_TOL = 1e-12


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


def _transport_intrinsic_dtype(
    transport: GeometryTransport | None,
) -> torch.dtype | None:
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


def _chunk_ranges(n_k: int, chunk_k: int | None) -> range:
    step = n_k if chunk_k is None else chunk_k
    return range(0, n_k, step)


def _frob_sq(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_complex():
        return (tensor.real.square() + tensor.imag.square()).sum()
    return tensor.square().sum()


def _frob_sq_last(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_complex():
        return (tensor.real.square() + tensor.imag.square()).sum(dim=-1)
    return tensor.square().sum(dim=-1)


def _hermitize_chunked_(mat: torch.Tensor, chunk_k: int | None) -> None:
    """In-place Hermitian projection ``mat <- 0.5 * (mat + mat^H)`` in k-chunks."""
    n_k = int(mat.shape[0])
    step = n_k if chunk_k is None else chunk_k
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        c = mat[k0:k1]
        mat[k0:k1] = 0.5 * (c + c.mH)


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
        if (
            frz_al is not None
            and frz_al.dims[axis] is not target
            and frz_al.dims[axis] != target
        ):
            frz_al = frz_al.align(axis, target)

    if stencil is None:
        eff_stencil = build_neighbor_stencil(
            outer_al,
            orig_orb_dim,
            scheme=scheme,
            transport=transport,
        )
    else:
        if not isinstance(stencil, NeighborStencil):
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


def _spaces_match(a: Any, b: Any) -> bool:
    if a is b or a == b:
        return True
    try:
        return bool(same_rays(a, b))
    except Exception:
        return False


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


def _validate_frame_inclusions(
    outer_raw: torch.Tensor,
    init_raw: torch.Tensor,
    frz_raw: torch.Tensor | None,
    *,
    work_dtype: torch.dtype,
    orth_tol: float,
    chunk_k: int | None,
) -> None:
    """Validate finiteness, orthonormality, and ``col(frozen) <= col(init) <= col(outer)``."""
    _check_batch_finite(outer_raw, "outer_frame", chunk_k)
    _check_batch_finite(init_raw, "initial_frame", chunk_k)
    if frz_raw is not None:
        _check_batch_finite(frz_raw, "frozen_frame", chunk_k)

    err_outer = _max_gram_orth_error(outer_raw, work_dtype, chunk_k)
    if err_outer > orth_tol:
        raise ValueError(
            f"outer_frame failed orthonormality check "
            f"(max ||F^H F - I||_F = {err_outer:.3e} > tol={orth_tol:.3e})."
        )
    err_init = _max_gram_orth_error(init_raw, work_dtype, chunk_k)
    if err_init > orth_tol:
        raise ValueError(
            f"initial_frame failed orthonormality check "
            f"(max ||Q0^H Q0 - I||_F = {err_init:.3e} > tol={orth_tol:.3e})."
        )
    leak_init_outer = _max_containment_leakage(init_raw, outer_raw, work_dtype, chunk_k)
    if leak_init_outer > orth_tol:
        raise ValueError(
            f"initial_frame is not contained in outer_frame "
            f"(max leakage = {leak_init_outer:.3e} > tol={orth_tol:.3e})."
        )
    if frz_raw is not None:
        err_frz = _max_gram_orth_error(frz_raw, work_dtype, chunk_k)
        if err_frz > orth_tol:
            raise ValueError(
                f"frozen_frame failed orthonormality check "
                f"(max ||Ff^H Ff - I||_F = {err_frz:.3e} > tol={orth_tol:.3e})."
            )
        leak_frz_init = _max_containment_leakage(frz_raw, init_raw, work_dtype, chunk_k)
        if leak_frz_init > orth_tol:
            raise ValueError(
                f"frozen_frame is not contained in initial_frame "
                f"(max leakage = {leak_frz_init:.3e} > tol={orth_tol:.3e})."
            )
        leak_frz_outer = _max_containment_leakage(
            frz_raw, outer_raw, work_dtype, chunk_k
        )
        if leak_frz_outer > orth_tol:
            raise ValueError(
                f"frozen_frame is not contained in outer_frame "
                f"(max leakage = {leak_frz_outer:.3e} > tol={orth_tol:.3e})."
            )
