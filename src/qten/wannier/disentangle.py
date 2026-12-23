"""Hard-subspace Souza-Marzari-Vanderbilt (SMV) and Grassmann disentanglement.

Layer 4 of :mod:`qten.wannier` (depends on :mod:`qten.wannier.stencil`,
:mod:`qten.wannier._constraints`, :mod:`qten.wannier._objective`, and
:mod:`qten.wannier._preconditioner`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import numpy as np
import torch

from ..geometries.transport import TransportSpec
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.complement import orthogonal_complement
from ..linalg.tensors import Tensor
from ..symbolics import IndexSpace
from ._constraints import (
    _ROLLBACK_REL_TOL,
    _bind_transport_and_phases,
    _finite_or_none,
    _post_cast_gate_ok,
    _resolve_output_dtype,
    _resolve_stencil_and_transport,
    _rms_projector_displacement,
    _transport_intrinsic_dtype,
    _validate_frame_inclusions,
    _validate_positive_int,
    _validate_real_scalar,
)
from ._objective import (
    _eval_frame_spread,
    _eval_m_tot_and_omega,
    _eval_m_tot_and_omega_comp,
    _eval_omega_and_grad,
    _eval_omega_and_grad_comp,
    _eval_omega_only,
    _eval_omega_only_comp,
    _eval_returned_metrics,
    _grassmann_retract_polar,
    _lift_free_frame,
    _pair_adjoint_edges,
    _polar_align_frame,
    _precompute_complement_bias,
    _precompute_frozen_frozen_overlap,
    _precompute_frozen_operator,
    _transport_primal_step,
    _unmixed_fixed_point_residual,
)
from ._preconditioner import (
    _apply_psd_preconditioner,
    _prepare_psd_preconditioner,
    _validate_preconditioner_structure,
)
from .stencil import NeighborStencil, _validate_stencil_arrays

_ARMIJO_C = 1e-4
_BACKTRACK_GROWTH = 1.25
_BACKTRACK_SHRINK = 0.5

StopReason = Literal[
    "grad_tol",
    "relative_drop",
    "stalled",
    "max_iters",
    "line_search_failed",
    "no_free_dimensions",
    "preconditioner_null",
    "non_descent_direction",
]

SnapshotMode = bool | Literal["reduced", "full"]


@dataclass(frozen=True)
class DisentangleStep:
    """Immutable per-iteration telemetry event emitted to ``on_step`` callbacks.

    By default ``subspace`` and ``reduced_state`` are ``None`` so telemetry
    observation incurs zero tensor cloning or full-frame reconstruction.
    Pass ``snapshot_frame="reduced"`` to capture a detached clone of the
    reduced-space iterate only, or ``snapshot_frame=True`` / ``"full"`` to
    also capture the lifted full subspace :class:`~qten.linalg.tensors.Tensor`.

    For Grassmann methods, ``step_size`` carries the physical unnormalized
    step length (or ``None`` if physical rescaling overflows ``float64``) and
    ``normalized_step_size`` carries the dimensionless step length while
    ``mixing`` is ``None``. For ``fixed_point``, ``step_size`` and
    ``normalized_step_size`` are ``None`` while ``mixing`` carries the mixing
    coefficient.
    """

    iteration: int
    omega_i: float
    method: Literal["grassmann", "fixed_point", "symmetric_grassmann"]
    representation: Literal["primal", "complement"]
    step_size: float | None = None
    normalized_step_size: float | None = None
    mixing: float | None = None
    backtracks: int = 0
    subspace: Tensor[Any] | None = None
    reduced_state: Tensor[Any] | None = None


def _emit_step_event(
    on_step: Callable[[DisentangleStep], None],
    *,
    iteration: int,
    omega_i: float,
    method: Literal["grassmann", "fixed_point", "symmetric_grassmann"],
    step_size: float | None,
    normalized_step_size: float | None,
    mixing: float | None,
    backtracks: int,
    use_complement: bool,
    snapshot_frame: SnapshotMode,
    state_raw: torch.Tensor,
    y_primal: torch.Tensor | None,
    f_free: torch.Tensor,
    f_frz: torch.Tensor | None,
    orig_k_dim: Any,
    orig_orb_dim: Any,
    orig_init_col_dim: Any,
    out_dtype: torch.dtype,
    chunk_k: int | None,
) -> None:
    rep: Literal["primal", "complement"] = "complement" if use_complement else "primal"
    sub_snap: Tensor[Any] | None = None
    red_snap: Tensor[Any] | None = None
    if snapshot_frame:
        m_free = int(state_raw.shape[1])
        r_state = int(state_raw.shape[2])
        red_snap = Tensor(
            data=state_raw.detach().clone(),
            dims=(orig_k_dim, IndexSpace.linear(m_free), IndexSpace.linear(r_state)),
        )
        if snapshot_frame is True or snapshot_frame == "full":
            y_src = y_primal
            if y_src is None and use_complement:
                y_src = orthogonal_complement(
                    Tensor(
                        data=state_raw,
                        dims=(
                            orig_k_dim,
                            IndexSpace.linear(m_free),
                            IndexSpace.linear(r_state),
                        ),
                    ),
                    rank=m_free - r_state,
                    method="eigh",
                    chunk_size=chunk_k,
                ).data.to(device=state_raw.device, dtype=state_raw.dtype)
            if y_src is not None:
                x_full = _lift_free_frame(f_free, y_src, chunk_k)
                q_full = (
                    torch.cat((f_frz, x_full), dim=-1) if f_frz is not None else x_full
                )
                col_dim = (
                    orig_init_col_dim
                    if f_frz is None
                    else IndexSpace.linear(int(q_full.shape[2]))
                )
                sub_snap = Tensor(
                    data=q_full.detach().to(dtype=out_dtype).clone(),
                    dims=(orig_k_dim, orig_orb_dim, col_dim),
                )
    on_step(
        DisentangleStep(
            iteration=int(iteration),
            omega_i=float(omega_i),
            method=method,
            representation=rep,
            step_size=None if step_size is None else float(step_size),
            normalized_step_size=(
                None if normalized_step_size is None else float(normalized_step_size)
            ),
            mixing=None if mixing is None else float(mixing),
            backtracks=int(backtracks),
            subspace=sub_snap,
            reduced_state=red_snap,
        )
    )


class DisentangleResult(TypedDict):
    """Structured result returned by :func:`disentangle_subspace`."""

    subspace: Tensor
    omega_i_before: float
    omega_i_after: float
    omega_i_history: tuple[float, ...]
    changed: bool
    converged: bool
    rolled_back: bool
    stop_reason: StopReason
    attempted_steps: int
    accepted_steps: int
    last_accepted_step: float | None
    preconditioner_scale: float | None
    normalized_last_accepted_step: float | None
    final_grad_norm: float
    preconditioned_grad_norm: float | None
    directional_derivative: float | None
    normalized_preconditioned_grad_norm: float
    normalized_directional_derivative: float
    preconditioner_null: bool
    encountered_preconditioner_null: bool
    representation: Literal["primal", "complement"]
    max_orth_error: float
    max_outer_leakage: float
    max_frozen_leakage: float


def disentangle_subspace(
    outer_frame: Tensor,
    *,
    initial_frame: Tensor,
    frozen_frame: Tensor | None = None,
    stencil: NeighborStencil | None = None,
    transport: TransportSpec = None,
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    method: Literal["grassmann", "fixed_point"] = "grassmann",
    representation: Literal["auto", "primal", "complement"] = "auto",
    preconditioner: Tensor | None = None,
    preconditioner_tol: float = 1e-10,
    check_kernel_compatibility: bool = True,
    kernel_mode: Literal["exact", "threshold"] = "exact",
    preconditioner_basis: Literal["auto", "orbital", "outer"] = "auto",
    mix: float = 0.5,
    step_size: float | None = None,
    max_backtrack: int = 12,
    max_iter: int = 500,
    grad_tol: float = 1e-8,
    relative_drop_tol: float = 1e-12,
    stall_steps: int = 3,
    orthonormality_tol: float = 1e-6,
    chunk_k: int | None = None,
    on_step: Callable[[DisentangleStep], None] | None = None,
    snapshot_frame: SnapshotMode = False,
) -> DisentangleResult:
    """Minimize gauge-invariant spread ``Omega_I`` inside ``outer_frame``.

    Supports hard-subspace constrained optimization with an optional uniform-rank
    ``frozen_frame`` using either:

    - ``method="grassmann"`` (default): normalized product-Grassmann gradient
      descent with polar retraction and Armijo backtracking line search.
      Guarantees monotone descent on every accepted step and exact ``U(r)``
      column-gauge covariance when ``frozen_frame is None``.
    - ``method="fixed_point"``: classical SMV projector-mixing iteration with
      projector-displacement cycle/stall detection and final rollback if the
      feasible endpoint spread worsens relative to ``initial_frame``. Does not
      perform line search (``last_accepted_step`` is always ``None``).

    Subspace representation:

    - ``representation="auto"`` (default) selects the low-rank complement dual
      ``C = I - Z Z^H`` when ``0 < r_comp < r_free`` (with ``r_free = r - p`` and
      ``r_comp = M - r``), ``max_iter >= 2``, and the primary ``M_bias`` buffer
      ``N_k * m_free^2 * itemsize(work_dtype)`` fits within ``2 GiB`` (this does
      not cap total process RAM); otherwise uses ``"primal"``. Both
      representations optimize the exact same objective including non-unitary
      linear terms via ``M(C) = M(I) - M(Q)``.
    - ``representation="primal"`` always evolves the free subspace of rank ``r_free``.
    - ``representation="complement"`` evolves the free complement of rank ``r_comp``.
      In Grassmann mode, the primal frame is parallel-transported step-by-step
      via exact polar projection to preserve ``U(r)`` column-gauge covariance
      even across near-singular endpoint overlaps; in fixed-point mode, the
      reconstructed frame is polar-aligned back to the initial frame using an
      ``eigh``/SVD fallback.

    Additional PSD operator storage by path (``chunk_k`` bounds temporary
    contractions and eigensolver workspaces):

    - ``method="grassmann"``, ``representation="primal"``, ``preconditioner=None``:
      no ``(N_k, m_free, m_free)`` operator allocation (peak work scales with
      ``chunk_k`` and ``N_k * m_free * r_free``).
    - ``method="grassmann"``, rank-2 diagonal preconditioner, ``p = 0``: ``O(N_k * M)``.
    - ``method="grassmann"``, rank-2 diagonal preconditioner, ``p > 0``: ``O(N_k * m_free^2)``.
    - ``method="grassmann"``, rank-3 dense orbital/outer preconditioner: ``O(N_k * m_free^2)``.
    - ``representation="complement"`` or ``method="fixed_point"``: ``O(N_k * m_free^2)``
      Hermitian operator storage.

    Preconditioner contract:

    - Positive scaling invariance is enforced internally by normalizing to the
      dimensionless operator ``D_hat = D_free / d_max`` (with ``D = 0`` handled
      separately). Explicit ``step_size`` and returned ``last_accepted_step``,
      ``preconditioned_grad_norm``, and ``directional_derivative`` are expressed
      in the original unnormalized scale of ``preconditioner`` (returning ``None``
      when physical rescaling overflows ``float64`` so telemetry remains strictly
      JSON-finite). Scale-invariant normalized equivalents are always returned in
      ``preconditioner_scale``, ``normalized_last_accepted_step``,
      ``normalized_preconditioned_grad_norm``, and
      ``normalized_directional_derivative``.
    - ``kernel_mode="exact"`` (default) treats only exact ``0.0`` entries as
      kernel on exact diagonal preconditioners (rank-2 with ``p = 0``, or
      unprojected exact-diagonal rank-3), preserving arbitrarily small positive
      soft-window weights. On projected or non-diagonal dense operators,
      ``kernel_mode="exact"`` applies a ``64 * eps_float64`` (``~1.42e-14``)
      numerical zero floor on the normalized spectrum.
    - ``kernel_mode="threshold"`` classifies normalized eigenvalues
      ``<= preconditioner_tol`` as kernel and synchronously zeros them in updates.
    - ``preconditioner_null`` reports whether the returned subspace has a
      numerically suppressed descent direction (either an algebraic kernel or
      tiny positive weights along the gradient); ``encountered_preconditioner_null``
      tracks whether suppression occurred at any point before a potential rollback.
    - ``preconditioner_basis="auto"`` (default) infers whether a rank-3 operator
      acts on ``outer_frame.dims[1]`` (orbital space) or ``outer_frame.dims[2]``
      (column space), raising ``ValueError`` if both spaces match. Pass
      ``"orbital"`` or ``"outer"`` explicitly to disambiguate.
    - Rank-3 preconditioners require global Hermiticity on the supplied operator
      and positive semidefiniteness on the reduced free subspace. Structure,
      finiteness, Hermiticity, and rank-2 nonnegativity are validated even on
      the ``no_free_dimensions`` (``p == r`` or ``r == M``) fast path.

    ``omega_i_before`` is measured directly on the raw ``initial_frame`` and
    ``omega_i_after`` is measured directly on the cast returned ``subspace``
    using the same physical spread evaluator as
    :func:`~qten.wannier.gauge_invariant_spread`.

    When ``transport=None`` and ``stencil=None``, follows the exact
    :func:`~qten.wannier.build_neighbor_stencil` /
    :func:`~qten.wannier.gauge_invariant_spread` default (orbital embedding when
    ``outer_frame.dims[1]`` is a :class:`HilbertSpace`).
    """
    return _disentangle_subspace_core(
        outer_frame,
        initial_frame=initial_frame,
        frozen_frame=frozen_frame,
        stencil=stencil,
        transport=transport,
        scheme=scheme,
        method=method,
        representation=representation,
        preconditioner=preconditioner,
        preconditioner_tol=preconditioner_tol,
        check_kernel_compatibility=check_kernel_compatibility,
        kernel_mode=kernel_mode,
        preconditioner_basis=preconditioner_basis,
        mix=mix,
        step_size=step_size,
        max_backtrack=max_backtrack,
        max_iter=max_iter,
        grad_tol=grad_tol,
        relative_drop_tol=relative_drop_tol,
        stall_steps=stall_steps,
        orthonormality_tol=orthonormality_tol,
        chunk_k=chunk_k,
        on_step=on_step,
        snapshot_frame=snapshot_frame,
    )


def _disentangle_subspace_core(
    outer_frame: Tensor,
    *,
    initial_frame: Tensor,
    frozen_frame: Tensor | None = None,
    stencil: NeighborStencil | None = None,
    transport: TransportSpec = None,
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    method: Literal["grassmann", "fixed_point"] = "grassmann",
    representation: Literal["auto", "primal", "complement"] = "auto",
    preconditioner: Tensor | None = None,
    preconditioner_tol: float = 1e-10,
    check_kernel_compatibility: bool = True,
    kernel_mode: Literal["exact", "threshold"] = "exact",
    preconditioner_basis: Literal["auto", "orbital", "outer"] = "auto",
    mix: float = 0.5,
    step_size: float | None = None,
    max_backtrack: int = 12,
    max_iter: int = 500,
    grad_tol: float = 1e-8,
    relative_drop_tol: float = 1e-12,
    stall_steps: int = 3,
    orthonormality_tol: float = 1e-6,
    chunk_k: int | None = None,
    on_step: Callable[[DisentangleStep], None] | None = None,
    snapshot_frame: SnapshotMode = False,
) -> DisentangleResult:
    if not isinstance(outer_frame, Tensor):
        raise TypeError(
            f"outer_frame must be a Tensor, got {type(outer_frame).__name__}."
        )
    if not isinstance(initial_frame, Tensor):
        raise TypeError(
            f"initial_frame must be a Tensor, got {type(initial_frame).__name__}."
        )
    if frozen_frame is not None and not isinstance(frozen_frame, Tensor):
        raise TypeError(
            f"frozen_frame must be a Tensor or None, got {type(frozen_frame).__name__}."
        )
    if preconditioner is not None and not isinstance(preconditioner, Tensor):
        raise TypeError(
            f"preconditioner must be a Tensor or None, got {type(preconditioner).__name__}."
        )
    if not isinstance(check_kernel_compatibility, bool):
        raise TypeError(
            "check_kernel_compatibility must be a bool, "
            f"got {type(check_kernel_compatibility).__name__}."
        )
    if outer_frame.rank() != 3:
        raise ValueError(
            f"outer_frame must be rank-3 (k, orb, m), got rank {outer_frame.rank()}."
        )
    if initial_frame.rank() != 3:
        raise ValueError(
            f"initial_frame must be rank-3 (k, orb, r), got rank {initial_frame.rank()}."
        )
    if frozen_frame is not None and frozen_frame.rank() != 3:
        raise ValueError(
            f"frozen_frame must be rank-3 (k, orb, p), got rank {frozen_frame.rank()}."
        )
    if scheme not in ("marzari_vanderbilt", "shortest_shell"):
        raise ValueError(
            f"scheme must be 'marzari_vanderbilt' or 'shortest_shell', got {scheme!r}."
        )
    if method not in ("grassmann", "fixed_point"):
        raise ValueError(
            f"method must be 'grassmann' or 'fixed_point', got {method!r}."
        )
    if on_step is not None and not callable(on_step):
        raise TypeError(
            f"on_step must be callable or None, got {type(on_step).__name__}."
        )
    if not (isinstance(snapshot_frame, bool) or snapshot_frame in ("reduced", "full")):
        raise ValueError(
            f"snapshot_frame must be bool, 'reduced', or 'full', got {snapshot_frame!r}."
        )
    if representation not in ("auto", "primal", "complement"):
        raise ValueError(
            f"representation must be 'auto', 'primal', or 'complement', got {representation!r}."
        )
    if kernel_mode not in ("exact", "threshold"):
        raise ValueError(
            f"kernel_mode must be 'exact' or 'threshold', got {kernel_mode!r}."
        )
    if preconditioner_basis not in ("auto", "orbital", "outer"):
        raise ValueError(
            "preconditioner_basis must be 'auto', 'orbital', or 'outer', "
            f"got {preconditioner_basis!r}."
        )
    if preconditioner is not None and method != "grassmann":
        raise ValueError("preconditioner is only supported with method='grassmann'.")

    precond_tol_val = _validate_real_scalar(
        preconditioner_tol, "preconditioner_tol", allow_zero=False
    )
    mix_val = _validate_real_scalar(mix, "mix", allow_zero=False, upper=1.0)
    step_val = (
        None
        if step_size is None
        else _validate_real_scalar(step_size, "step_size", allow_zero=False)
    )
    max_bt = _validate_positive_int(max_backtrack, "max_backtrack")
    n_iter = _validate_positive_int(max_iter, "max_iter", allow_zero=True)
    grad_tol_val = _validate_real_scalar(grad_tol, "grad_tol", allow_zero=True)
    rel_drop_val = _validate_real_scalar(
        relative_drop_tol, "relative_drop_tol", allow_zero=True
    )
    stall_val = _validate_positive_int(stall_steps, "stall_steps")
    orth_tol_val = _validate_real_scalar(
        orthonormality_tol, "orthonormality_tol", allow_zero=False
    )
    chunk_val = None if chunk_k is None else _validate_positive_int(chunk_k, "chunk_k")

    for label, tensor in (
        ("outer_frame", outer_frame),
        ("initial_frame", initial_frame),
        ("frozen_frame", frozen_frame),
        ("preconditioner", preconditioner),
    ):
        if tensor is None:
            continue
        dt = tensor.data.dtype
        if dt == torch.bool or (not dt.is_floating_point and not dt.is_complex):
            raise TypeError(f"{label} must have floating or complex dtype, got {dt}.")
    device = outer_frame.data.device
    for label, tensor in (
        ("initial_frame", initial_frame),
        ("frozen_frame", frozen_frame),
        ("preconditioner", preconditioner),
    ):
        if tensor is not None and tensor.data.device != device:
            raise ValueError(
                f"{label} device ({tensor.data.device}) does not match "
                f"outer_frame device ({device})."
            )

    (
        outer_al,
        init_al,
        frz_al,
        eff_stencil,
        eff_transport,
        use_legacy_phases,
        orig_k_dim,
        orig_orb_dim,
        orig_init_col_dim,
    ) = _resolve_stencil_and_transport(
        outer_frame,
        initial_frame,
        frozen_frame,
        stencil=stencil,
        transport=transport,
        scheme=scheme,
    )

    n_k, n_orb, m_outer = (
        int(outer_al.data.shape[0]),
        int(outer_al.data.shape[1]),
        int(outer_al.data.shape[2]),
    )
    total_rank = int(init_al.data.shape[2])
    n_frozen = 0 if frz_al is None else int(frz_al.data.shape[2])

    if n_k <= 0 or n_orb <= 0:
        raise ValueError("Momentum and orbital dimensions must be positive.")
    if m_outer <= 0 or m_outer > n_orb:
        raise ValueError(
            f"outer_frame column count ({m_outer}) must be in [1, {n_orb}]."
        )
    if total_rank <= 0 or total_rank > m_outer:
        raise ValueError(
            f"initial_frame rank ({total_rank}) must be in [1, {m_outer}]."
        )
    if n_frozen < 0 or n_frozen > total_rank:
        raise ValueError(
            f"frozen_frame rank ({n_frozen}) must be in [0, {total_rank}]."
        )
    _validate_stencil_arrays(
        eff_stencil,
        n_k=n_k,
        n_orb=n_orb,
        check_orbital_phases=use_legacy_phases,
    )

    promoted = torch.promote_types(outer_al.data.dtype, init_al.data.dtype)
    if frz_al is not None:
        promoted = torch.promote_types(promoted, frz_al.data.dtype)
    if preconditioner is not None:
        promoted = torch.promote_types(promoted, preconditioner.data.dtype)
    t_dt = _transport_intrinsic_dtype(eff_transport)
    if t_dt is not None:
        promoted = torch.promote_types(promoted, t_dt)
    need_complex = promoted.is_complex or (
        eff_transport.requires_complex
        if eff_transport is not None
        else (eff_stencil.orbital_phases is not None)
    )
    work_dtype = torch.complex128 if need_complex else torch.float64
    out_dtype = _resolve_output_dtype(promoted, need_complex=need_complex)

    with torch.no_grad():
        outer_work = outer_al.data.detach().to(dtype=work_dtype)
        init_work = init_al.data.detach().to(dtype=work_dtype)
        frz_work = None if frz_al is None else frz_al.data.detach().to(dtype=work_dtype)

        _validate_frame_inclusions(
            outer_work,
            init_work,
            frz_work if (frz_work is not None and n_frozen > 0) else None,
            work_dtype=work_dtype,
            orth_tol=orth_tol_val,
            chunk_k=chunk_val,
        )

        bound_transport, eb_tensor = _bind_transport_and_phases(
            outer_al,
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

        def _wrap_output(data_work: torch.Tensor, *, keep_init_cols: bool) -> Tensor:
            col_dim = (
                orig_init_col_dim if keep_init_cols else IndexSpace.linear(total_rank)
            )
            out_t = Tensor(
                data=data_work.to(dtype=out_dtype),
                dims=(outer_al.dims[0], outer_al.dims[1], col_dim),
            )
            if out_t.dims[0] is not orig_k_dim and out_t.dims[0] != orig_k_dim:
                out_t = out_t.align(0, orig_k_dim)
            if out_t.dims[1] is not orig_orb_dim and out_t.dims[1] != orig_orb_dim:
                out_t = out_t.align(1, orig_orb_dim)
            return out_t

        # Physical baseline spread measured directly on raw initial_frame
        omega_i_before = _eval_frame_spread(
            init_work,
            b_vectors,
            weights,
            nb_tensor,
            bound_transport,
            eb_tensor,
            weight_sum=weight_sum,
            total_rank=total_rank,
            chunk_k=chunk_val,
        )

        # Validate preconditioner structure even on the zero-free-dimensions fast path
        validated_precond = (
            None
            if preconditioner is None
            else _validate_preconditioner_structure(
                preconditioner,
                outer_al,
                work_dtype=work_dtype,
                preconditioner_tol=precond_tol_val,
                preconditioner_basis=preconditioner_basis,
                chunk_k=chunk_val,
            )
        )

        # Zero-free-dimensions fast path: avoid passing 0-column arrays to eigh/SVD
        if n_frozen == total_rank or total_rank == m_outer:
            precond_scale_nf: float | None = 1.0 if preconditioner is None else 0.0
            (
                om_after,
                _gn_b,
                _pgn_b,
                _dd_b,
                _pgn_hb,
                _dd_hb,
                _pn_b,
                orth_e,
                outer_l,
                frz_l,
                _chg,
            ) = _eval_returned_metrics(
                init_work,
                outer_work,
                frz_work if n_frozen > 0 else None,
                init_work,
                None,
                None,
                0.0,
                b_vectors,
                weights,
                nb_tensor,
                bound_transport,
                eb_tensor,
                weight_sum=weight_sum,
                total_rank=total_rank,
                chunk_k=chunk_val,
                out_dtype=out_dtype,
                force_unchanged=True,
            )
            return {
                "subspace": _wrap_output(init_work, keep_init_cols=True),
                "omega_i_before": omega_i_before,
                "omega_i_after": om_after,
                "omega_i_history": (omega_i_before,),
                "changed": False,
                "converged": True,
                "rolled_back": False,
                "stop_reason": "no_free_dimensions",
                "attempted_steps": 0,
                "accepted_steps": 0,
                "final_grad_norm": 0.0,
                "preconditioned_grad_norm": 0.0,
                "directional_derivative": 0.0,
                "preconditioner_scale": precond_scale_nf,
                "normalized_last_accepted_step": None,
                "normalized_preconditioned_grad_norm": 0.0,
                "normalized_directional_derivative": 0.0,
                "preconditioner_null": False,
                "encountered_preconditioner_null": False,
                "representation": "primal",
                "last_accepted_step": None,
                "max_orth_error": orth_e,
                "max_outer_leakage": outer_l,
                "max_frozen_leakage": frz_l,
            }

        # Two-step complement reduction for uniform-rank frozen_frame
        if frz_work is not None and n_frozen > 0:
            m_free = m_outer - n_frozen
            r_free = total_rank - n_frozen
            proj_tol = max(1e-4, 10.0 * orth_tol_val)
            frz_t = Tensor(
                data=frz_work,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(n_frozen)),
            )
            outer_t = Tensor(
                data=outer_work,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(m_outer)),
            )
            init_t = Tensor(
                data=init_work,
                dims=(
                    outer_al.dims[0],
                    outer_al.dims[1],
                    IndexSpace.linear(total_rank),
                ),
            )
            f_free_t = orthogonal_complement(
                frz_t,
                ambient=outer_t,
                rank=m_free,
                method="eigh",
                orthonormality_tol=orth_tol_val,
                containment_tol=orth_tol_val,
                projector_tol=proj_tol,
                chunk_size=chunk_val,
            )
            x0_t = orthogonal_complement(
                frz_t,
                ambient=init_t,
                rank=r_free,
                method="eigh",
                orthonormality_tol=orth_tol_val,
                containment_tol=orth_tol_val,
                projector_tol=proj_tol,
                chunk_size=chunk_val,
            )
            f_free = f_free_t.data
            f_frz: torch.Tensor | None = frz_work
            y0_raw = torch.matmul(f_free.mH, x0_t.data)
            e_ff = _precompute_frozen_frozen_overlap(
                frz_work,
                b_vectors,
                weights,
                nb_tensor,
                bound_transport,
                eb_tensor,
                chunk_val,
            )
        else:
            f_free = outer_work
            f_frz = None
            e_ff = 0.0
            y0_raw = torch.matmul(f_free.mH, init_work)

        y0_pol = _grassmann_retract_polar(y0_raw, None, 0.0, chunk_val)
        if y0_pol is None:
            raise ValueError(
                "Initial reduced frame is rank-deficient inside outer_frame."
            )
        y_cur = y0_pol

        d_free: torch.Tensor | None = None
        d_is_diag = False
        d_max = 1.0
        if preconditioner is not None:
            d_free, d_is_diag, d_max = _prepare_psd_preconditioner(
                preconditioner,
                outer_al,
                outer_work,
                f_free,
                y_cur,
                n_frozen=n_frozen,
                work_dtype=work_dtype,
                preconditioner_tol=precond_tol_val,
                orth_tol_val=orth_tol_val,
                check_kernel_compatibility=check_kernel_compatibility,
                kernel_mode=kernel_mode,
                preconditioner_basis=preconditioner_basis,
                chunk_k=chunk_val,
                _validated=validated_precond,
            )

        def _is_precond_null(gn: float, p_gn_hat: float, dd_hat: float) -> bool:
            if d_free is None or gn <= grad_tol_val:
                return False
            return (
                d_max == 0.0
                or p_gn_hat <= grad_tol_val
                or (-dd_hat) <= grad_tol_val * grad_tol_val
            )

        m_free = m_outer - n_frozen
        r_free = total_rank - n_frozen
        r_comp = m_free - r_free
        if representation == "primal":
            use_complement = False
        elif representation == "complement":
            use_complement = True
        else:
            m_bias_bytes = (
                n_k * m_free * m_free * torch.empty((), dtype=work_dtype).element_size()
            )
            use_complement = (
                (0 < r_comp < r_free)
                and (n_iter >= 2)
                and (m_bias_bytes <= 2 * 1024**3)
            )
        rep_used: Literal["primal", "complement"] = (
            "complement" if use_complement else "primal"
        )

        z_cur: torch.Tensor | None = None
        m_bias: torch.Tensor | None = None
        e_const = 0.0
        edge_list: list[tuple[int, float]] = []
        if use_complement:
            y0_t = Tensor(
                data=y0_pol,
                dims=(
                    outer_al.dims[0],
                    IndexSpace.linear(m_free),
                    IndexSpace.linear(r_free),
                ),
            )
            z0_t = orthogonal_complement(
                y0_t,
                rank=r_comp,
                method="eigh",
                orthonormality_tol=orth_tol_val,
                projector_tol=max(1e-4, 10.0 * orth_tol_val),
                chunk_size=chunk_val,
            )
            z_cur = z0_t.data
            nb_np = np.asarray(eff_stencil.neighbors, dtype=np.int64)
            edge_list = _pair_adjoint_edges(weights, nb_np, bound_transport, eb_tensor)
            m_bias, e_const = _precompute_complement_bias(
                f_free,
                f_frz,
                e_ff,
                edge_list,
                b_vectors,
                nb_tensor,
                bound_transport,
                eb_tensor,
                chunk_val,
            )

        attempted_steps = 0
        accepted_steps = 0
        converged = False
        rolled_back = False
        precond_null = False
        stop_reason: StopReason = "max_iters"
        last_accepted_step: float | None = None
        normalized_last_accepted_step: float | None = None
        w_abs = float(np.sum(np.abs(weights)))
        eta_ref_hat = 0.25 / max(w_abs, 1e-15)
        history: list[float] = [omega_i_before]

        if method == "grassmann":
            if use_complement:
                assert z_cur is not None and m_bias is not None
                omega_internal_init, g_cur, grad_norm = _eval_omega_and_grad_comp(
                    z_cur,
                    f_free,
                    m_bias,
                    e_const,
                    edge_list,
                    b_vectors,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                )
                xi_cur, p_grad_norm_hat, dir_deriv_hat = _apply_psd_preconditioner(
                    z_cur, g_cur, d_free, d_is_diag, chunk_val
                )
            else:
                omega_internal_init, g_cur, grad_norm = _eval_omega_and_grad(
                    y_cur,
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
                    chunk_k=chunk_val,
                )
                xi_cur, p_grad_norm_hat, dir_deriv_hat = _apply_psd_preconditioner(
                    y_cur, g_cur, d_free, d_is_diag, chunk_val
                )
            omega_cur = omega_internal_init

            if grad_norm <= grad_tol_val:
                converged = True
                stop_reason = "grad_tol"
            elif dir_deriv_hat > 1e-14 * max(grad_norm * p_grad_norm_hat, 1.0):
                converged = False
                stop_reason = "non_descent_direction"
            elif _is_precond_null(grad_norm, p_grad_norm_hat, dir_deriv_hat):
                converged = False
                precond_null = True
                stop_reason = "preconditioner_null"
            elif n_iter == 0:
                converged = False
                stop_reason = "max_iters"
            else:
                if step_val is None:
                    eta_hat_init = eta_ref_hat
                    eta_hat_max = 4.0 * eta_ref_hat
                else:
                    if d_free is not None and d_max > 0.0:
                        eta_hat_user = (step_val * d_max) * d_max
                        if not math.isfinite(eta_hat_user) or eta_hat_user <= 0.0:
                            raise ValueError(
                                "Scaled step_size * d_max^2 must be finite and positive "
                                f"(got {eta_hat_user!r} for step_size={step_val!r}, d_max={d_max:.3e})."
                            )
                    else:
                        eta_hat_user = step_val
                    eta_hat_init = eta_hat_user
                    eta_hat_max = eta_hat_user
                eta_hat = eta_hat_init
                stall_streak = 0
                tiny_stall_streak = 0

                for _it in range(n_iter):
                    attempted_steps += 1
                    direction = xi_cur
                    moved = False
                    prev_omega = omega_cur
                    eta_hat_used = 0.0

                    bt_used = 0
                    for _bt in range(max_bt):
                        if use_complement:
                            assert z_cur is not None and m_bias is not None
                            state_cand = _grassmann_retract_polar(
                                z_cur, direction, eta_hat, chunk_val
                            )
                            if state_cand is not None:
                                omega_cand = _eval_omega_only_comp(
                                    state_cand,
                                    f_free,
                                    m_bias,
                                    e_const,
                                    edge_list,
                                    b_vectors,
                                    nb_tensor,
                                    bound_transport,
                                    eb_tensor,
                                    weight_sum=weight_sum,
                                    total_rank=total_rank,
                                    chunk_k=chunk_val,
                                )
                            else:
                                omega_cand = float("nan")
                        else:
                            state_cand = _grassmann_retract_polar(
                                y_cur, direction, eta_hat, chunk_val
                            )
                            if state_cand is not None:
                                omega_cand = _eval_omega_only(
                                    state_cand,
                                    f_free,
                                    f_frz,
                                    b_vectors,
                                    weights,
                                    nb_tensor,
                                    bound_transport,
                                    eb_tensor,
                                    weight_sum=weight_sum,
                                    total_rank=total_rank,
                                    chunk_k=chunk_val,
                                )
                            else:
                                omega_cand = float("nan")
                        if state_cand is not None:
                            armijo_ok = (
                                math.isfinite(omega_cand)
                                and omega_cand
                                <= prev_omega + _ARMIJO_C * eta_hat * dir_deriv_hat
                                and (omega_cand < prev_omega or dir_deriv_hat == 0.0)
                            )
                            if armijo_ok:
                                if use_complement:
                                    z_cur = state_cand
                                    y_cur = _transport_primal_step(
                                        y_cur, z_cur, chunk_val
                                    )
                                else:
                                    y_cur = state_cand
                                omega_cur = omega_cand
                                accepted_steps += 1
                                bt_used = int(_bt)
                                eta_hat_used = float(eta_hat)
                                normalized_last_accepted_step = eta_hat_used
                                raw_step = (
                                    (eta_hat_used / d_max) / d_max
                                    if (d_free is not None and d_max > 0.0)
                                    else eta_hat_used
                                )
                                last_accepted_step = _finite_or_none(raw_step)
                                eta_hat = min(eta_hat * _BACKTRACK_GROWTH, eta_hat_max)
                                moved = True
                                break
                        eta_hat *= _BACKTRACK_SHRINK

                    if not moved:
                        converged = False
                        stop_reason = "line_search_failed"
                        break

                    if use_complement:
                        assert z_cur is not None and m_bias is not None
                        omega_cur, g_cur, grad_norm = _eval_omega_and_grad_comp(
                            z_cur,
                            f_free,
                            m_bias,
                            e_const,
                            edge_list,
                            b_vectors,
                            nb_tensor,
                            bound_transport,
                            eb_tensor,
                            weight_sum=weight_sum,
                            total_rank=total_rank,
                            chunk_k=chunk_val,
                        )
                        xi_cur, p_grad_norm_hat, dir_deriv_hat = (
                            _apply_psd_preconditioner(
                                z_cur, g_cur, d_free, d_is_diag, chunk_val
                            )
                        )
                    else:
                        omega_cur, g_cur, grad_norm = _eval_omega_and_grad(
                            y_cur,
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
                            chunk_k=chunk_val,
                        )
                        xi_cur, p_grad_norm_hat, dir_deriv_hat = (
                            _apply_psd_preconditioner(
                                y_cur, g_cur, d_free, d_is_diag, chunk_val
                            )
                        )
                    history.append(omega_cur)
                    if on_step is not None:
                        state_obs = z_cur if use_complement else y_cur
                        assert state_obs is not None
                        _emit_step_event(
                            on_step,
                            iteration=accepted_steps,
                            omega_i=omega_cur,
                            method="grassmann",
                            step_size=last_accepted_step,
                            normalized_step_size=normalized_last_accepted_step,
                            mixing=None,
                            backtracks=bt_used,
                            use_complement=use_complement,
                            snapshot_frame=snapshot_frame,
                            state_raw=state_obs,
                            y_primal=y_cur,
                            f_free=f_free,
                            f_frz=f_frz,
                            orig_k_dim=orig_k_dim,
                            orig_orb_dim=orig_orb_dim,
                            orig_init_col_dim=orig_init_col_dim,
                            out_dtype=out_dtype,
                            chunk_k=chunk_val,
                        )
                    drop = prev_omega - omega_cur

                    if grad_norm <= grad_tol_val:
                        converged = True
                        stop_reason = "grad_tol"
                        break
                    if dir_deriv_hat > 1e-14 * max(grad_norm * p_grad_norm_hat, 1.0):
                        converged = False
                        stop_reason = "non_descent_direction"
                        break
                    if _is_precond_null(grad_norm, p_grad_norm_hat, dir_deriv_hat):
                        converged = False
                        precond_null = True
                        stop_reason = "preconditioner_null"
                        break
                    drop_thresh = rel_drop_val * max(abs(prev_omega), 1.0)
                    if drop <= drop_thresh:
                        tiny_step_limited = (eta_hat_used < 1e-4 * eta_ref_hat) and (
                            eta_ref_hat * (-dir_deriv_hat) > drop_thresh
                        )
                        if tiny_step_limited:
                            tiny_stall_streak += 1
                            stall_streak = 0
                            if tiny_stall_streak >= stall_val:
                                converged = False
                                stop_reason = "stalled"
                                break
                        else:
                            stall_streak += 1
                            tiny_stall_streak = 0
                            if stall_streak >= stall_val:
                                converged = True
                                stop_reason = "relative_drop"
                                break
                    else:
                        stall_streak = 0
                        tiny_stall_streak = 0
        else:
            b_frz = None
            if use_complement:
                assert z_cur is not None and m_bias is not None
                m_feas, omega_internal_init, grad_norm = _eval_m_tot_and_omega_comp(
                    z_cur,
                    f_free,
                    m_bias,
                    e_const,
                    edge_list,
                    b_vectors,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                )
            else:
                b_frz = (
                    None
                    if f_frz is None
                    else _precompute_frozen_operator(
                        f_free,
                        f_frz,
                        b_vectors,
                        weights,
                        nb_tensor,
                        bound_transport,
                        eb_tensor,
                        chunk_val,
                    )
                )
                m_feas, omega_internal_init, grad_norm = _eval_m_tot_and_omega(
                    y_cur,
                    f_free,
                    b_frz,
                    e_ff,
                    b_vectors,
                    weights,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                )
            omega_cur = omega_internal_init

            if grad_norm <= grad_tol_val:
                converged = True
                stop_reason = "grad_tol"
            elif n_iter == 0:
                converged = False
                stop_reason = "max_iters"
            else:
                # Reuse m_feas directly as m_mix to avoid holding an extra (N_k, m, m) copy
                m_mix = m_feas
                del m_feas
                conv_drop_streak = 0
                osc_stall_streak = 0
                proj_stable_tol = max(1e-8, 10.0 * math.sqrt(max(rel_drop_val, 0.0)))
                step_k = n_k if chunk_val is None else chunk_val

                for _it in range(n_iter):
                    attempted_steps += 1
                    prev_omega = omega_cur
                    if use_complement:
                        assert z_cur is not None and m_bias is not None
                        z_new = torch.empty_like(z_cur)
                        for k0 in range(0, n_k, step_k):
                            k1 = min(k0 + step_k, n_k)
                            _ev, vec = batched_cpu_linalg(
                                torch.linalg.eigh, m_mix[k0:k1]
                            )
                            z_new[k0:k1] = vec[..., :r_comp]
                        d_proj = _rms_projector_displacement(z_new, z_cur, chunk_val)
                        m_feas_new, omega_new, grad_norm_new = (
                            _eval_m_tot_and_omega_comp(
                                z_new,
                                f_free,
                                m_bias,
                                e_const,
                                edge_list,
                                b_vectors,
                                nb_tensor,
                                bound_transport,
                                eb_tensor,
                                weight_sum=weight_sum,
                                total_rank=total_rank,
                                chunk_k=chunk_val,
                            )
                        )
                        z_cur = z_new
                    else:
                        y_new = torch.empty_like(y_cur)
                        for k0 in range(0, n_k, step_k):
                            k1 = min(k0 + step_k, n_k)
                            _ev, vec = batched_cpu_linalg(
                                torch.linalg.eigh, m_mix[k0:k1]
                            )
                            y_new[k0:k1] = vec[..., -r_free:]
                        d_proj = _rms_projector_displacement(y_new, y_cur, chunk_val)
                        m_feas_new, omega_new, grad_norm_new = _eval_m_tot_and_omega(
                            y_new,
                            f_free,
                            b_frz,
                            e_ff,
                            b_vectors,
                            weights,
                            nb_tensor,
                            bound_transport,
                            eb_tensor,
                            weight_sum=weight_sum,
                            total_rank=total_rank,
                            chunk_k=chunk_val,
                        )
                        y_cur = y_new

                    history.append(omega_new)
                    accepted_steps += 1
                    if on_step is not None:
                        state_obs = z_cur if use_complement else y_cur
                        assert state_obs is not None
                        _emit_step_event(
                            on_step,
                            iteration=accepted_steps,
                            omega_i=omega_new,
                            method="fixed_point",
                            step_size=None,
                            normalized_step_size=None,
                            mixing=mix_val,
                            backtracks=0,
                            use_complement=use_complement,
                            snapshot_frame=snapshot_frame,
                            state_raw=state_obs,
                            y_primal=None if use_complement else y_cur,
                            f_free=f_free,
                            f_frz=f_frz,
                            orig_k_dim=orig_k_dim,
                            orig_orb_dim=orig_orb_dim,
                            orig_init_col_dim=orig_init_col_dim,
                            out_dtype=out_dtype,
                            chunk_k=chunk_val,
                        )
                    m_mix.mul_(1.0 - mix_val).add_(m_feas_new, alpha=mix_val)
                    m_mix = 0.5 * (m_mix + m_mix.mH)

                    omega_cur = omega_new
                    grad_norm = grad_norm_new

                    if grad_norm_new <= grad_tol_val:
                        del m_feas_new
                        converged = True
                        stop_reason = "grad_tol"
                        break
                    drop = prev_omega - omega_new
                    if 0.0 <= drop <= rel_drop_val * max(abs(prev_omega), 1.0):
                        if d_proj <= proj_stable_tol:
                            conv_drop_streak += 1
                            osc_stall_streak = 0
                            if conv_drop_streak >= stall_val:
                                if use_complement:
                                    assert z_cur is not None
                                    r_fp = _unmixed_fixed_point_residual(
                                        z_cur, -m_feas_new, chunk_val
                                    )
                                else:
                                    r_fp = _unmixed_fixed_point_residual(
                                        y_cur, m_feas_new, chunk_val
                                    )
                                del m_feas_new
                                if r_fp <= proj_stable_tol:
                                    converged = True
                                    stop_reason = "relative_drop"
                                else:
                                    converged = False
                                    stop_reason = "stalled"
                                break
                        else:
                            osc_stall_streak += 1
                            conv_drop_streak = 0
                            if osc_stall_streak >= stall_val:
                                del m_feas_new
                                converged = False
                                stop_reason = "stalled"
                                break
                    else:
                        conv_drop_streak = 0
                        osc_stall_streak = 0
                    del m_feas_new

                if not math.isfinite(omega_cur) or omega_cur > (
                    omega_internal_init
                    + _ROLLBACK_REL_TOL * max(abs(omega_internal_init), 1.0)
                ):
                    rolled_back = True
                    converged = False
                    stop_reason = "stalled"

        use_initial = rolled_back or accepted_steps == 0
        if use_initial:
            subspace_work = init_work
            keep_init_cols = True
        else:
            if use_complement:
                assert z_cur is not None
                if method == "grassmann":
                    y_trans = _transport_primal_step(y_cur, z_cur, chunk_val)
                    y_pol = _grassmann_retract_polar(y_trans, None, 0.0, chunk_val)
                    y_cur = y_trans if y_pol is None else y_pol
                else:
                    z_cur_t = Tensor(
                        data=z_cur,
                        dims=(
                            outer_al.dims[0],
                            IndexSpace.linear(m_free),
                            IndexSpace.linear(r_comp),
                        ),
                    )
                    y_tilde_t = orthogonal_complement(
                        z_cur_t,
                        rank=r_free,
                        method="eigh",
                        orthonormality_tol=orth_tol_val,
                        projector_tol=max(1e-4, 10.0 * orth_tol_val),
                        chunk_size=chunk_val,
                    )
                    y_cur = _polar_align_frame(y_tilde_t.data, y0_pol, chunk_val)
            if f_frz is not None:
                x_fin = torch.matmul(f_free, y_cur)
                subspace_work = torch.cat((f_frz, x_fin), dim=-1)
                keep_init_cols = False
            else:
                subspace_work = torch.matmul(f_free, y_cur)
                keep_init_cols = True

        (
            omega_after,
            grad_norm_after,
            p_grad_norm_after,
            dir_deriv_after,
            p_grad_norm_hat_after,
            dir_deriv_hat_after,
            precond_null_after,
            orth_e,
            outer_l,
            frz_l,
            changed,
        ) = _eval_returned_metrics(
            subspace_work,
            outer_work,
            f_frz,
            init_work,
            f_free,
            f_frz,
            e_ff,
            b_vectors,
            weights,
            nb_tensor,
            bound_transport,
            eb_tensor,
            d_free=d_free,
            d_is_diag=d_is_diag,
            d_max=d_max,
            grad_tol_val=grad_tol_val,
            weight_sum=weight_sum,
            total_rank=total_rank,
            chunk_k=chunk_val,
            out_dtype=out_dtype,
            force_unchanged=use_initial,
        )

        # Shared post-cast final acceptance gate (protects against dtype-rounding regressions)
        if not use_initial:
            eps_out = float(torch.finfo(out_dtype).eps)
            omega_scale = max(abs(omega_i_before), w_abs * float(total_rank), 1.0)
            output_omega_tol = max(_ROLLBACK_REL_TOL, 64.0 * eps_out) * omega_scale
            output_orth_tol = max(
                orth_tol_val, 32.0 * eps_out * math.sqrt(float(total_rank))
            )
            output_constraint_tol = max(
                orth_tol_val,
                32.0 * eps_out * math.sqrt(float(max(total_rank, n_frozen))),
            )
            if not _post_cast_gate_ok(
                omega_before=omega_i_before,
                omega_after=omega_after,
                grad_norm_after=grad_norm_after,
                orth_err=orth_e,
                outer_leak=outer_l,
                frz_leak=frz_l,
                has_frozen=f_frz is not None,
                output_omega_tol=output_omega_tol,
                output_orth_tol=output_orth_tol,
                output_constraint_tol=output_constraint_tol,
            ):
                rolled_back = True
                converged = False
                stop_reason = "stalled"
                subspace_work = init_work
                keep_init_cols = True
                (
                    omega_after,
                    grad_norm_after,
                    p_grad_norm_after,
                    dir_deriv_after,
                    p_grad_norm_hat_after,
                    dir_deriv_hat_after,
                    precond_null_after,
                    orth_e,
                    outer_l,
                    frz_l,
                    changed,
                ) = _eval_returned_metrics(
                    subspace_work,
                    outer_work,
                    f_frz,
                    init_work,
                    f_free,
                    f_frz,
                    e_ff,
                    b_vectors,
                    weights,
                    nb_tensor,
                    bound_transport,
                    eb_tensor,
                    d_free=d_free,
                    d_is_diag=d_is_diag,
                    d_max=d_max,
                    grad_tol_val=grad_tol_val,
                    weight_sum=weight_sum,
                    total_rank=total_rank,
                    chunk_k=chunk_val,
                    out_dtype=out_dtype,
                    force_unchanged=True,
                )

        if stop_reason == "grad_tol" and (
            not math.isfinite(grad_norm_after) or grad_norm_after > grad_tol_val
        ):
            converged = False
            stop_reason = "stalled"

        return {
            "subspace": _wrap_output(subspace_work, keep_init_cols=keep_init_cols),
            "omega_i_before": omega_i_before,
            "omega_i_after": omega_after,
            "omega_i_history": tuple(history),
            "changed": changed,
            "converged": converged,
            "rolled_back": rolled_back,
            "stop_reason": stop_reason,
            "attempted_steps": attempted_steps,
            "accepted_steps": accepted_steps,
            "final_grad_norm": grad_norm_after,
            "preconditioned_grad_norm": p_grad_norm_after,
            "directional_derivative": dir_deriv_after,
            "preconditioner_scale": 1.0 if d_free is None else _finite_or_none(d_max),
            "normalized_last_accepted_step": normalized_last_accepted_step,
            "normalized_preconditioned_grad_norm": p_grad_norm_hat_after,
            "normalized_directional_derivative": dir_deriv_hat_after,
            "preconditioner_null": bool(precond_null_after),
            "encountered_preconditioner_null": bool(precond_null or precond_null_after),
            "representation": rep_used,
            "last_accepted_step": last_accepted_step,
            "max_orth_error": orth_e,
            "max_outer_leakage": outer_l,
            "max_frozen_leakage": frz_l,
        }


__all__ = [
    "DisentangleResult",
    "DisentangleStep",
    "SnapshotMode",
    "StopReason",
    "disentangle_subspace",
]
