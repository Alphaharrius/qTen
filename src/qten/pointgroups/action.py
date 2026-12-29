r"""Unified Bloch symmetry binding and action engine (ordinary and magnetic Groups I-IV).

This module forms Layer 3 of :mod:`qten.pointgroups`, depending strictly
downward on :mod:`~qten.pointgroups.finite`, :mod:`~qten.pointgroups.magnetic`,
and :mod:`~qten.pointgroups.magnetic_spacegroup` (acyclic DAG).

Core public entry points:
- :func:`bind_symmetry`: bind an ordinary :class:`~qten.pointgroups.finite.FinitePointGroup`,
  :class:`~qten.pointgroups.magnetic.MagneticPointGroup`,
  :class:`~qten.pointgroups.magnetic.PlacedMagneticPointGroup`, or
  :class:`~qten.pointgroups.magnetic_spacegroup.MagneticSpaceGroup` to a
  momentum mesh and orbital :class:`~qten.symbolics.hilbert_space.HilbertSpace`.
- :class:`BoundMagneticAction`: memory-bounded Bloch representation and
  symmetry action engine (sewing matrices, twisted cocycle verification,
  operator/subspace/frame residuals and averaging, and origin shifts).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
import sympy as sy
import torch

from .._row_index import _RowIndex, quantize_wrapped_frac
from ..geometries import AffineSpace, Lattice, Offset
from ..geometries.transport import _extract_momentum_mesh
from ..linalg._numerics import (
    cast_and_require_finite,
    coarsest_precision_dtype,
    default_frobenius_orthonormality_tol,
    default_normalized_symmetry_tol,
    default_polish_max_raw_residual,
    default_polish_target_residual,
    div_real_scalar,
    max_component_abs,
    require_finite_tensor,
    safe_max_float,
    stable_polar_orthonormalize,
    validate_nonneg_finite,
    validate_pos_finite,
    validate_unit_interval_tol,
)
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.ops import projector_distance
from ..linalg.tensors import Tensor
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    U1Basis,
)
from ..utils.devices import Device
from .elements import PointGroupElement
from .finite import FinitePointGroup
from .magnetic import (
    AntiunitarySquareInfo,
    MagneticOpr,
    MagneticPointElement,
    MagneticPointGroup,
    PlacedMagneticPointGroup,
    _is_exact_integer,
    _is_exact_zero_matrix,
    _is_integer_matrix,
    _mag_elem_key,
    _maybe_polar_orthonormalize_frames,
    _offset_rep_in_frame,
    _resolve_device,
    _split_cell_and_frac,
    _sympy_mat_to_np_float,
    _sympy_vec_to_np_float,
    _sympy_vec_to_np_int,
    build_time_reversal_unitary,
    classify_antiunitary_matrix,
)
from .magnetic_spacegroup import (
    MagneticSpaceGroup,
    MagneticSpaceGroupType,
    _strict_is_integer_vector,
    shift_orbital_space,
)
from .ops import hilbert_repr

if TYPE_CHECKING:
    from .corep import MagneticLittleGroup

SewingConvention = Literal["type_ii", "type_i"]
RepresentativeMode = Literal["active", "canonical", "raw"]
SymmetryGroupLike: TypeAlias = (
    FinitePointGroup
    | MagneticPointGroup
    | PlacedMagneticPointGroup
    | MagneticSpaceGroup
)


def _validate_chunk_k(chunk_k: int | None) -> int | None:
    if chunk_k is None:
        return None
    if isinstance(chunk_k, bool) or not isinstance(chunk_k, int):
        raise TypeError(
            f"chunk_k must be an int or None, got {type(chunk_k).__name__}."
        )
    if chunk_k < 1:
        raise ValueError(f"chunk_k must be >= 1, got {chunk_k}.")
    return int(chunk_k)


def _fast_simplify_matrix(mat: sy.MatrixBase) -> sy.ImmutableDenseMatrix:
    """Skip expensive symbolic ``sy.simplify`` when every entry is exact rational."""
    if all(isinstance(v, (sy.Integer, sy.Rational)) for v in mat):
        return sy.ImmutableDenseMatrix(mat)
    return sy.ImmutableDenseMatrix(sy.simplify(mat))


def _quantize_wrapped_frac(
    rows: np.ndarray, tol: float = 1e-9, scale: int = 1_000_000_000
) -> np.ndarray:
    return quantize_wrapped_frac(rows, tol=tol, scale=scale)


def _match_momentum_perm_and_wrap(
    q_mesh: np.ndarray,
    m_k: np.ndarray,
    *,
    tol: float = 1e-9,
    scale: int = 1_000_000_000,
    ref_index: _RowIndex | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_perm, g_wrap)`` for ``q_unwrapped = q_mesh @ m_k.T``."""
    n_k, _dim = q_mesh.shape
    if n_k == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, _dim), dtype=np.int64),
        )
    if ref_index is None:
        ref_index = _RowIndex(
            _quantize_wrapped_frac(q_mesh, tol=tol, scale=scale), scale
        )
    if not ref_index.unique:
        raise ValueError("Momentum space contains duplicate wrapped momentum points.")

    q_unwrapped = q_mesh @ m_k.T
    q_dst_keys = _quantize_wrapped_frac(q_unwrapped, tol=tol, scale=scale)
    k_perm = ref_index.locate(q_dst_keys)
    if k_perm is None:
        raise ValueError(
            "Momentum mesh is not closed under the magnetic point-group operation."
        )

    seen = np.zeros(n_k, dtype=bool)
    seen[k_perm] = True
    if not bool(seen.all()):
        raise ValueError(
            "Momentum-mesh map induced by magnetic point-group operation is not bijective."
        )
    diff = q_unwrapped - q_mesh[k_perm]
    g_wrap = np.rint(diff).astype(np.int64)
    residual = float(np.max(np.abs(diff - g_wrap)))
    if residual > tol:
        raise ValueError(
            "Momentum-mesh image deviates from exact reciprocal-lattice wrap "
            f"(max residual {residual:.3e} > tol={tol:.3e})."
        )
    return k_perm, g_wrap


def _validate_k_indices(
    k_indices: Sequence[int] | np.ndarray | torch.Tensor | None,
    n_k: int,
) -> np.ndarray:
    if k_indices is None:
        return np.arange(n_k, dtype=np.int64)
    if isinstance(k_indices, torch.Tensor):
        if (
            k_indices.dtype == torch.bool
            or k_indices.is_floating_point()
            or k_indices.is_complex()
        ):
            raise TypeError(
                f"k_indices must be integer indices, got {k_indices.dtype}."
            )
        arr = k_indices.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    else:
        raw = np.asarray(k_indices)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise TypeError(f"k_indices must be integer indices, got {raw.dtype}.")
        arr = raw.astype(np.int64, copy=False).reshape(-1)
    if arr.size > 0 and (int(arr.min()) < -n_k or int(arr.max()) >= n_k):
        raise IndexError(f"k_indices out of bounds for momentum mesh of length {n_k}.")
    return np.where(arr < 0, arr + n_k, arr)


def _lattice_phase_modulus(
    direct_lat: Lattice, q_mesh: np.ndarray
) -> np.ndarray | None:
    """Return per-axis positive integer period ``P`` where ``P * q_mesh in Z``, else None."""
    try:
        b_mat = direct_lat.boundaries.basis
        dim = int(b_mat.rows)
        # If diagonal, per-axis period is exact; otherwise use |det(B)| (common multiple).
        is_diag = all(
            b_mat[i, j] == 0 for i in range(dim) for j in range(dim) if i != j
        )
        if is_diag:
            periods = np.array(
                [abs(int(b_mat[i, i])) for i in range(dim)], dtype=np.int64
            )
        else:
            det_val = abs(int(b_mat.det()))
            periods = np.full((dim,), det_val, dtype=np.int64)
        if np.any(periods <= 0):
            return None
        if q_mesh.size > 0:
            scaled = q_mesh * periods[None, :].astype(np.float64)
            if float(np.max(np.abs(scaled - np.rint(scaled)))) > 1e-10:
                return None
        return periods
    except Exception:
        return None


def _reduce_int_shifts_for_phase(
    arr: np.ndarray, periods: np.ndarray | None
) -> np.ndarray:
    """Reduce integer shift vectors modulo finite-lattice periods to avoid float64 phase loss."""
    if periods is None or arr.size == 0:
        return arr.astype(np.float64)
    return np.mod(arr, periods).astype(np.float64)


def _index_space_for_k(k_indices: np.ndarray, n_k: int, full_space: Any) -> Any:
    if k_indices.size == n_k and np.array_equal(
        k_indices, np.arange(n_k, dtype=np.int64)
    ):
        return full_space
    return IndexSpace.linear(int(k_indices.size))


def _check_orthonormal_frames(
    data: torch.Tensor, *, tol: float, label: str = "frame"
) -> None:
    tol_f = validate_nonneg_finite(tol, "tol")
    require_finite_tensor(data, label)
    n_rows = int(data.shape[-2])
    r = int(data.shape[-1])
    if r > n_rows:
        raise ValueError(
            f"{label} cannot be orthonormal when band rank {r} exceeds orbital dimension {n_rows}."
        )
    if r == 0 or data.shape[0] == 0:
        return
    with torch.no_grad():
        eye_r = torch.eye(r, dtype=data.dtype, device=data.device).unsqueeze(0)
        err = float(
            torch.linalg.matrix_norm(data.mH @ data - eye_r, ord="fro").amax().item()
        )
    if not math.isfinite(err) or err > tol_f:
        raise ValueError(
            f"{label} failed orthonormality check (max ||W^H W - I||_F = {err:.3e} > tol={tol_f:.3e})."
        )


def _output_complex_dtype(orig_dtype: torch.dtype) -> torch.dtype:
    """Promote real/complex inputs to a complex dtype so imaginary parts are never dropped."""
    if orig_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        return torch.complex64
    return torch.complex128


# ---------------------------------------------------------------------------
# Layer 3 — Memory-Bounded BoundMagneticAction
# ---------------------------------------------------------------------------


class BoundMagneticAction:
    r"""Placed magnetic point group bound to a momentum mesh and orbital space.

    Caches only lightweight per-element tables (``k_perm``, ``g_wrap``,
    ``local_mat``, and integer cell shifts) — never dense
    ``(N_k, N_orb, N_orb)`` sewing buffers.

    Notes
    -----
    - An offset-free ``orbital_space`` treats all orbitals as located at the
      cell origin :math:`r_\alpha = 0`; binding therefore requires every
      operation to carry an integer lattice translation :math:`\tau_{\mathrm{dir}}`.
    - When ``check_tr=True``, momentum-space compatibility of ``tr_unitary`` is
      guaranteed analytically by stored-position preservation and exact
      :math:`\Gamma`-point commutation, and is additionally cross-checked on
      sampled mesh points plus a generic off-:math:`\Gamma` probe (not by
      exhaustive Brillouin-zone enumeration).
    - ``PointGroupBasis`` orbitals on a non-Cartesian lattice basis are not yet
      supported and raise ``NotImplementedError``.
    - Tolerance parameters default to ``None``, resolving to dtype- and
      rank-aware defaults (double-precision defaults match ``1e-8`` / ``1e-6``
      / ``1e-13``, while ``float32`` / ``complex64`` inputs relax automatically
      to single-precision roundoff scales); explicit numeric values are always
      enforced verbatim.
    - First-order PyTorch autograd is supported through ``apply_operator``,
      ``pullback_operator``, ``average_operator``, ``apply_frame``,
      ``induced_sewing``, and ``average_frame(..., orthonormalize=True)``
      (via an exact degeneracy-safe Sylvester polar backward; higher-order
      ``create_graph=True`` through polar orthonormalization raises
      ``NotImplementedError``). ``average_subspace`` uses eigendecomposition of
      the averaged projector and is intended for forward use.
    """

    def __init__(
        self,
        placed_group: PlacedMagneticPointGroup | MagneticSpaceGroup,
        momentum_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: HilbertSpace,
        *,
        tr_unitary: Tensor[Any] | None = None,
        check_tr: bool = True,
        tr_tol: float | None = None,
        canonicalize_section: bool | None = None,
        device: Device | None = None,
    ) -> None:
        if not isinstance(placed_group, (PlacedMagneticPointGroup, MagneticSpaceGroup)):
            raise TypeError(
                "placed_group must be PlacedMagneticPointGroup or MagneticSpaceGroup, "
                f"got {type(placed_group).__name__}."
            )
        if not isinstance(orbital_space, HilbertSpace):
            raise TypeError(
                f"orbital_space must be HilbertSpace, got {type(orbital_space).__name__}."
            )
        tr_tol_override = (
            validate_unit_interval_tol(tr_tol, "tr_tol", upper_exclusive=1.0)
            if tr_tol is not None
            else None
        )

        self._k_space = momentum_space
        self._orb_space = orbital_space
        self._device_arg = device
        self._check_tr = bool(check_tr)
        self._tr_tol_override = tr_tol_override
        self._device = _resolve_device(
            device, tr_unitary.data.device if tr_unitary is not None else None
        )

        # Extract momentum mesh lazily (compatible with QTEN_FORBID_MOMENTUM_MATERIALIZE=1).
        q_mesh, recip_lat = _extract_momentum_mesh(momentum_space)
        self._q_mesh = np.array(q_mesh, dtype=np.float64, copy=True, order="C")
        self._q_mesh.setflags(write=False)
        self._recip_lat = recip_lat
        self._direct_lat = recip_lat.dual
        self._dim = self._direct_lat.dim
        self._n_k = int(self._q_mesh.shape[0])
        self._n_orb = int(orbital_space.dim)
        self._frame = AffineSpace(basis=self._direct_lat.basis)
        self._phase_periods = _lattice_phase_modulus(self._direct_lat, self._q_mesh)

        raw_sg: MagneticSpaceGroup
        use_canonical: bool
        if isinstance(placed_group, MagneticSpaceGroup):
            if placed_group.dim != self._dim:
                raise ValueError(
                    f"Group dimension {placed_group.dim} does not match lattice dimension {self._dim}."
                )
            if not _is_exact_zero_matrix(
                sy.ImmutableDenseMatrix(
                    sy.simplify(placed_group.frame.basis - self._frame.basis)
                )
            ):
                raise ValueError(
                    "MagneticSpaceGroup lattice basis does not match momentum_space direct lattice basis."
                )
            self._placed: PlacedMagneticPointGroup | None = None
            raw_sg = placed_group
            use_canonical = (
                True if canonicalize_section is None else bool(canonicalize_section)
            )
        else:
            self._placed = placed_group
            if placed_group.group.axes and len(placed_group.group.axes) != self._dim:
                raise ValueError(
                    f"Group dimension {len(placed_group.group.axes)} does not match "
                    f"lattice dimension {self._dim}."
                )
            ops_rebased: list[MagneticOpr] = []
            c_rep = _offset_rep_in_frame(placed_group.center, self._frame)
            eye_d = sy.eye(self._dim)
            for idx, op in enumerate(placed_group.operations):
                op_f = op.rebase(self._frame)
                r_dir = sy.ImmutableDenseMatrix(op_f.opr.g.irrep)
                if not _is_integer_matrix(r_dir):
                    raise ValueError(
                        f"Operation #{idx} is incompatible with the Bravais lattice: "
                        f"R_dir is not integer ({r_dir.tolist()})."
                    )
                tau_dir = sy.ImmutableDenseMatrix(op_f.opr.offset.rep)
                delta = sy.ImmutableDenseMatrix(
                    sy.simplify(tau_dir - (eye_d - r_dir) @ c_rep)
                )
                if not all(_is_exact_integer(delta[i, 0]) for i in range(self._dim)):
                    raise ValueError(
                        f"Operation #{idx} violates common fixpoint congruence on the bound lattice "
                        f"(residual={delta.T.tolist()[0]})."
                    )
                ops_rebased.append(op_f)
            raw_sg = MagneticSpaceGroup(
                operations=tuple(ops_rebased),
                frame=self._frame,
                lattice=self._direct_lat,
                symbol=placed_group.group.symbol,
            )
            use_canonical = (
                False if canonicalize_section is None else bool(canonicalize_section)
            )

        canon_sg = raw_sg if raw_sg.is_canonical else raw_sg.canonicalize()
        active_sg = canon_sg if use_canonical else raw_sg

        self._raw_space_group = raw_sg
        self._canonical_space_group = canon_sg
        self._space_group = active_sg
        self._uses_canonical_section = use_canonical
        self._group = (
            placed_group.group
            if isinstance(placed_group, PlacedMagneticPointGroup)
            else active_sg.magnetic_point_group()
        )

        # Compute exact integer section gauge shifts n_g = tau_raw - tau_canon in Z^d.
        order = active_sg.order
        gauge_shifts = np.empty((order, self._dim), dtype=np.int64)
        for g_idx in range(order):
            diff_tau = _fast_simplify_matrix(
                raw_sg.translations_exact[g_idx] - canon_sg.translations_exact[g_idx]
            )
            ok_g, n_ints = _strict_is_integer_vector(diff_tau)
            if not ok_g:
                raise ValueError(
                    f"Internal error: section gauge shift for element #{g_idx} is not integer."
                )
            gauge_shifts[g_idx] = n_ints
        gauge_shifts.setflags(write=False)
        self._section_gauge_shifts = gauge_shifts
        self._section_gauge_shifts_t = torch.from_numpy(
            _reduce_int_shifts_for_phase(gauge_shifts, self._phase_periods)
        ).to(device=self._device, dtype=torch.float64)

        ops_frame = list(active_sg.operations)
        r_dir_list = [sy.ImmutableDenseMatrix(op.opr.g.irrep) for op in ops_frame]
        tau_dir_list = list(active_sg.translations_exact)
        r_dir_np_list = list(active_sg.direct_matrices)
        tau_dir_np_list = [_sympy_vec_to_np_float(tau_dir) for tau_dir in tau_dir_list]
        m_k_np_list: list[np.ndarray] = []
        for op_f, r_dir in zip(ops_frame, r_dir_list, strict=True):
            r_rec = _fast_simplify_matrix(r_dir.inv().T)
            m_k_sy = sy.ImmutableDenseMatrix(-r_rec) if op_f.antiunitary else r_rec
            m_k_np_list.append(_sympy_mat_to_np_float(m_k_sy))

        self._operations = tuple(ops_frame)
        self._r_dir_sy = tuple(r_dir_list)
        self._tau_dir_sy = tuple(tau_dir_list)
        self._r_dir_int = tuple(r_dir_np_list)
        self._tau_dir_float = tuple(tau_dir_np_list)
        self._m_k_float = tuple(m_k_np_list)
        self._elem_index: dict[
            tuple[tuple[float, ...], tuple[float, ...] | None, bool], int
        ] = {_mag_elem_key(elem): i for i, elem in enumerate(self._group.elements)}

        # Lightweight momentum permutations and BZ wrap vectors (build index once).
        quant_scale = 1_000_000_000
        if (
            self._n_k > 0
            and self._direct_lat is not None
            and self._direct_lat.diagonal_periods is not None
        ):
            p_lcm = math.lcm(*(int(p) for p in self._direct_lat.diagonal_periods))
            if 1 <= p_lcm <= 1_000_000 and (p_lcm**self._dim) < (1 << 62):
                scaled = np.mod(self._q_mesh, 1.0) * float(p_lcm)
                if float(np.max(np.abs(scaled - np.rint(scaled)))) <= 1e-9:
                    quant_scale = p_lcm
        ref_index: _RowIndex | None = None
        if self._n_k > 0:
            ref_index = _RowIndex(
                _quantize_wrapped_frac(self._q_mesh, tol=1e-9, scale=quant_scale),
                quant_scale,
            )
            if not ref_index.unique:
                raise ValueError(
                    "Momentum space contains duplicate wrapped momentum points."
                )
        k_perms: list[np.ndarray] = []
        g_wraps: list[np.ndarray] = []
        for m_k in self._m_k_float:
            kp, gw = _match_momentum_perm_and_wrap(
                self._q_mesh, m_k, scale=quant_scale, ref_index=ref_index
            )
            k_perms.append(kp)
            g_wraps.append(gw)
        self._k_perms = tuple(k_perms)
        self._g_wraps = tuple(g_wraps)

        # Extract ACTUAL stored orbital positions (never call .fractional() on them!).
        orb_elements = list(orbital_space.elements())
        saw_off = False
        saw_no_off = False
        r_orb_sy_list: list[sy.ImmutableDenseMatrix] = []
        c_orb_list: list[np.ndarray] = []
        s_orb_sy_list: list[sy.ImmutableDenseMatrix] = []
        r_orb_float_list: list[np.ndarray] = []

        for psi in orb_elements:
            offs = [rep for rep in psi.base if type(rep) is Offset]
            if len(offs) > 1:
                raise ValueError(
                    f"Orbital basis state {psi} carries multiple Offset labels."
                )
            if offs:
                saw_off = True
                r_rep = _offset_rep_in_frame(offs[0], self._frame)
                cell_sy, frac_sy = _split_cell_and_frac(r_rep)
                r_orb_sy_list.append(r_rep)
                c_orb_list.append(_sympy_vec_to_np_int(cell_sy))
                s_orb_sy_list.append(frac_sy)
                r_orb_float_list.append(_sympy_vec_to_np_float(r_rep))
            else:
                saw_no_off = True

        if saw_off and saw_no_off:
            raise ValueError(
                "orbital_space mixes states with and without Offset labels."
            )

        self._has_offsets = saw_off
        if saw_off:
            self._c_shifts = np.stack(c_orb_list, axis=0)
            self._r_orb_float = np.stack(r_orb_float_list, axis=0)
            self._c_shifts.setflags(write=False)
            self._r_orb_float.setflags(write=False)
            self._r_orb_t = torch.from_numpy(self._r_orb_float.copy()).to(
                device=self._device, dtype=torch.float64
            )
            self._c_shifts_t = torch.from_numpy(
                _reduce_int_shifts_for_phase(self._c_shifts, self._phase_periods)
            ).to(device=self._device, dtype=torch.float64)
            # Build a folded lattice-backed HilbertSpace solely for D(g, Gamma) assembly.
            folded_states: list[U1Basis] = []
            for psi, frac_sy in zip(orb_elements, s_orb_sy_list, strict=True):
                new_base = tuple(
                    Offset(rep=frac_sy, space=self._direct_lat)
                    if type(rep) is Offset
                    else rep
                    for rep in psi.base
                )
                folded_states.append(U1Basis(psi.coef, new_base))
            folded_space = HilbertSpace.new(folded_states)
            if folded_space.dim != orbital_space.dim:
                raise ValueError(
                    "orbital_space contains distinct states that collide after folding "
                    "offsets modulo the primitive lattice."
                )
        else:
            self._c_shifts = np.zeros((self._n_orb, self._dim), dtype=np.int64)
            self._r_orb_float = np.zeros((self._n_orb, self._dim), dtype=np.float64)
            self._c_shifts.setflags(write=False)
            self._r_orb_float.setflags(write=False)
            self._r_orb_t = torch.zeros(
                (self._n_orb, self._dim), dtype=torch.float64, device=self._device
            )
            self._c_shifts_t = torch.zeros(
                (self._n_orb, self._dim), dtype=torch.float64, device=self._device
            )
            folded_space = orbital_space

        # Compute spatial D(g, Gamma) and exact unwrapped integer shifts w_alpha(g).
        d_gamma_list: list[torch.Tensor] = []
        w_shifts_list: list[np.ndarray] = []
        w_shifts_t_list: list[torch.Tensor] = []
        q_mesh_t = torch.from_numpy(self._q_mesh.copy()).to(
            device=self._device, dtype=torch.float64
        )
        self._q_mesh_t = q_mesh_t

        for idx, (op_f, r_dir, tau_dir) in enumerate(
            zip(self._operations, self._r_dir_sy, self._tau_dir_sy, strict=True)
        ):
            d_g = hilbert_repr(op_f.opr, folded_space, device=device).data.to(
                device=self._device, dtype=torch.complex128
            )
            d_gamma_list.append(d_g)
            if saw_off:
                w_rows: list[np.ndarray] = []
                frac_img_list: list[sy.ImmutableDenseMatrix] = []
                for r_rep in r_orb_sy_list:
                    img = _fast_simplify_matrix(r_dir @ r_rep + tau_dir)
                    w_sy, s_img_sy = _split_cell_and_frac(img)
                    w_rows.append(_sympy_vec_to_np_int(w_sy))
                    frac_img_list.append(s_img_sy)
                # Confirm every nonzero entry maps onto matching intra-cell fractional coordinates.
                nz_rows, nz_cols = torch.nonzero(d_g.abs() > 1e-12, as_tuple=True)
                for row_i, col_j in zip(
                    nz_rows.tolist(), nz_cols.tolist(), strict=True
                ):
                    diff_s = _fast_simplify_matrix(
                        frac_img_list[col_j] - s_orb_sy_list[row_i]
                    )
                    if not all(v == 0 for v in diff_s) and not _is_exact_zero_matrix(
                        diff_s
                    ):
                        raise ValueError(
                            f"Operation #{idx} maps orbital {col_j} to fractional offset "
                            f"{frac_img_list[col_j].T.tolist()[0]} incompatible with orbital "
                            f"{row_i} at {s_orb_sy_list[row_i].T.tolist()[0]}."
                        )
                w_arr = np.stack(w_rows, axis=0)
                w_arr.setflags(write=False)
                w_shifts_list.append(w_arr)
                w_shifts_t_list.append(
                    torch.from_numpy(
                        _reduce_int_shifts_for_phase(w_arr, self._phase_periods)
                    ).to(device=self._device, dtype=torch.float64)
                )
            else:
                if not all(
                    _is_exact_integer(tau_dir[ax, 0]) for ax in range(self._dim)
                ):
                    raise ValueError(
                        "Offset-free orbital_space treats all orbitals as located at the cell origin "
                        f"r_alpha = 0, so operation #{idx} must have an integer lattice translation "
                        f"tau_dir; got {tau_dir.T.tolist()[0]}."
                    )
                tau_int = _sympy_vec_to_np_int(tau_dir)
                w_arr = np.broadcast_to(tau_int, (self._n_orb, self._dim)).copy()
                w_arr.setflags(write=False)
                w_shifts_list.append(w_arr)
                w_shifts_t_list.append(
                    torch.from_numpy(
                        _reduce_int_shifts_for_phase(w_arr, self._phase_periods)
                    ).to(device=self._device, dtype=torch.float64)
                )

        self._w_shifts = tuple(w_shifts_list)
        self._w_shifts_t = tuple(w_shifts_t_list)
        self._has_c_phase = bool(np.any(self._c_shifts != 0))
        self._has_w_phase = tuple(bool(np.any(w_arr != 0)) for w_arr in w_shifts_list)

        # Configure and validate time reversal when needed or explicitly provided.
        has_anti = any(op.antiunitary for op in self._operations)
        self._tr_input_dtype: torch.dtype = (
            tr_unitary.data.dtype if tr_unitary is not None else torch.complex128
        )
        tr_tol_eff = (
            default_normalized_symmetry_tol(self._tr_input_dtype, rank=self._n_orb)
            if tr_tol_override is None
            else tr_tol_override
        )
        u_tr_t: torch.Tensor | None = None
        tr_sign: int | None = None
        if tr_unitary is not None or has_anti:
            if tr_unitary is None:
                tr_tensor = build_time_reversal_unitary(orbital_space, device=device)
            else:
                if tr_unitary.rank() != 2:
                    raise ValueError(
                        f"tr_unitary must be rank-2, got rank {tr_unitary.rank()}."
                    )
                tr_al = tr_unitary
                if tr_al.dims[0] != orbital_space:
                    tr_al = tr_al.align(0, orbital_space)
                if tr_al.dims[1] != orbital_space:
                    tr_al = tr_al.align(1, orbital_space)
                tr_tensor = tr_al
            require_finite_tensor(tr_tensor.data, "tr_unitary")
            u_tr_t = tr_tensor.data.to(device=self._device, dtype=torch.complex128)
            require_finite_tensor(u_tr_t, "tr_unitary")
            if check_tr:
                tr_sign = self._validate_tr_unitary(
                    u_tr_t, d_gamma_list, tol=tr_tol_eff
                )
            else:
                info = classify_antiunitary_matrix(
                    Tensor(data=u_tr_t, dims=(orbital_space, orbital_space)),
                    tol=tr_tol_eff,
                )
                tr_sign = info.sign
        self._tr_unitary_t = u_tr_t
        self._tr_sign = tr_sign
        self._custom_tr_raw_t: torch.Tensor | None = (
            tr_tensor.data.clone() if tr_unitary is not None else None
        )

        # Assemble lightweight local matrices L_m = U_T^{eps_m} D(g, Gamma)^{*eps_m}.
        local_mats: list[torch.Tensor] = []
        for op_f, d_g in zip(self._operations, d_gamma_list, strict=True):
            if op_f.antiunitary:
                assert u_tr_t is not None
                local_mats.append(torch.matmul(u_tr_t, d_g.conj()))
            else:
                local_mats.append(d_g)
        self._local_mats = tuple(local_mats)

        # Consume verified exact group tables from MagneticSpaceGroup and compute alpha_{ij}.
        mul_table = active_sg.mul_table
        inverse_table = active_sg.inverse_table
        n_l_table = active_sg.translation_defects
        alpha_table = np.empty((order, order), dtype=np.complex128)
        proj_tol = max(1e-8, 4.0 * tr_tol_eff) if tr_unitary is not None else 1e-8

        for i in range(order):
            eps_i = self._operations[i].antiunitary
            li = self._local_mats[i]
            for j in range(order):
                lj = self._local_mats[j]
                ij = int(mul_table[i, j])

                lhs = torch.matmul(li, lj.conj() if eps_i else lj)
                rhs = self._local_mats[ij]
                if self._n_orb == 0:
                    alpha = 1.0 + 0.0j
                else:
                    alpha = complex(
                        (rhs.conj() * lhs).sum().item() / float(self._n_orb)
                    )
                    err = float(
                        torch.linalg.matrix_norm(lhs - alpha * rhs, ord="fro").item()
                    )
                    if (
                        not math.isfinite(err)
                        or not math.isfinite(abs(alpha))
                        or err > proj_tol * math.sqrt(float(self._n_orb))
                        or abs(abs(alpha) - 1.0) > proj_tol
                    ):
                        raise ValueError(
                            f"Local representations fail projective closure for pair ({i}, {j}) "
                            f"(|alpha|={abs(alpha):.6f}, residual={err:.3e})."
                        )
                alpha_table[i, j] = alpha

        alpha_table.setflags(write=False)
        self._mul_table = mul_table
        self._inverse_table = inverse_table
        self._alpha_table = alpha_table
        self._n_l_table = n_l_table
        self._alpha_table_t = torch.from_numpy(alpha_table.copy()).to(
            device=self._device, dtype=torch.complex128
        )
        self._n_l_table_t = torch.from_numpy(
            _reduce_int_shifts_for_phase(n_l_table, self._phase_periods)
        ).to(device=self._device, dtype=torch.float64)
        self._n_l_table_canon_t = torch.from_numpy(
            _reduce_int_shifts_for_phase(
                canon_sg.translation_defects, self._phase_periods
            )
        ).to(device=self._device, dtype=torch.float64)
        self._n_l_table_raw_t = torch.from_numpy(
            _reduce_int_shifts_for_phase(
                raw_sg.translation_defects, self._phase_periods
            )
        ).to(device=self._device, dtype=torch.float64)

    def _validate_tr_unitary(
        self,
        u_tr: torch.Tensor,
        d_gamma_list: list[torch.Tensor],
        *,
        tol: float,
    ) -> int:
        info = classify_antiunitary_matrix(
            Tensor(data=u_tr, dims=(self._orb_space, self._orb_space)),
            tol=tol,
        )
        if info.classification not in ("real", "kramers") or info.sign is None:
            raise ValueError(
                f"tr_unitary must satisfy U_T U_T* = ±I, got classification={info.classification!r}."
            )
        if self._n_orb == 0:
            return info.sign

        # (c) Position preservation on ACTUAL stored offsets (prevents site mixing).
        if self._has_offsets:
            nz_rows, nz_cols = torch.nonzero(u_tr.abs() > tol, as_tuple=True)
            for row_i, col_j in zip(nz_rows.tolist(), nz_cols.tolist(), strict=True):
                diff = float(
                    np.max(np.abs(self._r_orb_float[row_i] - self._r_orb_float[col_j]))
                )
                if diff > tol:
                    raise ValueError(
                        "tr_unitary mixes orbitals at distinct stored positions "
                        f"(row={row_i} at {self._r_orb_float[row_i].tolist()}, "
                        f"col={col_j} at {self._r_orb_float[col_j].tolist()}). "
                        "A momentum-independent tr_unitary must preserve orbital positions."
                    )

        scale = math.sqrt(float(self._n_orb))
        # (d) Compatibility at Gamma: U_T D(g, Gamma)* == D(g, Gamma) U_T.
        for idx, d_g in enumerate(d_gamma_list):
            comm = (
                float(
                    torch.linalg.matrix_norm(
                        u_tr @ d_g.conj() - d_g @ u_tr, ord="fro"
                    ).item()
                )
                / scale
            )
            if not math.isfinite(comm) or comm > tol:
                raise ValueError(
                    f"tr_unitary fails Gamma compatibility with operation #{idx} "
                    f"(residual={comm:.3e} > tol={tol:.3e})."
                )

        # (e) Cross-check U_T D_g^II(q)* == D_g^II(-q) U_T on sampled mesh points
        # plus an explicit generic off-Gamma probe (catches bugs even on Gamma-only meshes).
        sample_rows: list[np.ndarray] = []
        if self._n_k > 0:
            step = max(1, self._n_k // 16)
            for k_idx in range(0, self._n_k, step):
                sample_rows.append(self._q_mesh[k_idx])
        generic_q = np.array(
            [1.0 / (2.0 * ax + 3.0) for ax in range(self._dim)],
            dtype=np.float64,
        )
        sample_rows.append(generic_q)
        q_samples = np.stack(sample_rows, axis=0)
        q_samples_t = torch.from_numpy(q_samples).to(
            device=self._device, dtype=torch.float64
        )

        for idx, op_f in enumerate(self._operations):
            m_k_t = torch.from_numpy(self._m_k_float[idx]).to(
                device=self._device, dtype=torch.float64
            )
            r_rec_t = -m_k_t if op_f.antiunitary else m_k_t
            q_pos = q_samples_t @ r_rec_t.T
            q_neg = -q_pos
            d_pos = self._sewing_type_ii_at_q(idx, q_pos, local_mat=d_gamma_list[idx])
            d_neg = self._sewing_type_ii_at_q(idx, q_neg, local_mat=d_gamma_list[idx])
            lhs = torch.matmul(u_tr.unsqueeze(0), d_pos.conj())
            rhs = torch.matmul(d_neg, u_tr.unsqueeze(0))
            bz_err = (
                float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").amax().item())
                / scale
            )
            if not math.isfinite(bz_err) or bz_err > tol:
                raise ValueError(
                    f"tr_unitary fails BZ compatibility U_T D_g(q)* == D_g(-q) U_T "
                    f"for operation #{idx} (max residual={bz_err:.3e} > tol={tol:.3e})."
                )
        return info.sign

    def _sewing_type_ii_at_q(
        self,
        idx: int,
        q_dst: torch.Tensor,
        *,
        local_mat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        local = self._local_mats[idx] if local_mat is None else local_mat
        out = local.unsqueeze(0).expand(q_dst.shape[0], -1, -1)
        if not self._has_c_phase and not self._has_w_phase[idx]:
            return out.contiguous()
        if self._has_c_phase:
            lp = torch.exp(2j * math.pi * torch.matmul(q_dst, self._c_shifts_t.T))
            out = lp.unsqueeze(-1) * out
        if self._has_w_phase[idx]:
            rp = torch.exp(-2j * math.pi * torch.matmul(q_dst, self._w_shifts_t[idx].T))
            out = out * rp.unsqueeze(1)
        return out.contiguous()

    def _resolve_idx(
        self,
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        representative: RepresentativeMode = "active",
    ) -> int:
        if isinstance(element, bool):
            raise TypeError("element index cannot be a bool.")
        if isinstance(element, int):
            if element < -len(self._operations) or element >= len(self._operations):
                raise IndexError(
                    f"element index {element} out of range for order {len(self._operations)}."
                )
            return element if element >= 0 else element + len(self._operations)
        if isinstance(element, MagneticPointElement):
            key = _mag_elem_key(element)
        elif isinstance(element, MagneticOpr):
            key = _mag_elem_key(element.linear_element())
            idx_opr = self._elem_index.get(key)
            if idx_opr is None:
                raise KeyError(
                    f"Element {element} does not belong to the bound magnetic group."
                )
            op_f = element.rebase(self._frame)
            if representative == "active":
                expected_tau = self._tau_dir_sy[idx_opr]
            elif representative == "canonical":
                expected_tau = self._canonical_space_group.translations_exact[idx_opr]
            elif representative == "raw":
                expected_tau = self._raw_space_group.translations_exact[idx_opr]
            else:
                raise ValueError(
                    f"Unknown representative {representative!r}; expected 'active', 'canonical', or 'raw'."
                )
            if not _is_exact_zero_matrix(
                sy.ImmutableDenseMatrix(
                    sy.simplify(op_f.opr.offset.rep - expected_tau)
                ),
                float_tol=0.0,
            ):
                raise KeyError(
                    f"Operation {element} has translation {op_f.opr.offset.rep.T.tolist()[0]} "
                    f"that does not match the bound ({representative}) operation translation "
                    f"{expected_tau.T.tolist()[0]}."
                )
            return idx_opr
        elif isinstance(element, PointGroupElement):
            key = _mag_elem_key(MagneticPointElement(element, antiunitary=False))
        else:
            raise TypeError(
                f"Expected int, MagneticPointElement, MagneticOpr, or PointGroupElement, "
                f"got {type(element).__name__}."
            )
        idx = self._elem_index.get(key)
        if idx is None:
            raise KeyError(
                f"Element {element} does not belong to the bound magnetic group."
            )
        return idx

    # Properties and lightweight table accessors
    @property
    def placed_group(self) -> PlacedMagneticPointGroup | None:
        return self._placed

    @property
    def space_group(self) -> MagneticSpaceGroup:
        """Active :class:`MagneticSpaceGroup` used to evaluate Bloch actions and sewing."""
        return self._space_group

    @property
    def raw_space_group(self) -> MagneticSpaceGroup:
        """Original (unmodified) :class:`MagneticSpaceGroup` passed at binding time."""
        return self._raw_space_group

    @property
    def canonical_space_group(self) -> MagneticSpaceGroup:
        """Canonical ``[0, 1)^d`` section of the bound magnetic space group."""
        return self._canonical_space_group

    @property
    def group(self) -> MagneticPointGroup:
        return self._group

    @property
    def group_type(self) -> MagneticSpaceGroupType:
        return self._space_group.group_type

    @property
    def order(self) -> int:
        return self._space_group.order

    @property
    def mul_table(self) -> np.ndarray:
        """Read-only ``(order, order)`` ``int64`` multiplication table from ``space_group``."""
        return self._mul_table

    @property
    def inverse_table(self) -> np.ndarray:
        """Read-only ``(order,)`` ``int64`` inverse table from ``space_group``."""
        return self._inverse_table

    @property
    def translation_defects(self) -> np.ndarray:
        """Read-only ``(order, order, d)`` ``int64`` active translation defects ``L(g, h)``."""
        return self._n_l_table

    @property
    def section_is_canonical(self) -> bool:
        """True iff the active bound section has every translation in ``[0, 1)^d`` (so ``U_e(q) == I``)."""
        return self._space_group.is_canonical

    @property
    def section_gauge_shifts(self) -> np.ndarray:
        r"""Read-only ``(order, d)`` ``int64`` integer shifts :math:`n_g = \tau_g^{\mathrm{raw}} - \tau_g^{\mathrm{canon}}`."""
        return self._section_gauge_shifts

    @property
    def momentum_space(self) -> MomentumSpace | MomentumBlockSpace:
        return self._k_space

    @property
    def orbital_space(self) -> HilbertSpace:
        return self._orb_space

    @property
    def operations(self) -> tuple[MagneticOpr, ...]:
        return self._operations

    @property
    def tr_unitary(self) -> Tensor[Any] | None:
        if self._tr_unitary_t is None:
            return None
        return Tensor(
            data=self._tr_unitary_t.clone(),
            dims=(self._orb_space, self._orb_space),
        )

    @property
    def tr_sign(self) -> int | None:
        return self._tr_sign

    def section_gauge_phase(
        self,
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        k_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    ) -> Tensor[Any]:
        r"""Return :math:`e^{-2\pi i [g \cdot q]^T n_g}` relating raw and canonical sewing.

        Satisfies :math:`U_g^{\mathrm{raw}}(q) = \mathrm{phase}(g; q)\, U_g^{\mathrm{canon}}(q)`
        in both Type-I and Type-II conventions, where :math:`n_g = \tau_g^{\mathrm{raw}} - \tau_g^{\mathrm{canon}}`.
        """
        idx = self._resolve_idx(element)
        k_idx = _validate_k_indices(k_indices, self._n_k)
        k_dim = _index_space_for_k(k_idx, self._n_k, self._k_space)
        if k_idx.size == 0:
            return Tensor(
                data=torch.empty((0,), dtype=torch.complex128, device=self._device),
                dims=(k_dim,),
            )
        k_idx_t = torch.from_numpy(k_idx).to(device=self._device, dtype=torch.long)
        q_dst = self._q_mesh_t[
            torch.as_tensor(self._k_perms[idx], device=self._device)[k_idx_t]
        ]
        n_g = self._section_gauge_shifts_t[idx]
        phase = torch.exp(-2j * math.pi * torch.matmul(q_dst, n_g))
        return Tensor(data=phase, dims=(k_dim,))

    def _representative_delta_phase(
        self,
        idx: int,
        k_idx_t: torch.Tensor,
        representative: RepresentativeMode,
    ) -> torch.Tensor | None:
        if representative not in ("active", "canonical", "raw"):
            raise ValueError(
                f"Unknown representative {representative!r}; expected 'active', 'canonical', or 'raw'."
            )
        if representative == "active":
            return None
        if representative == "canonical":
            if self._uses_canonical_section:
                return None
            sign = -1.0
        else:  # "raw"
            if not self._uses_canonical_section:
                return None
            sign = 1.0
        if not np.any(self._section_gauge_shifts[idx] != 0):
            return None
        q_dst = self._q_mesh_t[
            torch.as_tensor(self._k_perms[idx], device=self._device)[k_idx_t]
        ]
        n_g = sign * self._section_gauge_shifts_t[idx]
        return torch.exp(-2j * math.pi * torch.matmul(q_dst, n_g))

    def shift_origin(
        self,
        shift: Offset[Any] | sy.MatrixBase | Sequence[Any],
        *,
        canonicalize_section: bool | None = None,
        fold_orbitals: bool = False,
    ) -> "BoundMagneticAction":
        r"""Synchronously shift space-group origin (:math:`\tau'_g = \tau_g + (R_g - I) s`) and orbital positions (:math:`r'_\alpha = r_\alpha - s`)."""
        shifted_sg = self._raw_space_group.shift_origin(shift, canonicalize=False)
        shifted_orb = shift_orbital_space(
            self._orb_space,
            shift,
            frame=self._frame,
            fold_to_unit_cell=fold_orbitals,
        )
        tr_new = (
            Tensor(
                data=self._custom_tr_raw_t.clone(),
                dims=(shifted_orb, shifted_orb),
            )
            if self._custom_tr_raw_t is not None
            else None
        )
        use_canon = (
            self._uses_canonical_section
            if canonicalize_section is None
            else bool(canonicalize_section)
        )
        return BoundMagneticAction(
            placed_group=shifted_sg,
            momentum_space=self._k_space,
            orbital_space=shifted_orb,
            tr_unitary=tr_new,
            check_tr=self._check_tr,
            tr_tol=self._tr_tol_override,
            canonicalize_section=use_canon,
            device=self._device_arg,
        )

    def k_permutation(
        self, element: int | MagneticPointElement | MagneticOpr | PointGroupElement
    ) -> np.ndarray:
        """Return read-only index map ``k_perm`` with ``k[k_perm[i]] == [m · k[i]]``."""
        return self._k_perms[self._resolve_idx(element)]

    def g_wrap(
        self, element: int | MagneticPointElement | MagneticOpr | PointGroupElement
    ) -> np.ndarray:
        """Return read-only integer wrap vectors ``G_m(k) = m·k - [m·k]``."""
        return self._g_wraps[self._resolve_idx(element)]

    def local_matrix(
        self, element: int | MagneticPointElement | MagneticOpr | PointGroupElement
    ) -> Tensor[Any]:
        """Return the ``(N_orb, N_orb)`` constant matrix :math:`L_m = U_\\Theta^{\\epsilon_m} D(g, \\Gamma)^{*\\epsilon_m}`."""
        idx = self._resolve_idx(element)
        return Tensor(
            data=self._local_mats[idx].clone(),
            dims=(self._orb_space, self._orb_space),
        )

    # Diagonal-phase factorized applications (no dense (chunk, N_orb, N_orb) sewing allocated)
    def _left_right_phases(
        self, idx: int, k_idx_t: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        need_c = self._has_c_phase
        need_w = self._has_w_phase[idx]
        if not need_c and not need_w:
            return None, None
        q_dst = self._q_mesh_t[
            torch.as_tensor(self._k_perms[idx], device=self._device)[k_idx_t]
        ]
        lp = (
            torch.exp(2j * math.pi * torch.matmul(q_dst, self._c_shifts_t.T))
            if need_c
            else None
        )
        rp = (
            torch.exp(-2j * math.pi * torch.matmul(q_dst, self._w_shifts_t[idx].T))
            if need_w
            else None
        )
        return lp, rp

    def _apply_u_left(
        self, idx: int, k_idx_t: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        local = self._local_mats[idx]
        lp, rp = self._left_right_phases(idx, k_idx_t)
        x_in = rp.unsqueeze(-1) * x if rp is not None else x
        out = torch.matmul(local.unsqueeze(0), x_in)
        return lp.unsqueeze(-1) * out if lp is not None else out

    def _apply_uh_left(
        self, idx: int, k_idx_t: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        local_h = self._local_mats[idx].mH
        lp, rp = self._left_right_phases(idx, k_idx_t)
        x_in = lp.conj().unsqueeze(-1) * x if lp is not None else x
        out = torch.matmul(local_h.unsqueeze(0), x_in)
        return rp.conj().unsqueeze(-1) * out if rp is not None else out

    def _apply_u_sandwich(
        self, idx: int, k_idx_t: torch.Tensor, h: torch.Tensor
    ) -> torch.Tensor:
        local = self._local_mats[idx]
        lp, rp = self._left_right_phases(idx, k_idx_t)
        scaled = rp.unsqueeze(-1) * h * rp.conj().unsqueeze(1) if rp is not None else h
        mid = torch.matmul(
            torch.matmul(local.unsqueeze(0), scaled), local.mH.unsqueeze(0)
        )
        return (
            lp.unsqueeze(-1) * mid * lp.conj().unsqueeze(1) if lp is not None else mid
        )

    def _apply_uh_sandwich(
        self, idx: int, k_idx_t: torch.Tensor, h: torch.Tensor
    ) -> torch.Tensor:
        local = self._local_mats[idx]
        lp, rp = self._left_right_phases(idx, k_idx_t)
        scaled = lp.conj().unsqueeze(-1) * h * lp.unsqueeze(1) if lp is not None else h
        mid = torch.matmul(
            torch.matmul(local.mH.unsqueeze(0), scaled), local.unsqueeze(0)
        )
        return (
            rp.conj().unsqueeze(-1) * mid * rp.unsqueeze(1) if rp is not None else mid
        )

    # On-demand sewing and factor system
    def sewing(
        self,
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        k_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
        convention: SewingConvention = "type_ii",
        representative: RepresentativeMode = "active",
        dtype: torch.dtype | None = None,
    ) -> Tensor[Any]:
        """Compute Bloch sewing matrices on demand for selected ``k_indices``."""
        if convention not in ("type_ii", "type_i"):
            raise ValueError(
                f"Unknown sewing convention {convention!r}; expected 'type_ii' or 'type_i'."
            )
        if representative not in ("active", "canonical", "raw"):
            raise ValueError(
                f"Unknown representative {representative!r}; expected 'active', 'canonical', or 'raw'."
            )
        if dtype is None:
            out_dtype = torch.complex128
        else:
            if not isinstance(dtype, torch.dtype):
                raise TypeError(
                    f"dtype must be a torch.dtype or None, got {type(dtype).__name__}."
                )
            if not dtype.is_complex:
                raise ValueError(
                    f"sewing requires a complex dtype to preserve phase information, got {dtype}."
                )
            out_dtype = dtype
        idx = self._resolve_idx(element, representative=representative)
        k_idx = _validate_k_indices(k_indices, self._n_k)
        k_dim = _index_space_for_k(k_idx, self._n_k, self._k_space)
        if k_idx.size == 0 or self._n_orb == 0:
            return Tensor(
                data=torch.empty(
                    (int(k_idx.size), self._n_orb, self._n_orb),
                    dtype=out_dtype,
                    device=self._device,
                ),
                dims=(k_dim, self._orb_space, self._orb_space),
            )
        k_idx_t = torch.from_numpy(k_idx).to(device=self._device, dtype=torch.long)
        if convention == "type_ii":
            q_dst = self._q_mesh_t[
                torch.as_tensor(self._k_perms[idx], device=self._device)[k_idx_t]
            ]
            raw = self._sewing_type_ii_at_q(idx, q_dst)
        else:
            local = self._local_mats[idx]
            m_k_t = torch.from_numpy(self._m_k_float[idx]).to(
                device=self._device, dtype=torch.float64
            )
            tau_t = torch.from_numpy(self._tau_dir_float[idx]).to(
                device=self._device, dtype=torch.float64
            )
            q_unwrapped = torch.matmul(self._q_mesh_t[k_idx_t], m_k_t.T)
            tau_phase = torch.exp(-2j * math.pi * torch.matmul(q_unwrapped, tau_t))
            raw = local.unsqueeze(0) * tau_phase.view(-1, 1, 1)
            if self._has_offsets:
                g_t = torch.from_numpy(self._g_wraps[idx][k_idx].astype(np.float64)).to(
                    device=self._device, dtype=torch.float64
                )
                v_g = torch.exp(2j * math.pi * torch.matmul(g_t, self._r_orb_t.T))
                raw = v_g.unsqueeze(-1) * raw
        rep_phase = self._representative_delta_phase(idx, k_idx_t, representative)
        if rep_phase is not None:
            raw = raw * rep_phase.view(-1, 1, 1)
        return Tensor(
            data=cast_and_require_finite(
                raw, device=self._device, dtype=out_dtype, label="sewing output"
            ),
            dims=(k_dim, self._orb_space, self._orb_space),
        )

    def factor_system(
        self,
        left: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        right: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        k_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
        representative: RepresentativeMode = "active",
    ) -> Tensor[Any]:
        r"""Return :math:`\Omega(m_1, m_2; q) = \alpha_{12} e^{-2\pi i (m_1 m_2 \cdot q)^T L(m_1, m_2)}`."""
        if representative not in ("active", "canonical", "raw"):
            raise ValueError(
                f"Unknown representative {representative!r}; expected 'active', 'canonical', or 'raw'."
            )
        i = self._resolve_idx(left, representative=representative)
        j = self._resolve_idx(right, representative=representative)
        ij = int(self._mul_table[i, j])
        k_idx = _validate_k_indices(k_indices, self._n_k)
        k_dim = _index_space_for_k(k_idx, self._n_k, self._k_space)
        if k_idx.size == 0:
            return Tensor(
                data=torch.empty((0,), dtype=torch.complex128, device=self._device),
                dims=(k_dim,),
            )
        k_idx_t = torch.from_numpy(k_idx).to(device=self._device, dtype=torch.long)
        q_12 = self._q_mesh_t[
            torch.as_tensor(self._k_perms[ij], device=self._device)[k_idx_t]
        ]
        if representative == "active":
            n_l = self._n_l_table_t[i, j]
        elif representative == "canonical":
            n_l = self._n_l_table_canon_t[i, j]
        else:
            n_l = self._n_l_table_raw_t[i, j]
        phase = torch.exp(-2j * math.pi * torch.matmul(q_12, n_l))
        omega = self._alpha_table_t[i, j] * phase
        return Tensor(data=omega, dims=(k_dim,))

    def verify_twisted_cocycle(
        self,
        *,
        k_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
        check_sewing: bool = True,
        representative: RepresentativeMode = "active",
        tol: float | None = None,
        raise_on_fail: bool = True,
        chunk_k: int | None = None,
    ) -> float:
        r"""Exhaustively verify the twisted 2-cocycle condition on all triples :math:`(g, h, l)`."""
        if representative not in ("active", "canonical", "raw"):
            raise ValueError(
                f"Unknown representative {representative!r}; expected 'active', 'canonical', or 'raw'."
            )
        if tol is None:
            tol_f = (
                1e-10
                if self._tr_input_dtype in (torch.float64, torch.complex128)
                else max(
                    1e-10,
                    4.0
                    * default_normalized_symmetry_tol(
                        self._tr_input_dtype, rank=self._n_orb
                    ),
                )
            )
        else:
            tol_f = validate_nonneg_finite(tol, "tol")
        chunk = _validate_chunk_k(chunk_k)
        k_idx = _validate_k_indices(k_indices, self._n_k)
        order = self._space_group.order
        step = int(k_idx.size) if (chunk is None or k_idx.size == 0) else chunk
        max_err = 0.0
        scale = math.sqrt(float(max(self._n_orb, 1)))

        for k0 in range(0, int(k_idx.size), step):
            k_sub = k_idx[k0 : min(k0 + step, int(k_idx.size))]
            if check_sewing and self._n_orb > 0:
                u_cache = [
                    self.sewing(
                        m,
                        k_indices=k_sub,
                        convention="type_ii",
                        representative=representative,
                    ).data
                    for m in range(order)
                ]
                for i in range(order):
                    eps_i = self._operations[i].antiunitary
                    for j in range(order):
                        ij = int(self._mul_table[i, j])
                        k_j = self._k_perms[j][k_sub]
                        u_i_at_jk = self.sewing(
                            i,
                            k_indices=k_j,
                            convention="type_ii",
                            representative=representative,
                        ).data
                        u_j = u_cache[j]
                        lhs = torch.matmul(u_i_at_jk, u_j.conj() if eps_i else u_j)
                        omega = self.factor_system(
                            i, j, k_indices=k_sub, representative=representative
                        ).data
                        rhs = omega.view(-1, 1, 1) * u_cache[ij]
                        err = (
                            float(
                                torch.linalg.matrix_norm(lhs - rhs, ord="fro")
                                .amax()
                                .item()
                            )
                            / scale
                        )
                        max_err = safe_max_float(
                            max_err, err, label="verify_twisted_cocycle"
                        )

            # All |G/T|^3 cocycle triples:
            # Omega(g, h; l·k) * Omega(gh, l; k) == Omega(h, l; k)^{*eps_g} * Omega(g, hl; k).
            for g in range(order):
                eps_g = self._operations[g].antiunitary
                for h in range(order):
                    gh = int(self._mul_table[g, h])
                    for l_idx in range(order):
                        hl = int(self._mul_table[h, l_idx])
                        k_l = self._k_perms[l_idx][k_sub]
                        om_gh_lk = self.factor_system(
                            g, h, k_indices=k_l, representative=representative
                        ).data
                        om_gh_l = self.factor_system(
                            gh, l_idx, k_indices=k_sub, representative=representative
                        ).data
                        om_h_l = self.factor_system(
                            h, l_idx, k_indices=k_sub, representative=representative
                        ).data
                        om_g_hl = self.factor_system(
                            g, hl, k_indices=k_sub, representative=representative
                        ).data
                        lhs_c = om_gh_lk * om_gh_l
                        rhs_c = (om_h_l.conj() if eps_g else om_h_l) * om_g_hl
                        c_err = float((lhs_c - rhs_c).abs().amax().item())
                        max_err = safe_max_float(
                            max_err, c_err, label="verify_twisted_cocycle"
                        )

        if raise_on_fail and (not math.isfinite(max_err) or max_err > tol_f):
            raise ValueError(
                f"Twisted 2-cocycle check failed (max residual={max_err:.3e} > tol={tol_f:.3e})."
            )
        return max_err

    # Alignment helpers for operators & frames
    def _align_operator(
        self, operator: Tensor[Any], fn_name: str
    ) -> tuple[Tensor[Any], bool]:
        if operator.rank() != 3:
            raise ValueError(
                f"{fn_name} requires a rank-3 operator (K, H, H), got rank {operator.rank()}."
            )
        out = operator
        if out.dims[0] != self._k_space:
            out = out.align(0, self._k_space)
        if out.dims[1] != self._orb_space:
            out = out.align(1, self._orb_space)
        if out.dims[2] != self._orb_space:
            out = out.align(2, self._orb_space)
        if out.data.shape != (self._n_k, self._n_orb, self._n_orb):
            raise ValueError(
                f"{fn_name} expected operator shape {(self._n_k, self._n_orb, self._n_orb)}, "
                f"got {tuple(out.data.shape)}."
            )
        return out, (out is not operator)

    def _align_frame(self, frame: Tensor[Any], fn_name: str) -> tuple[Tensor[Any], Any]:
        if frame.rank() != 3:
            raise ValueError(
                f"{fn_name} requires a rank-3 frame (K, H, band), got rank {frame.rank()}."
            )
        out = frame
        if out.dims[0] != self._k_space:
            out = out.align(0, self._k_space)
        if out.dims[1] != self._orb_space:
            out = out.align(1, self._orb_space)
        if out.data.shape[0] != self._n_k or out.data.shape[1] != self._n_orb:
            raise ValueError(
                f"{fn_name} expected leading frame shape {(self._n_k, self._n_orb)}, "
                f"got {tuple(out.data.shape[:2])}."
            )
        return out, out.dims[2]

    # Operator APIs
    def apply_operator(
        self,
        operator: Tensor[Any],
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        chunk_k: int | None = None,
    ) -> Tensor[Any]:
        r"""Apply forward action :math:`(\mathcal{A}_m H)([m\cdot q]) = U_m(q) H(q)^{*\epsilon_m} U_m(q)^\dagger`."""
        chunk = _validate_chunk_k(chunk_k)
        idx = self._resolve_idx(element)
        op_al, _ = self._align_operator(operator, "apply_operator")
        require_finite_tensor(op_al.data, "operator")
        orig_dtype = op_al.data.dtype
        h_all = op_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(h_all, "operator")
        if self._n_k == 0:
            out = torch.empty_like(h_all)
        else:
            step = self._n_k if chunk is None else chunk
            eps = self._operations[idx].antiunitary
            k_perm = self._k_perms[idx]
            inv_perm_t = torch.as_tensor(
                np.argsort(k_perm), device=self._device, dtype=torch.long
            )
            out_chunks: list[torch.Tensor] = []
            for k0 in range(0, self._n_k, step):
                k1 = min(k0 + step, self._n_k)
                k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
                h_src = h_all[k0:k1].conj() if eps else h_all[k0:k1]
                out_chunks.append(self._apply_u_sandwich(idx, k_idx_t, h_src))
            out = torch.cat(out_chunks, dim=0)[inv_perm_t]
        require_finite_tensor(out, "apply_operator output")
        return Tensor(
            data=cast_and_require_finite(
                out,
                device=op_al.data.device,
                dtype=_output_complex_dtype(orig_dtype),
                label="apply_operator output",
            ),
            dims=(self._k_space, self._orb_space, self._orb_space),
        )

    def pullback_operator(
        self,
        operator: Tensor[Any],
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        chunk_k: int | None = None,
    ) -> Tensor[Any]:
        r"""Apply pullback :math:`(\mathcal{A}_m^{-1} H)(q) = (U_m(q)^\dagger H([m\cdot q]) U_m(q))^{*\epsilon_m}`."""
        chunk = _validate_chunk_k(chunk_k)
        idx = self._resolve_idx(element)
        op_al, _ = self._align_operator(operator, "pullback_operator")
        require_finite_tensor(op_al.data, "operator")
        orig_dtype = op_al.data.dtype
        h_all = op_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(h_all, "operator")
        if self._n_k == 0:
            out = torch.empty_like(h_all)
        else:
            step = self._n_k if chunk is None else chunk
            eps = self._operations[idx].antiunitary
            k_perm = self._k_perms[idx]
            out_chunks: list[torch.Tensor] = []
            for k0 in range(0, self._n_k, step):
                k1 = min(k0 + step, self._n_k)
                k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
                dst_t = torch.as_tensor(
                    k_perm[k0:k1], device=self._device, dtype=torch.long
                )
                mid = self._apply_uh_sandwich(idx, k_idx_t, h_all[dst_t])
                out_chunks.append(mid.conj() if eps else mid)
            out = torch.cat(out_chunks, dim=0)
        require_finite_tensor(out, "pullback_operator output")
        return Tensor(
            data=cast_and_require_finite(
                out,
                device=op_al.data.device,
                dtype=_output_complex_dtype(orig_dtype),
                label="pullback_operator output",
            ),
            dims=(self._k_space, self._orb_space, self._orb_space),
        )

    def operator_residual(
        self,
        operator: Tensor[Any],
        *,
        element: int
        | MagneticPointElement
        | MagneticOpr
        | PointGroupElement
        | None = None,
        chunk_k: int | None = None,
    ) -> float:
        r"""Max relative residual :math:`\max_m \|\mathcal{A}_m^{-1} H - H\|_F / \|H\|_F`."""
        chunk = _validate_chunk_k(chunk_k)
        op_al, _ = self._align_operator(operator, "operator_residual")
        require_finite_tensor(op_al.data, "operator")
        if op_al.data.numel() == 0:
            return 0.0
        h_all = op_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(h_all, "operator")
        max_abs = max_component_abs(h_all)
        if not math.isfinite(max_abs):
            raise ValueError("operator contains non-finite entries.")
        if max_abs == 0.0:
            return 0.0
        h_scaled = div_real_scalar(h_all, max_abs)
        base = float(torch.linalg.vector_norm(h_scaled).item())
        if not math.isfinite(base) or base == 0.0:
            raise ValueError("operator has invalid Frobenius norm.")
        indices = (
            (self._resolve_idx(element),)
            if element is not None
            else tuple(range(self._space_group.order))
        )
        step = self._n_k if (chunk is None or self._n_k == 0) else chunk
        max_res = 0.0
        for idx in indices:
            eps = self._operations[idx].antiunitary
            k_perm = self._k_perms[idx]
            sq_sum = 0.0
            for k0 in range(0, self._n_k, step):
                k1 = min(k0 + step, self._n_k)
                k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
                dst_t = torch.as_tensor(
                    k_perm[k0:k1], device=self._device, dtype=torch.long
                )
                mid = self._apply_uh_sandwich(idx, k_idx_t, h_scaled[dst_t])
                pb = mid.conj() if eps else mid
                diff = pb - h_scaled[k0:k1]
                chunk_sq = float((diff.real.square() + diff.imag.square()).sum().item())
                if not math.isfinite(chunk_sq):
                    raise ValueError(
                        "operator_residual encountered non-finite intermediate values."
                    )
                sq_sum += chunk_sq
            if not math.isfinite(sq_sum):
                raise ValueError(
                    "operator_residual encountered non-finite norm accumulation."
                )
            max_res = safe_max_float(
                max_res, math.sqrt(sq_sum) / base, label="operator_residual"
            )
        return max_res

    def average_operator(
        self,
        operator: Tensor[Any],
        *,
        hermitize: bool = False,
        chunk_k: int | None = None,
    ) -> Tensor[Any]:
        r"""Compute symmetrized operator :math:`\frac{1}{|M|} \sum_{m \in M} \mathcal{A}_m^{-1} H`."""
        chunk = _validate_chunk_k(chunk_k)
        op_al, _ = self._align_operator(operator, "average_operator")
        require_finite_tensor(op_al.data, "operator")
        orig_dtype = op_al.data.dtype
        h_all = op_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(h_all, "operator")
        if self._n_k == 0:
            acc = torch.empty_like(h_all)
        else:
            step = self._n_k if chunk is None else chunk
            order = self._space_group.order
            out_chunks: list[torch.Tensor] = []
            for k0 in range(0, self._n_k, step):
                k1 = min(k0 + step, self._n_k)
                k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
                chunk_acc: torch.Tensor | None = None
                for idx in range(order):
                    eps = self._operations[idx].antiunitary
                    dst_t = torch.as_tensor(
                        self._k_perms[idx][k0:k1], device=self._device, dtype=torch.long
                    )
                    mid = self._apply_uh_sandwich(idx, k_idx_t, h_all[dst_t])
                    term = mid.conj() if eps else mid
                    chunk_acc = term if chunk_acc is None else (chunk_acc + term)
                assert chunk_acc is not None
                chunk_avg = chunk_acc / float(order)
                if hermitize:
                    chunk_avg = 0.5 * (chunk_avg + chunk_avg.mH)
                out_chunks.append(chunk_avg)
            acc = torch.cat(out_chunks, dim=0)
        require_finite_tensor(acc, "averaged operator")
        return Tensor(
            data=cast_and_require_finite(
                acc,
                device=op_al.data.device,
                dtype=_output_complex_dtype(orig_dtype),
                label="averaged operator",
            ),
            dims=(self._k_space, self._orb_space, self._orb_space),
        )

    def polish_operator(
        self,
        operator: Tensor[Any],
        *,
        max_raw_residual: float | None = None,
        target_residual: float | None = None,
        hermitize: bool = True,
        chunk_k: int | None = None,
    ) -> tuple[Tensor[Any], dict[str, float]]:
        """Assert near-symmetry, average over the group, and verify roundoff residual.

        When ``max_raw_residual`` or ``target_residual`` is ``None``, defaults
        are resolved from the input/output precision (``1e-5`` and ``1e-13``
        for double precision, ``1e-5`` and ``1e-5`` for ``float32`` / ``complex64``).
        """
        max_raw_override = (
            validate_pos_finite(max_raw_residual, "max_raw_residual")
            if max_raw_residual is not None
            else None
        )
        target_override = (
            validate_pos_finite(target_residual, "target_residual")
            if target_residual is not None
            else None
        )
        op_al, _ = self._align_operator(operator, "polish_operator")
        require_finite_tensor(op_al.data, "operator")
        in_dtype = op_al.data.dtype
        out_dtype = _output_complex_dtype(in_dtype)
        eff_in_dtype = coarsest_precision_dtype((in_dtype, self._tr_input_dtype))
        eff_out_dtype = coarsest_precision_dtype((out_dtype, self._tr_input_dtype))
        max_raw_f = (
            default_polish_max_raw_residual(eff_in_dtype)
            if max_raw_override is None
            else max_raw_override
        )
        target_f = (
            default_polish_target_residual(eff_out_dtype)
            if target_override is None
            else target_override
        )
        raw_res = self.operator_residual(op_al, chunk_k=chunk_k)
        if not math.isfinite(raw_res) or raw_res >= max_raw_f:
            raise AssertionError(
                f"Operator breaks magnetic symmetry before polish "
                f"(raw={raw_res:.3e} >= max_raw_residual={max_raw_f:.3e})."
            )
        polished = self.average_operator(op_al, hermitize=hermitize, chunk_k=chunk_k)
        require_finite_tensor(polished.data, "polished operator")
        post_res = self.operator_residual(polished, chunk_k=chunk_k)
        if not math.isfinite(post_res) or post_res >= target_f:
            raise AssertionError(
                f"Symmetry polish left residual {post_res:.3e} >= target={target_f:.3e}."
            )
        pol_c = polished.data.to(torch.complex128)
        require_finite_tensor(pol_c, "polished operator")
        herm_err = 0.0
        if hermitize and pol_c.numel() > 0:
            max_abs = max_component_abs(pol_c)
            if not math.isfinite(max_abs):
                raise ValueError("polished operator contains non-finite entries.")
            if max_abs > 0.0:
                pol_s = div_real_scalar(pol_c, max_abs)
                base = float(torch.linalg.vector_norm(pol_s).item())
                if not math.isfinite(base) or base == 0.0:
                    raise ValueError("polished operator has invalid Frobenius norm.")
                diff_h = pol_s - pol_s.mH
                herm_err = float(torch.linalg.vector_norm(diff_h).item()) / base
                if not math.isfinite(herm_err):
                    raise ValueError(
                        "polish_operator encountered non-finite hermiticity residual."
                    )
        delta = (
            float(
                (pol_c - op_al.data.to(device=pol_c.device, dtype=torch.complex128))
                .abs()
                .max()
                .item()
            )
            if op_al.data.numel()
            else 0.0
        )
        if not math.isfinite(delta):
            raise ValueError("polish_operator encountered non-finite delta_max.")
        return polished, {
            "raw_residual": raw_res,
            "residual": post_res,
            "hermiticity": herm_err,
            "delta_max": delta,
        }

    # Subspace / projector APIs
    def apply_frame(
        self,
        frame: Tensor[Any],
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        chunk_k: int | None = None,
    ) -> Tensor[Any]:
        r"""Apply forward action :math:`(\mathcal{A}_m W)([m\cdot q]) = U_m(q) W(q)^{*\epsilon_m}`."""
        chunk = _validate_chunk_k(chunk_k)
        idx = self._resolve_idx(element)
        f_al, band_dim = self._align_frame(frame, "apply_frame")
        require_finite_tensor(f_al.data, "frame")
        orig_dtype = f_al.data.dtype
        w_all = f_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(w_all, "frame")
        if self._n_k == 0:
            out = torch.empty_like(w_all)
        else:
            step = self._n_k if chunk is None else chunk
            eps = self._operations[idx].antiunitary
            k_perm = self._k_perms[idx]
            inv_perm_t = torch.as_tensor(
                np.argsort(k_perm), device=self._device, dtype=torch.long
            )
            out_chunks: list[torch.Tensor] = []
            for k0 in range(0, self._n_k, step):
                k1 = min(k0 + step, self._n_k)
                k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
                w_src = w_all[k0:k1].conj() if eps else w_all[k0:k1]
                out_chunks.append(self._apply_u_left(idx, k_idx_t, w_src))
            out = torch.cat(out_chunks, dim=0)[inv_perm_t]
        require_finite_tensor(out, "apply_frame output")
        return Tensor(
            data=cast_and_require_finite(
                out,
                device=f_al.data.device,
                dtype=_output_complex_dtype(orig_dtype),
                label="apply_frame output",
            ),
            dims=(self._k_space, self._orb_space, band_dim),
        )

    def subspace_residual(
        self,
        frame: Tensor[Any],
        *,
        element: int
        | MagneticPointElement
        | MagneticOpr
        | PointGroupElement
        | None = None,
        reduction: Literal["none", "max", "mean", "rms"] = "max",
        chunk_k: int | None = None,
        check_orthonormal: bool = True,
        orthonormality_tol: float | None = None,
    ) -> Tensor[Any] | float:
        r"""Measure unnormalized Frobenius projector distance :math:`\|g P g^{-1} - P\|_F` without materializing :math:`P`.

        Matches :func:`qten.linalg.projector_distance` directly: for rank-:math:`r`
        orthonormal frames, returns :math:`\sqrt{2(r - \|W^\dagger \mathcal{A}_g W\|_F^2)} \in [0, \sqrt{2r}]`.
        For the dimensionless normalized subspace error divided by :math:`\sqrt{2r}`,
        use :func:`qten.pointgroups.point_group_subspace_error`.
        """
        if reduction not in ("none", "max", "mean", "rms"):
            raise ValueError(
                f"Unknown reduction {reduction!r}; expected 'none', 'max', 'mean', or 'rms'."
            )
        ortho_override = (
            validate_nonneg_finite(orthonormality_tol, "orthonormality_tol")
            if orthonormality_tol is not None
            else None
        )
        f_al, _band_dim = self._align_frame(frame, "subspace_residual")
        require_finite_tensor(f_al.data, "frame")
        ortho_tol_f = (
            default_frobenius_orthonormality_tol(
                f_al.data.dtype, rank=int(f_al.data.shape[-1])
            )
            if (check_orthonormal and ortho_override is None)
            else (0.0 if ortho_override is None else ortho_override)
        )
        indices = (
            (self._resolve_idx(element),)
            if element is not None
            else tuple(range(self._space_group.order))
        )
        per_k_max = torch.zeros((self._n_k,), dtype=torch.float64, device=self._device)
        for idx in indices:
            applied = self.apply_frame(f_al, idx, chunk_k=chunk_k)
            dist = projector_distance(
                applied,
                f_al,
                reduction="none",
                chunk_k=chunk_k,
                check_orthonormal=check_orthonormal,
                orthonormality_tol=ortho_tol_f,
            )
            assert isinstance(dist, Tensor)
            require_finite_tensor(dist.data, "subspace_residual")
            per_k_max = torch.maximum(per_k_max, dist.data.to(device=self._device))
        if reduction == "none":
            return Tensor(data=per_k_max, dims=(self._k_space,))
        if self._n_k == 0:
            return 0.0
        if reduction == "max":
            val = float(per_k_max.amax().item())
        elif reduction == "mean":
            val = float(per_k_max.mean().item())
        else:
            val = math.sqrt(float(per_k_max.square().mean().item()))
        if not math.isfinite(val):
            raise ValueError(f"subspace_residual is non-finite ({val!r}).")
        return val

    def average_subspace(
        self,
        frame: Tensor[Any],
        *,
        min_gap: float = 0.1,
        chunk_k: int | None = None,
        check_orthonormal: bool = True,
        orthonormality_tol: float | None = None,
    ) -> Tensor[Any]:
        r"""Average subspace projectors in chunks and extract the leading rank-:math:`r` frame.

        Raises ``ValueError`` if ``r > n_orb`` or if the spectral gap
        :math:`\lambda_{N-r} - \lambda_{N-r-1}` of the averaged projector is at
        or below ``max(min_gap, 1e-12)``.
        """
        chunk = _validate_chunk_k(chunk_k)
        min_gap_f = validate_nonneg_finite(min_gap, "min_gap")
        ortho_override = (
            validate_nonneg_finite(orthonormality_tol, "orthonormality_tol")
            if orthonormality_tol is not None
            else None
        )
        gap_thresh = max(min_gap_f, 1e-12)
        f_al, band_dim = self._align_frame(frame, "average_subspace")
        require_finite_tensor(f_al.data, "frame")
        orig_dtype = f_al.data.dtype
        w_all = f_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(w_all, "frame")
        r = int(w_all.shape[-1])
        if r > self._n_orb:
            raise ValueError(
                f"average_subspace cannot extract a rank-{r} subspace from orbital dimension {self._n_orb}."
            )
        if self._n_k == 0 or r == 0:
            return Tensor(
                data=cast_and_require_finite(
                    w_all,
                    device=f_al.data.device,
                    dtype=_output_complex_dtype(orig_dtype),
                    label="averaged subspace",
                ),
                dims=(self._k_space, self._orb_space, band_dim),
            )
        if check_orthonormal:
            ortho_tol_f = (
                default_frobenius_orthonormality_tol(orig_dtype, rank=r)
                if ortho_override is None
                else ortho_override
            )
            w_all = _maybe_polar_orthonormalize_frames(
                w_all, tol=ortho_tol_f, label="frame"
            )

        out = torch.empty_like(w_all)
        step = self._n_k if chunk is None else chunk
        order = self._space_group.order
        for k0 in range(0, self._n_k, step):
            k1 = min(k0 + step, self._n_k)
            c = k1 - k0
            k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
            p_bar = torch.zeros(
                (c, self._n_orb, self._n_orb),
                dtype=torch.complex128,
                device=self._device,
            )
            for idx in range(order):
                eps = self._operations[idx].antiunitary
                dst_t = torch.as_tensor(
                    self._k_perms[idx][k0:k1], device=self._device, dtype=torch.long
                )
                w_dst = w_all[dst_t]
                v_m = self._apply_uh_left(idx, k_idx_t, w_dst)
                if eps:
                    v_m = v_m.conj()
                p_bar = p_bar + torch.matmul(v_m, v_m.mH)
            p_bar = p_bar / float(order)
            p_bar = 0.5 * (p_bar + p_bar.mH)
            require_finite_tensor(p_bar, "averaged subspace projector")
            evals, evecs = batched_cpu_linalg(torch.linalg.eigh, p_bar)
            if r < self._n_orb:
                gap = float((evals[:, -r] - evals[:, -r - 1]).amin().item())
                if not math.isfinite(gap) or gap <= gap_thresh:
                    raise ValueError(
                        f"Averaged subspace projector is gapless or ambiguous "
                        f"(min gap {gap:.3e} <= threshold {gap_thresh:.3e})."
                    )
            out[k0:k1] = evecs[:, :, -r:]
        return Tensor(
            data=cast_and_require_finite(
                out,
                device=f_al.data.device,
                dtype=_output_complex_dtype(orig_dtype),
                label="averaged subspace",
            ),
            dims=(self._k_space, self._orb_space, band_dim),
        )

    # Frame covariance APIs
    def induced_sewing(
        self,
        frame: Tensor[Any],
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        chunk_k: int | None = None,
        check_orthonormal: bool = True,
        orthonormality_tol: float | None = None,
    ) -> Tensor[Any]:
        r"""Compute induced frame sewing :math:`D_m(q) = W([m\cdot q])^\dagger U_m(q) W(q)^{*\epsilon_m}`."""
        chunk = _validate_chunk_k(chunk_k)
        ortho_override = (
            validate_nonneg_finite(orthonormality_tol, "orthonormality_tol")
            if orthonormality_tol is not None
            else None
        )
        idx = self._resolve_idx(element)
        f_al, band_dim = self._align_frame(frame, "induced_sewing")
        require_finite_tensor(f_al.data, "frame")
        orig_dtype = f_al.data.dtype
        w_all = f_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(w_all, "frame")
        r = int(w_all.shape[-1])
        if check_orthonormal:
            ortho_tol_f = (
                default_frobenius_orthonormality_tol(orig_dtype, rank=r)
                if ortho_override is None
                else ortho_override
            )
            w_all = _maybe_polar_orthonormalize_frames(
                w_all, tol=ortho_tol_f, label="frame"
            )
        if self._n_k == 0:
            out = torch.empty((0, r, r), dtype=torch.complex128, device=self._device)
        else:
            step = self._n_k if chunk is None else chunk
            eps = self._operations[idx].antiunitary
            k_perm = self._k_perms[idx]
            out_chunks: list[torch.Tensor] = []
            for k0 in range(0, self._n_k, step):
                k1 = min(k0 + step, self._n_k)
                k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
                w_src = w_all[k0:k1].conj() if eps else w_all[k0:k1]
                uw = self._apply_u_left(idx, k_idx_t, w_src)
                dst_t = torch.as_tensor(
                    k_perm[k0:k1], device=self._device, dtype=torch.long
                )
                out_chunks.append(torch.matmul(w_all[dst_t].mH, uw))
            out = torch.cat(out_chunks, dim=0)
        require_finite_tensor(out, "induced_sewing output")
        return Tensor(
            data=cast_and_require_finite(
                out,
                device=f_al.data.device,
                dtype=_output_complex_dtype(orig_dtype),
                label="induced_sewing output",
            ),
            dims=(self._k_space, band_dim, band_dim),
        )

    def _resolve_sewing_map(
        self,
        sewing_map: Mapping[Any, Tensor[Any]] | Sequence[Tensor[Any]],
        *,
        target_band_space: Any | None = None,
    ) -> tuple[list[torch.Tensor], torch.dtype]:
        order = self._space_group.order
        resolved: list[Tensor[Any] | None] = [None] * order
        if isinstance(sewing_map, Mapping):
            for key, val in sewing_map.items():
                idx = self._resolve_idx(key)
                if resolved[idx] is not None:
                    raise ValueError(
                        f"Duplicate sewing entry for group element #{idx}."
                    )
                resolved[idx] = val
        else:
            if len(sewing_map) != order:
                raise ValueError(
                    f"sewing_map length {len(sewing_map)} does not match group order {order}."
                )
            for idx, val in enumerate(sewing_map):
                resolved[idx] = val
        if any(item is None for item in resolved):
            missing = [i for i, item in enumerate(resolved) if item is None]
            raise ValueError(
                f"sewing_map is missing entries for element indices {missing}."
            )

        tensors: list[torch.Tensor] = []
        raw_dtypes: list[torch.dtype] = []
        ref_band: Any = target_band_space
        ref_r: int | None = (
            int(target_band_space.dim) if target_band_space is not None else None
        )
        for idx, item in enumerate(resolved):
            assert item is not None
            if item.rank() != 3:
                raise ValueError(
                    f"sewing_map[{idx}] must be rank-3 (K, band, band), got rank {item.rank()}."
                )
            t_al = (
                item.align(0, self._k_space) if item.dims[0] != self._k_space else item
            )
            if ref_band is None:
                ref_band = t_al.dims[1]
                ref_r = int(t_al.data.shape[1])
            if t_al.dims[1] != ref_band:
                try:
                    t_al = t_al.align(1, ref_band)
                except Exception as exc:
                    raise ValueError(
                        f"sewing_map[{idx}] row band space is incompatible with target band space."
                    ) from exc
            if t_al.dims[2] != ref_band:
                try:
                    t_al = t_al.align(2, ref_band)
                except Exception as exc:
                    raise ValueError(
                        f"sewing_map[{idx}] column band space is incompatible with target band space."
                    ) from exc
            if t_al.data.shape != (self._n_k, ref_r, ref_r):
                raise ValueError(
                    f"sewing_map[{idx}] shape {tuple(t_al.data.shape)} does not match "
                    f"expected {(self._n_k, ref_r, ref_r)}."
                )
            require_finite_tensor(t_al.data, f"sewing_map[{idx}]")
            raw_dtypes.append(t_al.data.dtype)
            t_c = t_al.data.to(device=self._device, dtype=torch.complex128)
            require_finite_tensor(t_c, f"sewing_map[{idx}]")
            tensors.append(t_c)
        return tensors, coarsest_precision_dtype(raw_dtypes)

    def _validate_resolved_sewing(
        self,
        mats: list[torch.Tensor],
        *,
        tol: float,
        chunk: int | None,
    ) -> float:
        tol_f = validate_unit_interval_tol(tol, "tol", upper_exclusive=1.0)
        order = self._space_group.order
        r = int(mats[0].shape[-1])
        for idx, d_m in enumerate(mats):
            require_finite_tensor(d_m, f"sewing_map[{idx}]")
        if self._n_k == 0 or r == 0:
            return 0.0
        scale = math.sqrt(float(r))
        eye_r = torch.eye(r, dtype=torch.complex128, device=self._device).unsqueeze(0)
        max_err = 0.0
        step = self._n_k if chunk is None else chunk

        with torch.no_grad():
            for idx, d_m in enumerate(mats):
                for k0 in range(0, self._n_k, step):
                    k1 = min(k0 + step, self._n_k)
                    dc = d_m[k0:k1]
                    u_err = (
                        float(
                            torch.linalg.matrix_norm(dc.mH @ dc - eye_r, ord="fro")
                            .amax()
                            .item()
                        )
                        / scale
                    )
                    if not math.isfinite(u_err) or u_err > tol_f:
                        raise ValueError(
                            f"Frame sewing for element #{idx} is not unitary "
                            f"(max residual={u_err:.3e} > tol={tol_f:.3e})."
                        )
                    max_err = safe_max_float(
                        max_err, u_err, label="validate_frame_sewing"
                    )

            for i in range(order):
                eps_i = self._operations[i].antiunitary
                for j in range(order):
                    ij = int(self._mul_table[i, j])
                    k_perm_j = self._k_perms[j]
                    for k0 in range(0, self._n_k, step):
                        k1 = min(k0 + step, self._n_k)
                        k_sub = np.arange(k0, k1, dtype=np.int64)
                        dst_j = torch.as_tensor(
                            k_perm_j[k0:k1], device=self._device, dtype=torch.long
                        )
                        d_i_at_jk = mats[i][dst_j]
                        d_j = mats[j][k0:k1]
                        lhs = torch.matmul(d_i_at_jk, d_j.conj() if eps_i else d_j)
                        omega = self.factor_system(i, j, k_indices=k_sub).data
                        rhs = omega.view(-1, 1, 1) * mats[ij][k0:k1]
                        err = (
                            float(
                                torch.linalg.matrix_norm(lhs - rhs, ord="fro")
                                .amax()
                                .item()
                            )
                            / scale
                        )
                        if not math.isfinite(err) or err > tol_f:
                            raise ValueError(
                                f"Prescribed frame sewing violates factor system Omega for pair ({i}, {j}) "
                                f"(max residual={err:.3e} > tol={tol_f:.3e})."
                            )
                        max_err = safe_max_float(
                            max_err, err, label="validate_frame_sewing"
                        )
        return max_err

    def validate_frame_sewing(
        self,
        sewing_map: Mapping[Any, Tensor[Any]] | Sequence[Tensor[Any]],
        *,
        target_band_space: Any | None = None,
        tol: float | None = None,
        chunk_k: int | None = None,
    ) -> float:
        r"""Validate unitarity and exact :math:`\Omega` compatibility of prescribed frame sewing."""
        chunk = _validate_chunk_k(chunk_k)
        tol_override = (
            validate_unit_interval_tol(tol, "tol", upper_exclusive=1.0)
            if tol is not None
            else None
        )
        mats, sewing_dtype = self._resolve_sewing_map(
            sewing_map, target_band_space=target_band_space
        )
        tol_f = (
            default_normalized_symmetry_tol(
                coarsest_precision_dtype((sewing_dtype, self._tr_input_dtype)),
                rank=int(mats[0].shape[-1]),
            )
            if tol_override is None
            else tol_override
        )
        return self._validate_resolved_sewing(mats, tol=tol_f, chunk=chunk)

    def frame_residual(
        self,
        frame: Tensor[Any],
        sewing_map: Mapping[Any, Tensor[Any]] | Sequence[Tensor[Any]],
        *,
        element: int
        | MagneticPointElement
        | MagneticOpr
        | PointGroupElement
        | None = None,
        validate_sewing: bool = True,
        sewing_tol: float | None = None,
        chunk_k: int | None = None,
    ) -> float:
        r"""Max covariance residual :math:`\|U_m(q) W(q)^{*\epsilon_m} - W([m\cdot q]) D_m(q)\|_F / \sqrt{r}`."""
        chunk = _validate_chunk_k(chunk_k)
        sewing_tol_override = (
            validate_unit_interval_tol(sewing_tol, "sewing_tol", upper_exclusive=1.0)
            if sewing_tol is not None
            else None
        )
        f_al, band_dim = self._align_frame(frame, "frame_residual")
        require_finite_tensor(f_al.data, "frame")
        mats, sewing_dtype = self._resolve_sewing_map(
            sewing_map, target_band_space=band_dim
        )
        if validate_sewing:
            tol_f = (
                default_normalized_symmetry_tol(
                    coarsest_precision_dtype((sewing_dtype, self._tr_input_dtype)),
                    rank=int(mats[0].shape[-1]),
                )
                if sewing_tol_override is None
                else sewing_tol_override
            )
            self._validate_resolved_sewing(mats, tol=tol_f, chunk=chunk)
        w_all = f_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(w_all, "frame")
        r = int(w_all.shape[-1])
        if self._n_k == 0 or r == 0:
            return 0.0
        if int(mats[0].shape[-1]) != r:
            raise ValueError(
                f"sewing_map rank {int(mats[0].shape[-1])} does not match frame rank {r}."
            )
        indices = (
            (self._resolve_idx(element),)
            if element is not None
            else tuple(range(self._space_group.order))
        )
        scale = math.sqrt(float(r))
        step = self._n_k if chunk is None else chunk
        max_res = 0.0
        for idx in indices:
            eps = self._operations[idx].antiunitary
            k_perm = self._k_perms[idx]
            d_m = mats[idx]
            for k0 in range(0, self._n_k, step):
                k1 = min(k0 + step, self._n_k)
                k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
                w_src = w_all[k0:k1].conj() if eps else w_all[k0:k1]
                lhs = self._apply_u_left(idx, k_idx_t, w_src)
                dst_t = torch.as_tensor(
                    k_perm[k0:k1], device=self._device, dtype=torch.long
                )
                rhs = torch.matmul(w_all[dst_t], d_m[k0:k1])
                err = (
                    float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").amax().item())
                    / scale
                )
                max_res = safe_max_float(max_res, err, label="frame_residual")
        return max_res

    def average_frame(
        self,
        frame: Tensor[Any],
        sewing_map: Mapping[Any, Tensor[Any]] | Sequence[Tensor[Any]],
        *,
        orthonormalize: bool = False,
        check_rank: bool = True,
        min_sv: float = 1e-6,
        validate_sewing: bool = True,
        sewing_tol: float | None = None,
        chunk_k: int | None = None,
    ) -> Tensor[Any]:
        r"""Average a frame under compatible sewing: :math:`\frac{1}{|M|} \sum_m (U_m(q)^\dagger W([m\cdot q]) D_m(q))^{*\epsilon_m}`.

        When ``orthonormalize=False``, returns the unnormalized group average
        and still rejects wide matrices (``r > n_orb``) or numerical rank
        collapse unless ``check_rank=False``. When ``orthonormalize=True``,
        applies degeneracy-safe differentiable polar orthonormalization
        (first-order autograd supported; ``create_graph=True`` raises
        ``NotImplementedError``).
        """
        chunk = _validate_chunk_k(chunk_k)
        sewing_tol_override = (
            validate_unit_interval_tol(sewing_tol, "sewing_tol", upper_exclusive=1.0)
            if sewing_tol is not None
            else None
        )
        min_sv_f = validate_nonneg_finite(min_sv, "min_sv")
        f_al, band_dim = self._align_frame(frame, "average_frame")
        require_finite_tensor(f_al.data, "frame")
        mats, sewing_dtype = self._resolve_sewing_map(
            sewing_map, target_band_space=band_dim
        )
        if validate_sewing:
            tol_f = (
                default_normalized_symmetry_tol(
                    coarsest_precision_dtype((sewing_dtype, self._tr_input_dtype)),
                    rank=int(mats[0].shape[-1]),
                )
                if sewing_tol_override is None
                else sewing_tol_override
            )
            self._validate_resolved_sewing(mats, tol=tol_f, chunk=chunk)
        orig_dtype = f_al.data.dtype
        w_all = f_al.data.to(device=self._device, dtype=torch.complex128)
        require_finite_tensor(w_all, "frame")
        r = int(w_all.shape[-1])
        if int(mats[0].shape[-1]) != r:
            raise ValueError(
                f"sewing_map rank {int(mats[0].shape[-1])} does not match frame rank {r}."
            )
        if (orthonormalize or check_rank) and r > self._n_orb:
            raise ValueError(
                f"average_frame cannot enforce full column rank or orthonormalize when "
                f"band rank {r} exceeds orbital dimension {self._n_orb}."
            )
        if self._n_k == 0 or r == 0:
            return Tensor(
                data=cast_and_require_finite(
                    w_all,
                    device=f_al.data.device,
                    dtype=_output_complex_dtype(orig_dtype),
                    label="averaged frame",
                ),
                dims=(self._k_space, self._orb_space, band_dim),
            )
        step = self._n_k if chunk is None else chunk
        order = self._space_group.order
        sv_thresh = max(min_sv_f, 1e-12)
        out_chunks: list[torch.Tensor] = []
        for k0 in range(0, self._n_k, step):
            k1 = min(k0 + step, self._n_k)
            k_idx_t = torch.arange(k0, k1, device=self._device, dtype=torch.long)
            chunk_acc: torch.Tensor | None = None
            for idx in range(order):
                eps = self._operations[idx].antiunitary
                dst_t = torch.as_tensor(
                    self._k_perms[idx][k0:k1], device=self._device, dtype=torch.long
                )
                wd = torch.matmul(w_all[dst_t], mats[idx][k0:k1])
                mid = self._apply_uh_left(idx, k_idx_t, wd)
                term = mid.conj() if eps else mid
                chunk_acc = term if chunk_acc is None else (chunk_acc + term)
            assert chunk_acc is not None
            chunk_avg = chunk_acc / float(order)
            require_finite_tensor(chunk_avg, "averaged frame")
            if orthonormalize:
                chunk_avg = stable_polar_orthonormalize(
                    chunk_avg, min_sv=min_sv_f, label="averaged frame"
                )
            elif check_rank:
                with torch.no_grad():
                    svals = batched_cpu_linalg(torch.linalg.svdvals, chunk_avg)
                    s_min = float(svals.amin().item()) if svals.numel() else 0.0
                if not math.isfinite(s_min) or s_min <= sv_thresh:
                    raise ValueError(
                        f"Averaged frame collapsed or became numerically rank-deficient "
                        f"(min singular value {s_min:.3e} <= threshold {sv_thresh:.3e})."
                    )
            out_chunks.append(chunk_avg)
        acc = torch.cat(out_chunks, dim=0)
        return Tensor(
            data=cast_and_require_finite(
                acc,
                device=f_al.data.device,
                dtype=_output_complex_dtype(orig_dtype),
                label="averaged frame",
            ),
            dims=(self._k_space, self._orb_space, band_dim),
        )

    def little_group(self, k_index: int) -> MagneticLittleGroup:
        """Return the restricted :class:`MagneticLittleGroup` at momentum ``k_index``."""
        from .corep import MagneticLittleGroup

        return MagneticLittleGroup(self, k_index)

    # Antiunitary classification & cross-fiber composition
    def classify_antiunitary_square(
        self,
        element: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        k_index: int,
        *,
        convention: SewingConvention = "type_ii",
        tol: float | None = None,
    ) -> AntiunitarySquareInfo:
        """Classify :math:`U_a(k) U_a(k)^*` at a momentum fixed by antiunitary element ``a``.

        Raises ``ValueError`` if ``element`` is unitary or does not fix ``k_index``.
        """
        tol_override = (
            validate_unit_interval_tol(tol, "tol", upper_exclusive=1.0)
            if tol is not None
            else None
        )
        idx = self._resolve_idx(element)
        if not self._operations[idx].antiunitary:
            raise ValueError(
                f"Element #{idx} is unitary; classify_antiunitary_square requires an antiunitary element."
            )
        if isinstance(k_index, bool) or not isinstance(k_index, int):
            raise TypeError(f"k_index must be an int, got {type(k_index).__name__}.")
        k_i = k_index if k_index >= 0 else k_index + self._n_k
        if k_i < 0 or k_i >= self._n_k:
            raise IndexError(
                f"k_index {k_index} out of bounds for mesh length {self._n_k}."
            )
        if int(self._k_perms[idx][k_i]) != k_i:
            raise ValueError(
                f"Antiunitary element #{idx} maps momentum {k_i} to "
                f"{int(self._k_perms[idx][k_i])}, not back to itself. "
                "Use antiunitary_composition for cross-fiber products."
            )
        tol_f = (
            default_normalized_symmetry_tol(self._tr_input_dtype, rank=self._n_orb)
            if tol_override is None
            else tol_override
        )
        u_mat = self.sewing(idx, k_indices=[k_i], convention=convention).data[0]
        return classify_antiunitary_matrix(
            Tensor(data=u_mat, dims=(self._orb_space, self._orb_space)),
            tol=tol_f,
        )

    def antiunitary_composition(
        self,
        left: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        right: int | MagneticPointElement | MagneticOpr | PointGroupElement,
        *,
        k_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
        convention: SewingConvention = "type_ii",
        representative: RepresentativeMode = "active",
    ) -> Tensor[Any]:
        r"""Compute cross-fiber product :math:`U_{m_1}([m_2 \cdot k]) U_{m_2}(k)^{*\epsilon_1}`."""
        i = self._resolve_idx(left, representative=representative)
        j = self._resolve_idx(right, representative=representative)
        k_idx = _validate_k_indices(k_indices, self._n_k)
        k_dim = _index_space_for_k(k_idx, self._n_k, self._k_space)
        if k_idx.size == 0 or self._n_orb == 0:
            return Tensor(
                data=torch.empty(
                    (int(k_idx.size), self._n_orb, self._n_orb),
                    dtype=torch.complex128,
                    device=self._device,
                ),
                dims=(k_dim, self._orb_space, self._orb_space),
            )
        k_j = self._k_perms[j][k_idx]
        u_left = self.sewing(
            i, k_indices=k_j, convention=convention, representative=representative
        ).data
        u_right = self.sewing(
            j, k_indices=k_idx, convention=convention, representative=representative
        ).data
        prod = torch.matmul(
            u_left,
            u_right.conj() if self._operations[i].antiunitary else u_right,
        )
        return Tensor(data=prod, dims=(k_dim, self._orb_space, self._orb_space))


def bind_symmetry(
    group: SymmetryGroupLike,
    momentum_space: MomentumSpace | MomentumBlockSpace,
    orbital_space: HilbertSpace,
    *,
    fixpoint: Offset[Any] | None = None,
    tr_unitary: Tensor[Any] | None = None,
    check_tr: bool = True,
    tr_tol: float | None = None,
    canonicalize_section: bool | None = None,
    device: Device | None = None,
) -> BoundMagneticAction:
    """Bind an ordinary or magnetic point/space group to a Bloch space.

    Unified top-layer binding entry point keeping :class:`FinitePointGroup`
    free of any reverse dependency on magnetic or Bloch modules.

    Parameters
    ----------
    group : FinitePointGroup | MagneticPointGroup | PlacedMagneticPointGroup | MagneticSpaceGroup
        Symmetry group to bind. Ordinary :class:`FinitePointGroup` instances
        are lifted internally as Type-I unitary groups anchored at ``fixpoint``
        (defaulting to the lattice origin ``0``).
    momentum_space : MomentumSpace | MomentumBlockSpace
        Brillouin-zone mesh.
    orbital_space : HilbertSpace
        Orbital Hilbert space.
    fixpoint : Offset | None, optional
        Real-space center for abstract :class:`FinitePointGroup` or
        :class:`MagneticPointGroup` inputs. Defaults to the lattice origin
        ``0`` when omitted. Must be ``None`` for already-placed groups
        (:class:`PlacedMagneticPointGroup`, :class:`MagneticSpaceGroup`).
    """
    if isinstance(group, MagneticSpaceGroup):
        if fixpoint is not None:
            raise ValueError(
                "fixpoint cannot be specified when binding a MagneticSpaceGroup "
                "(its translations are already anchored; use shift_origin() instead)."
            )
        return BoundMagneticAction(
            placed_group=group,
            momentum_space=momentum_space,
            orbital_space=orbital_space,
            tr_unitary=tr_unitary,
            check_tr=check_tr,
            tr_tol=tr_tol,
            canonicalize_section=canonicalize_section,
            device=device,
        )
    if isinstance(group, PlacedMagneticPointGroup):
        if fixpoint is not None:
            raise ValueError(
                "fixpoint cannot be specified when binding a PlacedMagneticPointGroup "
                "(its center is already fixed)."
            )
        return BoundMagneticAction(
            placed_group=group,
            momentum_space=momentum_space,
            orbital_space=orbital_space,
            tr_unitary=tr_unitary,
            check_tr=check_tr,
            tr_tol=tr_tol,
            canonicalize_section=canonicalize_section,
            device=device,
        )
    if isinstance(group, (FinitePointGroup, MagneticPointGroup)):
        if fixpoint is None:
            _q, recip_lat = _extract_momentum_mesh(momentum_space)
            lat = recip_lat.dual
            center = Offset(sy.ImmutableDenseMatrix.zeros(lat.dim, 1), lat)
        else:
            center = fixpoint
        mpg = (
            MagneticPointGroup.type_i(group)
            if isinstance(group, FinitePointGroup)
            else group
        )
        placed = mpg.fixpoint_at(center)
        return BoundMagneticAction(
            placed_group=placed,
            momentum_space=momentum_space,
            orbital_space=orbital_space,
            tr_unitary=tr_unitary,
            check_tr=check_tr,
            tr_tol=tr_tol,
            canonicalize_section=canonicalize_section,
            device=device,
        )
    raise TypeError(
        "group must be FinitePointGroup, MagneticPointGroup, PlacedMagneticPointGroup, "
        f"or MagneticSpaceGroup; got {type(group).__name__}."
    )


__all__ = [
    "BoundMagneticAction",
    "RepresentativeMode",
    "SewingConvention",
    "SymmetryGroupLike",
    "bind_symmetry",
]
