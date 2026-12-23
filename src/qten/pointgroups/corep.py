r"""Magnetic little groups, projective irreps, Herring-Wigner corepresentations, and compatibility relations.

Strictly consumes a full :class:`~qten.pointgroups.magnetic.BoundMagneticAction`
backed by an exact :class:`~qten.pointgroups.magnetic_spacegroup.MagneticSpaceGroup`,
always using the normalized **canonical** section so that :math:`U_e(q) = I` and
:math:`\Omega(e, m; q) = \Omega(m, e; q) = 1`.

Herring-Wigner Criterion
------------------------
For an irreducible projective representation :math:`\rho` of the unitary little
group :math:`H_q` with factor system :math:`\Omega_q`:

- When the antiunitary little coset :math:`A_q = \varnothing`, corepresentation
  classification does not apply and :class:`CorepInfo` returns
  ``applicable=False, corep_type=None, indicator=None`` (never misreporting ``"c"``).
- When :math:`A_q \neq \varnothing`, the Herring-Wigner indicator is

  .. math::

      W_q(\rho) = \frac{1}{|H_q|} \sum_{a \in A_q} \Omega(a, a; q)\, \chi_\rho([a^2])
      \in \{+1, -1, 0\},

  classifying the induced corepresentation as Wigner Type ``"a"`` (:math:`+1`,
  no doubling), ``"b"`` (:math:`-1`, Kramers doubling :math:`\rho \oplus \rho`),
  or ``"c"`` (:math:`0`, pairing :math:`\rho \oplus \bar{\rho}`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import sympy as sy
import torch

from ..linalg._numerics import (
    require_finite_tensor,
    stable_polar_orthonormalize,
    validate_nonneg_finite,
)
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.tensors import Tensor
from ..symbolics import IndexSpace
from .action import BoundMagneticAction, SewingConvention
from .magnetic import kramers_canonical_basis

CorepType = Literal["a", "b", "c"]


@dataclass(frozen=True)
class CorepInfo:
    """Wigner corepresentation classification for a projective irrep of ``H_q``."""

    applicable: bool
    corep_type: CorepType | None
    indicator: int | None
    indicator_value: float | None
    n_unitary: int
    n_antiunitary: int
    rep_dim: int
    corep_dim: int | None


@dataclass(frozen=True)
class ProjectiveIrrep:
    """Verified unitary projective irreducible representation of ``H_q``."""

    label: str
    dim: int
    matrices: tuple[torch.Tensor, ...]
    characters: tuple[complex, ...]
    unitary_group_indices: tuple[int, ...]

    def matrix_tensor(self, local_idx: int) -> Tensor[Any]:
        """Return ``rho(h)`` as a QTen ``Tensor`` with linear index spaces."""
        mat = self.matrices[local_idx]
        sp = IndexSpace.linear(self.dim)
        return Tensor(data=mat.clone(), dims=(sp, sp))


@dataclass(frozen=True)
class Corepresentation:
    """Constructed irreducible magnetic corepresentation of ``M_q = H_q U A_q``."""

    info: CorepInfo
    irrep: ProjectiveIrrep
    matrices: tuple[torch.Tensor, ...]
    group_indices: tuple[int, ...]
    antiunitary_flags: tuple[bool, ...]
    closure_residual: float

    @property
    def dim(self) -> int:
        return int(self.matrices[0].shape[0])

    def matrix_tensor(self, local_idx: int) -> Tensor[Any]:
        """Return ``D(m)`` as a QTen ``Tensor``."""
        mat = self.matrices[local_idx]
        sp = IndexSpace.linear(self.dim)
        return Tensor(data=mat.clone(), dims=(sp, sp))


@dataclass(frozen=True)
class LittleGroupDecomposition:
    """Decomposition of a representation / invariant subspace at ``k`` into projective irreps."""

    k_index: int
    irreps: tuple[ProjectiveIrrep, ...]
    multiplicities: tuple[int, ...]
    corep_infos: tuple[CorepInfo, ...]
    max_orthogonality_residual: float
    total_dim: int


@dataclass(frozen=True)
class CompatibilityTable:
    """Unitary projective-irrep branching table paired with Herring-Wigner corep summaries.

    ``branching_matrix[i, j]`` gives the multiplicity of ``child_irreps[j]`` in
    the restriction of ``parent_irreps[i]`` from :math:`H_{q_0}` to
    :math:`H_{q_1}` along the continuation displacement ``delta_q``.
    ``parent_coreps`` and ``child_coreps`` record the Herring-Wigner Wigner-type
    summaries for each unitary irrep; full antiunitary corepresentation pairing
    can be read directly from those ``CorepInfo`` entries.
    """

    parent_k_index: int
    child_k_index: int
    parent_irreps: tuple[ProjectiveIrrep, ...]
    child_irreps: tuple[ProjectiveIrrep, ...]
    branching_matrix: np.ndarray  # shape (n_parent, n_child) int64
    parent_coreps: tuple[CorepInfo, ...]
    child_coreps: tuple[CorepInfo, ...]
    delta_q: np.ndarray  # shape (dim,) float64 continuation displacement


class MagneticLittleGroup:
    """Restricted magnetic little group ``M_q = H_q U A_q`` at a single momentum ``k_index``.

    Always binds to the canonical ``[0, 1)^d`` section of ``action`` so that
    ``U_e(q) == I`` and ``Omega(e, m; q) == Omega(m, e; q) == 1``.
    """

    def __init__(self, action: BoundMagneticAction, k_index: int) -> None:
        if not isinstance(action, BoundMagneticAction):
            raise TypeError(
                f"action must be BoundMagneticAction, got {type(action).__name__}."
            )
        if isinstance(k_index, bool) or not isinstance(k_index, int):
            raise TypeError(f"k_index must be int, got {type(k_index).__name__}.")
        n_k = int(action.momentum_space.dim)
        if n_k == 0:
            raise ValueError(
                "Cannot build MagneticLittleGroup on an empty momentum mesh."
            )
        k_i = k_index if k_index >= 0 else k_index + n_k
        if k_i < 0 or k_i >= n_k:
            raise IndexError(
                f"k_index {k_index} out of bounds for momentum mesh of length {n_k}."
            )

        self._action = action
        self._k_index = k_i
        q_row = np.array(action._q_mesh[k_i], dtype=np.float64, copy=True)
        q_row.setflags(write=False)
        self._k_frac = q_row

        sg = action.canonical_space_group
        ident_global = sg.identity_index

        u_global: list[int] = []
        a_global: list[int] = []
        for g_idx in range(action.order):
            if int(action.k_permutation(g_idx)[k_i]) == k_i:
                if action.operations[g_idx].antiunitary:
                    a_global.append(g_idx)
                else:
                    u_global.append(g_idx)

        if ident_global not in u_global:
            raise ValueError(
                f"Identity element #{ident_global} failed to fix momentum k_index={k_i}."
            )
        # Ensure identity is strictly local index 0.
        u_global.remove(ident_global)
        u_global = [ident_global, *u_global]

        if len(a_global) not in (0, len(u_global)):
            raise ValueError(
                "Magnetic little group unitary subgroup must have index 1 or 2 "
                f"(got |H_q|={len(u_global)}, |A_q|={len(a_global)})."
            )

        all_global = tuple(u_global + a_global)
        self._unitary_global = tuple(u_global)
        self._antiunitary_global = tuple(a_global)
        self._all_global = all_global
        self._anti_flags = tuple(
            bool(action.operations[g].antiunitary) for g in all_global
        )
        global_to_local = {g: loc for loc, g in enumerate(all_global)}
        self._global_to_local = global_to_local

        order = len(all_global)
        n_u = len(u_global)
        full_mul = action.mul_table
        full_inv = action.inverse_table

        mul_loc = np.empty((order, order), dtype=np.int64)
        inv_loc = np.empty((order,), dtype=np.int64)
        omega = np.empty((order, order), dtype=np.complex128)

        for i, gi in enumerate(all_global):
            gi_inv = int(full_inv[gi])
            if gi_inv not in global_to_local:
                raise ValueError(
                    f"Little group at k_index={k_i} is not closed under inverses for element #{gi}."
                )
            inv_loc[i] = global_to_local[gi_inv]
            for j, gj in enumerate(all_global):
                gij = int(full_mul[gi, gj])
                if gij not in global_to_local:
                    raise ValueError(
                        f"Little group at k_index={k_i} is not closed under composition ({gi}, {gj})."
                    )
                mul_loc[i, j] = global_to_local[gij]
                om_val = complex(
                    action.factor_system(
                        gi, gj, k_indices=[k_i], representative="canonical"
                    )
                    .data[0]
                    .item()
                )
                omega[i, j] = om_val

        u_mul = mul_loc[:n_u, :n_u].copy()
        u_inv = inv_loc[:n_u].copy()
        u_omega = omega[:n_u, :n_u].copy()
        for arr in (mul_loc, inv_loc, omega, u_mul, u_inv, u_omega):
            arr.setflags(write=False)

        self._mul_table = mul_loc
        self._inverse_table = inv_loc
        self._omega_table = omega
        self._unitary_mul_table = u_mul
        self._unitary_inverse_table = u_inv
        self._unitary_omega_table = u_omega

    @property
    def action(self) -> BoundMagneticAction:
        return self._action

    @property
    def k_index(self) -> int:
        return self._k_index

    @property
    def k_frac(self) -> np.ndarray:
        return self._k_frac

    @property
    def unitary_group_indices(self) -> tuple[int, ...]:
        return self._unitary_global

    @property
    def antiunitary_group_indices(self) -> tuple[int, ...]:
        return self._antiunitary_global

    @property
    def group_indices(self) -> tuple[int, ...]:
        return self._all_global

    @property
    def antiunitary_flags(self) -> tuple[bool, ...]:
        return self._anti_flags

    @property
    def n_unitary(self) -> int:
        return len(self._unitary_global)

    @property
    def n_antiunitary(self) -> int:
        return len(self._antiunitary_global)

    @property
    def order(self) -> int:
        return len(self._all_global)

    @property
    def has_antiunitary(self) -> bool:
        return len(self._antiunitary_global) > 0

    @property
    def mul_table(self) -> np.ndarray:
        return self._mul_table

    @property
    def inverse_table(self) -> np.ndarray:
        return self._inverse_table

    @property
    def omega_table(self) -> np.ndarray:
        return self._omega_table

    @property
    def unitary_mul_table(self) -> np.ndarray:
        return self._unitary_mul_table

    @property
    def unitary_inverse_table(self) -> np.ndarray:
        return self._unitary_inverse_table

    @property
    def unitary_omega_table(self) -> np.ndarray:
        return self._unitary_omega_table

    def factor_system(self, local_i: int, local_j: int) -> complex:
        return complex(self._omega_table[local_i, local_j])

    def sewing(
        self, local_idx: int, *, convention: SewingConvention = "type_ii"
    ) -> Tensor[Any]:
        """Return canonical Bloch sewing matrix ``U_m(k)`` of shape ``(N_orb, N_orb)``."""
        g_idx = self._all_global[local_idx]
        full = self._action.sewing(
            g_idx,
            k_indices=[self._k_index],
            convention=convention,
            representative="canonical",
        )
        return Tensor(data=full.data[0], dims=(full.dims[1], full.dims[2]))

    def subspace_representation(
        self,
        frame_at_k: Tensor[Any],
        *,
        unitary_only: bool = False,
        check_invariant: bool = True,
        tol: float = 1e-7,
    ) -> tuple[torch.Tensor, ...]:
        """Compute restricted matrices ``D_m = W^H U_m(k) W^{*eps_m}`` for an invariant subspace at ``k``."""
        tol_f = validate_nonneg_finite(tol, "tol")
        if frame_at_k.rank() != 2:
            raise ValueError(
                f"frame_at_k must be rank-2 (orb, band), got rank {frame_at_k.rank()}."
            )
        orb_sp = self._action.orbital_space
        f_al = (
            frame_at_k.align(0, orb_sp) if frame_at_k.dims[0] != orb_sp else frame_at_k
        )
        require_finite_tensor(f_al.data, "frame_at_k")
        w = stable_polar_orthonormalize(
            f_al.data.to(device=self._action._device, dtype=torch.complex128),
            label="frame_at_k",
        )
        r = int(w.shape[1])
        scale = math.sqrt(float(max(r, 1)))
        limit = self.n_unitary if unitary_only else self.order
        mats: list[torch.Tensor] = []
        for loc in range(limit):
            u_m = self.sewing(loc, convention="type_ii").data
            eps = self._anti_flags[loc]
            uw = u_m @ (w.conj() if eps else w)
            d_m = w.mH @ uw
            if check_invariant and r > 0:
                leak = (
                    float(torch.linalg.matrix_norm(uw - w @ d_m, ord="fro").item())
                    / scale
                )
                if leak > tol_f:
                    raise ValueError(
                        f"Subspace at k_index={self._k_index} is not invariant under "
                        f"little-group element #{loc} (global #{self._all_global[loc]}, "
                        f"leakage={leak:.3e} > tol={tol_f:.3e})."
                    )
            mats.append(d_m)
        return tuple(mats)

    def unitary_irreps(
        self, *, tol: float = 1e-8, seed: int = 0
    ) -> tuple[ProjectiveIrrep, ...]:
        """Compute a complete set of inequivalent projective irreps of ``H_q`` from ``C^{omega}[H_q]``."""
        return compute_projective_irreps(self, tol=tol, seed=seed)


# ---------------------------------------------------------------------------
# Projective irrep verification & discovery (twisted group algebra C^omega[H_q])
# ---------------------------------------------------------------------------


def _normalize_rep_sequence(
    rep: ProjectiveIrrep | Sequence[Tensor[Any] | torch.Tensor],
    expected_len: int,
    label: str = "rep",
) -> tuple[torch.Tensor, ...]:
    if isinstance(rep, ProjectiveIrrep):
        mats = rep.matrices
    else:
        raw = tuple(rep)
        mats = tuple(
            (m.data if isinstance(m, Tensor) else m).to(dtype=torch.complex128)
            for m in raw
        )
    if len(mats) != expected_len:
        raise ValueError(
            f"{label} length {len(mats)} does not match expected group size {expected_len}."
        )
    if not mats:
        raise ValueError(f"{label} cannot be empty.")
    dim = int(mats[0].shape[0])
    for idx, m in enumerate(mats):
        if m.ndim != 2 or m.shape != (dim, dim):
            raise ValueError(
                f"{label}[{idx}] must be square {(dim, dim)}, got {tuple(m.shape)}."
            )
        require_finite_tensor(m, f"{label}[{idx}]")
    return mats


def verify_projective_irrep(
    little_group: MagneticLittleGroup,
    rep: ProjectiveIrrep | Sequence[Tensor[Any] | torch.Tensor],
    *,
    tol: float = 1e-7,
    require_irreducible: bool = True,
) -> dict[str, float]:
    """Verify unitarity, projective closure ``rho(h1)rho(h2)=Omega(h1,h2)rho(h1 h2)``, and Schur irreducibility."""
    tol_f = validate_nonneg_finite(tol, "tol")
    n_u = little_group.n_unitary
    mats = _normalize_rep_sequence(rep, n_u, label="projective_rep")
    d = int(mats[0].shape[0])
    if d < 1:
        raise ValueError("Representation dimension must be >= 1.")
    eye = torch.eye(d, dtype=torch.complex128, device=mats[0].device)
    scale = math.sqrt(float(d))

    max_unit = 0.0
    for idx, m in enumerate(mats):
        err = float(torch.linalg.matrix_norm(m.mH @ m - eye, ord="fro").item()) / scale
        max_unit = max(max_unit, err)
        if err > tol_f:
            raise ValueError(
                f"Representation matrix #{idx} is not unitary (err={err:.3e} > tol={tol_f:.3e})."
            )

    mul = little_group.unitary_mul_table
    om = little_group.unitary_omega_table
    max_mul = 0.0
    for i in range(n_u):
        for j in range(n_u):
            ij = int(mul[i, j])
            lhs = mats[i] @ mats[j]
            rhs = complex(om[i, j]) * mats[ij]
            err = float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").item()) / scale
            max_mul = max(max_mul, err)
            if err > tol_f:
                raise ValueError(
                    f"Projective closure violated for unitary pair ({i}, {j}) "
                    f"(err={err:.3e} > tol={tol_f:.3e})."
                )

    chars = [complex(torch.trace(m).item()) for m in mats]
    schur_norm = sum(abs(c) ** 2 for c in chars) / float(n_u)
    if require_irreducible and abs(schur_norm - 1.0) > max(tol_f, 1e-5):
        raise ValueError(
            f"Representation is not irreducible: (1/|H_q|) sum |chi(h)|^2 = {schur_norm:.6f} != 1."
        )
    return {
        "unitarity_error": max_unit,
        "closure_error": max_mul,
        "schur_norm": float(schur_norm),
    }


def _extract_invariant_irrep_blocks(
    left_reg: list[torch.Tensor],
    omega: np.ndarray,
    mul: np.ndarray,
    *,
    tol: float,
    seed: int,
) -> list[tuple[tuple[torch.Tensor, ...], tuple[complex, ...]]]:
    """Decompose the left twisted regular representation into inequivalent projective irreps."""
    n_u = len(left_reg)
    device = left_reg[0].device
    rng = np.random.default_rng(seed)

    def _random_commutant_hermitian(subspace: torch.Tensor) -> torch.Tensor:
        dim_s = int(subspace.shape[1])
        x_np = rng.normal(size=(dim_s, dim_s)) + 1j * rng.normal(size=(dim_s, dim_s))
        x_t = torch.tensor(
            0.5 * (x_np + x_np.conj().T), dtype=torch.complex128, device=device
        )
        x_full = subspace @ x_t @ subspace.mH
        avg = torch.zeros((n_u, n_u), dtype=torch.complex128, device=device)
        for l_mat in left_reg:
            avg = avg + l_mat @ x_full @ l_mat.mH
        avg = avg / float(n_u)
        c_sub = subspace.mH @ avg @ subspace
        return 0.5 * (c_sub + c_sub.mH)

    def _split_subspace(basis: torch.Tensor, depth: int = 0) -> list[torch.Tensor]:
        d_cur = int(basis.shape[1])
        if d_cur == 0:
            return []
        mats_cur = [basis.mH @ l_mat @ basis for l_mat in left_reg]
        schur = sum(abs(complex(torch.trace(m).item())) ** 2 for m in mats_cur) / float(
            n_u
        )
        if abs(schur - 1.0) <= 1e-5:
            return [basis]
        if depth > 12:
            raise RuntimeError(
                f"Failed to split reducible projective subspace of dim {d_cur} (schur={schur:.6f})."
            )
        c_mat = _random_commutant_hermitian(basis)
        evals, evecs = batched_cpu_linalg(torch.linalg.eigh, c_mat)
        # Group eigenvalues by relative gap.
        span = max(1.0, float((evals[-1] - evals[0]).item()))
        cluster_tol = 1e-7 * span
        pieces: list[torch.Tensor] = []
        idx = 0
        while idx < d_cur:
            end = idx + 1
            while (
                end < d_cur and float((evals[end] - evals[idx]).item()) <= cluster_tol
            ):
                end += 1
            sub_basis = basis @ evecs[:, idx:end]
            pieces.extend(_split_subspace(sub_basis, depth=depth + 1))
            idx = end
        return pieces

    eye_full = torch.eye(n_u, dtype=torch.complex128, device=device)
    irrep_subspaces = _split_subspace(eye_full)

    unique: list[tuple[tuple[torch.Tensor, ...], tuple[complex, ...]]] = []
    for sub in irrep_subspaces:
        mats = tuple(sub.mH @ l_mat @ sub for l_mat in left_reg)
        chars = tuple(complex(torch.trace(m).item()) for m in mats)
        is_dup = False
        for _prev_mats, prev_chars in unique:
            overlap = sum(
                c1.conjugate() * c2 for c1, c2 in zip(prev_chars, chars, strict=True)
            ) / float(n_u)
            if abs(overlap - 1.0) < 1e-4:
                is_dup = True
                break
        if not is_dup:
            unique.append((mats, chars))

    # Verify Burnside identity sum d_mu^2 == |H_q|.
    dim_sq_sum = sum(int(m[0].shape[0]) ** 2 for m, _c in unique)
    if dim_sq_sum != n_u:
        raise RuntimeError(
            f"Incomplete projective irrep decomposition: sum d_mu^2 = {dim_sq_sum} != |H_q| = {n_u}."
        )
    # Deterministic sort by (dim, rounded character trace signature).
    unique.sort(
        key=lambda item: (
            int(item[0][0].shape[0]),
            tuple((round(c.real, 6), round(c.imag, 6)) for c in item[1]),
        )
    )
    return unique


def compute_projective_irreps(
    little_group: MagneticLittleGroup,
    *,
    tol: float = 1e-8,
    seed: int = 0,
) -> tuple[ProjectiveIrrep, ...]:
    """Compute all inequivalent projective irreps of the unitary little group ``H_q``."""
    tol_f = validate_nonneg_finite(tol, "tol")
    n_u = little_group.n_unitary
    mul = little_group.unitary_mul_table
    om = little_group.unitary_omega_table
    device = little_group.action._device

    # Left twisted regular representation: L(h)|x> = Omega(h, x) |h x>.
    left_reg: list[torch.Tensor] = []
    for h in range(n_u):
        arr = np.zeros((n_u, n_u), dtype=np.complex128)
        for x in range(n_u):
            hx = int(mul[h, x])
            arr[hx, x] = complex(om[h, x])
        left_reg.append(torch.from_numpy(arr).to(device=device, dtype=torch.complex128))

    raw_irreps = _extract_invariant_irrep_blocks(
        left_reg, om, mul, tol=tol_f, seed=seed
    )
    out: list[ProjectiveIrrep] = []
    for idx, (mats, chars) in enumerate(raw_irreps):
        irrep = ProjectiveIrrep(
            label=f"irrep_{idx}_d{int(mats[0].shape[0])}",
            dim=int(mats[0].shape[0]),
            matrices=mats,
            characters=chars,
            unitary_group_indices=little_group.unitary_group_indices,
        )
        verify_projective_irrep(
            little_group, irrep, tol=max(tol_f, 1e-7), require_irreducible=True
        )
        out.append(irrep)
    return tuple(out)


# ---------------------------------------------------------------------------
# Herring-Wigner indicator, Wigner corepresentation construction, and pairing
# ---------------------------------------------------------------------------


def herring_wigner_indicator(
    little_group: MagneticLittleGroup,
    rep: ProjectiveIrrep | Sequence[Tensor[Any] | torch.Tensor],
    *,
    tol: float = 1e-6,
) -> CorepInfo:
    r"""Evaluate the Herring-Wigner indicator :math:`W_q(\rho)` and classify into ``"a"``, ``"b"``, or ``"c"``.

    When ``little_group.has_antiunitary`` is False (:math:`A_q = \varnothing`),
    returns ``CorepInfo(applicable=False, corep_type=None, indicator=None, ...)``
    without misreporting ``"c"``.
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    n_u = little_group.n_unitary
    n_a = little_group.n_antiunitary
    mats = _normalize_rep_sequence(rep, n_u, label="projective_irrep")
    d = int(mats[0].shape[0])

    # Always validate that ``rep`` is a valid projective irrep of H_q.
    verify_projective_irrep(
        little_group, mats, tol=max(tol_f, 1e-6), require_irreducible=True
    )

    if not little_group.has_antiunitary:
        return CorepInfo(
            applicable=False,
            corep_type=None,
            indicator=None,
            indicator_value=None,
            n_unitary=n_u,
            n_antiunitary=0,
            rep_dim=d,
            corep_dim=None,
        )

    mul = little_group.mul_table
    om = little_group.omega_table
    chars = [complex(torch.trace(m).item()) for m in mats]

    total = 0.0 + 0.0j
    for a_loc in range(n_u, n_u + n_a):
        a2_loc = int(mul[a_loc, a_loc])
        if a2_loc >= n_u:
            raise ValueError(
                f"Internal error: square of antiunitary element #{a_loc} did not land in H_q."
            )
        total += complex(om[a_loc, a_loc]) * chars[a2_loc]

    w_val = total / float(n_u)
    if abs(w_val.imag) > max(tol_f, 1e-5):
        raise ValueError(
            f"Herring-Wigner indicator is not real ({w_val!r}); check factor system and irrep."
        )
    w_real = float(w_val.real)

    nearest = int(round(w_real))
    if nearest not in (-1, 0, 1) or abs(w_real - float(nearest)) > max(tol_f, 1e-4):
        raise ValueError(
            f"Herring-Wigner indicator {w_real:.6f} does not match {{-1, 0, +1}} "
            f"within tol={tol_f:.3e}."
        )
    if nearest == 1:
        ctype: CorepType = "a"
        cdim = d
    elif nearest == -1:
        ctype = "b"
        cdim = 2 * d
    else:
        ctype = "c"
        cdim = 2 * d

    return CorepInfo(
        applicable=True,
        corep_type=ctype,
        indicator=nearest,
        indicator_value=w_real,
        n_unitary=n_u,
        n_antiunitary=n_a,
        rep_dim=d,
        corep_dim=cdim,
    )


def _conjugate_irrep(
    little_group: MagneticLittleGroup,
    mats: tuple[torch.Tensor, ...],
    a0_loc: int,
) -> tuple[torch.Tensor, ...]:
    r"""Build conjugate representation :math:`\bar{\rho}(h) = \frac{\Omega(h, a_0)}{\Omega(a_0, a_0^{-1} h a_0)} \rho(a_0^{-1} h a_0)^*`."""
    n_u = little_group.n_unitary
    mul = little_group.mul_table
    inv = little_group.inverse_table
    om = little_group.omega_table
    a0_inv = int(inv[a0_loc])
    out: list[torch.Tensor] = []
    for h in range(n_u):
        h_a0 = int(mul[h, a0_loc])
        h_conj = int(mul[a0_inv, h_a0])
        if h_conj >= n_u:
            raise ValueError(
                "Conjugation of unitary element by antiunitary a0 left H_q."
            )
        phase = complex(om[h, a0_loc]) / complex(om[a0_loc, h_conj])
        out.append(phase * mats[h_conj].conj())
    return tuple(out)


def _find_unitary_intertwiner(
    rho_left: Sequence[torch.Tensor],
    rho_right: Sequence[torch.Tensor],
    *,
    tol: float = 1e-8,
) -> torch.Tensor:
    """Find a unitary matrix ``N`` obeying ``rho_left(h) N == N rho_right(h)`` for all ``h``."""
    d = int(rho_left[0].shape[0])
    device = rho_left[0].device
    n_u = len(rho_left)

    best_mat: torch.Tensor | None = None
    best_norm = -1.0
    for p in range(d):
        for q in range(d):
            e_pq = torch.zeros((d, d), dtype=torch.complex128, device=device)
            e_pq[p, q] = 1.0
            acc = torch.zeros((d, d), dtype=torch.complex128, device=device)
            for ml, mr in zip(rho_left, rho_right, strict=True):
                acc = acc + ml @ e_pq @ mr.mH
            acc = acc / float(n_u)
            nrm = float(torch.linalg.matrix_norm(acc, ord="fro").item())
            if nrm > best_norm:
                best_norm = nrm
                best_mat = acc

    if best_mat is None or best_norm <= max(tol, 1e-10):
        raise ValueError(
            "No nonzero intertwiner exists between rho and bar(rho) "
            f"(max average norm {best_norm:.3e})."
        )
    n_mat = stable_polar_orthonormalize(
        best_mat, min_sv=1e-12, label="corep intertwiner"
    )
    scale = math.sqrt(float(d))
    for h_idx, (ml, mr) in enumerate(zip(rho_left, rho_right, strict=True)):
        err = (
            float(torch.linalg.matrix_norm(ml @ n_mat - n_mat @ mr, ord="fro").item())
            / scale
        )
        if err > max(tol, 1e-7):
            raise ValueError(
                f"Intertwiner failed equivariance at h={h_idx} (err={err:.3e})."
            )
    return n_mat


def build_corepresentation(
    little_group: MagneticLittleGroup,
    irrep: ProjectiveIrrep | Sequence[Tensor[Any] | torch.Tensor],
    *,
    a0_local_idx: int | None = None,
    tol: float = 1e-7,
) -> Corepresentation:
    """Construct the irreducible Wigner corepresentation (Type ``"a"``, ``"b"``, or ``"c"``) on ``M_q``."""
    tol_f = validate_nonneg_finite(tol, "tol")
    if not little_group.has_antiunitary:
        raise ValueError(
            "Cannot build magnetic corepresentation when antiunitary little coset A_q is empty."
        )
    n_u = little_group.n_unitary
    order = little_group.order

    if isinstance(irrep, ProjectiveIrrep):
        irrep_obj = irrep
    else:
        mats_raw = _normalize_rep_sequence(irrep, n_u, label="irrep")
        chars_raw = tuple(complex(torch.trace(m).item()) for m in mats_raw)
        irrep_obj = ProjectiveIrrep(
            label=f"custom_d{int(mats_raw[0].shape[0])}",
            dim=int(mats_raw[0].shape[0]),
            matrices=mats_raw,
            characters=chars_raw,
            unitary_group_indices=little_group.unitary_group_indices,
        )

    info = herring_wigner_indicator(little_group, irrep_obj, tol=tol_f)
    assert info.applicable and info.corep_type is not None

    a0 = n_u if a0_local_idx is None else int(a0_local_idx)
    if a0 < n_u or a0 >= order:
        raise ValueError(
            f"a0_local_idx must index an antiunitary element in [{n_u}, {order}), got {a0}."
        )

    mul = little_group.mul_table
    om = little_group.omega_table
    rho = irrep_obj.matrices
    d = irrep_obj.dim
    device = rho[0].device

    rho_bar = _conjugate_irrep(little_group, rho, a0)
    a0_sq_loc = int(mul[a0, a0])
    target_sq = complex(om[a0, a0]) * rho[a0_sq_loc]

    d_unitary: list[torch.Tensor] = []
    d_a0: torch.Tensor

    if info.corep_type in ("a", "b"):
        n_mat = _find_unitary_intertwiner(rho, rho_bar, tol=tol_f)
        # By Schur's lemma, N N^* = c * Omega(a0, a0) * rho(a0^2) with c = +1 (a) or -1 (b).
        ratio = (n_mat @ n_mat.conj()) @ target_sq.mH
        c_val = complex(torch.trace(ratio).item()) / float(d)
        expected_c = 1.0 if info.corep_type == "a" else -1.0
        if abs(c_val - expected_c) > max(tol_f, 1e-5):
            raise ValueError(
                f"Intertwiner square sign {c_val!r} disagrees with Wigner type "
                f"{info.corep_type!r} (expected {expected_c:+.1f})."
            )
        if info.corep_type == "a":
            d_unitary = list(rho)
            d_a0 = n_mat
        else:
            zeros = torch.zeros((d, d), dtype=torch.complex128, device=device)
            for h in range(n_u):
                top = torch.cat((rho[h], zeros), dim=1)
                bot = torch.cat((zeros, rho[h]), dim=1)
                d_unitary.append(torch.cat((top, bot), dim=0))
            top_a = torch.cat((zeros, -n_mat), dim=1)
            bot_a = torch.cat((n_mat, zeros), dim=1)
            d_a0 = torch.cat((top_a, bot_a), dim=0)
    else:
        zeros = torch.zeros((d, d), dtype=torch.complex128, device=device)
        eye_d = torch.eye(d, dtype=torch.complex128, device=device)
        for h in range(n_u):
            top = torch.cat((rho[h], zeros), dim=1)
            bot = torch.cat((zeros, rho_bar[h]), dim=1)
            d_unitary.append(torch.cat((top, bot), dim=0))
        top_a = torch.cat((zeros, target_sq), dim=1)
        bot_a = torch.cat((eye_d, zeros), dim=1)
        d_a0 = torch.cat((top_a, bot_a), dim=0)

    # Populate antiunitary coset via D(a0 h) = Omega(a0, h)^{-1} D(a0) D(h)^*.
    d_full: list[torch.Tensor | None] = [*d_unitary, *([None] * (order - n_u))]
    for h in range(n_u):
        a0_h = int(mul[a0, h])
        d_full[a0_h] = (1.0 / complex(om[a0, h])) * (d_a0 @ d_unitary[h].conj())

    mats_full = tuple(m for m in d_full if m is not None)
    assert len(mats_full) == order

    # Exhaustively verify corepresentation closure over all M_q x M_q pairs.
    d_tot = int(mats_full[0].shape[0])
    scale = math.sqrt(float(d_tot))
    max_err = 0.0
    flags = little_group.antiunitary_flags
    for i in range(order):
        eps_i = flags[i]
        for j in range(order):
            ij = int(mul[i, j])
            lhs = mats_full[i] @ (mats_full[j].conj() if eps_i else mats_full[j])
            rhs = complex(om[i, j]) * mats_full[ij]
            err = float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").item()) / scale
            max_err = max(max_err, err)

    if max_err > max(tol_f, 1e-6):
        raise ValueError(
            f"Constructed corepresentation failed closure check (max residual={max_err:.3e})."
        )

    return Corepresentation(
        info=info,
        irrep=irrep_obj,
        matrices=mats_full,
        group_indices=little_group.group_indices,
        antiunitary_flags=flags,
        closure_residual=max_err,
    )


def decompose_little_group_representation(
    little_group: MagneticLittleGroup,
    rep_or_frame: Tensor[Any] | Sequence[Tensor[Any] | torch.Tensor],
    *,
    irreps: Sequence[ProjectiveIrrep] | None = None,
    tol: float = 1e-6,
) -> LittleGroupDecomposition:
    """Decompose an invariant subspace frame or unitary little-group representation into projective irreps."""
    tol_f = validate_nonneg_finite(tol, "tol")
    n_u = little_group.n_unitary
    if isinstance(rep_or_frame, Tensor):
        mats = little_group.subspace_representation(
            rep_or_frame, unitary_only=True, check_invariant=True, tol=max(tol_f, 1e-6)
        )
    else:
        mats = _normalize_rep_sequence(rep_or_frame, n_u, label="rep")
        verify_projective_irrep(
            little_group, mats, tol=max(tol_f, 1e-6), require_irreducible=False
        )

    irrep_list = (
        tuple(irreps)
        if irreps is not None
        else little_group.unitary_irreps(tol=min(tol_f, 1e-8))
    )
    rep_chars = [complex(torch.trace(m).item()) for m in mats]
    total_dim = int(mats[0].shape[0])

    mults: list[int] = []
    max_resid = 0.0
    for irr in irrep_list:
        val = sum(
            c_i.conjugate() * c_r
            for c_i, c_r in zip(irr.characters, rep_chars, strict=True)
        ) / float(n_u)
        m_int = int(round(val.real))
        err = abs(val - complex(m_int, 0.0))
        max_resid = max(max_resid, float(err))
        if m_int < 0 or err > max(tol_f, 1e-4):
            raise ValueError(
                f"Non-integer multiplicity {val!r} for irrep {irr.label!r} (residual={err:.3e})."
            )
        mults.append(m_int)

    sum_dim = sum(m * irr.dim for m, irr in zip(mults, irrep_list, strict=True))
    if sum_dim != total_dim:
        raise ValueError(
            f"Irrep decomposition dimensions sum to {sum_dim} != representation dim {total_dim}."
        )

    corep_infos = tuple(
        herring_wigner_indicator(little_group, irr, tol=tol_f) for irr in irrep_list
    )
    return LittleGroupDecomposition(
        k_index=little_group.k_index,
        irreps=irrep_list,
        multiplicities=tuple(mults),
        corep_infos=corep_infos,
        max_orthogonality_residual=max_resid,
        total_dim=total_dim,
    )


def kramers_pairing(
    little_group: MagneticLittleGroup,
    frame_at_k: Tensor[Any],
    *,
    a0_local_idx: int | None = None,
    tol: float | None = None,
) -> Tensor[Any]:
    """Build a canonical symplectic Kramers-paired basis for an invariant subspace at ``k``.

    Selects an antiunitary element ``a`` in ``A_q`` whose restricted square on
    ``frame_at_k`` is ``-I`` (Kramers) and delegates to
    :func:`~qten.pointgroups.magnetic.kramers_canonical_basis`.
    """
    if not little_group.has_antiunitary:
        raise ValueError(
            "Cannot perform Kramers pairing when antiunitary little coset A_q is empty."
        )
    n_u = little_group.n_unitary
    order = little_group.order
    candidates = (
        (int(a0_local_idx),) if a0_local_idx is not None else tuple(range(n_u, order))
    )
    last_err: Exception | None = None
    for a_loc in candidates:
        if a_loc < n_u or a_loc >= order:
            raise ValueError(f"a0_local_idx must be in [{n_u}, {order}), got {a_loc}.")
        u_a = little_group.sewing(a_loc, convention="type_ii")
        try:
            return kramers_canonical_basis(frame_at_k, u_a, tol=tol)
        except ValueError as exc:
            last_err = exc
            if a0_local_idx is not None:
                raise
    raise ValueError(
        "No antiunitary element in A_q acts as a Kramers operator (M M* = -I) on the given subspace."
    ) from last_err


def compatibility_relations(
    parent_lg: MagneticLittleGroup,
    child_lg: MagneticLittleGroup,
    *,
    parent_irreps: Sequence[ProjectiveIrrep] | None = None,
    child_irreps: Sequence[ProjectiveIrrep] | None = None,
    delta_q: Sequence[float] | np.ndarray | None = None,
    reciprocal_winding: Sequence[int] | np.ndarray | None = None,
    tol: float = 1e-6,
) -> CompatibilityTable:
    r"""Compute unitary projective-irrep compatibility / branching relations from ``parent_lg`` (:math:`q_0`) to ``child_lg`` (:math:`q_1`).

    Requires ``parent_lg`` and ``child_lg`` to belong to the same bound space-group
    action and :math:`H_{q_1} \subseteq H_{q_0}`. Applies the nonsymmorphic Bloch
    continuation phase :math:`e^{-2\pi i \Delta q^T \tau_h}` along a continuous
    high-symmetry line/plane so restricted projective irreps match
    :math:`\Omega_{q_1}` exactly.

    Parameters
    ----------
    delta_q : Sequence[float] | np.ndarray | None
        Explicit reciprocal continuation displacement :math:`\Delta q` satisfying
        :math:`\Delta q \equiv q_1 - q_0 \pmod{\mathbb{Z}^d}`. Mutually exclusive
        with ``reciprocal_winding``. Use this (or ``reciprocal_winding``) when
        disambiguating BZ-boundary paths such as :math:`\Delta q_z = +\frac{1}{2}`
        vs :math:`-\frac{1}{2}` on a nonsymmorphic screw axis, where opposite
        continuation paths swap eigenvalue branches.
    reciprocal_winding : Sequence[int] | np.ndarray | None
        Explicit integer reciprocal lattice winding :math:`G \in \mathbb{Z}^d`
        added to the default shortest displacement
        :math:`\Delta q_{\mathrm{short}} = \mathrm{mod}(q_1 - q_0 + \tfrac{1}{2}, 1) - \tfrac{1}{2}`.
        Mutually exclusive with ``delta_q``.

    Notes
    -----
    ``branching_matrix`` decomposes the restriction of unitary projective irreps
    :math:`H_{q_0} \downarrow H_{q_1}` and accompanies them with the parent and
    child Herring-Wigner :class:`CorepInfo` summaries (rather than merging
    Case-"b"/"c" corep blocks into a separate reduced table).
    """
    tol_f = validate_nonneg_finite(tol, "tol")
    if parent_lg.action is not child_lg.action:
        raise ValueError(
            "parent_lg and child_lg must belong to the same BoundMagneticAction."
        )
    if delta_q is not None and reciprocal_winding is not None:
        raise ValueError("Specify at most one of delta_q or reciprocal_winding.")

    parent_u_map = {g: loc for loc, g in enumerate(parent_lg.unitary_group_indices)}
    child_to_parent: list[int] = []
    for g in child_lg.unitary_group_indices:
        p_loc = parent_u_map.get(g)
        if p_loc is None:
            raise ValueError(
                f"Child unitary element #{g} at k_index={child_lg.k_index} does not belong to "
                f"parent little group at k_index={parent_lg.k_index}."
            )
        child_to_parent.append(p_loc)

    action = parent_lg.action
    sg_can = action.canonical_space_group
    dim = sg_can.dim
    raw_diff = child_lg.k_frac - parent_lg.k_frac
    dq_short = np.mod(raw_diff + 0.5, 1.0) - 0.5
    explicit_path = delta_q is not None or reciprocal_winding is not None

    if delta_q is not None:
        dq = np.asarray(delta_q, dtype=np.float64).copy()
        if dq.shape != (dim,) or not bool(np.all(np.isfinite(dq))):
            raise ValueError(
                f"delta_q must be a finite 1D sequence of length {dim}, got {delta_q!r}."
            )
        # Validate delta_q == q_child - q_parent (mod Z^d).
        mod_err = np.abs((dq - raw_diff) - np.round(dq - raw_diff))
        if float(np.max(mod_err)) > max(tol_f, 1e-8):
            raise ValueError(
                f"delta_q={dq.tolist()} is not congruent to q_child - q_parent = "
                f"{raw_diff.tolist()} mod Z^{dim} (max residual={float(np.max(mod_err)):.3e})."
            )
    elif reciprocal_winding is not None:
        w_list = list(reciprocal_winding)
        if len(w_list) != dim:
            raise ValueError(
                f"reciprocal_winding must have length {dim}, got {len(w_list)}."
            )
        w_ints: list[int] = []
        for entry in w_list:
            if isinstance(entry, bool) or not isinstance(entry, (int, np.integer)):
                raise TypeError(
                    f"reciprocal_winding entries must be exact integers, got {entry!r}."
                )
            w_ints.append(int(entry))
        dq = dq_short + np.asarray(w_ints, dtype=np.float64)
    else:
        dq = dq_short.copy()

    # Two valid regimes exist:
    # 1. Continuous high-symmetry line/plane: R_h^{-T} dq == dq strictly for all h in H_{q_1}.
    #    Apply Bloch continuation phase exp(-2 pi i dq . tau_h).
    # 2. Direct subgroup cocycle match (only when no explicit path was specified, e.g.,
    #    symmorphic Gamma -> X where dq is only invariant mod Z^d): if restricted parent
    #    unitary factor system already equals child's Omega_{q_1}, use trivial phase 1.0.
    n_c = child_lg.n_unitary
    is_continuous_line = all(
        float(np.max(np.abs(action._m_k_float[g_idx] @ dq - dq))) <= 1e-8
        for g_idx in child_lg.unitary_group_indices
    )
    phases = np.ones((n_c,), dtype=np.complex128)
    if is_continuous_line:
        for c_loc, g_idx in enumerate(child_lg.unitary_group_indices):
            tau_g = np.array(
                [
                    float(
                        complex(sy.N(sg_can.translations_exact[g_idx][ax, 0], 30)).real
                    )
                    for ax in range(dim)
                ],
                dtype=np.float64,
            )
            phases[c_loc] = np.exp(-2j * math.pi * float(np.dot(dq, tau_g)))
    else:
        if explicit_path:
            raise ValueError(
                f"Explicit continuation displacement delta_q={dq.tolist()} is not invariant "
                f"under child little group H_{{q_1}} at k_index={child_lg.k_index}."
            )
        restricted_omega = parent_lg.unitary_omega_table[
            np.ix_(child_to_parent, child_to_parent)
        ]
        omega_err = (
            float(np.max(np.abs(restricted_omega - child_lg.unitary_omega_table)))
            if n_c > 0
            else 0.0
        )
        if omega_err > max(tol_f, 1e-8):
            raise ValueError(
                f"Momentum displacement dq={dq.tolist()} is not strictly invariant under H_{{q_1}} "
                f"and restricted parent factor system differs from child Omega_{{q_1}} (err={omega_err:.3e}); "
                "compatibility requires a shared continuous high-symmetry line/plane or matching cocycle."
            )

    p_irreps = (
        tuple(parent_irreps)
        if parent_irreps is not None
        else parent_lg.unitary_irreps(tol=min(tol_f, 1e-8))
    )
    c_irreps = (
        tuple(child_irreps)
        if child_irreps is not None
        else child_lg.unitary_irreps(tol=min(tol_f, 1e-8))
    )

    branching = np.zeros((len(p_irreps), len(c_irreps)), dtype=np.int64)
    for i, p_irr in enumerate(p_irreps):
        restricted_chars = [
            complex(phases[c_loc]) * p_irr.characters[child_to_parent[c_loc]]
            for c_loc in range(n_c)
        ]
        # Verify restricted character matches valid child projective representation.
        restricted_mats = tuple(
            complex(phases[c_loc]) * p_irr.matrices[child_to_parent[c_loc]]
            for c_loc in range(n_c)
        )
        verify_projective_irrep(
            child_lg, restricted_mats, tol=max(tol_f, 1e-6), require_irreducible=False
        )
        for j, c_irr in enumerate(c_irreps):
            val = sum(
                c_ch.conjugate() * r_ch
                for c_ch, r_ch in zip(c_irr.characters, restricted_chars, strict=True)
            ) / float(n_c)
            m_int = int(round(val.real))
            if m_int < 0 or abs(val - complex(m_int, 0.0)) > max(tol_f, 1e-4):
                raise ValueError(
                    f"Non-integer branching multiplicity {val!r} from parent {p_irr.label} "
                    f"to child {c_irr.label}."
                )
            branching[i, j] = m_int
        if (
            sum(int(branching[i, j]) * c_irreps[j].dim for j in range(len(c_irreps)))
            != p_irr.dim
        ):
            raise ValueError(
                f"Dimension mismatch in branching of parent irrep {p_irr.label}."
            )

    branching.setflags(write=False)
    dq.setflags(write=False)
    p_coreps = tuple(
        herring_wigner_indicator(parent_lg, irr, tol=tol_f) for irr in p_irreps
    )
    c_coreps = tuple(
        herring_wigner_indicator(child_lg, irr, tol=tol_f) for irr in c_irreps
    )
    return CompatibilityTable(
        parent_k_index=parent_lg.k_index,
        child_k_index=child_lg.k_index,
        parent_irreps=p_irreps,
        child_irreps=c_irreps,
        branching_matrix=branching,
        parent_coreps=p_coreps,
        child_coreps=c_coreps,
        delta_q=dq,
    )


def magnetic_little_group(
    action: BoundMagneticAction,
    k_index: int,
) -> MagneticLittleGroup:
    """Construct the restricted :class:`MagneticLittleGroup` at momentum ``k_index``.

    Acyclic top-level companion to :meth:`BoundMagneticAction.little_group`.
    """
    return MagneticLittleGroup(action, k_index)


__all__ = [
    "CompatibilityTable",
    "CorepInfo",
    "CorepType",
    "Corepresentation",
    "LittleGroupDecomposition",
    "MagneticLittleGroup",
    "ProjectiveIrrep",
    "build_corepresentation",
    "compatibility_relations",
    "compute_projective_irreps",
    "decompose_little_group_representation",
    "herring_wigner_indicator",
    "kramers_pairing",
    "magnetic_little_group",
    "verify_projective_irrep",
]
