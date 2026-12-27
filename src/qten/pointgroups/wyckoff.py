"""Wyckoff orbits, site-symmetry groups, magnetic orbital representations, and Magnetic EBRs.

Implements exact symbolic Wyckoff orbit and stabilizer decomposition for
:class:`~qten.pointgroups.magnetic_spacegroup.MagneticSpaceGroup` (Types I-IV),
exact unit-cell relabeling helpers, site-symmetry representations/corepresentations,
and exact Bloch-induced band representations / Magnetic Elementary Band
Representations (MEBRs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import sympy as sy
import torch

from .._row_index import _RowIndex, quantize_wrapped_frac
from ..geometries.boundary import PeriodicBoundary
from ..geometries.spatials import AffineSpace, Lattice, Offset
from ..linalg._numerics import require_finite_tensor, validate_nonneg_finite
from ..linalg.tensors import Tensor
from ..symbolics import same_rays
from ..symbolics.hilbert_space import HilbertSpace, U1Basis
from ..symbolics.state_space import IndexSpace, MomentumBlockSpace, MomentumSpace
from ..utils.devices import Device
from .corep import (
    CorepInfo,
    LittleGroupDecomposition,
    MagneticLittleGroup,
    ProjectiveIrrep,
    herring_wigner_indicator,
)
from .elements import PointGroupElement, PointGroupOpr
from .magnetic import (
    MagneticOpr,
    MagneticPointElement,
    MagneticPointGroup,
    Spin,
    build_time_reversal_unitary,
)
from .magnetic_spacegroup import (
    MagneticSpaceGroup,
    _is_strict_zero_matrix,
    _parse_exact_vector_in_frame,
    _strict_is_integer_vector,
    _strict_split_cell_and_frac,
)
from .ops import hilbert_repr


def _spin_factor_system_for_group(
    group: MagneticSpaceGroup, *, spinful: bool
) -> np.ndarray:
    """Return the exact ``(order, order)`` complex128 spinor factor table ``alpha[g, h]``."""
    order = group.order
    if not spinful:
        out = np.ones((order, order), dtype=np.complex128)
        out.setflags(write=False)
        return out

    spin_space = HilbertSpace.new([U1Basis.new(Spin.up), U1Basis.new(Spin.down)])
    u_tr = build_time_reversal_unitary(spin_space).data.to(dtype=torch.complex128)
    basis = group.frame.basis
    basis_inv = sy.ImmutableDenseMatrix(sy.simplify(basis.inv()))

    local_mats: list[torch.Tensor] = []
    for op in group.operations:
        r_cart = sy.ImmutableDenseMatrix(
            sy.simplify(basis @ op.opr.g.irrep @ basis_inv)
        )
        pg_cart = PointGroupElement(
            irrep=r_cart,
            axes=group.axes,
            rotation3=op.opr.g.rotation3,
            spin=op.opr.g.spin,
        )
        d_spin = hilbert_repr(PointGroupOpr(pg_cart), spin_space).data.to(
            dtype=torch.complex128
        )
        if op.antiunitary:
            local_mats.append(u_tr @ d_spin.conj())
        else:
            local_mats.append(d_spin)

    mul_table = group.mul_table
    alpha = np.empty((order, order), dtype=np.complex128)
    for i in range(order):
        eps_i = group.operations[i].antiunitary
        li = local_mats[i]
        for j in range(order):
            lj = local_mats[j]
            ij = int(mul_table[i, j])
            lhs = li @ (lj.conj() if eps_i else lj)
            rhs = local_mats[ij]
            val = complex((rhs.conj() * lhs).sum().item() / 2.0)
            err = float(torch.linalg.matrix_norm(lhs - val * rhs, ord="fro").item())
            if err > 1e-10 or abs(abs(val) - 1.0) > 1e-10:
                raise RuntimeError(
                    f"Spinor representation failed projective closure for pair ({i}, {j}) "
                    f"(alpha={val!r}, err={err:.3e})."
                )
            # Snap exact +/-1 if within 1e-12 for crisp double-group tables.
            if abs(val - 1.0) < 1e-12:
                val = 1.0 + 0.0j
            elif abs(val + 1.0) < 1e-12:
                val = -1.0 + 0.0j
            alpha[i, j] = val
    alpha.setflags(write=False)
    return alpha


def _exact_vec_key(vec: sy.ImmutableDenseMatrix) -> tuple[sy.Expr, ...]:
    return tuple(sy.simplify(v) for v in vec)


def _apply_seitz_exact(
    group: MagneticSpaceGroup,
    g_idx: int,
    pos: sy.ImmutableDenseMatrix,
) -> sy.ImmutableDenseMatrix:
    r_mat = group.operations[g_idx].opr.g.irrep
    tau = group.translations_exact[g_idx]
    return sy.ImmutableDenseMatrix(sy.simplify(r_mat @ pos + tau))


@dataclass(frozen=True)
class SiteSymmetryGroup:
    """Exact magnetic site-symmetry (stabilizer) group :math:`G_r` of a Wyckoff position :math:`r`."""

    space_group: MagneticSpaceGroup
    position: sy.ImmutableDenseMatrix
    group_indices: tuple[int, ...]
    unitary_indices: tuple[int, ...]
    antiunitary_indices: tuple[int, ...]
    lattice_shifts: tuple[tuple[int, ...], ...]
    local_mul_table: np.ndarray = field(compare=False)
    local_inverse_table: np.ndarray = field(compare=False)

    @property
    def order(self) -> int:
        return len(self.group_indices)

    @property
    def n_unitary(self) -> int:
        return len(self.unitary_indices)

    @property
    def n_antiunitary(self) -> int:
        return len(self.antiunitary_indices)

    @property
    def has_antiunitary(self) -> bool:
        return len(self.antiunitary_indices) > 0

    @property
    def operations(self) -> tuple[MagneticOpr, ...]:
        """Exact point-fixing Seitz operators ``T_{-n_s} s`` satisfying ``s_tilde(r) == r``."""
        ops: list[MagneticOpr] = []
        frame = self.space_group.frame
        for g_idx, n_shift in zip(self.group_indices, self.lattice_shifts, strict=True):
            raw_op = self.space_group.operations[g_idx]
            n_col = sy.ImmutableDenseMatrix([[sy.Integer(v)] for v in n_shift])
            tau_fix = sy.ImmutableDenseMatrix(
                sy.simplify(self.space_group.translations_exact[g_idx] - n_col)
            )
            opr = PointGroupOpr._from_parts(  # type: ignore[attr-defined]
                raw_op.opr.g, Offset(rep=tau_fix, space=frame)
            )
            ops.append(MagneticOpr(opr=opr, antiunitary=raw_op.antiunitary))
        return tuple(ops)

    def factor_system(self, *, spinful: bool = False) -> np.ndarray:
        """Return ``(order, order)`` projective factor system for ``G_r`` (trivial if spinless)."""
        full = _spin_factor_system_for_group(self.space_group, spinful=spinful)
        idx = list(self.group_indices)
        sub = full[np.ix_(idx, idx)].copy()
        sub.setflags(write=False)
        return sub

    def magnetic_point_group(self) -> MagneticPointGroup:
        """Return the abstract :class:`MagneticPointGroup` isomorphic to ``G_r``."""
        basis = self.space_group.frame.basis
        basis_inv = sy.ImmutableDenseMatrix(sy.simplify(basis.inv()))
        elems: list[MagneticPointElement] = []
        for g_idx in self.group_indices:
            op = self.space_group.operations[g_idx]
            r_cart = sy.ImmutableDenseMatrix(
                sy.simplify(basis @ op.opr.g.irrep @ basis_inv)
            )
            pg = PointGroupElement(
                irrep=r_cart,
                axes=self.space_group.axes,
                rotation3=op.opr.g.rotation3,
                spin=self.space_group.spin,
            )
            elems.append(MagneticPointElement(element=pg, antiunitary=op.antiunitary))
        return MagneticPointGroup(
            elements=tuple(elems),
            axes=self.space_group.axes,
            spin=self.space_group.spin,
            symbol=None,
        )


def site_symmetry_group(
    group: MagneticSpaceGroup,
    position: Offset[Any] | sy.MatrixBase | Sequence[Any],
    *,
    canonicalize_position: bool = True,
) -> SiteSymmetryGroup:
    """Compute the exact site-symmetry group :math:`G_r = \\{g \\in G : g r \\equiv r \\pmod{\\mathbb{Z}^d}\\}`."""
    if not isinstance(group, MagneticSpaceGroup):
        raise TypeError(
            f"group must be MagneticSpaceGroup, got {type(group).__name__}."
        )
    sg = group.canonicalize()
    r_vec = _parse_exact_vector_in_frame(
        position, sg.frame, sg.frame.basis, label="position"
    )
    if canonicalize_position:
        _, r_vec = _strict_split_cell_and_frac(r_vec)

    u_idx: list[int] = []
    a_idx: list[int] = []
    shifts_by_g: dict[int, tuple[int, ...]] = {}
    for g_idx in range(sg.order):
        r_img = _apply_seitz_exact(sg, g_idx, r_vec)
        diff = sy.ImmutableDenseMatrix(sy.simplify(r_img - r_vec))
        is_int, n_ints = _strict_is_integer_vector(diff)
        if is_int:
            shifts_by_g[g_idx] = n_ints
            if sg.operations[g_idx].antiunitary:
                a_idx.append(g_idx)
            else:
                u_idx.append(g_idx)

    g_indices = tuple(u_idx + a_idx)
    if not g_indices or g_indices[0] != sg.identity_index:
        raise RuntimeError("Site-symmetry group must contain the space-group identity.")
    loc_of_g = {g: loc for loc, g in enumerate(g_indices)}
    order = len(g_indices)
    mul = np.empty((order, order), dtype=np.int64)
    inv = np.empty((order,), dtype=np.int64)
    for i, g1 in enumerate(g_indices):
        inv[i] = loc_of_g[int(sg.inverse_table[g1])]
        for j, g2 in enumerate(g_indices):
            prod_g = int(sg.mul_table[g1, g2])
            if prod_g not in loc_of_g:
                raise RuntimeError(
                    f"Site-symmetry group is not closed under multiplication ({g1}, {g2})."
                )
            mul[i, j] = loc_of_g[prod_g]
    mul.setflags(write=False)
    inv.setflags(write=False)

    return SiteSymmetryGroup(
        space_group=sg,
        position=r_vec,
        group_indices=g_indices,
        unitary_indices=tuple(u_idx),
        antiunitary_indices=tuple(a_idx),
        lattice_shifts=tuple(shifts_by_g[g] for g in g_indices),
        local_mul_table=mul,
        local_inverse_table=inv,
    )


@dataclass(frozen=True)
class WyckoffOrbit:
    """Exact Wyckoff orbit of a fractional position under a :class:`MagneticSpaceGroup`."""

    space_group: MagneticSpaceGroup
    representative: sy.ImmutableDenseMatrix
    positions: tuple[sy.ImmutableDenseMatrix, ...]
    coset_representatives: tuple[int, ...]
    coset_lattice_shifts: tuple[tuple[int, ...], ...]
    site_symmetry: SiteSymmetryGroup

    @property
    def multiplicity(self) -> int:
        return len(self.positions)

    def to_unit_cell(self, prefix: str = "w") -> dict[str, sy.ImmutableDenseMatrix]:
        """Return a ``unit_cell`` dict suitable for constructing a :class:`~qten.geometries.spatials.Lattice`."""
        return {f"{prefix}{i}": pos for i, pos in enumerate(self.positions)}

    def build_lattice(
        self,
        shape: Sequence[int],
        *,
        prefix: str = "w",
    ) -> Lattice:
        """Build a :class:`~qten.geometries.spatials.Lattice` whose unit cell is this Wyckoff orbit."""
        return Lattice(
            basis=self.space_group.frame.basis,
            boundaries=PeriodicBoundary(
                sy.ImmutableDenseMatrix.diag(*(int(s) for s in shape))
            ),
            unit_cell=self.to_unit_cell(prefix=prefix),
        )


def wyckoff_orbit(
    group: MagneticSpaceGroup,
    position: Offset[Any] | sy.MatrixBase | Sequence[Any],
) -> WyckoffOrbit:
    """Compute the exact Wyckoff orbit and left-coset decomposition of ``position`` under ``group``."""
    if not isinstance(group, MagneticSpaceGroup):
        raise TypeError(
            f"group must be MagneticSpaceGroup, got {type(group).__name__}."
        )
    sg = group.canonicalize()
    r0_raw = _parse_exact_vector_in_frame(
        position, sg.frame, sg.frame.basis, label="position"
    )
    _, r0 = _strict_split_cell_and_frac(r0_raw)
    stab = site_symmetry_group(sg, r0, canonicalize_position=True)

    positions: list[sy.ImmutableDenseMatrix] = [r0]
    cosets: list[int] = [sg.identity_index]
    shifts: list[tuple[int, ...]] = [(0,) * sg.dim]

    for g_idx in range(sg.order):
        r_img = _apply_seitz_exact(sg, g_idx, r0)
        n_cell, r_frac = _strict_split_cell_and_frac(r_img)
        if not any(
            _is_strict_zero_matrix(sy.ImmutableDenseMatrix(sy.simplify(r_frac - p)))
            for p in positions
        ):
            positions.append(r_frac)
            cosets.append(g_idx)
            shifts.append(n_cell)

    if len(positions) * stab.order != sg.order:
        raise RuntimeError(
            f"Orbit-stabilizer theorem violated: mult={len(positions)} * |G_r|={stab.order} != |G/T|={sg.order}."
        )

    return WyckoffOrbit(
        space_group=sg,
        representative=r0,
        positions=tuple(positions),
        coset_representatives=tuple(cosets),
        coset_lattice_shifts=tuple(shifts),
        site_symmetry=stab,
    )


def relabel_orbital_cells(
    orbital_space: HilbertSpace,
    cell_shifts: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    *,
    frame: Lattice | AffineSpace | None = None,
) -> tuple[HilbertSpace, np.ndarray]:
    r"""Relabel individual orbital unit-cell offsets by exact integer lattice vectors :math:`r'_\alpha = r_\alpha + n_\alpha`.

    Returns ``(relabeled_space, shifts_int)`` where ``shifts_int`` is a
    read-only ``(n_orb, d)`` ``int64`` array. In Type-II Bloch convention, this
    relabeling induces the diagonal Bloch gauge transformation
    :math:`V_{\alpha\beta}(q) = \delta_{\alpha\beta} e^{-2\pi i q \cdot n_\alpha}`.
    """
    if not isinstance(orbital_space, HilbertSpace):
        raise TypeError(
            f"orbital_space must be HilbertSpace, got {type(orbital_space).__name__}."
        )
    elems = list(orbital_space.elements())
    n_orb = len(elems)
    if n_orb == 0:
        raise ValueError("orbital_space cannot be empty.")

    first_space: AffineSpace | None = None
    for psi in elems:
        offs = [rep for rep in psi.base if type(rep) is Offset]
        if len(offs) != 1:
            raise ValueError(
                f"relabel_orbital_cells requires exactly one Offset per basis state; got {psi}."
            )
        if first_space is None:
            first_space = offs[0].space

    assert first_space is not None
    if frame is None:
        clean_frame = AffineSpace(basis=first_space.basis)
    elif isinstance(frame, Lattice):
        clean_frame = AffineSpace(basis=frame.basis)
    elif isinstance(frame, AffineSpace):
        clean_frame = frame
    else:
        raise TypeError(
            f"frame must be Lattice, AffineSpace, or None, got {type(frame).__name__}."
        )
    dim = clean_frame.dim

    shifts_arr = np.zeros((n_orb, dim), dtype=np.int64)
    if isinstance(cell_shifts, Mapping):
        for idx, vec in cell_shifts.items():
            if not (0 <= int(idx) < n_orb):
                raise IndexError(f"Orbital index {idx} out of range [0, {n_orb}).")
            if len(vec) != dim:
                raise ValueError(
                    f"Shift for orbital {idx} must have length {dim}, got {len(vec)}."
                )
            for ax, v in enumerate(vec):
                if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                    raise TypeError(
                        f"Cell shift entries must be exact integers, got {v!r}."
                    )
                shifts_arr[int(idx), ax] = int(v)
    else:
        if len(cell_shifts) != n_orb:
            raise ValueError(
                f"cell_shifts sequence length {len(cell_shifts)} != orbital_space.dim ({n_orb})."
            )
        for idx, vec in enumerate(cell_shifts):
            if len(vec) != dim:
                raise ValueError(
                    f"Shift for orbital {idx} must have length {dim}, got {len(vec)}."
                )
            for ax, v in enumerate(vec):
                if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                    raise TypeError(
                        f"Cell shift entries must be exact integers, got {v!r}."
                    )
                shifts_arr[idx, ax] = int(v)

    new_states: list[U1Basis] = []
    for idx, psi in enumerate(elems):
        shift_col = sy.ImmutableDenseMatrix(
            [[sy.Integer(int(v))] for v in shifts_arr[idx]]
        )
        new_base: list[Any] = []
        for rep in psi.base:
            if type(rep) is Offset:
                r_vec = _parse_exact_vector_in_frame(
                    rep, clean_frame, clean_frame.basis, label=f"orbital[{idx}]"
                )
                r_new = sy.ImmutableDenseMatrix(sy.simplify(r_vec + shift_col))
                new_base.append(Offset(rep=r_new, space=clean_frame))
            else:
                new_base.append(rep)
        new_states.append(U1Basis(psi.coef, tuple(new_base)))

    relabeled = HilbertSpace.new(new_states)
    if relabeled.dim != n_orb:
        raise ValueError(
            "Unit-cell relabeling caused distinct orbital states to collide."
        )
    shifts_arr.setflags(write=False)
    return relabeled, shifts_arr


def _build_site_coreps(
    site_sym: SiteSymmetryGroup,
    *,
    spinful: bool,
    tol: float = 1e-8,
    seed: int = 0,
) -> tuple[MagneticOrbitalRep, ...]:
    """Compute all inequivalent irreducible site-symmetry representations / corepresentations."""
    from .corep import _extract_invariant_irrep_blocks, _find_unitary_intertwiner

    n_u = site_sym.n_unitary
    order = site_sym.order
    mul = site_sym.local_mul_table
    inv = site_sym.local_inverse_table
    omega = site_sym.factor_system(spinful=spinful)
    u_mul = mul[:n_u, :n_u]
    u_om = omega[:n_u, :n_u]

    # Left twisted regular representation of unitary site-symmetry subgroup H_r.
    left_reg: list[torch.Tensor] = []
    for h in range(n_u):
        arr = np.zeros((n_u, n_u), dtype=np.complex128)
        for x in range(n_u):
            hx = int(u_mul[h, x])
            arr[hx, x] = complex(u_om[h, x])
        left_reg.append(torch.from_numpy(arr))

    raw_irreps = _extract_invariant_irrep_blocks(
        left_reg, u_om, u_mul, tol=tol, seed=seed
    )

    if not site_sym.has_antiunitary:
        reps: list[MagneticOrbitalRep] = []
        for idx, (mats, _chars) in enumerate(raw_irreps):
            d = int(mats[0].shape[0])
            rep = MagneticOrbitalRep(
                site_symmetry=site_sym,
                dim=d,
                matrices=mats,
                spinful=spinful,
                label=f"site_irrep_{idx}_d{d}",
                corep_info=CorepInfo(
                    applicable=False,
                    corep_type=None,
                    indicator=None,
                    indicator_value=None,
                    n_unitary=n_u,
                    n_antiunitary=0,
                    rep_dim=d,
                    corep_dim=None,
                ),
            )
            rep.verify(tol=max(tol, 1e-7))
            reps.append(rep)
        return tuple(reps)

    # Compute Herring-Wigner indicators on G_r and pair Case-"c" conjugate irreps.
    a0 = n_u
    a0_inv = int(inv[a0])
    a0_sq = int(mul[a0, a0])
    used: set[int] = set()
    out: list[MagneticOrbitalRep] = []

    for idx, (mats, chars) in enumerate(raw_irreps):
        if idx in used:
            continue
        d = int(mats[0].shape[0])
        hw_val = 0.0 + 0.0j
        for a in range(n_u, order):
            a_sq = int(mul[a, a])
            hw_val += complex(omega[a, a]) * chars[a_sq]
        hw_val /= float(n_u)

        if abs(hw_val - 1.0) <= 1e-4:
            ctype: Any = "a"
            ind = 1
            cdim = d
        elif abs(hw_val + 1.0) <= 1e-4:
            ctype = "b"
            ind = -1
            cdim = 2 * d
        elif abs(hw_val) <= 1e-4:
            ctype = "c"
            ind = 0
            cdim = 2 * d
        else:
            raise RuntimeError(
                f"Non-canonical site-symmetry Herring-Wigner value {hw_val!r}."
            )

        # Build conjugate representation bar_rho(h).
        conj_mats: list[torch.Tensor] = []
        conj_chars: list[complex] = []
        for h in range(n_u):
            h_conj = int(mul[a0_inv, int(mul[h, a0])])
            phase = complex(omega[h, a0]) / complex(omega[a0, h_conj])
            m_bar = phase * mats[h_conj].conj()
            conj_mats.append(m_bar)
            conj_chars.append(complex(torch.trace(m_bar).item()))

        if ctype == "c":
            # Mark conjugate partner as consumed so each Case-"c" corep appears once.
            for j in range(idx + 1, len(raw_irreps)):
                if j in used:
                    continue
                ov = sum(
                    c1.conjugate() * c2
                    for c1, c2 in zip(raw_irreps[j][1], conj_chars, strict=True)
                ) / float(n_u)
                if abs(ov - 1.0) < 1e-4:
                    used.add(j)
                    break

        used.add(idx)

        zero_d = torch.zeros((d, d), dtype=torch.complex128)
        eye_d = torch.eye(d, dtype=torch.complex128)
        d_a0_sq = complex(omega[a0, a0]) * mats[a0_sq]
        if ctype == "a":
            n_mat = _find_unitary_intertwiner(mats, conj_mats, tol=max(tol, 1e-7))
            nn_star = n_mat @ n_mat.conj()
            if float(
                torch.linalg.matrix_norm(nn_star - d_a0_sq, ord="fro").item()
            ) > 1e-6 * math.sqrt(d):
                raise RuntimeError(
                    "Site-symmetry Case-'a' intertwiner failed N N* = Omega(a0,a0) rho(a0^2)."
                )
            d_u_list = list(mats)
            d_a0 = n_mat
        elif ctype == "b":
            n_mat = _find_unitary_intertwiner(mats, conj_mats, tol=max(tol, 1e-7))
            nn_star = n_mat @ n_mat.conj()
            if float(
                torch.linalg.matrix_norm(nn_star + d_a0_sq, ord="fro").item()
            ) > 1e-6 * math.sqrt(d):
                raise RuntimeError(
                    "Site-symmetry Case-'b' intertwiner failed N N* = -Omega(a0,a0) rho(a0^2)."
                )
            d_u_list = [
                torch.cat(
                    [torch.cat([m, zero_d], dim=1), torch.cat([zero_d, m], dim=1)],
                    dim=0,
                )
                for m in mats
            ]
            d_a0 = torch.cat(
                [torch.cat([zero_d, -n_mat], dim=1), torch.cat([n_mat, zero_d], dim=1)],
                dim=0,
            )
        else:
            d_u_list = [
                torch.cat(
                    [torch.cat([m, zero_d], dim=1), torch.cat([zero_d, mb], dim=1)],
                    dim=0,
                )
                for m, mb in zip(mats, conj_mats, strict=True)
            ]
            d_a0 = torch.cat(
                [
                    torch.cat([zero_d, d_a0_sq], dim=1),
                    torch.cat([eye_d, zero_d], dim=1),
                ],
                dim=0,
            )

        all_mats: list[torch.Tensor] = list(d_u_list)
        for a in range(n_u, order):
            h = int(mul[a, a0_inv])
            om_ha0 = complex(omega[h, a0])
            all_mats.append((d_u_list[h] @ d_a0) / om_ha0)

        info = CorepInfo(
            applicable=True,
            corep_type=ctype,
            indicator=ind,
            indicator_value=float(hw_val.real),
            n_unitary=n_u,
            n_antiunitary=site_sym.n_antiunitary,
            rep_dim=d,
            corep_dim=cdim,
        )
        rep = MagneticOrbitalRep(
            site_symmetry=site_sym,
            dim=cdim,
            matrices=tuple(all_mats),
            spinful=spinful,
            label=f"site_corep_{len(out)}_{ctype}_d{cdim}",
            corep_info=info,
        )
        rep.verify(tol=max(tol, 1e-7))
        out.append(rep)

    return tuple(out)


@dataclass(frozen=True)
class MagneticOrbitalRep:
    """Local orbital representation or magnetic corepresentation of a :class:`SiteSymmetryGroup`."""

    site_symmetry: SiteSymmetryGroup
    dim: int
    matrices: tuple[torch.Tensor, ...]
    spinful: bool = False
    label: str = "orbital_rep"
    corep_info: CorepInfo | None = None

    def __post_init__(self) -> None:
        if len(self.matrices) != self.site_symmetry.order:
            raise ValueError(
                f"Expected {self.site_symmetry.order} matrices for site symmetry group, "
                f"got {len(self.matrices)}."
            )
        norm_mats: list[torch.Tensor] = []
        for idx, m in enumerate(self.matrices):
            mt = m.to(dtype=torch.complex128)
            if mt.shape != (self.dim, self.dim):
                raise ValueError(
                    f"Matrix #{idx} has shape {tuple(mt.shape)}, expected ({self.dim}, {self.dim})."
                )
            require_finite_tensor(mt, f"MagneticOrbitalRep matrix #{idx}")
            norm_mats.append(mt)
        object.__setattr__(self, "matrices", tuple(norm_mats))

    def verify(self, *, tol: float = 1e-8) -> float:
        """Verify unitarity and projective / corepresentation closure on ``G_r``."""
        tol_f = validate_nonneg_finite(tol, "tol")
        order = self.site_symmetry.order
        n_u = self.site_symmetry.n_unitary
        mul = self.site_symmetry.local_mul_table
        omega = self.site_symmetry.factor_system(spinful=self.spinful)
        eye = torch.eye(
            self.dim, dtype=torch.complex128, device=self.matrices[0].device
        )
        scale = math.sqrt(float(max(self.dim, 1)))
        max_err = 0.0
        for i in range(order):
            mi = self.matrices[i]
            require_finite_tensor(mi, f"Site-symmetry matrix #{i}")
            u_err = (
                float(torch.linalg.matrix_norm(mi.mH @ mi - eye, ord="fro").item())
                / scale
            )
            if not math.isfinite(u_err) or u_err > tol_f:
                raise ValueError(
                    f"Site-symmetry matrix #{i} is not unitary (err={u_err:.3e} > tol={tol_f:.3e})."
                )
            max_err = max(max_err, u_err)
            eps_i = i >= n_u
            for j in range(order):
                mj = self.matrices[j]
                ij = int(mul[i, j])
                lhs = mi @ (mj.conj() if eps_i else mj)
                rhs = complex(omega[i, j]) * self.matrices[ij]
                err = (
                    float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").item()) / scale
                )
                if not math.isfinite(err) or err > tol_f:
                    raise ValueError(
                        f"Site-symmetry representation fails closure at ({i}, {j}) "
                        f"(err={err:.3e} > tol={tol_f:.3e})."
                    )
                max_err = max(max_err, err)
        return max_err

    @classmethod
    def trivial(
        cls,
        site_symmetry: SiteSymmetryGroup,
        *,
        label: str = "A1",
    ) -> "MagneticOrbitalRep":
        """Spinless 1D trivial s-orbital representation ``D(s) = [[1]]``."""
        one = torch.ones((1, 1), dtype=torch.complex128)
        return cls(
            site_symmetry=site_symmetry,
            dim=1,
            matrices=tuple(one.clone() for _ in range(site_symmetry.order)),
            spinful=False,
            label=label,
        )

    @classmethod
    def from_local_hilbert_space(
        cls,
        site_symmetry: SiteSymmetryGroup,
        local_space: HilbertSpace,
        *,
        tr_unitary: Tensor[Any] | None = None,
        spinful: bool | None = None,
        label: str = "local_basis",
        tol: float = 1e-8,
    ) -> "MagneticOrbitalRep":
        """Build a :class:`MagneticOrbitalRep` from an offset-free local orbital :class:`HilbertSpace`."""
        tol_f = validate_nonneg_finite(tol, "tol")
        basis = site_symmetry.space_group.frame.basis
        basis_inv = sy.ImmutableDenseMatrix(sy.simplify(basis.inv()))

        has_spin = any(
            any(isinstance(rep, Spin) for rep in psi.base)
            for psi in local_space.elements()
        )
        is_spinful = has_spin if spinful is None else bool(spinful)

        u_tr: torch.Tensor | None = None
        if site_symmetry.has_antiunitary:
            if tr_unitary is not None:
                if tr_unitary.rank() != 2:
                    raise ValueError(
                        f"tr_unitary must be a rank-2 Tensor, got rank {tr_unitary.rank()}."
                    )
                if not same_rays(tr_unitary.dims[0], local_space) or not same_rays(
                    tr_unitary.dims[1], local_space
                ):
                    raise ValueError(
                        "tr_unitary row and column spaces must span the same rays as local_space."
                    )
                tr_al = tr_unitary
                if tr_al.dims[0] != local_space:
                    tr_al = tr_al.align(0, local_space)
                if tr_al.dims[1] != local_space:
                    # Antiunitary transformation acts antilinearly on the ket (column) axis:
                    # U' = P^H U P^* = ( (P^H U)^* P )^*.
                    tr_al = Tensor(data=tr_al.data.conj(), dims=tr_al.dims).align(
                        1, local_space
                    )
                    tr_al = Tensor(data=tr_al.data.conj(), dims=tr_al.dims)
                require_finite_tensor(tr_al.data, "tr_unitary")
                u_tr = tr_al.data.to(dtype=torch.complex128)
            else:
                u_tr = build_time_reversal_unitary(local_space).data.to(
                    dtype=torch.complex128
                )

        mats: list[torch.Tensor] = []
        for g_idx in site_symmetry.group_indices:
            op = site_symmetry.space_group.operations[g_idx]
            r_cart = sy.ImmutableDenseMatrix(
                sy.simplify(basis @ op.opr.g.irrep @ basis_inv)
            )
            pg_cart = PointGroupElement(
                irrep=r_cart,
                axes=site_symmetry.space_group.axes,
                rotation3=op.opr.g.rotation3,
                spin=site_symmetry.space_group.spin,
            )
            d_g = hilbert_repr(PointGroupOpr(pg_cart), local_space).data.to(
                dtype=torch.complex128
            )
            if op.antiunitary:
                assert u_tr is not None
                mats.append(u_tr @ d_g.conj())
            else:
                mats.append(d_g)

        rep = cls(
            site_symmetry=site_symmetry,
            dim=local_space.dim,
            matrices=tuple(mats),
            spinful=is_spinful,
            label=label,
        )
        rep.verify(tol=tol_f)
        return rep

    @classmethod
    def irreps(
        cls,
        site_symmetry: SiteSymmetryGroup,
        *,
        spinful: bool = False,
        tol: float = 1e-8,
        seed: int = 0,
    ) -> tuple["MagneticOrbitalRep", ...]:
        """Compute all inequivalent irreducible site-symmetry representations / corepresentations."""
        return _build_site_coreps(site_symmetry, spinful=spinful, tol=tol, seed=seed)


@dataclass(frozen=True)
class InducedBandRep:
    """Bloch-induced band representation :math:`(\\rho_{G_r} \\uparrow G)(k)` on a momentum mesh."""

    orbit: WyckoffOrbit
    orbital_rep: MagneticOrbitalRep
    momentum_space: MomentumSpace | MomentumBlockSpace
    _perm_alpha: tuple[np.ndarray, ...]
    _delta_shifts: tuple[np.ndarray, ...]
    _stab_local: tuple[np.ndarray, ...]
    _coset_anti: np.ndarray
    _spin_sigma: tuple[np.ndarray, ...]
    _alpha_table: np.ndarray
    _k_perms: tuple[np.ndarray, ...]
    _q_mesh: np.ndarray
    _r_sites_float: np.ndarray
    _device: torch.device

    @property
    def space_group(self) -> MagneticSpaceGroup:
        return self.orbit.space_group

    @property
    def rank(self) -> int:
        return self.orbit.multiplicity * self.orbital_rep.dim

    @property
    def spinful(self) -> bool:
        return self.orbital_rep.spinful

    @property
    def band_space(self) -> IndexSpace:
        return IndexSpace.linear(self.rank)

    def k_permutation(self, element: int) -> np.ndarray:
        return self._k_perms[int(element)]

    def factor_system(self, i: int, j: int) -> Tensor[Any]:
        """Return ``(N_k,)`` twisted Bloch factor system ``Omega(i, j; q)``."""
        sg = self.space_group
        ij = int(sg.mul_table[i, j])
        kp_ij = self._k_perms[ij]
        q_ij = self._q_mesh[kp_ij]
        l_vec = sg.translation_defects[i, j].astype(np.float64)
        phase = np.exp(-2j * math.pi * (q_ij @ l_vec)) * complex(
            self._alpha_table[i, j]
        )
        return Tensor(
            data=torch.from_numpy(phase).to(
                device=self._device, dtype=torch.complex128
            ),
            dims=(self.momentum_space,),
        )

    def sewing(
        self,
        element: int,
        *,
        convention: str = "type_ii",
    ) -> Tensor[Any]:
        """Return the ``(N_k, rank, rank)`` induced Bloch sewing matrix ``U^{ind}_g(q)``."""
        if convention not in ("type_i", "type_ii"):
            raise ValueError(
                f"convention must be 'type_i' or 'type_ii', got {convention!r}."
            )
        sg = self.space_group
        g = int(element)
        m_orb = self.orbit.multiplicity
        d_loc = self.orbital_rep.dim
        rank = self.rank
        n_k = int(self._q_mesh.shape[0])

        q_gq = self._q_mesh[self._k_perms[g]]  # (N_k, d)
        perm = self._perm_alpha[g]  # beta = perm[alpha]
        deltas = self._delta_shifts[g]  # (m_orb, d)
        s_locs = self._stab_local[g]  # (m_orb,)
        sigmas = self._spin_sigma[g]  # (m_orb,)

        # Build (N_k, rank, rank) block-sparse matrix directly.
        out = torch.zeros(
            (n_k, rank, rank), dtype=torch.complex128, device=self._device
        )
        q_gq_t = torch.from_numpy(q_gq.copy()).to(
            device=self._device, dtype=torch.float64
        )
        for alpha in range(m_orb):
            beta = int(perm[alpha])
            delta_t = torch.from_numpy(deltas[alpha].astype(np.float64, copy=True)).to(
                device=self._device, dtype=torch.float64
            )
            phase = torch.exp(-2j * math.pi * (q_gq_t @ delta_t)) * complex(
                sigmas[alpha]
            )
            d_mat = self.orbital_rep.matrices[int(s_locs[alpha])].to(
                device=self._device
            )
            if bool(self._coset_anti[beta]):
                d_mat = d_mat.conj()
            r0, r1 = beta * d_loc, (beta + 1) * d_loc
            c0, c1 = alpha * d_loc, (alpha + 1) * d_loc
            out[:, r0:r1, c0:c1] = phase.view(n_k, 1, 1) * d_mat.unsqueeze(0)

        if convention == "type_i":
            # U^I_g(q) = V(g q)^H U^II_g(q) V(q)^{(* if antiunitary)}
            r_all = np.repeat(self._r_sites_float, d_loc, axis=0)  # (rank, d)
            q_t = torch.from_numpy(self._q_mesh.copy()).to(
                device=self._device, dtype=torch.float64
            )
            r_t = torch.from_numpy(r_all.copy()).to(
                device=self._device, dtype=torch.float64
            )
            v_q = torch.exp(2j * math.pi * (q_t @ r_t.T))
            v_gq_conj = torch.exp(-2j * math.pi * (q_gq_t @ r_t.T))
            v_src = v_q.conj() if sg.operations[g].antiunitary else v_q
            out = v_gq_conj.unsqueeze(2) * out * v_src.unsqueeze(1)

        b_space = self.band_space
        return Tensor(data=out, dims=(self.momentum_space, b_space, b_space))

    def verify_cocycle(
        self, *, convention: str = "type_ii", tol: float = 1e-10
    ) -> float:
        """Exhaustively verify ``U_i(j q) U_j(q)^{(*)} == Omega(i, j; q) U_{ij}(q)``."""
        tol_f = validate_nonneg_finite(tol, "tol")
        sg = self.space_group
        order = sg.order
        sewings = [self.sewing(g, convention=convention).data for g in range(order)]
        scale = math.sqrt(float(max(self.rank, 1)))
        max_err = 0.0
        for i in range(order):
            eps_i = sg.operations[i].antiunitary
            u_i = sewings[i]
            for j in range(order):
                ij = int(sg.mul_table[i, j])
                kp_j = torch.from_numpy(self._k_perms[j].copy()).to(
                    device=self._device, dtype=torch.long
                )
                u_i_at_jq = u_i.index_select(0, kp_j)
                u_j = sewings[j].conj() if eps_i else sewings[j]
                lhs = torch.matmul(u_i_at_jq, u_j)
                om = self.factor_system(i, j).data.view(-1, 1, 1)
                rhs = om * sewings[ij]
                err = (
                    float(torch.linalg.matrix_norm(lhs - rhs, ord="fro").amax().item())
                    / scale
                )
                if not math.isfinite(err) or err > tol_f:
                    raise ValueError(
                        f"Induced band representation failed twisted cocycle at ({i}, {j}) "
                        f"(err={err:.3e} > tol={tol_f:.3e})."
                    )
                max_err = max(max_err, err)
        return max_err

    def _little_group_indices_at(
        self, k_index: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        n_k = int(self._q_mesh.shape[0])
        k_i = int(k_index)
        if k_i < -n_k or k_i >= n_k:
            raise IndexError(f"k_index {k_index} out of range for mesh of size {n_k}.")
        if k_i < 0:
            k_i += n_k
        sg = self.space_group
        u_idx: list[int] = []
        a_idx: list[int] = []
        for g in range(sg.order):
            if int(self._k_perms[g][k_i]) == k_i:
                if sg.operations[g].antiunitary:
                    a_idx.append(g)
                else:
                    u_idx.append(g)
        return tuple(u_idx), tuple(a_idx)

    def characters_at(self, k_index: int) -> dict[int, complex]:
        """Return unitary little-group characters ``{g_idx: Tr U^{ind}_g(q)}`` at ``k_index``."""
        u_idx, _a_idx = self._little_group_indices_at(k_index)
        k_i = int(k_index) % int(self._q_mesh.shape[0])
        chars: dict[int, complex] = {}
        for g in u_idx:
            mat = self.sewing(g, convention="type_ii").data[k_i]
            chars[g] = complex(torch.trace(mat).item())
        return chars

    def decompose_at(
        self,
        k_index: int,
        *,
        little_group: MagneticLittleGroup | None = None,
        tol: float = 1e-6,
    ) -> LittleGroupDecomposition:
        """Decompose this induced band representation into projective irreps and coreps at ``k_index``."""
        from .corep import _extract_invariant_irrep_blocks

        tol_f = validate_nonneg_finite(tol, "tol")
        k_i = int(k_index) % int(self._q_mesh.shape[0])
        if little_group is not None:
            irreps = little_group.unitary_irreps(tol=min(tol_f, 1e-8))
            u_g_indices = little_group.unitary_group_indices
            coreps_info = tuple(
                herring_wigner_indicator(little_group, irr, tol=tol_f) for irr in irreps
            )
            n_u = little_group.n_unitary
        else:
            # Build exact unitary little group & projective irreps directly from this InducedBandRep!
            u_g_indices, a_g_indices = self._little_group_indices_at(k_i)
            n_u = len(u_g_indices)
            g_indices = u_g_indices + a_g_indices
            order_lg = len(g_indices)
            loc_of_g = {g: loc for loc, g in enumerate(g_indices)}
            sg = self.space_group
            mul_lg = np.empty((order_lg, order_lg), dtype=np.int64)
            om_lg = np.empty((order_lg, order_lg), dtype=np.complex128)
            q_k = self._q_mesh[k_i]
            for a_i, g1 in enumerate(g_indices):
                for b_i, g2 in enumerate(g_indices):
                    g12 = int(sg.mul_table[g1, g2])
                    mul_lg[a_i, b_i] = loc_of_g[g12]
                    l_vec = sg.translation_defects[g1, g2].astype(np.float64)
                    om_lg[a_i, b_i] = complex(self._alpha_table[g1, g2]) * np.exp(
                        -2j * math.pi * float(np.dot(q_k, l_vec))
                    )
            u_mul = mul_lg[:n_u, :n_u]
            u_om = om_lg[:n_u, :n_u]
            left_reg: list[torch.Tensor] = []
            for h in range(n_u):
                arr = np.zeros((n_u, n_u), dtype=np.complex128)
                for x in range(n_u):
                    arr[int(u_mul[h, x]), x] = complex(u_om[h, x])
                left_reg.append(torch.from_numpy(arr))
            raw_irreps = _extract_invariant_irrep_blocks(
                left_reg, u_om, u_mul, tol=min(tol_f, 1e-8), seed=0
            )
            irreps = tuple(
                ProjectiveIrrep(
                    label=f"irrep_{idx}_d{int(mats[0].shape[0])}",
                    dim=int(mats[0].shape[0]),
                    matrices=mats,
                    characters=ch,
                    unitary_group_indices=u_g_indices,
                )
                for idx, (mats, ch) in enumerate(raw_irreps)
            )
            c_infos: list[CorepInfo] = []
            for irr in irreps:
                if not a_g_indices:
                    c_infos.append(
                        CorepInfo(
                            applicable=False,
                            corep_type=None,
                            indicator=None,
                            indicator_value=None,
                            n_unitary=n_u,
                            n_antiunitary=0,
                            rep_dim=irr.dim,
                            corep_dim=None,
                        )
                    )
                else:
                    hw = sum(
                        complex(om_lg[a_loc, a_loc])
                        * irr.characters[int(mul_lg[a_loc, a_loc])]
                        for a_loc in range(n_u, order_lg)
                    ) / float(n_u)
                    if abs(hw - 1.0) <= 1e-4:
                        ct, ind, cd = "a", 1, irr.dim
                    elif abs(hw + 1.0) <= 1e-4:
                        ct, ind, cd = "b", -1, 2 * irr.dim
                    else:
                        ct, ind, cd = "c", 0, 2 * irr.dim
                    c_infos.append(
                        CorepInfo(
                            applicable=True,
                            corep_type=ct,  # type: ignore[arg-type]
                            indicator=ind,
                            indicator_value=float(hw.real),
                            n_unitary=n_u,
                            n_antiunitary=len(a_g_indices),
                            rep_dim=irr.dim,
                            corep_dim=cd,
                        )
                    )
            coreps_info = tuple(c_infos)

        chars_map = self.characters_at(k_i)
        sub_chars = tuple(chars_map[g] for g in u_g_indices)
        mults: list[int] = []
        max_orth_err = 0.0
        for irr in irreps:
            val = sum(
                c_irr.conjugate() * c_sub
                for c_irr, c_sub in zip(irr.characters, sub_chars, strict=True)
            ) / float(n_u)
            m_int = int(round(val.real))
            err = abs(val - complex(m_int, 0.0))
            if not math.isfinite(err) or m_int < 0 or err > max(tol_f, 1e-4):
                raise ValueError(
                    f"Non-integer multiplicity {val!r} for irrep {irr.label} at k_index={k_i}."
                )
            mults.append(m_int)
            max_orth_err = max(max_orth_err, err)

        if sum(m * irr.dim for m, irr in zip(mults, irreps, strict=True)) != self.rank:
            raise ValueError(
                f"Irrep decomposition dimension mismatch at k_index={k_i} (rank={self.rank})."
            )
        return LittleGroupDecomposition(
            k_index=k_i,
            total_dim=self.rank,
            irreps=irreps,
            multiplicities=tuple(mults),
            corep_infos=coreps_info,
            max_orthogonality_residual=max_orth_err,
        )

    def band_representation_summary(
        self,
        k_indices: Mapping[str, int],
        *,
        tol: float = 1e-6,
    ) -> dict[str, LittleGroupDecomposition]:
        """Return little-group decompositions keyed by high-symmetry momentum labels."""
        return {
            name: self.decompose_at(k_idx, tol=tol) for name, k_idx in k_indices.items()
        }

    def elementarity(self, *, tol: float = 1e-6) -> "BandRepElementarity":
        """Classify whether this induced band representation is certified elementary, composite, or unknown."""
        return classify_band_representation_elementarity(self, tol=tol)


ElementaryStatus = Literal["elementary", "composite", "unknown"]


@dataclass(frozen=True)
class BandRepElementarity:
    """Three-state elementarity certificate for an :class:`InducedBandRep`.

    Attributes
    ----------
    status : {"elementary", "composite", "unknown"}
        - ``"elementary"``: mathematically certified indecomposable EBR.
        - ``"composite"``: proven reducible into a direct sum of smaller band
          representations (either via reducible site-symmetry representation or
          via induction to a higher-symmetry Wyckoff position along the same
          connected stratum).
        - ``"unknown"``: not proven composite, but no complete elementary proof
          is available without a full magnetic EBR exception catalogue.
    reason : str
        Machine-readable diagnostic code explaining the classification.
    is_maximal_wyckoff : bool
        ``True`` iff no point on the connected Wyckoff stratum of ``orbit`` has
        a strictly larger site-symmetry group.
    site_rep_irreducible : bool
        ``True`` iff ``orbital_rep`` is an irreducible site-symmetry
        representation (when ``A_r`` is empty) or magnetic corepresentation
        (when ``A_r`` is non-empty).
    blocking_wyckoff_position : sympy.ImmutableDenseMatrix | None
        A strictly higher-symmetry fractional Wyckoff position reachable on the
        connected stratum when ``is_maximal_wyckoff`` is ``False``.
    decomposition_evidence : tuple[str, ...]
        Proven site-symmetry decomposition terms when ``status == "composite"``.
    """

    status: ElementaryStatus
    reason: str
    is_maximal_wyckoff: bool
    site_rep_irreducible: bool
    blocking_wyckoff_position: sy.ImmutableDenseMatrix | None = None
    decomposition_evidence: tuple[str, ...] = ()


def _solve_integer_linear_system(
    a_rows: list[list[int]], y_vec: list[int]
) -> list[int] | None:
    """Solve ``A m = y`` for an exact integer vector ``m in Z^d`` via column HNF.

    Returns ``None`` iff no integer solution exists. Exact for arbitrary
    ``p x d`` integer matrices with Python bigints.
    """
    p = len(a_rows)
    if p == 0:
        return []
    d = len(a_rows[0])
    # Work on mutable copies: A @ U = H_col (lower-triangularized column HNF).
    mat = [[int(v) for v in row] for row in a_rows]
    u_mat = [[1 if i == j else 0 for j in range(d)] for i in range(d)]

    pivot_col = 0
    pivot_rows: list[tuple[int, int]] = []
    for r in range(p):
        if pivot_col >= d:
            break
        # Reduce row r across columns pivot_col..d-1 using Euclidean column ops
        # until at most one nonzero entry remains at column pivot_col.
        while True:
            nz = [c for c in range(pivot_col, d) if mat[r][c] != 0]
            if not nz:
                break
            min_c = min(nz, key=lambda c: abs(mat[r][c]))
            if min_c != pivot_col:
                for i in range(p):
                    mat[i][pivot_col], mat[i][min_c] = mat[i][min_c], mat[i][pivot_col]
                for i in range(d):
                    u_mat[i][pivot_col], u_mat[i][min_c] = (
                        u_mat[i][min_c],
                        u_mat[i][pivot_col],
                    )
            if mat[r][pivot_col] < 0:
                for i in range(p):
                    mat[i][pivot_col] = -mat[i][pivot_col]
                for i in range(d):
                    u_mat[i][pivot_col] = -u_mat[i][pivot_col]
            piv = mat[r][pivot_col]
            changed = False
            for c in range(pivot_col + 1, d):
                if mat[r][c] != 0:
                    q = mat[r][c] // piv
                    for i in range(p):
                        mat[i][c] -= q * mat[i][pivot_col]
                    for i in range(d):
                        u_mat[i][c] -= q * u_mat[i][pivot_col]
                    changed = True
            if not changed:
                break
        if mat[r][pivot_col] != 0:
            pivot_rows.append((r, pivot_col))
            pivot_col += 1

    # Forward substitution for H z = y with z[pivot_col:] = 0.
    z = [0] * d
    piv_row_set = {r: c for r, c in pivot_rows}
    for r in range(p):
        rhs = int(y_vec[r])
        for c in range(pivot_col):
            if r in piv_row_set and c == piv_row_set[r]:
                continue
            rhs -= mat[r][c] * z[c]
        if r in piv_row_set:
            c = piv_row_set[r]
            piv = mat[r][c]
            if rhs % piv != 0:
                return None
            z[c] = rhs // piv
        else:
            if rhs != 0:
                return None

    m = [sum(u_mat[i][j] * z[j] for j in range(d)) for i in range(d)]
    # Exact self-verification.
    for r in range(p):
        if sum(a_rows[r][j] * m[j] for j in range(d)) != y_vec[r]:
            raise RuntimeError("Internal integer HNF solver verification failed.")
    return m


def _solve_affine_mod_z(m_mat: sy.Matrix, b_vec: sy.Matrix) -> sy.Matrix | None:
    """Solve ``M c - m = b`` for rational ``c`` and integer ``m in Z^d``.

    Returns an exact rational column vector ``c`` (with any free parameters set
    to zero) iff a solution exists, or ``None`` if no ``(c, m)`` exists.
    """
    d, k = m_mat.shape
    m_mat_s = sy.Matrix(m_mat).applyfunc(sy.nsimplify)
    b_vec_s = sy.Matrix(b_vec).applyfunc(sy.nsimplify)

    # Row basis of ker(M^T) = col(M)^perp.
    left_null = m_mat_s.T.nullspace()
    if not left_null:
        # col(M) == R^d: m = 0 always admits a rational solution M c = b.
        m_int_col = sy.zeros(d, 1)
    else:
        n_rows_int: list[list[int]] = []
        y_int: list[int] = []
        for vec in left_null:
            vec_r = [sy.Rational(sy.simplify(v)) for v in vec]
            lcm_den = 1
            for vr in vec_r:
                lcm_den = math.lcm(lcm_den, int(vr.q))
            int_row = [int(vr * lcm_den) for vr in vec_r]
            row_gcd = 0
            for iv in int_row:
                row_gcd = math.gcd(row_gcd, abs(iv))
            if row_gcd > 1:
                int_row = [iv // row_gcd for iv in int_row]
            # Condition: int_row . (m + b) = 0  <=>  int_row . m = -int_row . b.
            rhs_q = sy.simplify(
                -sum(sy.Integer(iv) * b_vec_s[ax, 0] for ax, iv in enumerate(int_row))
            )
            if not rhs_q.is_integer:
                return None
            n_rows_int.append(int_row)
            y_int.append(int(rhs_q))

        m_sol = _solve_integer_linear_system(n_rows_int, y_int)
        if m_sol is None:
            return None
        m_int_col = sy.Matrix([[sy.Integer(v)] for v in m_sol])

    if k == 0:
        # Check whether m + b == 0.
        if _is_strict_zero_matrix(
            sy.ImmutableDenseMatrix(sy.simplify(m_int_col + b_vec_s))
        ):
            return sy.zeros(0, 1)
        return None

    target = sy.Matrix(sy.simplify(m_int_col + b_vec_s))
    sol, params = m_mat_s.gauss_jordan_solve(target)
    if params:
        sol = sol.subs({p: sy.Integer(0) for p in params})
    sol = sol.applyfunc(sy.simplify)
    # Exact verification: M c - b must be an exact integer vector.
    resid = sy.ImmutableDenseMatrix(sy.simplify(m_mat_s @ sol - b_vec_s))
    is_int, _ = _strict_is_integer_vector(resid)
    if not is_int:
        return None
    return sol


def _op_has_real_space_fixpoint(sg: MagneticSpaceGroup, g_idx: int) -> bool:
    """Return True iff ``(R_g - I) r + tau_g in Z^d`` admits some ``r in R^d``."""
    r_mat = sy.Matrix(sg.operations[g_idx].opr.g.irrep)
    tau = sy.Matrix(sg.translations_exact[g_idx])
    eye = sy.eye(sg.dim)
    return _solve_affine_mod_z(r_mat - eye, -tau) is not None


def _wyckoff_stratum_basis(site_sym: SiteSymmetryGroup) -> sy.Matrix:
    """Return an exact rational ``(d, k)`` basis of ``V = cap_{g in G_r} ker(R_g - I)``."""
    sg = site_sym.space_group
    dim = sg.dim
    eye = sy.eye(dim)
    blocks = [
        sy.Matrix(sg.operations[g_idx].opr.g.irrep) - eye
        for g_idx in site_sym.group_indices
    ]
    stacked = sy.Matrix.vstack(*blocks) if blocks else sy.zeros(1, dim)
    null_vecs = stacked.nullspace()
    if not null_vecs:
        return sy.zeros(dim, 0)
    return sy.Matrix.hstack(*null_vecs)


def _find_higher_symmetry_positions_on_stratum(
    site_sym: SiteSymmetryGroup,
) -> list[sy.ImmutableDenseMatrix]:
    """Find distinct fractional points on the connected Wyckoff stratum with strictly larger stabilizer."""
    sg = site_sym.space_group
    dim = sg.dim
    r0 = sy.Matrix(site_sym.position)
    b_v = _wyckoff_stratum_basis(site_sym)
    if b_v.cols == 0:
        return []

    stab_set = set(site_sym.group_indices)
    eye = sy.eye(dim)
    found: list[sy.ImmutableDenseMatrix] = []
    seen_keys: set[tuple[sy.Expr, ...]] = set()

    for h_idx in range(sg.order):
        if h_idx in stab_set:
            continue
        r_h = sy.Matrix(sg.operations[h_idx].opr.g.irrep)
        tau_h = sy.Matrix(sg.translations_exact[h_idx])
        m_h = (r_h - eye) @ b_v
        b_h = -((r_h - eye) @ r0 + tau_h)
        c_sol = _solve_affine_mod_z(m_h, b_h)
        if c_sol is None:
            continue
        r_cand_raw = sy.ImmutableDenseMatrix(sy.simplify(r0 + b_v @ c_sol))
        _, r_cand = _strict_split_cell_and_frac(r_cand_raw)
        key = _exact_vec_key(r_cand)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        found.append(r_cand)
    return found


def _decompose_site_rep_into_coreps(
    site_sym: SiteSymmetryGroup,
    unitary_chars: Sequence[complex],
    total_dim: int,
    *,
    spinful: bool,
    tol: float = 1e-6,
) -> tuple[tuple[MagneticOrbitalRep, ...], tuple[int, ...]]:
    """Decompose a site-symmetry representation (given by unitary characters) into irreducible coreps."""
    irreps = MagneticOrbitalRep.irreps(site_sym, spinful=spinful, tol=min(tol, 1e-8))
    n_u = site_sym.n_unitary
    mults: list[int] = []
    for irr in irreps:
        irr_chars = [complex(torch.trace(irr.matrices[h]).item()) for h in range(n_u)]
        norm_sq = (sum(c.conjugate() * c for c in irr_chars) / float(n_u)).real
        if norm_sq <= 0.5:
            raise RuntimeError(
                f"Degenerate site-symmetry corep character norm {norm_sq}."
            )
        ov = (
            sum(
                c_i.conjugate() * c_r
                for c_i, c_r in zip(irr_chars, unitary_chars, strict=True)
            )
            / float(n_u)
        ) / norm_sq
        m_int = int(round(ov.real))
        if m_int < 0 or abs(ov - complex(m_int, 0.0)) > max(tol, 1e-4):
            raise ValueError(
                f"Site-symmetry representation failed integer corep decomposition "
                f"(overlap={ov!r} for {irr.label})."
            )
        mults.append(m_int)
    if sum(m * irr.dim for m, irr in zip(mults, irreps, strict=True)) != total_dim:
        raise ValueError(
            f"Site-symmetry decomposition dimension mismatch (expected {total_dim})."
        )
    return irreps, tuple(mults)


def _induce_finite_site_rep_unitary_chars(
    orbital_rep: MagneticOrbitalRep,
    super_site_sym: SiteSymmetryGroup,
) -> tuple[list[complex], int]:
    """Compute unitary characters of the finite-group induction ``(orbital_rep ↑ G_{r'})``."""
    sub = orbital_rep.site_symmetry
    sg = sub.space_group
    sub_set = set(sub.group_indices)
    if not sub_set.issubset(set(super_site_sym.group_indices)):
        raise ValueError("super_site_sym does not contain orbital_rep.site_symmetry.")

    # Build left coset representatives c_t of sub in super_site_sym.
    cosets: list[int] = [sg.identity_index]
    covered: set[int] = set(sub.group_indices)
    for g in super_site_sym.group_indices:
        if g not in covered:
            cosets.append(g)
            for s in sub.group_indices:
                covered.add(int(sg.mul_table[g, s]))
    if len(cosets) * sub.order != super_site_sym.order:
        raise RuntimeError("Finite site-symmetry coset decomposition failed.")

    alpha = _spin_factor_system_for_group(sg, spinful=orbital_rep.spinful)
    sub_u_loc = {g: loc for loc, g in enumerate(sub.unitary_indices)}
    sub_u_chars = [
        complex(torch.trace(orbital_rep.matrices[loc]).item())
        for loc in range(sub.n_unitary)
    ]

    ind_chars: list[complex] = []
    for u in super_site_sym.unitary_indices:
        tr_val = 0.0 + 0.0j
        for c_g in cosets:
            c_inv = int(sg.inverse_table[c_g])
            s_g = int(sg.mul_table[c_inv, int(sg.mul_table[u, c_g])])
            s_loc = sub_u_loc.get(s_g)
            if s_loc is None:
                continue
            coeff = complex(alpha[u, c_g]) / complex(alpha[c_g, s_g])
            ch = (
                sub_u_chars[s_loc].conjugate()
                if sg.operations[c_g].antiunitary
                else sub_u_chars[s_loc]
            )
            tr_val += coeff * ch
        ind_chars.append(tr_val)
    return ind_chars, len(cosets) * orbital_rep.dim


def _is_single_irreducible_corep_at_k(
    band_rep: InducedBandRep,
    k_idx: int,
    *,
    tol: float = 1e-6,
) -> bool:
    """Return True iff ``band_rep`` restricts to a single irreducible corep at ``k_idx``."""
    decomp = band_rep.decompose_at(k_idx, tol=tol)
    nz = [
        (idx, m, decomp.irreps[idx], decomp.corep_infos[idx])
        for idx, m in enumerate(decomp.multiplicities)
        if m > 0
    ]
    if not nz:
        return False

    # Case 1: no antiunitary little group (A_q empty) -> single unitary irrep with mult == 1.
    if not nz[0][3].applicable:
        return len(nz) == 1 and nz[0][1] == 1 and nz[0][2].dim == band_rep.rank

    # Case 2: single unitary irrep entry -> Case "a" (mult 1) or Case "b" (mult 2).
    if len(nz) == 1:
        _idx, mult, irr, info = nz[0]
        if info.corep_type == "a" and mult == 1 and irr.dim == band_rep.rank:
            return True
        if info.corep_type == "b" and mult == 2 and 2 * irr.dim == band_rep.rank:
            return True
        return False

    # Case 3: two Case-"c" irreps each with mult == 1 that are exact antiunitary conjugates.
    if len(nz) == 2:
        (_i1, m1, irr1, info1), (_i2, m2, irr2, info2) = nz
        if (
            m1 == 1
            and m2 == 1
            and info1.corep_type == "c"
            and info2.corep_type == "c"
            and irr1.dim == irr2.dim
            and 2 * irr1.dim == band_rep.rank
        ):
            u_g_indices, a_g_indices = band_rep._little_group_indices_at(k_idx)
            if not a_g_indices:
                return False
            sg = band_rep.space_group
            a0 = a_g_indices[0]
            a0_inv = int(sg.inverse_table[a0])
            q_k = band_rep._q_mesh[k_idx]
            u_loc_of_g = {g: loc for loc, g in enumerate(u_g_indices)}
            # Check chi_{irr2}(h) == (Omega(h, a0) / Omega(a0, a0^-1 h a0)) * chi_{irr1}(a0^-1 h a0)^*.
            for h_loc, h_g in enumerate(u_g_indices):
                h_conj_g = int(sg.mul_table[a0_inv, int(sg.mul_table[h_g, a0])])
                h_conj_loc = u_loc_of_g[h_conj_g]
                om_h_a0 = complex(band_rep._alpha_table[h_g, a0]) * np.exp(
                    -2j
                    * math.pi
                    * float(
                        np.dot(q_k, sg.translation_defects[h_g, a0].astype(np.float64))
                    )
                )
                om_a0_hc = complex(band_rep._alpha_table[a0, h_conj_g]) * np.exp(
                    -2j
                    * math.pi
                    * float(
                        np.dot(
                            q_k, sg.translation_defects[a0, h_conj_g].astype(np.float64)
                        )
                    )
                )
                expected = (om_h_a0 / om_a0_hc) * irr1.characters[
                    h_conj_loc
                ].conjugate()
                if abs(irr2.characters[h_loc] - expected) > max(tol, 1e-4):
                    return False
            return True
    return False


def classify_band_representation_elementarity(
    band_rep: InducedBandRep,
    *,
    tol: float = 1e-6,
) -> BandRepElementarity:
    """Classify an :class:`InducedBandRep` as ``"elementary"``, ``"composite"``, or ``"unknown"``.

    Uses exact symbolic Wyckoff stratum analysis, exact site-symmetry corep
    decomposition, finite-overgroup induction, and momentum-space / rank-bound
    indecoposability certificates. Never guesses ``"elementary"`` without proof.
    """
    if not isinstance(band_rep, InducedBandRep):
        raise TypeError(
            f"band_rep must be InducedBandRep, got {type(band_rep).__name__}."
        )

    site_sym = band_rep.orbit.site_symmetry
    orbital_rep = band_rep.orbital_rep
    sg = band_rep.space_group

    # 1. Check Wyckoff maximality via exact affine stratum analysis.
    higher_positions = _find_higher_symmetry_positions_on_stratum(site_sym)
    is_maximal = len(higher_positions) == 0
    first_blocking = higher_positions[0] if higher_positions else None

    # 2. Check irreducibility of the local site-symmetry representation / corep.
    u_chars = [
        complex(torch.trace(orbital_rep.matrices[h]).item())
        for h in range(site_sym.n_unitary)
    ]
    site_irreps, site_mults = _decompose_site_rep_into_coreps(
        site_sym, u_chars, orbital_rep.dim, spinful=orbital_rep.spinful, tol=tol
    )
    site_irred = sum(site_mults) == 1
    if not site_irred:
        ev = tuple(
            f"{m}*{irr.label}"
            for m, irr in zip(site_mults, site_irreps, strict=True)
            if m > 0
        )
        return BandRepElementarity(
            status="composite",
            reason="reducible_site_symmetry_representation",
            is_maximal_wyckoff=is_maximal,
            site_rep_irreducible=False,
            blocking_wyckoff_position=first_blocking,
            decomposition_evidence=ev,
        )

    # 3. For non-maximal Wyckoff positions, traverse reachable higher-symmetry
    #    positions on the connected stratum and test finite-group induction
    #    (orbital_rep ↑ G_{r'}) for explicit decomposition!
    if not is_maximal:
        queue: list[sy.ImmutableDenseMatrix] = list(higher_positions)
        visited: set[tuple[sy.Expr, ...]] = {_exact_vec_key(site_sym.position)}
        while queue:
            r_cand = queue.pop(0)
            key = _exact_vec_key(r_cand)
            if key in visited:
                continue
            visited.add(key)
            super_sym = site_symmetry_group(sg, r_cand, canonicalize_position=True)
            if not set(site_sym.group_indices).issubset(set(super_sym.group_indices)):
                continue
            if super_sym.order > site_sym.order:
                ind_chars, ind_dim = _induce_finite_site_rep_unitary_chars(
                    orbital_rep, super_sym
                )
                super_irreps, super_mults = _decompose_site_rep_into_coreps(
                    super_sym, ind_chars, ind_dim, spinful=orbital_rep.spinful, tol=tol
                )
                if sum(super_mults) > 1:
                    ev = tuple(
                        f"{m}*{irr.label}"
                        for m, irr in zip(super_mults, super_irreps, strict=True)
                        if m > 0
                    )
                    return BandRepElementarity(
                        status="composite",
                        reason="decomposes_at_higher_symmetry_wyckoff_position",
                        is_maximal_wyckoff=False,
                        site_rep_irreducible=True,
                        blocking_wyckoff_position=super_sym.position,
                        decomposition_evidence=ev,
                    )
                # Continue specializing along the stratum of r_cand toward maximal points.
                for r_next in _find_higher_symmetry_positions_on_stratum(super_sym):
                    if _exact_vec_key(r_next) not in visited:
                        queue.append(r_next)

        return BandRepElementarity(
            status="unknown",
            reason="non_maximal_wyckoff_position",
            is_maximal_wyckoff=False,
            site_rep_irreducible=True,
            blocking_wyckoff_position=first_blocking,
        )

    # 4. Maximal Wyckoff position + irreducible site rep: apply sound elementary certificates.
    # Certificate A: rank 1 cannot decompose into two positive-rank band representations.
    if band_rep.rank == 1:
        return BandRepElementarity(
            status="elementary",
            reason="rank_one_maximal_wyckoff",
            is_maximal_wyckoff=True,
            site_rep_irreducible=True,
        )

    # Certificate B: single irreducible corep at some momentum on the mesh.
    n_k = int(band_rep._q_mesh.shape[0])
    # Prioritize distinct little groups by descending size |H_k| + |A_k|.
    k_candidates: list[tuple[int, int]] = []
    seen_lg_sigs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    all_lg_info = [(k_i, band_rep._little_group_indices_at(k_i)) for k_i in range(n_k)]
    all_lg_info.sort(key=lambda item: -(len(item[1][0]) + len(item[1][1])))
    for k_i, sig in all_lg_info:
        if n_k <= 64:
            k_candidates.append((k_i, len(sig[0]) + len(sig[1])))
        elif sig not in seen_lg_sigs or len(k_candidates) < 32:
            seen_lg_sigs.add(sig)
            k_candidates.append((k_i, len(sig[0]) + len(sig[1])))
            if len(k_candidates) >= 32:
                break

    for k_i, _sz in k_candidates:
        if _is_single_irreducible_corep_at_k(band_rep, k_i, tol=tol):
            return BandRepElementarity(
                status="elementary",
                reason=f"single_irreducible_corep_at_k_index_{k_i}",
                is_maximal_wyckoff=True,
                site_rep_irreducible=True,
            )

    # Certificate C: fixed-point-free space groups (universal minimum band rank).
    fixpoint_ops = [
        g_idx for g_idx in range(sg.order) if _op_has_real_space_fixpoint(sg, g_idx)
    ]
    tr_idx = sg.time_reversal_index
    if fixpoint_ops == [sg.identity_index]:
        min_rank = sg.order
        if band_rep.rank < 2 * min_rank:
            return BandRepElementarity(
                status="elementary",
                reason="minimal_possible_band_rank_in_fixed_point_free_group",
                is_maximal_wyckoff=True,
                site_rep_irreducible=True,
            )
    elif tr_idx is not None and set(fixpoint_ops) == {sg.identity_index, tr_idx}:
        min_site_dim = 2 if orbital_rep.spinful else 1
        min_rank = (sg.order // 2) * min_site_dim
        if band_rep.rank < 2 * min_rank:
            return BandRepElementarity(
                status="elementary",
                reason="minimal_possible_band_rank_in_fixed_point_free_group",
                is_maximal_wyckoff=True,
                site_rep_irreducible=True,
            )

    # Otherwise: cannot certify elementary without a full exception catalogue.
    return BandRepElementarity(
        status="unknown",
        reason="maximal_wyckoff_unverified_against_exception_catalogue",
        is_maximal_wyckoff=True,
        site_rep_irreducible=True,
    )


@dataclass(frozen=True)
class MagneticEBR:
    """Certified Magnetic Elementary Band Representation (MEBR).

    Only accepts an :class:`InducedBandRep` whose
    :func:`classify_band_representation_elementarity` status is strictly
    ``"elementary"``. For uncertified or composite induced band representations,
    use :class:`InducedBandRep` directly via :func:`induce_band_representation`
    or :func:`induce_band_representations`.
    """

    band_rep: InducedBandRep
    elementarity: BandRepElementarity | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.band_rep, InducedBandRep):
            raise TypeError(
                f"band_rep must be InducedBandRep, got {type(self.band_rep).__name__}."
            )
        elem = (
            self.elementarity
            if self.elementarity is not None
            else classify_band_representation_elementarity(self.band_rep)
        )
        if not isinstance(elem, BandRepElementarity):
            raise TypeError(
                f"elementarity must be BandRepElementarity or None, got {type(elem).__name__}."
            )
        if elem.status != "elementary":
            raise ValueError(
                f"Cannot construct MagneticEBR for non-certified band representation: "
                f"elementary_status={elem.status!r}, reason={elem.reason!r}. "
                "Use induce_band_representation() or induce_band_representations() instead."
            )
        object.__setattr__(self, "elementarity", elem)

    @property
    def elementary_status(self) -> ElementaryStatus:
        assert self.elementarity is not None
        return self.elementarity.status

    @property
    def orbit(self) -> WyckoffOrbit:
        return self.band_rep.orbit

    @property
    def orbital_rep(self) -> MagneticOrbitalRep:
        return self.band_rep.orbital_rep

    @property
    def rank(self) -> int:
        return self.band_rep.rank

    @property
    def label(self) -> str:
        pos_str = ",".join(str(v) for v in self.orbit.representative)
        return f"EBR({self.orbital_rep.label}@[{pos_str}],rank={self.rank})"

    def sewing(self, element: int, *, convention: str = "type_ii") -> Tensor[Any]:
        return self.band_rep.sewing(element, convention=convention)

    def verify_cocycle(
        self, *, convention: str = "type_ii", tol: float = 1e-10
    ) -> float:
        return self.band_rep.verify_cocycle(convention=convention, tol=tol)

    def characters_at(self, k_index: int) -> dict[int, complex]:
        return self.band_rep.characters_at(k_index)

    def decompose_at(
        self,
        k_index: int,
        *,
        little_group: MagneticLittleGroup | None = None,
        tol: float = 1e-6,
    ) -> LittleGroupDecomposition:
        return self.band_rep.decompose_at(k_index, little_group=little_group, tol=tol)

    def band_representation_summary(
        self,
        k_indices: Mapping[str, int],
        *,
        tol: float = 1e-6,
    ) -> dict[str, LittleGroupDecomposition]:
        return self.band_rep.band_representation_summary(k_indices, tol=tol)


def _compute_k_permutations_for_group(
    group: MagneticSpaceGroup,
    momentum_space: MomentumSpace | MomentumBlockSpace,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    q_mesh = np.asarray(momentum_space.fractional_coords(), dtype=np.float64)
    n_k, dim = q_mesh.shape
    if dim != group.dim:
        raise ValueError(
            f"Momentum space dimension {dim} != MagneticSpaceGroup dimension {group.dim}."
        )
    # Build fast wrapped k-point lookup via vectorized quantized integer keys.
    q_wrapped = np.mod(q_mesh, 1.0)
    q_wrapped[np.abs(q_wrapped - 1.0) < 1e-10] = 0.0
    scale = 10**9
    q_keys = quantize_wrapped_frac(q_wrapped, tol=1e-10, scale=scale)
    index = _RowIndex(q_keys, scale)
    fallback_map: dict[tuple[int, ...], int] | None = None
    if not index.unique:
        fallback_map = {}
        for idx, row in enumerate(q_keys):
            key = tuple(int(v) for v in row)
            fallback_map[key] = -1 if key in fallback_map else idx

    perms: list[np.ndarray] = []
    for g in range(group.order):
        r_mat = group.direct_matrices[g].astype(np.float64)
        m_k = np.linalg.inv(r_mat).T
        if group.operations[g].antiunitary:
            m_k = -m_k
        q_img = np.mod(q_wrapped @ m_k.T, 1.0)
        q_img[np.abs(q_img - 1.0) < 1e-10] = 0.0
        q_img_keys = quantize_wrapped_frac(q_img, tol=1e-10, scale=scale)
        if fallback_map is None:
            perm, matched = index.locate_with_mask(q_img_keys)
            miss_indices = np.flatnonzero(~matched)
        else:
            perm = np.empty((n_k,), dtype=np.int64)
            miss_list: list[int] = []
            for idx, row in enumerate(q_img_keys):
                dst = fallback_map.get(tuple(int(v) for v in row))
                if dst is None or dst < 0:
                    miss_list.append(idx)
                else:
                    perm[idx] = dst
            miss_indices = np.asarray(miss_list, dtype=np.int64)
        for idx in miss_indices.tolist():
            # Fallback brute-force tolerance check for irrational meshes.
            diffs = np.mod(q_wrapped - q_img[idx] + 0.5, 1.0) - 0.5
            dists = np.max(np.abs(diffs), axis=1)
            best = int(np.argmin(dists))
            if float(dists[best]) > 1e-8:
                raise ValueError(
                    f"Momentum mesh is not closed under operation #{g} at k_index={idx}."
                )
            perm[idx] = best
        perm.setflags(write=False)
        perms.append(perm)
    q_mesh.setflags(write=False)
    return q_mesh, tuple(perms)


def induce_band_representation(
    orbit: WyckoffOrbit,
    orbital_rep: MagneticOrbitalRep,
    momentum_space: MomentumSpace | MomentumBlockSpace,
    *,
    device: Device | None = None,
    verify: bool = True,
    tol: float = 1e-9,
) -> InducedBandRep:
    """Induce a Bloch band representation ``(orbital_rep ↑ G)(k)`` on ``momentum_space``."""
    if orbital_rep.site_symmetry != orbit.site_symmetry:
        raise ValueError(
            "orbital_rep.site_symmetry does not match orbit.site_symmetry."
        )
    if verify:
        orbital_rep.verify(tol=max(tol, 1e-8))

    sg = orbit.space_group
    order = sg.order
    dim = sg.dim
    m_orb = orbit.multiplicity
    alpha_table = _spin_factor_system_for_group(sg, spinful=orbital_rep.spinful)
    q_mesh, k_perms = _compute_k_permutations_for_group(sg, momentum_space)

    stab_loc_of_g = {
        g_idx: loc for loc, g_idx in enumerate(orbit.site_symmetry.group_indices)
    }
    coset_anti = np.array(
        [sg.operations[g_a].antiunitary for g_a in orbit.coset_representatives],
        dtype=np.bool_,
    )
    coset_anti.setflags(write=False)

    perm_alpha_list: list[np.ndarray] = []
    delta_shifts_list: list[np.ndarray] = []
    stab_local_list: list[np.ndarray] = []
    spin_sigma_list: list[np.ndarray] = []

    for g in range(order):
        perm = np.empty((m_orb,), dtype=np.int64)
        deltas = np.empty((m_orb, dim), dtype=np.int64)
        s_locs = np.empty((m_orb,), dtype=np.int64)
        sigmas = np.empty((m_orb,), dtype=np.complex128)
        for alpha in range(m_orb):
            r_a = orbit.positions[alpha]
            g_a = orbit.coset_representatives[alpha]
            r_img = _apply_seitz_exact(sg, g, r_a)
            delta_cell, r_frac = _strict_split_cell_and_frac(r_img)

            beta: int | None = None
            for b_i, r_b in enumerate(orbit.positions):
                if _is_strict_zero_matrix(
                    sy.ImmutableDenseMatrix(sy.simplify(r_frac - r_b))
                ):
                    beta = b_i
                    break
            if beta is None:
                raise RuntimeError(
                    f"Wyckoff orbit not closed under operation #{g} at site #{alpha}."
                )
            g_b = orbit.coset_representatives[beta]
            gg_a = int(sg.mul_table[g, g_a])
            g_b_inv = int(sg.inverse_table[g_b])
            s_global = int(sg.mul_table[g_b_inv, gg_a])
            s_loc = stab_loc_of_g.get(s_global)
            if s_loc is None:
                raise RuntimeError(
                    f"Coset decomposition failed: g_b^-1 g g_a = #{s_global} not in stabilizer."
                )

            perm[alpha] = beta
            deltas[alpha] = np.array(delta_cell, dtype=np.int64)
            s_locs[alpha] = s_loc
            sigmas[alpha] = complex(alpha_table[g, g_a]) / complex(
                alpha_table[g_b, s_global]
            )

        perm.setflags(write=False)
        deltas.setflags(write=False)
        s_locs.setflags(write=False)
        sigmas.setflags(write=False)
        perm_alpha_list.append(perm)
        delta_shifts_list.append(deltas)
        stab_local_list.append(s_locs)
        spin_sigma_list.append(sigmas)

    r_sites_float = np.array(
        [
            [float(complex(sy.N(p[ax, 0], 30)).real) for ax in range(dim)]
            for p in orbit.positions
        ],
        dtype=np.float64,
    )
    r_sites_float.setflags(write=False)

    torch_dev = device.torch_device() if device is not None else torch.device("cpu")
    ibr = InducedBandRep(
        orbit=orbit,
        orbital_rep=orbital_rep,
        momentum_space=momentum_space,
        _perm_alpha=tuple(perm_alpha_list),
        _delta_shifts=tuple(delta_shifts_list),
        _stab_local=tuple(stab_local_list),
        _coset_anti=coset_anti,
        _spin_sigma=tuple(spin_sigma_list),
        _alpha_table=alpha_table,
        _k_perms=k_perms,
        _q_mesh=q_mesh,
        _r_sites_float=r_sites_float,
        _device=torch_dev,
    )
    if verify:
        ibr.verify_cocycle(tol=tol)
    return ibr


def induce_band_representations(
    group: MagneticSpaceGroup,
    position: Offset[Any] | sy.MatrixBase | Sequence[Any],
    momentum_space: MomentumSpace | MomentumBlockSpace,
    *,
    spinful: bool = False,
    device: Device | None = None,
    tol: float = 1e-8,
    seed: int = 0,
) -> tuple[InducedBandRep, ...]:
    """Induce all band representations from irreducible site-symmetry coreps at ``position``.

    Works for arbitrary Wyckoff positions (maximal or non-maximal) without
    requiring an elementarity certificate. Inspect ``ibr.elementarity()`` on
    each returned :class:`InducedBandRep` to check whether it is
    ``"elementary"``, ``"composite"``, or ``"unknown"``.
    """
    orbit = wyckoff_orbit(group, position)
    site_reps = MagneticOrbitalRep.irreps(
        orbit.site_symmetry, spinful=spinful, tol=tol, seed=seed
    )
    return tuple(
        induce_band_representation(
            orbit, rep, momentum_space, device=device, verify=True, tol=max(tol, 1e-9)
        )
        for rep in site_reps
    )


def elementary_band_representation(
    group: MagneticSpaceGroup,
    position: Offset[Any] | sy.MatrixBase | Sequence[Any],
    orbital_rep: MagneticOrbitalRep,
    momentum_space: MomentumSpace | MomentumBlockSpace,
    *,
    device: Device | None = None,
    verify: bool = True,
    tol: float = 1e-9,
) -> MagneticEBR:
    """Construct a certified :class:`MagneticEBR` induced from ``orbital_rep`` at ``position``.

    Raises :class:`ValueError` if the induced band representation is proven
    ``"composite"`` or has ``"unknown"`` elementarity status.
    """
    orbit = wyckoff_orbit(group, position)
    ibr = induce_band_representation(
        orbit, orbital_rep, momentum_space, device=device, verify=verify, tol=tol
    )
    elem = classify_band_representation_elementarity(ibr, tol=max(tol, 1e-6))
    return MagneticEBR(band_rep=ibr, elementarity=elem)


def elementary_band_representations(
    group: MagneticSpaceGroup,
    position: Offset[Any] | sy.MatrixBase | Sequence[Any],
    momentum_space: MomentumSpace | MomentumBlockSpace,
    *,
    spinful: bool = False,
    device: Device | None = None,
    tol: float = 1e-8,
    seed: int = 0,
) -> tuple[MagneticEBR, ...]:
    """Generate certified :class:`MagneticEBR` objects induced from Wyckoff position ``position``.

    Raises :class:`ValueError` if any induced band representation at ``position``
    is ``"composite"`` or ``"unknown"``. For general or uncertified positions,
    use :func:`induce_band_representations`.
    """
    ibrs = induce_band_representations(
        group,
        position,
        momentum_space,
        spinful=spinful,
        device=device,
        tol=tol,
        seed=seed,
    )
    return tuple(
        MagneticEBR(
            band_rep=ibr,
            elementarity=classify_band_representation_elementarity(
                ibr, tol=max(tol, 1e-6)
            ),
        )
        for ibr in ibrs
    )


__all__ = [
    "BandRepElementarity",
    "ElementaryStatus",
    "InducedBandRep",
    "MagneticEBR",
    "MagneticOrbitalRep",
    "SiteSymmetryGroup",
    "WyckoffOrbit",
    "classify_band_representation_elementarity",
    "elementary_band_representation",
    "elementary_band_representations",
    "induce_band_representation",
    "induce_band_representations",
    "relabel_orbital_cells",
    "site_symmetry_group",
    "wyckoff_orbit",
]
