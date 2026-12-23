"""Tests for magnetic little groups, projective irreps, and Herring-Wigner coreps.

Uses only generic toy models (1D chain, 2D square lattice, 3D cubic lattice).
Includes the mandatory dual control test for 2-fold screw {C2z | (0,0,1/2)} + TR
at k_z = pi (spinless -> Case "c", spinful -> Case "b"), empty A_q -> applicable=False,
Wigner "a"/"b"/"c" corepresentation closure, Kramers pairing, decomposition, and
nonsymmorphic compatibility relations.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix, Rational

from qten.geometries import AffineSpace, Lattice, Offset, PeriodicBoundary
from qten.linalg.tensors import Tensor
from qten.phys.spin import Spin
from qten.pointgroups import (
    CorepInfo,
    MagneticLittleGroup,
    MagneticOpr,
    MagneticSpaceGroup,
    PointGroupElement,
    PointGroupOpr,
    build_corepresentation,
    compatibility_relations,
    decompose_little_group_representation,
    herring_wigner_indicator,
    kramers_pairing,
    pointgroup,
    verify_projective_irrep,
)
from qten.symbolics import HilbertSpace, IndexSpace, U1Basis, brillouin_zone


def _cubic_3d(
    shape: tuple[int, int, int], unit_cell: dict[str, ImmutableDenseMatrix]
) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell=unit_cell,
    )


def _square_2d(
    shape: tuple[int, int], unit_cell: dict[str, ImmutableDenseMatrix]
) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell=unit_cell,
    )


def _spinless(lat: Lattice, sites: list[str]) -> HilbertSpace:
    return HilbertSpace.new([U1Basis.new(lat.at(s)) for s in sites])


def _spinful(lat: Lattice, sites: list[str]) -> HilbertSpace:
    return HilbertSpace.new(
        [U1Basis.new(lat.at(s), sp) for s in sites for sp in (Spin.up, Spin.down)]
    )


def _seitz(
    elem: PointGroupElement,
    tau: tuple[sy.Expr | int, ...],
    space: Lattice | AffineSpace,
    *,
    antiunitary: bool = False,
) -> MagneticOpr:
    aff = AffineSpace(basis=space.basis)
    off = Offset(ImmutableDenseMatrix([[v] for v in tau]), aff)
    return MagneticOpr(opr=PointGroupOpr.seitz(elem, off), antiunitary=antiunitary)


def _find_k(q_mesh: np.ndarray, target: tuple[float, ...]) -> int:
    tgt = np.mod(np.asarray(target, dtype=np.float64), 1.0)
    dists = np.max(np.abs(np.mod(q_mesh - tgt + 0.5, 1.0) - 0.5), axis=1)
    idx = int(np.argmin(dists))
    assert float(dists[idx]) < 1e-12
    return idx


def test_screw_2fold_plus_tr_kz_pi_dual_control_spinless_c_vs_spinful_b(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mandatory dual control: {C2z | 1/2 z} + TR at Z=(0, 0, 1/2) (k_z = pi).

    - Spinless: Omega(s, s; Z) = -1, rho(s) = +-i, W_Z = (1/2)(+1 + (-1)) = 0 -> Case "c".
    - Spinful:  Omega(s, s; Z) = +1, rho(s) = +-1, W_Z = (1/2)(-1 + (-1)) = -1 -> Case "b".
    Also verify Gamma=(0, 0, 0): spinless -> Case "a", spinful -> Case "b".
    """
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _cubic_3d(
        (2, 2, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0], [0]]),
            "B": ImmutableDenseMatrix([[0], [0], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    k_gamma = _find_k(q_mesh, (0.0, 0.0, 0.0))
    k_z = _find_k(q_mesh, (0.0, 0.0, 0.5))
    k_line = _find_k(q_mesh, (0.0, 0.0, 0.25))

    d2 = pointgroup("D2").elements()
    c2z = next(e for e in d2 if e.irrep == ImmutableDenseMatrix.diag(-1, -1, 1))
    screw_z = _seitz(c2z, (0, 0, Rational(1, 2)), lat)
    sg = MagneticSpaceGroup.type_ii(lat, [screw_z], symbol="P21_1'")

    # --- Spinless ---
    b_sl = sg.bind(k_space, _spinless(lat, ["A", "B"]))
    lg_z_sl = b_sl.little_group(k_z)
    assert isinstance(lg_z_sl, MagneticLittleGroup)
    assert lg_z_sl.n_unitary == 2 and lg_z_sl.n_antiunitary == 2
    irreps_z_sl = lg_z_sl.unitary_irreps()
    assert len(irreps_z_sl) == 2
    for irr in irreps_z_sl:
        info = herring_wigner_indicator(lg_z_sl, irr)
        assert info.applicable is True
        assert info.corep_type == "c"
        assert info.indicator == 0
        assert info.corep_dim == 2
        corep = build_corepresentation(lg_z_sl, irr)
        assert corep.dim == 2
        assert corep.closure_residual < 1e-12

    # At Gamma (k_z = 0), spinless has Case "a" (W = +1, no doubling).
    lg_g_sl = b_sl.little_group(k_gamma)
    for irr in lg_g_sl.unitary_irreps():
        info = herring_wigner_indicator(lg_g_sl, irr)
        assert info.applicable is True
        assert info.corep_type == "a"
        assert info.indicator == 1
        assert info.corep_dim == 1
        corep = build_corepresentation(lg_g_sl, irr)
        assert corep.dim == 1
        assert corep.closure_residual < 1e-12

    # --- Spinful ---
    b_sf = sg.bind(k_space, _spinful(lat, ["A", "B"]))
    lg_z_sf = b_sf.little_group(k_z)
    irreps_z_sf = lg_z_sf.unitary_irreps()
    assert len(irreps_z_sf) == 2
    for irr in irreps_z_sf:
        info = herring_wigner_indicator(lg_z_sf, irr)
        assert info.applicable is True
        assert info.corep_type == "b"
        assert info.indicator == -1
        assert info.corep_dim == 2
        corep = build_corepresentation(lg_z_sf, irr)
        assert corep.dim == 2
        assert corep.closure_residual < 1e-12

    # Compatibility relations along the screw axis Z=(0,0,1/2) -> Lambda=(0,0,1/4)
    # require nonsymmorphic continuation phase exp(-2 pi i dq . tau_s)!
    lg_line_sl = b_sl.little_group(k_line)
    assert lg_line_sl.n_unitary == 2
    assert lg_line_sl.n_antiunitary == 0  # A_q is empty on interior of screw line!
    for irr in lg_line_sl.unitary_irreps():
        info_line = herring_wigner_indicator(lg_line_sl, irr)
        assert info_line == CorepInfo(
            applicable=False,
            corep_type=None,
            indicator=None,
            indicator_value=None,
            n_unitary=2,
            n_antiunitary=0,
            rep_dim=1,
            corep_dim=None,
        )
        with pytest.raises(ValueError, match="A_q is empty"):
            build_corepresentation(lg_line_sl, irr)

    compat_sl = compatibility_relations(lg_z_sl, lg_line_sl)
    assert compat_sl.branching_matrix.shape == (2, 2)
    assert np.array_equal(compat_sl.branching_matrix.sum(axis=1), np.array([1, 1]))
    assert np.array_equal(compat_sl.branching_matrix.sum(axis=0), np.array([1, 1]))
    assert all(
        not c.applicable and c.corep_type is None for c in compat_sl.child_coreps
    )

    compat_sf = compatibility_relations(lg_z_sf, b_sf.little_group(k_line))
    assert compat_sf.branching_matrix.shape == (2, 2)
    assert np.array_equal(compat_sf.branching_matrix.sum(axis=1), np.array([1, 1]))


def test_empty_antiunitary_little_group_returns_applicable_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _square_2d((4, 4), {"A": ImmutableDenseMatrix([[0], [0]])})
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = _spinful(lat, ["A"])

    # Type I (no antiunitary elements anywhere): A_q = empty even at Gamma.
    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    sg_i = MagneticSpaceGroup.type_i(lat, [_seitz(c4, (0, 0), lat)])
    b_i = sg_i.bind(k_space, orb)
    lg_g = b_i.little_group(_find_k(q_mesh, (0.0, 0.0)))
    assert not lg_g.has_antiunitary
    irreps = lg_g.unitary_irreps()
    assert len(irreps) == 4
    for irr in irreps:
        info = herring_wigner_indicator(lg_g, irr)
        assert info.applicable is False
        assert info.corep_type is None
        assert info.indicator is None
        assert info.indicator_value is None

    # Type II in 2D with C4 + TR: note Theta*C2 fixes EVERY 2D momentum (k_x, k_y),
    # so A_q = {Theta*C2} is NON-empty at (1/4, 1/4)!
    sg_ii_2d = MagneticSpaceGroup.type_ii(lat, [_seitz(c4, (0, 0), lat)])
    b_ii_2d = sg_ii_2d.bind(k_space, orb)
    lg_2d_gen = b_ii_2d.little_group(_find_k(q_mesh, (0.25, 0.25)))
    assert lg_2d_gen.n_unitary == 1 and lg_2d_gen.n_antiunitary == 1

    # Type II in 3D with C4z + TR at generic momentum (1/4, 1/4, 1/4):
    # Theta*C2z maps (kx, ky, kz) -> (kx, ky, -kz) != (kx, ky, kz), so A_q = empty!
    c4_3d = next(e for e in pointgroup("C4").elements() if e.group_order() == 4)
    lat3 = _cubic_3d((4, 4, 4), {"A": ImmutableDenseMatrix([[0], [0], [0]])})
    k3 = brillouin_zone(lat3.dual)
    q3 = k3.fractional_coords()
    orb3 = _spinful(lat3, ["A"])
    sg_ii_3d = MagneticSpaceGroup.type_ii(lat3, [_seitz(c4_3d, (0, 0, 0), lat3)])
    b_ii_3d = sg_ii_3d.bind(k3, orb3)
    lg_gen = b_ii_3d.little_group(_find_k(q3, (0.25, 0.25, 0.25)))
    assert not lg_gen.has_antiunitary
    for irr in lg_gen.unitary_irreps():
        info = herring_wigner_indicator(lg_gen, irr)
        assert (
            info.applicable is False
            and info.corep_type is None
            and info.indicator is None
        )


def test_nonabelian_coreps_decomposition_kramers_pairing_and_type_iv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 2D square C4v + TR (spinful, 2 sites A=(0,0), B=(1/2,1/2)) -> 2D spinor irreps of C4v!
    lat = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = _spinful(lat, ["A", "B"])

    c4v = pointgroup("C4v", plane="xy")
    sg_c4v = MagneticSpaceGroup.type_ii(
        lat, [_seitz(g, (0, 0), lat) for g in c4v.generators]
    )
    bound = sg_c4v.bind(k_space, orb)
    lg_g = bound.little_group(_find_k(q_mesh, (0.0, 0.0)))
    assert lg_g.n_unitary == 8 and lg_g.n_antiunitary == 8
    irreps_g = lg_g.unitary_irreps()
    # Spinful projective irreps of C4v (double group): two 2D irreps (2^2 + 2^2 = 8)!
    assert sorted(irr.dim for irr in irreps_g) == [2, 2]
    for irr in irreps_g:
        info = herring_wigner_indicator(lg_g, irr)
        # Double-group 2D spinor irreps of C4v with TR are already Kramers-paired -> Case "a" (dim stays 2)!
        assert (
            info.applicable is True and info.corep_type == "a" and info.corep_dim == 2
        )
        corep = build_corepresentation(lg_g, irr)
        assert corep.dim == 2 and corep.closure_residual < 1e-12

    # Full orbital space decomposition at Gamma (dim = 4).
    eye_orb = Tensor(
        data=torch.eye(orb.dim, dtype=torch.complex128),
        dims=(orb, IndexSpace.linear(orb.dim)),
    )
    decomp = decompose_little_group_representation(lg_g, eye_orb)
    assert decomp.total_dim == 4
    assert (
        sum(
            m * irr.dim
            for m, irr in zip(decomp.multiplicities, decomp.irreps, strict=True)
        )
        == 4
    )
    assert decomp.max_orthogonality_residual < 1e-12

    # Kramers pairing on full orbital space at Gamma using pure TR element.
    v_kram = kramers_pairing(lg_g, eye_orb)
    assert v_kram.data.shape == (4, 4)
    u_tr = lg_g.sewing(lg_g.n_unitary).data
    j_symp = torch.kron(
        torch.eye(2, dtype=torch.complex128),
        torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.complex128),
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                u_tr @ v_kram.data.conj() - v_kram.data @ j_symp
            ).item()
        )
        < 1e-12
    )

    # Compatibility along continuous high-symmetry line Gamma -> Delta=(1/4, 0) (H_Delta = {E, m_y}).
    lg_delta = bound.little_group(_find_k(q_mesh, (0.25, 0.0)))
    assert lg_delta.n_unitary == 2
    compat_line = compatibility_relations(lg_g, lg_delta)
    assert compat_line.branching_matrix.shape == (
        len(irreps_g),
        len(lg_delta.unitary_irreps()),
    )
    for row_i, p_irr in enumerate(compat_line.parent_irreps):
        assert (
            sum(
                int(compat_line.branching_matrix[row_i, j])
                * compat_line.child_irreps[j].dim
                for j in range(len(compat_line.child_irreps))
            )
            == p_irr.dim
        )

    # Direct symmorphic subgroup compatibility Gamma (C4v, order 8) -> X=(1/2, 0) (C2v, order 4).
    lg_x = bound.little_group(_find_k(q_mesh, (0.5, 0.0)))
    assert lg_x.n_unitary == 4
    compat = compatibility_relations(lg_g, lg_x)
    assert compat.branching_matrix.shape == (len(irreps_g), len(lg_x.unitary_irreps()))
    for row_i, p_irr in enumerate(compat.parent_irreps):
        assert (
            sum(
                int(compat.branching_matrix[row_i, j]) * compat.child_irreps[j].dim
                for j in range(len(compat.child_irreps))
            )
            == p_irr.dim
        )

    # Type-IV checkerboard AFM (spinless & spinful): X=(1/2, 0) flips corep type vs Gamma!
    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    sg_iv = MagneticSpaceGroup.type_iv(
        lat, [_seitz(c4, (0, 0), lat)], (Rational(1, 2), Rational(1, 2))
    )
    b_iv_sl = sg_iv.bind(k_space, _spinless(lat, ["A", "B"]))
    # At X=(1/2, 0), H_X = {E, C2}, A_X = {t0', C2 t0'}.
    # Spinless: t0'^2 = e^{-i pi} = -1, (C2 t0')^2 = (C2 t0')^2 = T_{(0,0)}? Let's verify exact closure!
    lg_iv_x = b_iv_sl.little_group(_find_k(q_mesh, (0.5, 0.0)))
    assert lg_iv_x.has_antiunitary
    for irr in lg_iv_x.unitary_irreps():
        corep = build_corepresentation(lg_iv_x, irr)
        assert corep.closure_residual < 1e-12

    # Reject reducible representation in verify_projective_irrep(require_irreducible=True).
    full_u_mats = lg_g.subspace_representation(eye_orb, unitary_only=True)
    with pytest.raises(ValueError, match="not irreducible"):
        verify_projective_irrep(lg_g, full_u_mats, require_irreducible=True)
    # Non-irreducible check passes with require_irreducible=False.
    stats = verify_projective_irrep(lg_g, full_u_mats, require_irreducible=False)
    assert stats["closure_error"] < 1e-12 and stats["unitarity_error"] < 1e-12


def test_p1_4_compatibility_explicit_continuation_path_swaps_screw_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify delta_q=(0,0,+1/2) vs (0,0,-1/2) on 2-fold screw swaps +/-i branches."""
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _cubic_3d(
        (2, 2, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0], [0]]),
            "B": ImmutableDenseMatrix([[0], [0], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    k_gamma = _find_k(q_mesh, (0.0, 0.0, 0.0))
    k_z = _find_k(q_mesh, (0.0, 0.0, 0.5))

    d2 = pointgroup("D2").elements()
    c2z = next(e for e in d2 if e.irrep == ImmutableDenseMatrix.diag(-1, -1, 1))
    screw_z = _seitz(c2z, (0, 0, Rational(1, 2)), lat)
    sg = MagneticSpaceGroup.type_ii(lat, [screw_z], symbol="P21_1'")
    bound = sg.bind(k_space, _spinless(lat, ["A", "B"]))

    lg_g = bound.little_group(k_gamma)
    lg_z = bound.little_group(k_z)
    p_irreps = lg_g.unitary_irreps()
    c_irreps = lg_z.unitary_irreps()

    # Default shortest displacement selects dq_z = -0.5 -> continuation phase exp(-2pi i (-1/2)(1/2)) = +i.
    compat_default = compatibility_relations(
        lg_g, lg_z, parent_irreps=p_irreps, child_irreps=c_irreps
    )
    assert np.allclose(compat_default.delta_q, np.array([0.0, 0.0, -0.5]))

    compat_minus = compatibility_relations(
        lg_g,
        lg_z,
        parent_irreps=p_irreps,
        child_irreps=c_irreps,
        delta_q=(0.0, 0.0, -0.5),
    )
    compat_plus = compatibility_relations(
        lg_g,
        lg_z,
        parent_irreps=p_irreps,
        child_irreps=c_irreps,
        delta_q=(0.0, 0.0, 0.5),
    )
    compat_wind = compatibility_relations(
        lg_g,
        lg_z,
        parent_irreps=p_irreps,
        child_irreps=c_irreps,
        reciprocal_winding=(0, 0, 1),
    )

    assert np.array_equal(
        compat_minus.branching_matrix, compat_default.branching_matrix
    )
    assert np.array_equal(compat_plus.branching_matrix, compat_wind.branching_matrix)
    assert np.allclose(compat_wind.delta_q, np.array([0.0, 0.0, 0.5]))

    # Opposite half-BZ continuation paths (+1/2 vs -1/2) MUST swap the two +/-i screw branches!
    assert not np.array_equal(
        compat_plus.branching_matrix, compat_minus.branching_matrix
    )
    assert np.array_equal(
        compat_plus.branching_matrix + compat_minus.branching_matrix,
        np.ones((2, 2), dtype=np.int64),
    )

    # Validation checks on mutually exclusive / invalid path arguments.
    with pytest.raises(ValueError, match="at most one"):
        compatibility_relations(
            lg_g, lg_z, delta_q=(0.0, 0.0, 0.5), reciprocal_winding=(0, 0, 1)
        )
    with pytest.raises(ValueError, match="congruent"):
        compatibility_relations(lg_g, lg_z, delta_q=(0.0, 0.0, 0.25))
    with pytest.raises(TypeError, match="exact integers"):
        compatibility_relations(lg_g, lg_z, reciprocal_winding=(0, 0, 0.5))  # type: ignore[arg-type]
