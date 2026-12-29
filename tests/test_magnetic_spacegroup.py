"""Tests for exact magnetic space groups (Types I-IV) and numeric import.

Uses only generic toy models (1D chain, 2D square/triangular lattices, 3D cubic
lattice) with exact symbolic and rationalized numeric tests.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational

from qten.geometries import AffineSpace, Lattice, Offset, PeriodicBoundary
from qten.pointgroups import (
    MagneticOpr,
    MagneticPointElement,
    MagneticPointGroup,
    MagneticSpaceGroup,
    NumericImportReport,
    PointGroupElement,
    PointGroupOpr,
    SpaceGroup,
    pointgroup,
)
from qten.pointgroups.magnetic_spacegroup import _verify_integer_associativity


# ---------------------------------------------------------------------------
# Generic toy-lattice builders
# ---------------------------------------------------------------------------


def _chain_1d(n: int = 4) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[n]])),
        unit_cell={"A": ImmutableDenseMatrix([[0]])},
    )


def _square_2d(shape: tuple[int, int] = (4, 4)) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )


def _triangular_2d(shape: tuple[int, int] = (3, 3)) -> Lattice:
    basis = ImmutableDenseMatrix([[1, Rational(1, 2)], [0, sy.sqrt(3) / 2]])
    return Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )


def _cubic_3d(shape: tuple[int, int, int] = (2, 2, 2)) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0], [0]])},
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


def _assert_group_algebra_and_defects(group: MagneticSpaceGroup) -> None:
    """Independently cross-check mul_table, inverse_table, and integer L(g, h) against MagneticOpr."""
    n = group.order
    d = group.dim
    mul = group.mul_table
    inv = group.inverse_table
    defects = group.translation_defects

    assert mul.shape == (n, n) and mul.dtype == np.int64
    assert inv.shape == (n,) and inv.dtype == np.int64
    assert defects.shape == (n, n, d) and defects.dtype == np.int64

    # Read-only guards.
    with pytest.raises(ValueError):
        mul[0, 0] = 0
    with pytest.raises(ValueError):
        inv[0] = 0
    with pytest.raises(ValueError):
        defects[0, 0, 0] = 0
    with pytest.raises(ValueError):
        group.direct_matrices[0][0, 0] = 0

    group.verify_translation_associativity()

    # Cross-check s(g) s(h) == T_{L(g,h)} s(gh) and s(g)^{-1} == T_{L_inv} s(g^{-1}).
    for g in range(n):
        sg = group.operations[g]
        g_inv, l_inv = group.inverse(g)
        assert g_inv == int(inv[g])
        sg_inv_direct = sg.inv()
        s_ginv = group.operations[g_inv]
        assert sy.simplify(sg_inv_direct.opr.g.irrep - s_ginv.opr.g.irrep).equals(
            sy.zeros(d)
        )
        l_inv_col = ImmutableDenseMatrix([[sy.Integer(v)] for v in l_inv])
        assert sy.simplify(
            sg_inv_direct.opr.offset.rep - (s_ginv.opr.offset.rep + l_inv_col)
        ).equals(sy.zeros(d, 1))

        for h in range(n):
            sh = group.operations[h]
            gh, l_gh = group.multiply(g, h)
            assert gh == int(mul[g, h])
            assert l_gh == tuple(int(v) for v in defects[g, h])
            prod = sg @ sh
            s_gh = group.operations[gh]
            assert prod.antiunitary == s_gh.antiunitary
            assert sy.simplify(prod.opr.g.irrep - s_gh.opr.g.irrep).equals(sy.zeros(d))
            l_col = ImmutableDenseMatrix([[sy.Integer(v)] for v in l_gh])
            assert sy.simplify(
                prod.opr.offset.rep - (s_gh.opr.offset.rep + l_col)
            ).equals(sy.zeros(d, 1))

    # Independent triple check in Python ints (antiunitary g still acts linearly via R_g, no minus sign).
    r_list = [group.direct_matrices[g].tolist() for g in range(n)]
    for g in range(n):
        for h in range(n):
            gh = int(mul[g, h])
            for ell in range(n):
                hl = int(mul[h, ell])
                assert int(mul[gh, ell]) == int(mul[g, hl])
                lhs = [
                    int(defects[g, h, i]) + int(defects[gh, ell, i]) for i in range(d)
                ]
                rhs = [
                    sum(
                        int(r_list[g][i][j]) * int(defects[h, ell, j]) for j in range(d)
                    )
                    + int(defects[g, hl, i])
                    for i in range(d)
                ]
                assert lhs == rhs


# ---------------------------------------------------------------------------
# Types I, II, III, IV construction, classification, and algebra
# ---------------------------------------------------------------------------


def test_type_i_glide_screw_p212121_and_triangular() -> None:
    # 2D square lattice glide group pg: {m_y | (1/2, 0)}
    lat2 = _square_2d()
    my = pointgroup("m", plane="xy").generators[0]
    glide = _seitz(my, (Rational(1, 2), 0), lat2)
    pg = MagneticSpaceGroup.type_i(lat2, [glide], symbol="pg")
    assert pg.group_type == "I"
    assert pg.order == 2
    assert pg.identity_index == 0
    assert not pg.contains_time_reversal
    assert pg.anti_translation is None
    assert pg.antiunitary_coset == ()
    assert pg.multiply(1, 1) == (0, (1, 0))
    assert not pg.has_common_fixpoint((0, 0))
    assert not pg.has_common_fixpoint((Rational(1, 4), Rational(1, 4)))
    _assert_group_algebra_and_defects(pg)

    # Type I can also be constructed from SpaceGroup.
    sg_plain = SpaceGroup.from_generators([glide.opr])
    pg_from_sg = MagneticSpaceGroup.type_i(lat2, sg_plain)
    assert pg_from_sg.order == 2
    assert pg_from_sg.operations == pg.operations

    # 3D nonsymmorphic non-abelian space group P2_1 2_1 2_1 (order 4, three orthogonal 2-fold screws).
    lat3 = _cubic_3d()
    d2_elems = pointgroup("D2").elements()
    c2x = next(e for e in d2_elems if e.irrep == ImmutableDenseMatrix.diag(1, -1, -1))
    c2y = next(e for e in d2_elems if e.irrep == ImmutableDenseMatrix.diag(-1, 1, -1))
    sx = _seitz(c2x, (Rational(1, 2), Rational(1, 2), 0), lat3)
    sy_op = _seitz(c2y, (0, Rational(1, 2), Rational(1, 2)), lat3)
    p212121 = MagneticSpaceGroup.type_i(lat3, [sx, sy_op], symbol="P212121")
    assert p212121.group_type == "I"
    assert p212121.order == 4
    assert not p212121.has_common_fixpoint((0, 0, 0))
    # Verify non-zero integer translation defects exist for every screw square.
    for idx in range(1, 4):
        sq_idx, l_sq = p212121.multiply(idx, idx)
        assert sq_idx == 0
        assert sum(abs(v) for v in l_sq) == 1
    _assert_group_algebra_and_defects(p212121)

    # 2D non-orthogonal triangular lattice p6 (order 6).
    tri = _triangular_2d()
    c6 = next(
        e for e in pointgroup("C6", plane="xy").elements() if e.group_order() == 6
    )
    p6 = MagneticSpaceGroup.type_i(tri, [_seitz(c6, (0, 0), tri)], symbol="p6")
    assert p6.group_type == "I"
    assert p6.order == 6
    assert p6.has_common_fixpoint((0, 0))
    assert p6.magnetic_point_group().group_type == "I"
    assert p6.unitary_point_group().order == 6
    _assert_group_algebra_and_defects(p6)


def test_type_ii_grey_screw_and_triangular() -> None:
    lat3 = _cubic_3d()
    c2z = next(
        e
        for e in pointgroup("D2").elements()
        if e.irrep == ImmutableDenseMatrix.diag(-1, -1, 1)
    )
    screw_z = _seitz(c2z, (0, 0, Rational(1, 2)), lat3)
    g_ii = MagneticSpaceGroup.type_ii(lat3, [screw_z], symbol="P21_1'")
    assert g_ii.group_type == "II"
    assert g_ii.order == 4
    assert g_ii.contains_time_reversal
    assert g_ii.time_reversal_index == 2
    assert g_ii.anti_translation is None
    assert g_ii.anti_translation_index is None
    assert len(g_ii.unitary_subgroup) == 2
    assert len(g_ii.antiunitary_coset) == 2
    assert g_ii.unitary_space_group().group_type == "I"
    assert g_ii.unitary_space_group().order == 2
    assert g_ii.magnetic_point_group().group_type == "II"
    _assert_group_algebra_and_defects(g_ii)

    # Triangular lattice Type II p61' (order 12).
    tri = _triangular_2d()
    c6 = next(
        e for e in pointgroup("C6", plane="xy").elements() if e.group_order() == 6
    )
    p6_grey = MagneticSpaceGroup.type_ii(tri, [_seitz(c6, (0, 0), tri)])
    assert p6_grey.group_type == "II"
    assert p6_grey.order == 12
    assert p6_grey.contains_time_reversal
    _assert_group_algebra_and_defects(p6_grey)

    # Passing an antiunitary generator to type_i or type_ii raises ValueError.
    anti_screw = _seitz(c2z, (0, 0, Rational(1, 2)), lat3, antiunitary=True)
    with pytest.raises(ValueError, match="antiunitary=True"):
        MagneticSpaceGroup.type_i(lat3, [anti_screw])
    with pytest.raises(ValueError, match="antiunitary=True"):
        MagneticSpaceGroup.type_ii(lat3, [anti_screw])


def test_type_iii_nonsymmorphic_2d_and_3d_and_guards() -> None:
    # 2D nonsymmorphic Type III: H = {E, C2z}, a0 = {m_y | (1/2, 0)}'.
    lat2 = _square_2d()
    c2v = pointgroup("C2v", plane="xy").elements()
    c2z = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(-1, -1))
    my = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(1, -1))
    h_gen = _seitz(c2z, (0, 0), lat2)
    a_glide = _seitz(my, (Rational(1, 2), 0), lat2, antiunitary=True)

    g_iii_2d = MagneticSpaceGroup.type_iii(lat2, [h_gen], a_glide)
    assert g_iii_2d.group_type == "III"
    assert g_iii_2d.order == 4
    assert not g_iii_2d.contains_time_reversal
    assert g_iii_2d.anti_translation is None
    assert g_iii_2d.magnetic_point_group().group_type == "III"
    assert g_iii_2d.unitary_space_group().order == 2
    _assert_group_algebra_and_defects(g_iii_2d)

    # 3D nonsymmorphic Type III: P2_1' 2_1' 2_1 (order 4).
    lat3 = _cubic_3d()
    d2 = pointgroup("D2").elements()
    c2z3 = next(e for e in d2 if e.irrep == ImmutableDenseMatrix.diag(-1, -1, 1))
    c2x3 = next(e for e in d2 if e.irrep == ImmutableDenseMatrix.diag(1, -1, -1))
    screw_z = _seitz(c2z3, (0, 0, Rational(1, 2)), lat3)
    anti_screw_x = _seitz(
        c2x3, (Rational(1, 2), Rational(1, 2), 0), lat3, antiunitary=True
    )
    g_iii_3d = MagneticSpaceGroup.type_iii(lat3, [screw_z], anti_screw_x)
    assert g_iii_3d.group_type == "III"
    assert g_iii_3d.order == 4
    assert not g_iii_3d.contains_time_reversal
    assert g_iii_3d.anti_translation is None
    _assert_group_algebra_and_defects(g_iii_3d)

    # Guards: antiunitary=False, linear part already in H, or index > 2 rejected.
    with pytest.raises(ValueError, match="antiunitary=True"):
        MagneticSpaceGroup.type_iii(
            lat2, [h_gen], _seitz(my, (Rational(1, 2), 0), lat2)
        )
    with pytest.raises(ValueError, match="already belongs to the unitary subgroup"):
        MagneticSpaceGroup.type_iii(
            lat2, [h_gen], _seitz(c2z, (0, 0), lat2, antiunitary=True)
        )

    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    ident2 = next(e for e in c2v if e.group_order() == 1)
    with pytest.raises(ValueError, match="Type-III"):
        # H = {E}, a0 = C4' generates C2 in H -> |G/T| = 4 != 2 |H/T| = 2.
        MagneticSpaceGroup.type_iii(
            lat2,
            [_seitz(ident2, (0, 0), lat2)],
            _seitz(c4, (0, 0), lat2, antiunitary=True),
        )


def test_type_iv_black_and_white_bravais_and_incompatibility_guards() -> None:
    # 1D antiferromagnetic chain: H = {E, I}, t_0 = (1/2).
    lat1 = _chain_1d()
    inv1 = pointgroup("Cs", plane="x").generators[0]
    g_iv_1d = MagneticSpaceGroup.type_iv(
        lat1, [_seitz(inv1, (0,), lat1)], (Rational(1, 2),)
    )
    assert g_iv_1d.group_type == "IV"
    assert g_iv_1d.order == 4
    assert not g_iv_1d.contains_time_reversal
    assert g_iv_1d.time_reversal_index is None
    assert g_iv_1d.anti_translation_index == 2
    assert g_iv_1d.anti_translation is not None
    assert g_iv_1d.anti_translation.rep == ImmutableDenseMatrix([[Rational(1, 2)]])
    # Key magnetic group fact: Type-IV space group projects to Type-II (grey) magnetic point group.
    assert g_iv_1d.magnetic_point_group().group_type == "II"
    assert g_iv_1d.multiply(2, 2) == (0, (1,))
    assert not g_iv_1d.has_common_fixpoint((0,))
    _assert_group_algebra_and_defects(g_iv_1d)

    # 2D square checkerboard AFM: H = C4, t_0 = (1/2, 1/2).
    lat2 = _square_2d()
    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    g_iv_2d = MagneticSpaceGroup.type_iv(
        lat2, [_seitz(c4, (0, 0), lat2)], (Rational(1, 2), Rational(1, 2))
    )
    assert g_iv_2d.group_type == "IV"
    assert g_iv_2d.order == 8
    assert g_iv_2d.anti_translation is not None
    assert g_iv_2d.anti_translation.rep == ImmutableDenseMatrix(
        [[Rational(1, 2)], [Rational(1, 2)]]
    )
    _assert_group_algebra_and_defects(g_iv_2d)

    # Equivalent construction directly via from_generators.
    ident2 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 1
    )
    a0 = _seitz(ident2, (Rational(1, 2), Rational(1, 2)), lat2, antiunitary=True)
    g_iv_2d_gen = MagneticSpaceGroup.from_generators(
        lat2, [_seitz(c4, (0, 0), lat2), a0]
    )
    assert g_iv_2d_gen.group_type == "IV"
    assert g_iv_2d_gen.order == 8
    assert g_iv_2d_gen.anti_translation == g_iv_2d.anti_translation
    _assert_group_algebra_and_defects(g_iv_2d_gen)

    # 3D nonsymmorphic Type IV: P2_1 + anti-translation (1/2, 1/2, 0).
    lat3 = _cubic_3d()
    c2z = next(
        e
        for e in pointgroup("D2").elements()
        if e.irrep == ImmutableDenseMatrix.diag(-1, -1, 1)
    )
    g_iv_3d = MagneticSpaceGroup.type_iv(
        lat3,
        [_seitz(c2z, (0, 0, Rational(1, 2)), lat3)],
        (Rational(1, 2), Rational(1, 2), 0),
    )
    assert g_iv_3d.group_type == "IV"
    assert g_iv_3d.order == 4
    _assert_group_algebra_and_defects(g_iv_3d)

    # Reject t_0 incompatible with C4: (C4 - I)(1/2, 0) = (-1/2, 1/2) not in Z^2.
    with pytest.raises(ValueError, match="incompatible"):
        MagneticSpaceGroup.type_iv(
            lat2, [_seitz(c4, (0, 0), lat2)], (Rational(1, 2), 0)
        )
    # Same failure through raw from_generators (generates non-primitive unitary translation).
    bad_a0 = _seitz(ident2, (Rational(1, 2), 0), lat2, antiunitary=True)
    with pytest.raises(ValueError, match="Non-primitive unitary translation"):
        MagneticSpaceGroup.from_generators(lat2, [_seitz(c4, (0, 0), lat2), bad_a0])

    # Reject 2 t_0 not in Z^2.
    with pytest.raises(ValueError, match="2 t_0"):
        MagneticSpaceGroup.type_iv(
            lat2, [_seitz(ident2, (0, 0), lat2)], (Rational(1, 3), 0)
        )

    # Reject integer t_0 (that is Type II).
    with pytest.raises(ValueError, match="type_ii"):
        MagneticSpaceGroup.type_iv(lat2, [_seitz(ident2, (0, 0), lat2)], (1, 0))

    # Reject two distinct anti-translations (their product is a non-primitive unitary translation).
    a_x = _seitz(ident2, (Rational(1, 2), 0), lat2, antiunitary=True)
    a_y = _seitz(ident2, (0, Rational(1, 2)), lat2, antiunitary=True)
    with pytest.raises(ValueError, match="Non-primitive unitary translation"):
        MagneticSpaceGroup.from_generators(lat2, [a_x, a_y])


# ---------------------------------------------------------------------------
# Primitive unitary translation lattice enforcement
# ---------------------------------------------------------------------------


def test_primitive_unitary_translation_enforcement() -> None:
    lat2 = _square_2d()
    c2v = pointgroup("C2v", plane="xy").elements()
    ident2 = next(e for e in c2v if e.group_order() == 1)
    my = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(1, -1))
    c2z = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(-1, -1))

    # Direct unitary half-translation (supercell / centered cell) is rejected.
    half_tx = _seitz(ident2, (Rational(1, 2), 0), lat2)
    with pytest.raises(ValueError, match="Non-primitive unitary translation"):
        MagneticSpaceGroup.from_generators(lat2, [half_tx])

    # Same linear part with incompatible translations generates a non-primitive unitary translation.
    m0 = _seitz(my, (0, 0), lat2)
    m_half = _seitz(my, (Rational(1, 2), 0), lat2)
    with pytest.raises(ValueError, match="Non-primitive unitary translation"):
        MagneticSpaceGroup.from_generators(lat2, [m0, m_half])

    # Two rotations around different centers with 1/3 shift generate a 1/3 unitary translation.
    r0 = _seitz(c2z, (0, 0), lat2)
    r_shift = _seitz(c2z, (Rational(1, 3), 0), lat2)
    with pytest.raises(ValueError, match="Non-primitive unitary translation"):
        MagneticSpaceGroup.from_generators(lat2, [r0, r_shift])

    # Non-isometry on rectangular lattice: C4 integer matrix is NOT orthogonal on diag(2, 1).
    rect = AffineSpace(basis=ImmutableDenseMatrix.diag(2, 1))
    x, y = sy.symbols("x y")
    bad_c4_elem = PointGroupElement(
        irrep=ImmutableDenseMatrix([[0, -1], [1, 0]]),
        axes=(x, y),
    )
    bad_op = MagneticOpr(
        opr=PointGroupOpr._from_parts(  # type: ignore[attr-defined]
            bad_c4_elem,
            Offset(ImmutableDenseMatrix([[0], [0]]), rect),
        ),
        antiunitary=False,
    )
    with pytest.raises(ValueError, match="Euclidean isometry"):
        MagneticSpaceGroup.from_generators(rect, [bad_op])

    # ReciprocalLattice is rejected.
    with pytest.raises(TypeError, match="ReciprocalLattice"):
        MagneticSpaceGroup.from_generators(lat2.dual, [_seitz(ident2, (0, 0), lat2)])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Strict exactness vs. numeric snapping counterexamples
# ---------------------------------------------------------------------------


def test_strict_exact_forbids_floats_and_zero_snapping() -> None:
    lat2 = _square_2d()
    c2v = pointgroup("C2v", plane="xy").elements()
    ident2 = next(e for e in c2v if e.group_order() == 1)
    my = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(1, -1))
    aff2 = AffineSpace(basis=lat2.basis)

    # 1. Exact constructors reject sy.Float in basis, offset, anti_translation, and shift_origin.
    float_space = AffineSpace(basis=ImmutableDenseMatrix([[sy.Float(1.0), 0], [0, 1]]))
    with pytest.raises(ValueError, match="Float|floating-point"):
        MagneticSpaceGroup.from_generators(float_space, [_seitz(ident2, (0, 0), lat2)])

    float_offset = Offset(ImmutableDenseMatrix([[sy.Float(0.5)], [0]]), aff2)
    float_glide = MagneticOpr(
        opr=PointGroupOpr.seitz(my, float_offset), antiunitary=False
    )
    with pytest.raises(ValueError, match="Float|floating-point"):
        MagneticSpaceGroup.from_generators(lat2, [float_glide])

    # Even sy.Float(0.0) in offset is forbidden on the exact path.
    float_zero = Offset(ImmutableDenseMatrix([[sy.Float(0.0)], [0]]), aff2)
    float_id = MagneticOpr(
        opr=PointGroupOpr.seitz(ident2, float_zero), antiunitary=False
    )
    with pytest.raises(ValueError, match="Float|floating-point"):
        MagneticSpaceGroup.from_generators(lat2, [float_id])

    with pytest.raises(ValueError, match="floating-point|Float"):
        MagneticSpaceGroup.type_iv(lat2, [_seitz(ident2, (0, 0), lat2)], (0.5, 0))

    pg = MagneticSpaceGroup.type_i(lat2, [_seitz(my, (Rational(1, 2), 0), lat2)])
    with pytest.raises(ValueError, match="floating-point|Float"):
        pg.shift_origin((0.25, 0))
    with pytest.raises(ValueError, match="floating-point|Float"):
        pg.shift_origin((sy.Float(0.25), 0))

    # 2. Tiny exact rationals (10^-12 << 10^-10) must NEVER be snapped to zero or integers!
    tiny = Rational(1, 10**12)
    tiny_t = _seitz(ident2, (tiny, 0), lat2)
    with pytest.raises(ValueError, match="Non-primitive unitary translation"):
        MagneticSpaceGroup.from_generators(lat2, [tiny_t])

    # Perturbed glide {m_y | (1/2 + 10^-12, 0)} squares to non-integer translation 2e-12 -> rejected.
    perturbed_glide = _seitz(my, (Rational(1, 2) + tiny, 0), lat2)
    with pytest.raises(ValueError, match="Non-primitive unitary translation"):
        MagneticSpaceGroup.from_generators(lat2, [perturbed_glide])

    # Perturbed anti-translation t_0 = (1/2 + 10^-12, 0) violates 2 t_0 in Z^2 -> rejected.
    with pytest.raises(ValueError, match="2 t_0"):
        MagneticSpaceGroup.type_iv(
            lat2, [_seitz(ident2, (0, 0), lat2)], (Rational(1, 2) + tiny, 0)
        )


# ---------------------------------------------------------------------------
# Explicit opt-in numeric import with approximation error reporting
# ---------------------------------------------------------------------------


def test_explicit_numeric_import_and_error_reporting() -> None:
    # 1. Triangular 2D p6 imported from noisy Cartesian floating-point matrices.
    tri = _triangular_2d()
    theta = np.pi / 3.0
    r_c6_cart = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    noise_r = np.array([[2e-9, -3e-9], [1e-9, -2e-9]], dtype=np.float64)
    noise_t = np.array([4e-9, -5e-9], dtype=np.float64)
    g_tri, rep_tri = MagneticSpaceGroup.from_numeric(
        tri,
        [(r_c6_cart + noise_r, noise_t, False)],
        coordinate_system="cartesian",
        matrix_tol=1e-6,
        translation_tol=1e-6,
        orthogonality_tol=1e-6,
    )
    assert isinstance(rep_tri, NumericImportReport)
    assert g_tri.group_type == "I"
    assert g_tri.order == 6
    assert 1e-10 < rep_tri.max_matrix_error < 1e-7
    assert 1e-10 < rep_tri.max_translation_error < 1e-7
    assert 1e-10 < rep_tri.max_orthogonality_error < 1e-7
    assert rep_tri.n_input_operations == 1
    assert rep_tri.n_group_operations == 6
    _assert_group_algebra_and_defects(g_tri)

    # 2. 3D P2_1 2_1 2_1 + Type-IV anti-translation from noisy direct tuples.
    lat3 = _cubic_3d()
    r_c2x = np.diag([1.0, -1.0, -1.0]) + 1e-8 * np.array(
        [[0.5, -0.2, 0.1], [0.2, -0.4, 0.3], [-0.1, 0.2, 0.3]]
    )
    r_c2y = np.diag([-1.0, 1.0, -1.0])
    g_num_3d, rep_3d = MagneticSpaceGroup.from_numeric(
        lat3,
        [
            (r_c2x, [0.5 + 3e-8, 0.5 - 2e-8, 1e-8], False),
            (r_c2y, [0.0, 0.5, 0.5], False),
            (np.eye(3), [0.5 - 1e-8, 0.5 + 1e-8, 0.5], True),
        ],
        coordinate_system="direct",
    )
    assert g_num_3d.group_type == "IV"
    assert g_num_3d.order == 8
    assert g_num_3d.anti_translation is not None
    assert g_num_3d.anti_translation.rep == ImmutableDenseMatrix(
        [[Rational(1, 2)], [Rational(1, 2)], [Rational(1, 2)]]
    )
    assert 1e-9 < rep_3d.max_translation_error < 1e-6
    assert 1e-9 < rep_3d.max_matrix_error < 1e-6
    # Verify 3D raw numeric import attaches exact O(3) rotation3 automatically.
    assert all(op.opr.g.rotation3 is not None for op in g_num_3d.operations)
    _assert_group_algebra_and_defects(g_num_3d)

    # 3. Importing a MagneticOpr containing sy.Float works via from_numeric.
    lat2 = _square_2d()
    my = pointgroup("m", plane="xy").generators[0]
    float_glide = MagneticOpr(
        opr=PointGroupOpr.seitz(
            my,
            Offset(
                ImmutableDenseMatrix([[sy.Float(0.50000001)], [sy.Float(-1e-9)]]),
                AffineSpace(lat2.basis),
            ),
        ),
        antiunitary=False,
    )
    g_glide, rep_glide = MagneticSpaceGroup.from_numeric(lat2, [float_glide])
    assert g_glide.group_type == "I"
    assert g_glide.order == 2
    assert g_glide.translations_exact[1] == ImmutableDenseMatrix(
        [[Rational(1, 2)], [0]]
    )
    assert 1e-9 < rep_glide.max_translation_error < 1e-7

    # 4. Tolerance & denominator & orthogonality rejections.
    with pytest.raises(ValueError, match="matrix_tol"):
        MagneticSpaceGroup.from_numeric(
            lat2,
            [(np.array([[1.0, 1e-3], [0.0, 1.0]]), [0.0, 0.0], False)],
            matrix_tol=1e-6,
        )
    with pytest.raises(ValueError, match="translation_tol"):
        MagneticSpaceGroup.from_numeric(
            lat2,
            [(np.diag([1.0, -1.0]), [0.5 + 1e-3, 0.0], False)],
            translation_tol=1e-6,
        )
    with pytest.raises(ValueError, match="translation_tol"):
        # 1/7 cannot be rationalized with max_denominator=6 within 1e-6.
        MagneticSpaceGroup.from_numeric(
            lat2,
            [(np.eye(2), [1.0 / 7.0, 0.0], False)],
            max_denominator=6,
            translation_tol=1e-6,
        )
    rect = AffineSpace(basis=ImmutableDenseMatrix.diag(2, 1))
    with pytest.raises(ValueError, match="orthogonality"):
        MagneticSpaceGroup.from_numeric(
            rect,
            [(np.array([[0.0, -1.0], [1.0, 0.0]]), [0.0, 0.0], False)],
            coordinate_system="direct",
        )


# ---------------------------------------------------------------------------
# Origin shifts, canonicalization, coboundary invariance, and defect verifier
# ---------------------------------------------------------------------------


def test_shift_origin_canonicalize_coboundary_and_irrational_shift() -> None:
    lat2 = _square_2d()
    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    g_iv = MagneticSpaceGroup.type_iv(
        lat2, [_seitz(c4, (0, 0), lat2)], (Rational(1, 2), Rational(1, 2))
    )

    # Exact irrational origin shift s = (sqrt(2), -sqrt(3)/2).
    s_vec = ImmutableDenseMatrix([[sy.sqrt(2)], [-sy.sqrt(3) / 2]])
    g_shifted = g_iv.shift_origin(s_vec, canonicalize=False)

    # Verify tau'_g = tau_g + (R_g - I) s and EXACT invariance of L(g, h) before canonicalize.
    eye2 = sy.eye(2)
    for idx in range(g_iv.order):
        r_g = g_iv.operations[idx].opr.g.irrep
        expected_tau = sy.simplify(g_iv.translations_exact[idx] + (r_g - eye2) @ s_vec)
        assert sy.simplify(g_shifted.translations_exact[idx] - expected_tau).equals(
            sy.zeros(2, 1)
        )
    assert np.array_equal(g_shifted.translation_defects, g_iv.translation_defects)
    _assert_group_algebra_and_defects(g_shifted)

    # Shifting back by -s restores exact translations verbatim.
    g_back = g_shifted.shift_origin(-s_vec, canonicalize=False)
    for idx in range(g_iv.order):
        assert sy.simplify(
            g_back.translations_exact[idx] - g_iv.translations_exact[idx]
        ).equals(sy.zeros(2, 1))

    # Canonicalize changes L(g, h) by an exact integer 2-coboundary -(n_g + R_g n_h - n_{gh}).
    g_can = g_shifted.canonicalize()
    n_vecs: list[np.ndarray] = []
    for idx in range(g_shifted.order):
        diff = sy.simplify(
            g_shifted.translations_exact[idx] - g_can.translations_exact[idx]
        )
        n_vecs.append(np.array([int(diff[0, 0]), int(diff[1, 0])], dtype=np.int64))
    for g in range(g_can.order):
        r_g_np = g_can.direct_matrices[g]
        for h in range(g_can.order):
            gh = int(g_can.mul_table[g, h])
            coboundary = n_vecs[g] + r_g_np @ n_vecs[h] - n_vecs[gh]
            assert np.array_equal(
                g_can.translation_defects[g, h] - g_shifted.translation_defects[g, h],
                -coboundary,
            )
    _assert_group_algebra_and_defects(g_can)


def test_non_canonical_operations_and_associativity_verifier_catches_corruption() -> (
    None
):
    lat2 = _square_2d()
    c2v = pointgroup("C2v", plane="xy").elements()
    ident2 = next(e for e in c2v if e.group_order() == 1)
    my = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(1, -1))

    # Non-canonical representatives with non-zero integer identity translation (2, -1) and glide (5/2, 3).
    op_e = _seitz(ident2, (2, -1), lat2)
    op_g = _seitz(my, (Rational(5, 2), 3), lat2)
    g_noncan = MagneticSpaceGroup.from_operations(
        lat2, [op_g, op_e], canonicalize=False
    )
    assert g_noncan.identity_index == 0
    assert g_noncan.translations_exact[0] == ImmutableDenseMatrix([[2], [-1]])
    assert g_noncan.translations_exact[1] == ImmutableDenseMatrix(
        [[Rational(5, 2)], [3]]
    )
    assert (
        g_noncan.index_of(_seitz(my, (Rational(1, 2), 0), lat2), modulo_lattice=True)
        == 1
    )
    with pytest.raises(KeyError, match="stored representative"):
        g_noncan.index_of(_seitz(my, (Rational(1, 2), 0), lat2), modulo_lattice=False)
    _assert_group_algebra_and_defects(g_noncan)

    # Corrupt a non-cocycle entry (y-component of L(m_y, m_y), where R_{m_y} flips y so
    # L(g,g)+L(e,g) != R_g L(g,g)+L(g,e)) and confirm verifier catches it immediately.
    bad_defects = g_noncan.translation_defects.copy()
    bad_defects[1, 1, 1] += 1
    with pytest.raises(ValueError, match="associativity failed"):
        _verify_integer_associativity(
            g_noncan.mul_table,
            g_noncan.inverse_table,
            bad_defects,
            np.stack(g_noncan.direct_matrices, axis=0),
            g_noncan.identity_index,
        )


# ---------------------------------------------------------------------------
# PlacedMagneticPointGroup interop & 2D rotation3 distinction
# ---------------------------------------------------------------------------


def test_placed_point_group_roundtrip_and_2d_rotation3_distinction() -> None:
    lat2 = _square_2d()
    center = Offset(ImmutableDenseMatrix([[Rational(1, 4)], [Rational(1, 4)]]), lat2)
    mg = MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
    placed = mg.fixpoint_at(center)

    msg = MagneticSpaceGroup.from_placed_point_group(placed, canonicalize=False)
    assert msg.group_type == "II"
    assert msg.order == placed.group.order
    assert msg.has_common_fixpoint(center)
    roundtrip = msg.to_placed_point_group(center, canonicalize=False)
    assert roundtrip.group.order == placed.group.order
    _assert_group_algebra_and_defects(msg)

    # Without a Lattice, canonicalized representatives differ by Z^2 from (I-R)c -> require canonicalize=True.
    aff2 = AffineSpace(basis=lat2.basis)
    center_big = Offset(
        ImmutableDenseMatrix([[Rational(5, 4)], [Rational(1, 4)]]), aff2
    )
    placed_aff = mg.fixpoint_at(center_big)
    msg_aff_can = MagneticSpaceGroup.from_placed_point_group(
        placed_aff, lattice=aff2, canonicalize=True
    )
    assert msg_aff_can.has_common_fixpoint(center_big)
    with pytest.raises(ValueError, match="canonicalize=True"):
        msg_aff_can.to_placed_point_group(center_big, canonicalize=False)
    placed_back = msg_aff_can.to_placed_point_group(center_big, canonicalize=True)
    assert placed_back.group.order == placed_aff.group.order

    # Nonsymmorphic glide group cannot be converted to PlacedMagneticPointGroup.
    my = pointgroup("m", plane="xy").generators[0]
    glide_grp = MagneticSpaceGroup.type_i(lat2, [_seitz(my, (Rational(1, 2), 0), lat2)])
    with pytest.raises(ValueError, match="common fixpoint"):
        glide_grp.to_placed_point_group(center)

    # 2D operations sharing the same 2x2 spatial matrix diag(1, -1) but distinct 3D rotation3
    # (C2x: z -> -z vs sigma_xz: z -> +z) must remain distinct group elements (order 4).
    x, y = sy.symbols("x y")
    r_2d = ImmutableDenseMatrix.diag(1, -1)
    c2x_2d = PointGroupElement(
        irrep=r_2d,
        axes=(x, y),
        rotation3=ImmutableDenseMatrix.diag(1, -1, -1),
    )
    sig_xz_2d = PointGroupElement(
        irrep=r_2d,
        axes=(x, y),
        rotation3=ImmutableDenseMatrix.diag(1, -1, 1),
    )
    # Give them different translations (valid because their product is sigma_xy with rotation3=diag(1,1,-1), not identity!).
    op_c2x = _seitz(c2x_2d, (0, 0), lat2)
    op_sig = _seitz(sig_xz_2d, (Rational(1, 2), 0), lat2)
    g_rot3 = MagneticSpaceGroup.from_generators(lat2, [op_c2x, op_sig])
    assert g_rot3.group_type == "I"
    assert g_rot3.order == 4
    # Note: op_c2x @ op_sig = ({I_2 | (1/2, 0)}, rot3 = diag(1, 1, -1) = sigma_xy), which is a z-mirror glide, NOT a pure translation!
    assert g_rot3.magnetic_point_group().order == 4
    _assert_group_algebra_and_defects(g_rot3)
    # Also confirm MagneticPointElement roundtrip is consistent.
    assert any(
        isinstance(e, MagneticPointElement)
        and e.element.rotation3 == ImmutableDenseMatrix.diag(1, 1, -1)
        for e in g_rot3.magnetic_point_group().elements
    )


# ---------------------------------------------------------------------------
# Edge-case regressions: low-dim rotation3 restriction, INT64_MIN overflow, noncanonical Type IV
# ---------------------------------------------------------------------------


def test_low_dim_rotation3_restriction_compatibility_and_explicit_embedding() -> None:
    lat2 = _square_2d()
    x, y = sy.symbols("x y")

    # Contradictory 2D operation: R_dir = I_2, R_3 = -I_3, tau = (1/2, 0).
    # 3D inversion restricts to -I_2 on every 2D subspace, never +I_2.
    bad_elem = PointGroupElement(
        irrep=ImmutableDenseMatrix.eye(2),
        axes=(x, y),
        rotation3=-ImmutableDenseMatrix.eye(3),
    )
    for anti in (False, True):
        bad_op = _seitz(bad_elem, (Rational(1, 2), 0), lat2, antiunitary=anti)
        with pytest.raises(ValueError, match="R_3 E != E R_cart"):
            MagneticSpaceGroup.from_generators(lat2, [bad_op])

    # 1D contradiction: R_dir = [[1]] on x-axis paired with 3D mirror flipping x.
    lat1 = _chain_1d()
    bad_1d = PointGroupElement(
        irrep=ImmutableDenseMatrix([[1]]),
        axes=(x,),
        rotation3=ImmutableDenseMatrix.diag(-1, 1, 1),
    )
    with pytest.raises(ValueError, match="R_3 E != E R_cart"):
        MagneticSpaceGroup.from_generators(lat1, [_seitz(bad_1d, (0,), lat1)])

    # Custom non-(x, y, z) axes with rotation3 require an explicit orthonormal embedding E.
    u, v = sy.symbols("u v")
    custom_c2 = PointGroupElement(
        irrep=ImmutableDenseMatrix.diag(-1, -1),
        axes=(u, v),
        rotation3=ImmutableDenseMatrix.diag(-1, -1, 1),
    )
    custom_op = _seitz(custom_c2, (0, 0), lat2)
    with pytest.raises(ValueError, match="Cannot infer 3D embedding"):
        MagneticSpaceGroup.from_generators(lat2, [custom_op])

    emb_xy = ImmutableDenseMatrix([[1, 0], [0, 1], [0, 0]])
    g_custom = MagneticSpaceGroup.from_generators(lat2, [custom_op], embedding=emb_xy)
    assert g_custom.group_type == "I" and g_custom.order == 2
    assert g_custom.embedding == emb_xy
    assert g_custom.shift_origin((Rational(1, 4), 0)).embedding == emb_xy
    assert g_custom.canonicalize().embedding == emb_xy

    # Non-orthonormal or float embedding is rejected.
    with pytest.raises(ValueError, match="orthonormal"):
        MagneticSpaceGroup.from_generators(
            lat2, [custom_op], embedding=ImmutableDenseMatrix([[2, 0], [0, 1], [0, 0]])
        )
    with pytest.raises(ValueError, match="Float"):
        MagneticSpaceGroup.from_generators(
            lat2,
            [custom_op],
            embedding=ImmutableDenseMatrix([[sy.Float(1.0), 0], [0, 1], [0, 0]]),
        )

    # Tilted 2D plane cut: C3v on plane=(1, 1, 1) passes with its exact orthonormal embedding E.
    from qten.pointgroups._registry import _plane_onb

    first, second = _plane_onb((1, 1, 1))
    emb_111 = ImmutableDenseMatrix(first.row_join(second))
    c3v_111 = pointgroup("C3v", plane=(1, 1, 1))
    tri = _triangular_2d()
    ops_111 = [_seitz(g, (0, 0), tri) for g in c3v_111.generators]
    # Without explicit embedding, standard xy embedding disagrees with tilted 3D rotation3.
    with pytest.raises(ValueError, match="R_3 E != E R_cart"):
        MagneticSpaceGroup.from_generators(tri, ops_111)
    g_111 = MagneticSpaceGroup.from_generators(tri, ops_111, embedding=emb_111)
    assert g_111.group_type == "I" and g_111.order == 6
    _assert_group_algebra_and_defects(g_111)


def test_int64_min_overflow_guard_and_noncanonical_type_iv_properties() -> None:
    # INT64_MIN = -2**63 counterexample: np.abs(INT64_MIN) overflows negative in int64,
    # so the guard MUST inspect Python big-int extrema and fall back to exact big-int check.
    mul = np.array([[0, 1], [1, 0]], dtype=np.int64)
    inv = np.array([0, 1], dtype=np.int64)
    r_mats = np.array([[[1]], [[-1]]], dtype=np.int64)
    bad_l = np.zeros((2, 2, 1), dtype=np.int64)
    bad_l[1, 1, 0] = np.int64(-(1 << 63))
    with pytest.raises(ValueError, match="associativity failed"):
        _verify_integer_associativity(mul, inv, bad_l, r_mats, 0)

    # Noncanonical Type-IV group: s(e) = {I | (1, 0)}, s(a) = Theta {I | (3/2, 0)}.
    lat2 = _square_2d()
    ident2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 1
    )
    op_e = _seitz(ident2, (1, 0), lat2, antiunitary=False)
    op_a = _seitz(ident2, (Rational(3, 2), 0), lat2, antiunitary=True)
    g_nc_iv = MagneticSpaceGroup.from_operations(lat2, [op_e, op_a], canonicalize=False)
    assert g_nc_iv.group_type == "IV"
    assert not g_nc_iv.is_canonical
    assert g_nc_iv.identity_translation == (1, 0)
    assert g_nc_iv.anti_translation is not None
    assert g_nc_iv.anti_translation.rep == ImmutableDenseMatrix([[Rational(3, 2)], [0]])
    assert g_nc_iv.canonical_anti_translation is not None
    assert g_nc_iv.canonical_anti_translation.rep == ImmutableDenseMatrix(
        [[Rational(1, 2)], [0]]
    )
    assert g_nc_iv.multiply(1, 1) == (0, (2, 0))
    assert g_nc_iv.inverse(1) == (1, (-3, 0))
    _assert_group_algebra_and_defects(g_nc_iv)

    g_can_iv = g_nc_iv.canonicalize()
    assert g_can_iv.is_canonical
    assert g_can_iv.identity_translation == (0, 0)
    assert g_can_iv.anti_translation == g_nc_iv.canonical_anti_translation
    assert g_can_iv.multiply(1, 1) == (0, (1, 0))
    assert g_can_iv.inverse(1) == (1, (-1, 0))
    _assert_group_algebra_and_defects(g_can_iv)
