"""Tests for 1651 MSG catalog, Wyckoff orbits, site symmetry, MEBRs,
non-Cartesian PointGroupBasis, arbitrary low-dim embeddings, and unit-cell relabeling.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational, sqrt
import torch

from qten.geometries import AffineSpace, Lattice, Offset, PeriodicBoundary
from qten.phys.spin import Spin
from qten.pointgroups import (
    BandRepElementarity,
    MagneticEBR,
    MagneticOpr,
    MagneticOrbitalRep,
    MagneticSpaceGroup,
    PointGroupBasis,
    PointGroupElement,
    PointGroupOpr,
    classify_band_representation_elementarity,
    elementary_band_representation,
    elementary_band_representations,
    identify_magnetic_spacegroup,
    induce_band_representation,
    induce_band_representations,
    list_magnetic_spacegroups,
    lookup_magnetic_spacegroup,
    magnetic_spacegroup_database_conversion,
    magnetic_spacegroup_from_database,
    pointgroup,
    relabel_orbital_cells,
    site_symmetry_group,
    transform_conventional_positions,
    wyckoff_orbit,
)
from qten.symbolics import HilbertSpace, U1Basis, brillouin_zone


def _find_k(q_mesh: np.ndarray, target: tuple[float, ...]) -> int:
    t = np.asarray(target, dtype=np.float64)
    diffs = np.mod(q_mesh - t + 0.5, 1.0) - 0.5
    dists = np.max(np.abs(diffs), axis=1)
    idx = int(np.argmin(dists))
    assert float(dists[idx]) < 1e-10
    return idx


def _seitz(
    elem: PointGroupElement,
    tau_frac: tuple[int | sy.Expr, ...],
    lat: Lattice,
    *,
    antiunitary: bool = False,
) -> MagneticOpr:
    off = Offset(
        rep=ImmutableDenseMatrix([[sy.sympify(v)] for v in tau_frac]),
        space=AffineSpace(basis=lat.basis),
    )
    return MagneticOpr(opr=PointGroupOpr.seitz(elem, off), antiunitary=antiunitary)


# ---------------------------------------------------------------------------
# 1. 1,651 Magnetic Space Group catalog & exact primitive-cell roundtrip
# ---------------------------------------------------------------------------


def test_msg_catalog_1651_counts_and_lookups() -> None:
    all_msgs = list_magnetic_spacegroups()
    assert len(all_msgs) == 1651
    assert len(list_magnetic_spacegroups(group_type="I")) == 230
    assert len(list_magnetic_spacegroups(group_type="II")) == 230
    assert len(list_magnetic_spacegroups(group_type="III")) == 674
    assert len(list_magnetic_spacegroups(group_type="IV")) == 517

    # Cross-scheme lookup (UNI, BNS, OG, Litvin).
    info = lookup_magnetic_spacegroup(1651)
    assert info.uni_number == 1651
    assert info.bns_number == "230.149"
    assert info.og_number == "230.5.1651"
    assert info.group_type == "III"
    assert lookup_magnetic_spacegroup("BNS:230.149") == info
    assert lookup_magnetic_spacegroup("230.149") == info
    assert lookup_magnetic_spacegroup("OG:230.5.1651") == info
    assert lookup_magnetic_spacegroup("230.5.1651") == info
    assert lookup_magnetic_spacegroup("UNI:1651") == info
    assert lookup_magnetic_spacegroup(f"LITVIN:{info.litvin_number}") == info

    sg_194 = list_magnetic_spacegroups(number=194)
    assert len(sg_194) > 0
    assert all(e.number == 194 for e in sg_194)


@pytest.mark.parametrize(
    "query,expected_type,expected_det_p",
    [
        (1, "I", Rational(1)),  # P1 (triclinic primitive, Type I)
        (2, "II", Rational(1)),  # P11' (triclinic Type II)
        (15, "II", Rational(1)),  # P2_11' (monoclinic nonsymmorphic Type II)
        (160, "IV", Rational(1)),  # P_a mm2 (orthorhombic Type IV)
        (166, "III", Rational(1)),  # P m c' 2_1' (orthorhombic Type III)
        (1200, "IV", Rational(1, 2)),  # I-centered tetragonal Type IV
        (
            "166.98",
            "II",
            Rational(1, 3),
        ),  # R-centered trigonal Type II (3-fold centering)
        (1500, "III", Rational(1)),  # Hexagonal P6_3/mmc Type III
        (1651, "III", Rational(1, 2)),  # BCC cubic Ia-3d Type III
    ],
)
def test_msg_database_exact_primitive_import_and_identify_roundtrip(
    query: int | str, expected_type: str, expected_det_p: Rational
) -> None:
    sg, info, p_mat = magnetic_spacegroup_database_conversion(query)
    assert sg.group_type == expected_type
    assert info.group_type == expected_type
    assert sy.simplify(p_mat.det() - expected_det_p) == 0
    assert sg.is_canonical

    # Exact primitive lattice metric invariance holds for every operation.
    identified = identify_magnetic_spacegroup(sg)
    assert identified.uni_number == info.uni_number
    assert identified.bns_number == info.bns_number

    # Convenience helper matches directly.
    sg_direct = magnetic_spacegroup_from_database(info.bns_number)
    assert sg_direct.order == sg.order
    assert sg_direct.group_type == sg.group_type

    # Conventional-to-primitive position helper round-trips exact rationals.
    conv_pts = [(0, 0, 0), (Rational(1, 2), Rational(1, 2), Rational(1, 2))]
    prim_pts = transform_conventional_positions(conv_pts, p_mat)
    assert len(prim_pts) == 2
    assert prim_pts[0] == ImmutableDenseMatrix([[0], [0], [0]])


# ---------------------------------------------------------------------------
# 2. Wyckoff orbits, site-symmetry groups, MagneticOrbitalRep, and MagneticEBR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spinful", [False, True])
def test_wyckoff_site_symmetry_and_mebr_type_iv_antiunitary_coset(
    monkeypatch: pytest.MonkeyPatch, spinful: bool
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 2D square checkerboard AFM (Type IV): H = C4, t_0 = (1/2, 1/2).
    # Wyckoff position r0 = (0, 0) has orbit {(0, 0), (1/2, 1/2)} linked ONLY by
    # antiunitary coset representative Theta{I | (1/2, 1/2)}, with site symmetry G_r0 = C4 (unitary)!
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1, 0], [0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    sg = MagneticSpaceGroup.type_iv(
        lat, [_seitz(c4, (0, 0), lat)], (Rational(1, 2), Rational(1, 2))
    )

    orbit = wyckoff_orbit(sg, (0, 0))
    assert orbit.multiplicity == 2
    assert orbit.site_symmetry.order == 4
    assert orbit.site_symmetry.n_unitary == 4
    assert orbit.site_symmetry.n_antiunitary == 0
    # Second coset representative must be antiunitary!
    assert sg.operations[orbit.coset_representatives[1]].antiunitary is True

    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    ebrs = elementary_band_representations(sg, (0, 0), k_space, spinful=spinful)
    assert len(ebrs) == 4  # C4 has 4 1D irreps (both ordinary and spinor).
    for ebr in ebrs:
        assert ebr.rank == 2
        assert ebr.verify_cocycle(convention="type_ii") < 1e-12
        assert ebr.verify_cocycle(convention="type_i") < 1e-12
        summary = ebr.band_representation_summary(
            {
                "Gamma": _find_k(q_mesh, (0.0, 0.0)),
                "X": _find_k(q_mesh, (0.5, 0.0)),
                "M": _find_k(q_mesh, (0.5, 0.5)),
            }
        )
        for decomp in summary.values():
            assert decomp.total_dim == 2
            assert decomp.max_orthogonality_residual < 1e-12


def test_wyckoff_mebr_matches_bound_action_and_nonsymmorphic_screw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 3D nonsymmorphic Type-II P2_1 1' (UNI 15): 2-fold screw {C2y | (0, 1/2, 0)} + TR.
    sg = magnetic_spacegroup_from_database(15, shape=(2, 4, 2))
    assert sg.group_type == "II"
    assert sg.order == 4

    # General Wyckoff position (0, 0, 0) has multiplicity 2 under 2_1 screw, stabilizer = {E, TR}!
    orbit = wyckoff_orbit(sg, (0, 0, 0))
    assert orbit.multiplicity == 2
    assert orbit.site_symmetry.order == 2
    assert orbit.site_symmetry.has_antiunitary is True

    lat = orbit.build_lattice((2, 4, 2), prefix="s")
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()

    # Spinful site-symmetry corep at (0, 0, 0) with stabilizer {E, TR}: Kramers doublet (dim=2) -> rank=4 EBR!
    ebrs_sf = elementary_band_representations(sg, (0, 0, 0), k_space, spinful=True)
    assert len(ebrs_sf) == 1
    ebr_sf = ebrs_sf[0]
    assert ebr_sf.orbital_rep.dim == 2
    assert ebr_sf.orbital_rep.corep_info is not None
    assert ebr_sf.orbital_rep.corep_info.corep_type == "b"
    assert ebr_sf.rank == 4
    assert ebr_sf.verify_cocycle(convention="type_ii") < 1e-12

    # Compare EBR characters directly with BoundMagneticAction on the exact same Wyckoff lattice!
    orb_sf = HilbertSpace.new(
        [
            U1Basis.new(lat.at(name), sp)
            for name in ("s0", "s1")
            for sp in (Spin.up, Spin.down)
        ]
    )
    bound = sg.bind(k_space, orb_sf)
    k_y = _find_k(q_mesh, (0.0, 0.5, 0.0))
    lg_y = bound.little_group(k_y)
    decomp_ebr = ebr_sf.decompose_at(k_y, little_group=lg_y)
    # Build identical local spinful rep via from_local_hilbert_space and verify identical characters.
    loc_spin = HilbertSpace.new([U1Basis.new(Spin.up), U1Basis.new(Spin.down)])
    orb_rep_loc = MagneticOrbitalRep.from_local_hilbert_space(
        orbit.site_symmetry, loc_spin, spinful=True
    )
    ebr_loc = elementary_band_representation(sg, (0, 0, 0), orb_rep_loc, k_space)
    assert ebr_loc.verify_cocycle() < 1e-12
    assert (
        decomp_ebr.multiplicities
        == ebr_loc.decompose_at(k_y, little_group=lg_y).multiplicities
    )
    for g_idx, ch in ebr_loc.characters_at(k_y).items():
        u_bound = bound.sewing(g_idx, convention="type_ii").data[k_y]
        assert abs(ch - complex(torch.trace(u_bound).item())) < 1e-12

    # Verify site_symmetry_group standalone helper and magnetic_point_group conversion.
    stab = site_symmetry_group(sg, (0, 0, 0))
    assert stab == orbit.site_symmetry
    assert stab.magnetic_point_group().group_type == "II"

    # Spinless trivial s-orbital induction on the same orbit.
    triv = MagneticOrbitalRep.trivial(stab)
    ibr_sl = induce_band_representation(orbit, triv, k_space)
    assert ibr_sl.rank == 2
    assert ibr_sl.verify_cocycle() < 1e-12


# ---------------------------------------------------------------------------
# 3. Non-Cartesian PointGroupBasis (2D triangular lattice with p_x, p_y orbitals)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spinful", [False, True])
def test_non_cartesian_point_group_basis_triangular_c6(
    monkeypatch: pytest.MonkeyPatch, spinful: bool
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 60-degree non-Cartesian triangular lattice with p_x, p_y orbitals (PointGroupBasis).
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1, Rational(1, 2)], [0, sqrt(3) / 2]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(3, 3)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    x, y = sy.symbols("x y")
    px = PointGroupBasis(
        expr=x, axes=(x, y), order=1, rep=ImmutableDenseMatrix([[1], [0]])
    )
    py = PointGroupBasis(
        expr=y, axes=(x, y), order=1, rep=ImmutableDenseMatrix([[0], [1]])
    )

    if spinful:
        orb = HilbertSpace.new(
            [
                U1Basis.new(lat.at("A"), p, sp)
                for p in (px, py)
                for sp in (Spin.up, Spin.down)
            ]
        )
    else:
        orb = HilbertSpace.new([U1Basis.new(lat.at("A"), p) for p in (px, py)])

    c6_gen = next(
        e for e in pointgroup("C6", plane="xy").elements() if e.group_order() == 6
    )
    sg_ii = MagneticSpaceGroup.type_ii(lat, [_seitz(c6_gen, (0, 0), lat)])
    k_space = brillouin_zone(lat.dual)
    bound = sg_ii.bind(k_space, orb)
    assert bound.verify_twisted_cocycle() < 1e-12

    # Check C6 character on (p_x, p_y) at Gamma: Tr(R_60) = 2 cos(pi/3) = 1.0 (spinless),
    # and Tr(R_60) * 2 cos(pi/6) = sqrt(3) (spinful, up to spinor sign).
    q_mesh = k_space.fractional_coords()
    k_g = _find_k(q_mesh, (0.0, 0.0))
    c6_idx = next(
        i for i in sg_ii.unitary_indices if int(np.trace(sg_ii.direct_matrices[i])) == 1
    )
    tr_c6 = complex(torch.trace(bound.sewing(c6_idx).data[k_g]).item())
    if spinful:
        assert abs(abs(tr_c6) - math.sqrt(3.0)) < 1e-12
    else:
        assert abs(tr_c6 - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 4. Arbitrary explicit low-dim embedding & unit-cell relabeling covariance
# ---------------------------------------------------------------------------


def test_arbitrary_tilted_low_dim_embedding_and_unit_cell_relabeling_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 2D square lattice embedded in the tilted plane orthogonal to (1, 1, 1):
    # e1 = (1, -1, 0)/sqrt(2), e2 = (1, 1, -2)/sqrt(6), n = (1, 1, 1)/sqrt(3).
    e_mat = ImmutableDenseMatrix(
        [
            [1 / sqrt(2), 1 / sqrt(6)],
            [-1 / sqrt(2), 1 / sqrt(6)],
            [0, -2 / sqrt(6)],
        ]
    )
    assert sy.simplify(e_mat.T @ e_mat - sy.eye(2)) == sy.zeros(2, 2)

    # 3D 180-degree rotation around normal n = (1, 1, 1)/sqrt(3):
    # R3 = 2 n n^T - I_3 -> restricts to -I_2 on the tilted plane!
    n_vec = ImmutableDenseMatrix([[1 / sqrt(3)], [1 / sqrt(3)], [1 / sqrt(3)]])
    r3_c2n = ImmutableDenseMatrix(sy.simplify(2 * (n_vec @ n_vec.T) - sy.eye(3)))
    assert sy.simplify(r3_c2n @ e_mat - e_mat @ (-sy.eye(2))) == sy.zeros(3, 2)

    lat = Lattice(
        basis=ImmutableDenseMatrix([[1, 0], [0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={
            "A": ImmutableDenseMatrix([[Rational(1, 4)], [0]]),
            "B": ImmutableDenseMatrix([[Rational(3, 4)], [0]]),
        },
    )
    axes2 = sy.symbols("u v")
    c2_elem = PointGroupElement(
        irrep=ImmutableDenseMatrix(-sy.eye(2)),
        axes=axes2,
        rotation3=r3_c2n,
        spin="electron",
    )
    sg = MagneticSpaceGroup.type_ii(
        lat,
        [_seitz(c2_elem, (0, 0), lat)],
        embedding=e_mat,
    )
    assert sg.embedding == e_mat
    assert sg.canonicalize().embedding == e_mat
    assert sg.shift_origin((Rational(1, 4), 0)).embedding == e_mat

    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = HilbertSpace.new(
        [
            U1Basis.new(lat.at(name), sp)
            for name in ("A", "B")
            for sp in (Spin.up, Spin.down)
        ]
    )
    bound = sg.bind(k_space, orb)
    assert bound.verify_twisted_cocycle() < 1e-12

    # Origin shift preserves embedding and twisted cocycle.
    bound_shifted = bound.shift_origin((Rational(1, 4), 0))
    assert bound_shifted.space_group.embedding == e_mat
    assert bound_shifted.verify_twisted_cocycle() < 1e-12

    # Unit-cell relabeling: shift orbital B states by integer lattice vector (2, -1).
    relabeled_orb, cell_shifts = relabel_orbital_cells(
        orb,
        {0: (0, 0), 1: (0, 0), 2: (2, -1), 3: (2, -1)},
        frame=lat,
    )
    bound_rel = sg.bind(k_space, relabeled_orb)
    assert bound_rel.verify_twisted_cocycle() < 1e-12

    # Verify exact diagonal Bloch gauge covariance:
    # U'_g(q) == V(g q)^H U_g(q) V(q)^{(* if antiunitary)}, V_aa(q) = exp(-2 pi i q . n_a).
    v_diag = np.exp(-2j * math.pi * (q_mesh @ cell_shifts.T))  # (N_k, n_orb)
    for g in range(sg.order):
        kp = bound.k_permutation(g)
        eps = sg.operations[g].antiunitary
        u_orig = bound.sewing(g, convention="type_ii").to_numpy()
        u_rel = bound_rel.sewing(g, convention="type_ii").to_numpy()
        v_dst_conj = v_diag[kp].conj()
        v_src = v_diag.conj() if eps else v_diag
        u_expected = v_dst_conj[:, :, None] * u_orig * v_src[:, None, :]
        assert np.allclose(u_rel, u_expected, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Elementary Band Representation Certification & spglib Consistency Guard Tests
# ---------------------------------------------------------------------------


def test_p0_4_ebr_elementarity_three_state_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinguish 'elementary', 'composite', and 'unknown' induced band representations."""
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1, 0], [0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    k_space = brillouin_zone(lat.dual)

    # 1. Counterexample: spinless C2 at general position r = (1/4, 0) decomposes into BR_+ (+) BR_- at (0, 0).
    c2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 2
    )
    sg_c2 = MagneticSpaceGroup.type_i(lat, [_seitz(c2, (0, 0), lat)])

    ibrs_gen = induce_band_representations(
        sg_c2, (Rational(1, 4), 0), k_space, spinful=False
    )
    assert len(ibrs_gen) == 1
    ibr_gen = ibrs_gen[0]
    assert ibr_gen.rank == 2
    elem_gen = ibr_gen.elementarity()
    assert isinstance(elem_gen, BandRepElementarity)
    assert elem_gen.status == "composite"
    assert elem_gen.is_maximal_wyckoff is False
    assert elem_gen.site_rep_irreducible is True
    assert elem_gen.blocking_wyckoff_position == ImmutableDenseMatrix([[0], [0]])
    assert len(elem_gen.decomposition_evidence) == 2

    with pytest.raises(ValueError, match="composite"):
        MagneticEBR(band_rep=ibr_gen)
    with pytest.raises(ValueError, match="composite"):
        elementary_band_representations(
            sg_c2, (Rational(1, 4), 0), k_space, spinful=False
        )
    with pytest.raises(ValueError, match="composite"):
        elementary_band_representation(
            sg_c2, (Rational(1, 4), 0), ibr_gen.orbital_rep, k_space
        )

    # Maximal Wyckoff position (0, 0) under spinless C2 yields two certified rank-1 EBRs!
    ebrs_orig = elementary_band_representations(sg_c2, (0, 0), k_space, spinful=False)
    assert len(ebrs_orig) == 2
    for ebr in ebrs_orig:
        assert ebr.rank == 1
        assert ebr.elementary_status == "elementary"
        assert (
            ebr.elementarity is not None and ebr.elementarity.is_maximal_wyckoff is True
        )

    # Reducible site-symmetry rep at maximal position (0, 0) -> strictly "composite"!
    stab_orig = site_symmetry_group(sg_c2, (0, 0))
    orig_irreps = MagneticOrbitalRep.irreps(stab_orig, spinful=False)
    direct_sum_mats = tuple(
        torch.block_diag(orig_irreps[0].matrices[i], orig_irreps[1].matrices[i])
        for i in range(stab_orig.order)
    )
    red_rep = MagneticOrbitalRep(
        site_symmetry=stab_orig,
        dim=2,
        matrices=direct_sum_mats,
        spinful=False,
        label="A+B",
    )
    ibr_red = induce_band_representation(wyckoff_orbit(sg_c2, (0, 0)), red_rep, k_space)
    elem_red = classify_band_representation_elementarity(ibr_red)
    assert elem_red.status == "composite"
    assert elem_red.site_rep_irreducible is False
    with pytest.raises(ValueError, match="composite"):
        MagneticEBR(band_rep=ibr_red)

    # 2. Unverified maximal Wyckoff case -> honest "unknown" (never silently certified as EBR!).
    # Type-I spinless C4 at maximal Wyckoff position 2c = (1/2, 0): stabilizer C2, orbit {(1/2,0),(0,1/2)},
    # rank=2, abelian little groups everywhere (all irreps 1D) -> not provably single-corep or rank-1.
    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    sg_c4 = MagneticSpaceGroup.type_i(lat, [_seitz(c4, (0, 0), lat)])
    ibrs_2c = induce_band_representations(
        sg_c4, (Rational(1, 2), 0), k_space, spinful=False
    )
    assert len(ibrs_2c) == 2
    elem_2c = ibrs_2c[0].elementarity()
    assert elem_2c.status == "unknown"
    assert elem_2c.is_maximal_wyckoff is True
    assert elem_2c.site_rep_irreducible is True
    with pytest.raises(ValueError, match="unknown"):
        MagneticEBR(band_rep=ibrs_2c[0])


def test_spglib_silent_misidentification_guard() -> None:
    """Guard against corrupted spglib UNI 282/284 database entries and UNI 283 identify failure."""
    # Neighbors UNI 281 and 285 round-trip cleanly with full verification enabled.
    for ok_uni in (281, 285):
        sg_ok = magnetic_spacegroup_from_database(ok_uni)
        identified = identify_magnetic_spacegroup(sg_ok)
        assert identified.uni_number == ok_uni

    # Upstream spglib 2.7.0 stores SG 36 (Cmc2_1) instead of SG 37 (Ccc2) for UNI 282 and 284.
    # Database import with default verify=True must either reject a corrupted entry or round-trip
    # cleanly on a fixed upstream spglib—never silently load the wrong space group.
    for guarded_uni in (282, 284):
        try:
            sg_guarded = magnetic_spacegroup_from_database(guarded_uni)
        except ValueError as exc:
            assert "corrupted" in str(exc)
        else:
            assert identify_magnetic_spacegroup(sg_guarded).uni_number == guarded_uni

    # Even if raw UNI 284 is loaded with verify=False, identify_magnetic_spacegroup must refuse
    # silent misidentification (UNI 277) whenever exact nonsymmorphic invariants disagree.
    sg_284_raw = magnetic_spacegroup_from_database(284, verify=False)
    try:
        id_284 = identify_magnetic_spacegroup(sg_284_raw)
    except ValueError as exc:
        assert "inconsistent" in str(exc) or "mismatch" in str(exc)
    else:
        assert id_284.uni_number == 284

    # UNI 283 has valid SG 37 unitary subgroup in database; spglib 2.7.0 returns None -> must raise
    # rather than misidentifying (a fixed upstream spglib must return UNI 283).
    sg_283 = magnetic_spacegroup_from_database(283)
    try:
        id_283 = identify_magnetic_spacegroup(sg_283)
    except ValueError:
        pass
    else:
        assert id_283.uni_number == 283


def test_compute_k_permutations_handles_quantization_collision() -> None:
    from types import SimpleNamespace

    from qten.pointgroups.wyckoff import _compute_k_permutations_for_group

    # Two distinct points separated by 1e-11 collide under 1e9 integer quantization.
    # Under identity op g=0, each point must map to itself (never silently overwritten).
    coords = np.array([[0.0, 0.0], [0.25, 0.0], [0.25 + 1e-11, 0.0]], dtype=np.float64)
    fake_k = SimpleNamespace(fractional_coords=lambda: coords)
    fake_group = SimpleNamespace(
        dim=2,
        order=1,
        direct_matrices=(np.eye(2, dtype=np.int64),),
        operations=(SimpleNamespace(antiunitary=False),),
    )
    _q, perms = _compute_k_permutations_for_group(fake_group, fake_k)  # type: ignore[arg-type]
    assert np.array_equal(perms[0], np.array([0, 1, 2], dtype=np.int64))

