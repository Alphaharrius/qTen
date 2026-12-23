"""Public tests for generic magnetic point groups (Types I, II, and III)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix, Rational

from qten.geometries import AffineSpace, Lattice, OrbitalEmbedding, PeriodicBoundary
from qten.geometries.spatials import Offset
from qten.linalg import projector_distance
from qten.linalg.tensors import Tensor
from qten.phys import Spin
from qten.pointgroups import (
    BoundMagneticAction,
    MagneticOpr,
    MagneticPointElement,
    MagneticPointGroup,
    PlacedMagneticPointGroup,
    PointGroupElement,
    PointGroupOpr,
    antiunitary_real_basis,
    build_time_reversal_unitary,
    classify_antiunitary_matrix,
    kramers_canonical_basis,
    pointgroup,
)
from qten.symbolics import HilbertSpace, IndexSpace, U1Basis, brillouin_zone


def _make_1d_chain(length: int, sites: dict[str, ImmutableDenseMatrix]) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        unit_cell=sites,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[length]])),
    )


def _make_2d_square(
    shape: tuple[int, int], sites: dict[str, ImmutableDenseMatrix]
) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        unit_cell=sites,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix(sy.diag(*shape))),
    )


def _make_3d_cubic(
    shape: tuple[int, int, int], sites: dict[str, ImmutableDenseMatrix]
) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        unit_cell=sites,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix(sy.diag(*shape))),
    )


def _spinless_space(lat: Lattice, names: list[str]) -> HilbertSpace:
    return HilbertSpace.new(U1Basis.new(lat.at(name)) for name in names)


def _spinful_space(
    lat: Lattice, names: list[str], *, order: str = "orbital_major"
) -> HilbertSpace:
    if order == "orbital_major":
        return HilbertSpace.new(
            U1Basis.new(lat.at(name), sp)
            for name in names
            for sp in (Spin.up, Spin.down)
        )
    if order == "spin_major":
        return HilbertSpace.new(
            U1Basis.new(lat.at(name), sp)
            for sp in (Spin.up, Spin.down)
            for name in names
        )
    raise ValueError(f"Unknown order {order!r}.")


def _rand_hermitian(n_k: int, n_orb: int, *, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_orb, n_orb)) + 1j * rng.normal(
        size=(n_k, n_orb, n_orb)
    )
    h = 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2))
    return torch.tensor(h, dtype=torch.complex128)


def _rand_iso(n_k: int, n_orb: int, rank: int, *, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_orb, rank)) + 1j * rng.normal(size=(n_k, n_orb, rank))
    q, _r = np.linalg.qr(raw, mode="reduced")
    return torch.tensor(q, dtype=torch.complex128)


def _inv_1d_element() -> PointGroupElement:
    x = sy.Symbol("x")
    return PointGroupElement(
        irrep=ImmutableDenseMatrix([[-1]]),
        axes=(x,),
        rotation3=ImmutableDenseMatrix([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    )


def _id_1d_element() -> PointGroupElement:
    x = sy.Symbol("x")
    return PointGroupElement(
        irrep=ImmutableDenseMatrix([[1]]),
        axes=(x,),
        rotation3=ImmutableDenseMatrix.eye(3),
    )


def test_non_origin_fixpoints_and_shifted_seitz_representatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1D inversion centered at c = 1/4: g = {-1 | 1/2} (both Type I, II, and Type III).
    lat_1d = _make_1d_chain(
        4,
        {
            "A": ImmutableDenseMatrix([[0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)]]),
        },
    )
    k_1d = brillouin_zone(lat_1d.dual)
    orb_1d = _spinless_space(lat_1d, ["A", "B"])
    aff_1d = AffineSpace(basis=lat_1d.basis)
    center_1d = Offset(ImmutableDenseMatrix([[Rational(1, 4)]]), aff_1d)
    id_1d = _id_1d_element()
    inv_1d = _inv_1d_element()

    # Type I via fixpoint_at
    mg_i = MagneticPointGroup.type_i([id_1d, inv_1d])
    assert mg_i.group_type == "I"
    placed_i = mg_i.fixpoint_at(center_1d)
    assert placed_i.operations[1].translation_in(aff_1d) == ImmutableDenseMatrix(
        [[Rational(1, 2)]]
    )
    bound_i = placed_i.bind(k_1d, orb_1d)
    assert bound_i.verify_twisted_cocycle() < 1e-13

    # Type III: {E | 0} and Theta * {-1 | 1/2}
    mg_iii = MagneticPointGroup.type_iii([id_1d], inv_1d)
    assert mg_iii.group_type == "III"
    op_e = MagneticOpr(
        PointGroupOpr.seitz(id_1d, Offset(ImmutableDenseMatrix([[0]]), aff_1d)), False
    )
    op_ti = MagneticOpr(
        PointGroupOpr.seitz(
            inv_1d, Offset(ImmutableDenseMatrix([[Rational(1, 2)]]), aff_1d)
        ),
        True,
    )
    placed_iii = PlacedMagneticPointGroup.from_seitz(
        [op_e, op_ti], center=center_1d, lattice=lat_1d
    )
    bound_iii = placed_iii.bind(k_1d, orb_1d)
    assert bound_iii.verify_twisted_cocycle() < 1e-13

    # 3D inversion centered at generic c = (3/8, 3/8, 3/8) with lattice-shifted Seitz rep
    # tau = (-1/4, -1/4, -1/4); (I - (-I)) c = (3/4, 3/4, 3/4), diff = (-1, -1, -1) in Z^3.
    lat_3d = _make_3d_cubic(
        (2, 2, 2),
        {
            "A": ImmutableDenseMatrix(
                [[Rational(1, 4)], [Rational(1, 4)], [Rational(1, 4)]]
            ),
            "B": ImmutableDenseMatrix(
                [[Rational(1, 2)], [Rational(1, 2)], [Rational(1, 2)]]
            ),
        },
    )
    k_3d = brillouin_zone(lat_3d.dual)
    orb_3d = _spinless_space(lat_3d, ["A", "B"])
    aff_3d = AffineSpace(basis=lat_3d.basis)
    c_3d = Offset(
        ImmutableDenseMatrix([[Rational(3, 8)], [Rational(3, 8)], [Rational(3, 8)]]),
        aff_3d,
    )
    ci_3d = pointgroup("Ci")
    id_3d = ci_3d.elements()[0]
    inv_3d = ci_3d.elements()[1]
    shifted_tau = Offset(
        ImmutableDenseMatrix([[Rational(-1, 4)], [Rational(-1, 4)], [Rational(-1, 4)]]),
        aff_3d,
    )
    op_e3 = MagneticOpr(
        PointGroupOpr.seitz(id_3d, Offset(ImmutableDenseMatrix.zeros(3, 1), aff_3d)),
        False,
    )
    op_i3 = MagneticOpr(PointGroupOpr.seitz(inv_3d, shifted_tau), False)
    placed_3d = PlacedMagneticPointGroup.from_seitz(
        [op_e3, op_i3], center=c_3d, lattice=lat_3d, canonicalize=False
    )
    assert placed_3d.operations[1].translation_in(aff_3d) == shifted_tau.rep
    bound_3d = placed_3d.bind(k_3d, orb_3d)
    assert bound_3d.verify_twisted_cocycle() < 1e-13

    # 2D non-origin C4 with lattice-shifted Seitz representatives producing nontrivial n_L != 0
    lat_2d = _make_2d_square(
        (4, 4), {"A": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]])}
    )
    k_2d = brillouin_zone(lat_2d.dual)
    orb_2d = _spinless_space(lat_2d, ["A"])
    aff_2d = AffineSpace(basis=lat_2d.basis)
    c_2d = Offset(ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]), aff_2d)
    c4_pg = pointgroup("C4", plane="xy")
    c4_elems = c4_pg.elements()
    ops_2d: list[MagneticOpr] = []
    for idx, elem in enumerate(c4_elems):
        op = MagneticPointElement(elem, antiunitary=False).fixpoint_at(c_2d)
        if idx == 1:
            tau_shift = Offset(
                op.translation_in(aff_2d) + ImmutableDenseMatrix([[1], [0]]), aff_2d
            )
            op = MagneticOpr(PointGroupOpr.seitz(elem, tau_shift), False)
        ops_2d.append(op)
    placed_c4 = PlacedMagneticPointGroup.from_seitz(
        ops_2d, center=c_2d, lattice=lat_2d, canonicalize=False
    )
    bound_c4 = placed_c4.bind(k_2d, orb_2d)
    assert int(np.max(np.abs(bound_c4._n_l_table))) > 0
    omega_vals = bound_c4.factor_system(1, 1).to_numpy()
    assert np.max(np.abs(omega_vals - omega_vals[0])) > 0.1
    assert bound_c4.verify_twisted_cocycle() < 1e-13


def test_from_seitz_rejects_glides_screws_antitranslations_and_mismatched_centers() -> (
    None
):
    x, y, z = sy.symbols("x y z")

    # 2D glide: Theta * {diag(-1, 1) | (0, 1/2)}
    lat_2d = _make_2d_square((2, 2), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    aff_2d = AffineSpace(basis=lat_2d.basis)
    id_2d = PointGroupElement(
        ImmutableDenseMatrix.eye(2), (x, y), ImmutableDenseMatrix.eye(3)
    )
    mx_2d = PointGroupElement(
        ImmutableDenseMatrix([[-1, 0], [0, 1]]),
        (x, y),
        ImmutableDenseMatrix([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    )
    glide_ops = [
        MagneticOpr(
            PointGroupOpr.seitz(
                id_2d, Offset(ImmutableDenseMatrix.zeros(2, 1), aff_2d)
            ),
            False,
        ),
        MagneticOpr(
            PointGroupOpr.seitz(
                mx_2d, Offset(ImmutableDenseMatrix([[0], [Rational(1, 2)]]), aff_2d)
            ),
            True,
        ),
    ]
    with pytest.raises(ValueError, match="common fixpoint"):
        PlacedMagneticPointGroup.from_seitz(
            glide_ops,
            center=Offset(ImmutableDenseMatrix.zeros(2, 1), aff_2d),
            lattice=lat_2d,
        )

    # 3D screw: {diag(-1, -1, 1) | (0, 0, 1/2)}
    lat_3d = _make_3d_cubic((2, 2, 2), {"A": ImmutableDenseMatrix.zeros(3, 1)})
    aff_3d = AffineSpace(basis=lat_3d.basis)
    id_3d = PointGroupElement(ImmutableDenseMatrix.eye(3), (x, y, z))
    c2z_3d = PointGroupElement(ImmutableDenseMatrix(sy.diag(-1, -1, 1)), (x, y, z))
    screw_ops = [
        MagneticOpr(
            PointGroupOpr.seitz(
                id_3d, Offset(ImmutableDenseMatrix.zeros(3, 1), aff_3d)
            ),
            False,
        ),
        MagneticOpr(
            PointGroupOpr.seitz(
                c2z_3d,
                Offset(ImmutableDenseMatrix([[0], [0], [Rational(1, 2)]]), aff_3d),
            ),
            False,
        ),
    ]
    with pytest.raises(ValueError, match="common fixpoint"):
        PlacedMagneticPointGroup.from_seitz(
            screw_ops,
            center=Offset(ImmutableDenseMatrix.zeros(3, 1), aff_3d),
            lattice=lat_3d,
        )

    # 1D anti-translation: Theta * {+1 | 1/2}
    lat_1d = _make_1d_chain(2, {"A": ImmutableDenseMatrix([[0]])})
    aff_1d = AffineSpace(basis=lat_1d.basis)
    id_1d = _id_1d_element()
    anti_t_ops = [
        MagneticOpr(
            PointGroupOpr.seitz(id_1d, Offset(ImmutableDenseMatrix([[0]]), aff_1d)),
            False,
        ),
        MagneticOpr(
            PointGroupOpr.seitz(
                id_1d, Offset(ImmutableDenseMatrix([[Rational(1, 2)]]), aff_1d)
            ),
            True,
        ),
    ]
    with pytest.raises(ValueError, match="common fixpoint"):
        PlacedMagneticPointGroup.from_seitz(
            anti_t_ops,
            center=Offset(ImmutableDenseMatrix([[Rational(1, 4)]]), aff_1d),
            lattice=lat_1d,
        )

    # Two inversions with distinct fixpoints (0 and 1/4)
    inv_1d = _inv_1d_element()
    mixed_ops = [
        MagneticOpr(
            PointGroupOpr.seitz(id_1d, Offset(ImmutableDenseMatrix([[0]]), aff_1d)),
            False,
        ),
        MagneticOpr(
            PointGroupOpr.seitz(inv_1d, Offset(ImmutableDenseMatrix([[0]]), aff_1d)),
            False,
        ),
        MagneticOpr(
            PointGroupOpr.seitz(
                inv_1d, Offset(ImmutableDenseMatrix([[Rational(1, 2)]]), aff_1d)
            ),
            True,
        ),
    ]
    with pytest.raises(ValueError, match="common fixpoint"):
        PlacedMagneticPointGroup.from_seitz(
            mixed_ops,
            center=Offset(ImmutableDenseMatrix([[0]]), aff_1d),
            lattice=lat_1d,
        )


def test_triangular_lattice_contragredient_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    basis = ImmutableDenseMatrix([[1, Rational(1, 2)], [0, sy.sqrt(3) / 2]])
    lat = Lattice(
        basis=basis,
        unit_cell={"A": ImmutableDenseMatrix.zeros(2, 1)},
        boundaries=PeriodicBoundary(ImmutableDenseMatrix(sy.diag(6, 6))),
    )
    k_space = brillouin_zone(lat.dual)
    orb_space = _spinless_space(lat, ["A"])
    c6 = pointgroup("C6", plane="xy")
    gen_c6 = next(e for e in c6.elements() if e.group_order() == 6)
    m_c6 = MagneticPointElement(gen_c6, antiunitary=False)
    r_dir = m_c6.direct_fractional_matrix(lat)
    r_rec = m_c6.reciprocal_fractional_matrix(lat)
    assert r_dir != r_rec
    assert sy.simplify(r_rec.T @ r_dir - sy.eye(2)) == sy.zeros(2, 2)

    mg = MagneticPointGroup.type_iii(
        [e for e in c6.elements() if e.group_order() in (1, 3)],
        gen_c6,
    )
    assert mg.group_type == "III"
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    bound = mg.fixpoint_at(center).bind(k_space, orb_space)
    assert bound.verify_twisted_cocycle() < 1e-13

    # Real nearest-neighbor hopping on triangular lattice:
    # H(q) = -2 (cos(2pi q1) + cos(2pi q2) + cos(2pi (q1 - q2))).
    q = k_space.fractional_coords()
    disp = -2.0 * (
        np.cos(2.0 * math.pi * q[:, 0])
        + np.cos(2.0 * math.pi * q[:, 1])
        + np.cos(2.0 * math.pi * (q[:, 0] - q[:, 1]))
    )
    h_t = Tensor(
        data=torch.tensor(disp, dtype=torch.complex128).view(-1, 1, 1),
        dims=(k_space, orb_space, orb_space),
    )
    assert bound.operator_residual(h_t) < 1e-13


def test_exhaustive_twisted_cocycle_types_i_ii_iii_spinless_and_spinful(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    orb_sl = _spinless_space(lat, ["A"])
    orb_sf = _spinful_space(lat, ["A"])

    c4v = pointgroup("C4v", plane="xy")
    c4_sub = pointgroup("C4", plane="xy")
    mirror = next(e for e in c4v.elements() if e.irrep.det() == -1)
    groups = [
        MagneticPointGroup.type_i(c4v),
        MagneticPointGroup.type_ii(c4v),
        MagneticPointGroup.type_iii(c4_sub, mirror),
    ]
    for mg in groups:
        for orb in (orb_sl, orb_sf):
            bound = mg.fixpoint_at(center).bind(k_space, orb)
            assert bound.verify_twisted_cocycle(chunk_k=5) < 1e-13


def test_symbolic_spin_permutation_covariance_and_mixed_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square(
        (2, 2),
        {
            "A": ImmutableDenseMatrix.zeros(2, 1),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    s_orb = _spinful_space(lat, ["A", "B"], order="orbital_major")
    s_sp_raw = list(_spinful_space(lat, ["A", "B"], order="spin_major").elements())
    # Also attach a nontrivial phase factor coef = I on state 1 to verify phase covariance.
    s_sp_raw[1] = U1Basis(sy.I, s_sp_raw[1].base)
    s_sp = HilbertSpace.new(s_sp_raw)

    u_orb = build_time_reversal_unitary(s_orb)
    u_sp = build_time_reversal_unitary(s_sp)

    # Basis change matrix P_{ij} = <e_i | e'_j>
    n = s_orb.dim
    p_mat = torch.zeros((n, n), dtype=torch.complex128)
    orb_map = {
        psi.rays(): (i, complex(sy.N(psi.coef)))
        for i, psi in enumerate(s_orb.elements())
    }
    for j, psi in enumerate(s_sp.elements()):
        i, c_orig = orb_map[psi.rays()]
        c_new = complex(sy.N(psi.coef))
        p_mat[i, j] = c_orig.conjugate() * c_new
    expected = p_mat.mH @ u_orb.data @ p_mat.conj()
    assert float(torch.linalg.matrix_norm(u_sp.data - expected).item()) < 1e-14

    # Operator residuals and averages are invariant across orbital/spin ordering
    mg = MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    b_orb = mg.fixpoint_at(center).bind(k_space, s_orb)
    b_sp = mg.fixpoint_at(center).bind(k_space, s_sp)
    h_raw = _rand_hermitian(k_space.dim, n, seed=31)
    h_orb = Tensor(data=h_raw, dims=(k_space, s_orb, s_orb))
    h_sp = Tensor(
        data=p_mat.mH.unsqueeze(0) @ h_raw @ p_mat.unsqueeze(0),
        dims=(k_space, s_sp, s_sp),
    )
    assert b_orb.operator_residual(h_orb) == pytest.approx(
        b_sp.operator_residual(h_sp), abs=1e-13
    )
    avg_orb = b_orb.average_operator(h_orb)
    avg_sp = b_sp.average_operator(h_sp)
    transformed_avg = p_mat.mH.unsqueeze(0) @ avg_orb.data @ p_mat.unsqueeze(0)
    assert (
        float(torch.linalg.matrix_norm(avg_sp.data - transformed_avg).amax().item())
        < 1e-13
    )

    # Mixed spinful / spinless Hilbert space rejected
    mixed_space = HilbertSpace.new(
        [U1Basis.new(lat.at("A"), Spin.up), U1Basis.new(lat.at("B"))]
    )
    with pytest.raises(ValueError, match="mixed spinful and spinless"):
        build_time_reversal_unitary(mixed_space)


def test_custom_tr_unitary_rejects_site_mixing_off_gamma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square(
        (4, 4),
        {
            "A": ImmutableDenseMatrix.zeros(2, 1),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = _spinless_space(lat, ["A", "B"])
    center = Offset(
        ImmutableDenseMatrix([[Rational(1, 4)], [0]]), AffineSpace(basis=lat.basis)
    )
    c2 = pointgroup("C2", plane="xy")
    mg = MagneticPointGroup.type_ii(c2)
    # U_T = sigma_x commutes with D(C2, Gamma) = sigma_x at Gamma,
    # yet swaps distinct sites r_A=(0,0) and r_B=(1/2,0).
    u_bad = Tensor(
        data=torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128),
        dims=(orb, orb),
    )
    with pytest.raises(ValueError, match="distinct stored positions"):
        mg.fixpoint_at(center).bind(k_space, orb, tr_unitary=u_bad, check_tr=True)


def test_type_i_bz_wrap_nonstandard_offsets_and_embedding_intertwining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    aff = AffineSpace(basis=lat.basis)
    k_space = brillouin_zone(lat.dual)

    # Non-standard stored offsets outside [0, 1)^2 on an AffineSpace.
    r_a = Offset(ImmutableDenseMatrix([[Rational(1, 4)], [0]]), aff)
    r_b = Offset(ImmutableDenseMatrix([[Rational(3, 4)], [1]]), aff)
    # Use C2 centered at (1/2, 1/2): maps (1/4,0)->(3/4,1) and (3/4,1)->(1/4,0)!
    # Shift r_b by cell vector (1, 0) to compare cell-shift relabeling!
    r_b_shifted = Offset(ImmutableDenseMatrix([[Rational(7, 4)], [1]]), aff)
    orb_ref = HilbertSpace.new([U1Basis.new(r_a), U1Basis.new(r_b)])
    orb_shift = HilbertSpace.new([U1Basis.new(r_a), U1Basis.new(r_b_shifted)])

    # Check on a supercell-backed C2 pair as well
    center = Offset(ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]), aff)
    mg = MagneticPointGroup.type_ii(pointgroup("C2", plane="xy"))
    bound_ref = mg.fixpoint_at(center).bind(k_space, orb_ref)
    bound_shift = mg.fixpoint_at(center).bind(k_space, orb_shift)
    assert bound_ref.verify_twisted_cocycle() < 1e-13
    assert bound_shift.verify_twisted_cocycle() < 1e-13

    # Verify nonzero BZ-boundary wrap G_m(k) != 0 and exact Type-I vs Type-II identity:
    # U_m^I(q) == V(q')^H U_m^II(q) V(q)^{*eps}.
    q_np = k_space.fractional_coords()
    r_mat = np.array([[0.25, 0.0], [1.75, 1.0]], dtype=np.float64)
    v_q = np.exp(2j * math.pi * (q_np @ r_mat.T))
    saw_nonzero_g = False
    for m in range(bound_shift.group.order):
        g_m = bound_shift.g_wrap(m)
        if np.any(g_m != 0):
            saw_nonzero_g = True
        k_perm = bound_shift.k_permutation(m)
        eps = bound_shift.operations[m].antiunitary
        u_ii = bound_shift.sewing(m, convention="type_ii").to_numpy()
        u_i = bound_shift.sewing(m, convention="type_i").to_numpy()
        v_dst_conj = v_q[k_perm].conj()
        v_src = v_q.conj() if eps else v_q
        expected_i = v_dst_conj[:, :, None] * u_ii * v_src[:, None, :]
        assert np.allclose(u_i, expected_i, atol=1e-13)
    assert saw_nonzero_g

    # Verify cell-shift relabeling r~_alpha = r_alpha + t_alpha (t_A=0, t_B=(1,0)):
    # U_m^{II,shift}(q) == S(m·q) U_m^{II,ref}(q) S(q)^{H *eps_bar}
    # (since shifting r -> r + t multiplies V(q) by S(q) = diag(e^{+2pi i q^T t})).
    t_mat = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    s_q = np.exp(2j * math.pi * (q_np @ t_mat.T))
    for m in range(bound_ref.group.order):
        k_perm = bound_ref.k_permutation(m)
        eps = bound_ref.operations[m].antiunitary
        u_ref = bound_ref.sewing(m, convention="type_ii").to_numpy()
        u_sh = bound_shift.sewing(m, convention="type_ii").to_numpy()
        s_dst = s_q[k_perm]
        s_src = s_q if eps else s_q.conj()
        expected_sh = s_dst[:, :, None] * u_ref * s_src[:, None, :]
        assert np.allclose(u_sh, expected_sh, atol=1e-13)

    # Verify OrbitalEmbedding intertwining:
    # U_m^II(q) T^II(q, b)^{*eps} U_m^II(q + b)^H == exp(+2pi i (m·b)^T tau_dir) T^II(m·q, m·b)
    emb = OrbitalEmbedding.from_space(orb_shift)
    b_frac = np.array([0.25, 0.0], dtype=np.float64)
    recip_b = np.array(lat.dual.basis.evalf(), dtype=np.float64)
    b_cart = recip_b @ b_frac
    t_b = (
        emb.bind(k_space, orb_shift)
        .overlap(
            torch.eye(2, dtype=torch.complex128)
            .unsqueeze(0)
            .expand(k_space.dim, -1, -1),
            torch.eye(2, dtype=torch.complex128)
            .unsqueeze(0)
            .expand(k_space.dim, -1, -1),
            b_cart,
        )
        .numpy()
    )
    for m in range(bound_shift.group.order):
        eps = bound_shift.operations[m].antiunitary
        m_k = np.array(
            bound_shift.operations[m].momentum_fractional_matrix(lat).evalf(),
            dtype=np.float64,
        )
        tau_dir = np.array(
            bound_shift.operations[m].translation_in(lat).evalf(), dtype=np.float64
        ).reshape(-1)
        b_prime = m_k @ b_frac
        b_prime_cart = recip_b @ b_prime
        t_bp = np.diag(
            np.exp(
                -1j
                * (np.array(lat.basis.evalf(), dtype=np.float64) @ r_mat.T).T
                @ b_prime_cart
            )
        )
        u_q = bound_shift.sewing(m, convention="type_ii").to_numpy()
        # Evaluate q + b directly on bound_shift (shift by +1 along axis 0 since b_frac = [1/4, 0]).
        q_plus_idx = np.empty(k_space.dim, dtype=np.int64)
        for i in range(k_space.dim):
            target = np.mod(q_np[i] + b_frac, 1.0)
            dists = np.max(np.abs(np.mod(q_np - target + 0.5, 1.0) - 0.5), axis=1)
            q_plus_idx[i] = int(np.argmin(dists))
        u_qb = bound_shift.sewing(
            m, k_indices=q_plus_idx, convention="type_ii"
        ).to_numpy()
        lhs = u_q @ (t_b.conj() if eps else t_b) @ np.swapaxes(u_qb.conj(), -1, -2)
        phase = np.exp(2j * math.pi * float(np.dot(b_prime, tau_dir)))
        rhs = phase * t_bp[None, :, :]
        assert np.allclose(lhs, rhs, atol=1e-13)


def test_operator_subspace_frame_separation_and_incompatible_sewing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square(
        (2, 2),
        {
            "A": ImmutableDenseMatrix.zeros(2, 1),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A", "B"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    mg = MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
    bound = mg.fixpoint_at(center).bind(k_space, orb)

    # Complex U_m(k) pullback conjugation regression
    h_rand = Tensor(
        data=_rand_hermitian(k_space.dim, orb.dim, seed=41),
        dims=(k_space, orb, orb),
    )
    for m in range(bound.group.order):
        h_fwd = bound.apply_operator(h_rand, m)
        h_back = bound.pullback_operator(h_fwd, m)
        assert (
            float(torch.linalg.matrix_norm(h_back.data - h_rand.data).amax().item())
            < 1e-13
        )

    h_sym = bound.average_operator(h_rand, hermitize=True)
    assert bound.operator_residual(h_sym) < 1e-13

    h_near = Tensor(data=h_sym.data + 1e-7 * h_rand.data, dims=h_sym.dims)
    h_pol, report = bound.polish_operator(h_near)
    assert report["residual"] < 1e-13
    assert bound.operator_residual(h_pol) < 1e-13
    with pytest.raises(AssertionError, match="breaks magnetic symmetry"):
        bound.polish_operator(h_rand)

    # Build a gapped invariant 2-band subspace from h_sym
    _ev, evec = torch.linalg.eigh(h_sym.data)
    w_sym = Tensor(data=evec[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
    assert bound.subspace_residual(w_sym) < 1e-13

    # Perturbed invariant subspace recovers via average_subspace
    rng = np.random.default_rng(42)
    noise = torch.tensor(
        rng.normal(size=(k_space.dim, orb.dim, 2))
        + 1j * rng.normal(size=(k_space.dim, orb.dim, 2)),
        dtype=torch.complex128,
    )
    w_pert_raw, _r = torch.linalg.qr(w_sym.data + 1e-2 * noise, mode="reduced")
    w_pert = Tensor(data=w_pert_raw, dims=w_sym.dims)
    assert bound.subspace_residual(w_pert) > 1e-3
    w_avg = bound.average_subspace(w_pert)
    assert bound.subspace_residual(w_avg) < 1e-13
    assert projector_distance(w_avg, w_sym, reduction="max") < 0.05
    assert (
        projector_distance(bound.average_subspace(w_sym), w_sym, reduction="max")
        < 1e-13
    )

    # Gapless broken-symmetry subspace raises ValueError
    w_rand = Tensor(data=_rand_iso(k_space.dim, orb.dim, 2, seed=43), dims=w_sym.dims)
    with pytest.raises(ValueError, match="gapless"):
        bound.average_subspace(w_rand, min_gap=0.45)

    # Induced sewing passes validation and restores perturbed covariant frame
    sewing = [bound.induced_sewing(w_sym, m) for m in range(bound.group.order)]
    assert bound.validate_frame_sewing(sewing) < 1e-12
    assert bound.frame_residual(w_sym, sewing) < 1e-12
    w_cov_avg = bound.average_frame(w_pert, sewing, orthonormalize=True)
    assert bound.frame_residual(w_cov_avg, sewing) < 1e-12
    eye_2 = torch.eye(2, dtype=torch.complex128).unsqueeze(0)
    orth_err = float(
        torch.linalg.matrix_norm(w_cov_avg.data.mH @ w_cov_avg.data - eye_2)
        .amax()
        .item()
    )
    assert orth_err < 1e-13

    # Incompatible full-rank unitary sewing rejected BEFORE averaging
    bad_sewing = list(sewing)
    bad_sewing[1] = Tensor(data=-bad_sewing[1].data, dims=bad_sewing[1].dims)
    with pytest.raises(ValueError, match="factor system Omega"):
        bound.frame_residual(w_sym, bad_sewing)
    with pytest.raises(ValueError, match="factor system Omega"):
        bound.average_frame(w_pert, bad_sewing)


def test_antiunitary_square_classification_and_canonical_bases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb_sl = _spinless_space(lat, ["A"])
    orb_sf = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    c4_pg = pointgroup("C4", plane="xy")
    c4_gen = next(e for e in c4_pg.elements() if e.group_order() == 4)
    c2_gen = c4_gen @ c4_gen

    # Spinless Theta -> "real"
    b_sl = (
        MagneticPointGroup.type_ii([c2_gen]).fixpoint_at(center).bind(k_space, orb_sl)
    )
    idx_theta_sl = next(
        i
        for i, e in enumerate(b_sl.group.elements)
        if e.antiunitary and e.cartesian_matrix == ImmutableDenseMatrix.eye(2)
    )
    info_real_sl = b_sl.classify_antiunitary_square(idx_theta_sl, 0)
    assert info_real_sl.classification == "real" and info_real_sl.sign == 1

    # Spin-1/2: Theta -> "kramers", Theta*C2z -> "real", Theta*C4z -> "non_scalar"
    b_sf = MagneticPointGroup.type_ii(c4_pg).fixpoint_at(center).bind(k_space, orb_sf)
    theta_idx = next(
        i
        for i, e in enumerate(b_sf.group.elements)
        if e.antiunitary and e.cartesian_matrix == ImmutableDenseMatrix.eye(2)
    )
    tc2_idx = next(
        i
        for i, e in enumerate(b_sf.group.elements)
        if e.antiunitary and e.cartesian_matrix == c2_gen.irrep
    )
    tc4_idx = next(
        i
        for i, e in enumerate(b_sf.group.elements)
        if e.antiunitary and e.cartesian_matrix == c4_gen.irrep
    )
    assert b_sf.classify_antiunitary_square(theta_idx, 0).classification == "kramers"
    assert b_sf.classify_antiunitary_square(tc2_idx, 0).classification == "real"
    assert b_sf.classify_antiunitary_square(tc4_idx, 0).classification == "non_scalar"

    # Non-little-group k rejected by classify_antiunitary_square; cross-fiber uses antiunitary_composition
    non_fixed_k = next(
        i for i in range(k_space.dim) if int(b_sf.k_permutation(theta_idx)[i]) != i
    )
    with pytest.raises(ValueError, match="antiunitary_composition"):
        b_sf.classify_antiunitary_square(theta_idx, non_fixed_k)
    comp = b_sf.antiunitary_composition(theta_idx, theta_idx, k_indices=[non_fixed_k])
    eye_2 = torch.eye(2, dtype=torch.complex128)
    assert float(torch.linalg.matrix_norm(comp.data[0] + eye_2).item()) < 1e-13

    # antiunitary_real_basis: passes on M = -I, M = iI, degenerate symmetric unitary, and subspace
    s2 = IndexSpace.linear(2)
    s4 = IndexSpace.linear(4)
    for m_raw in (
        -torch.eye(2, dtype=torch.complex128),
        1j * torch.eye(2, dtype=torch.complex128),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128),
    ):
        m_t = Tensor(data=m_raw, dims=(s2, s2))
        w_t = Tensor(data=torch.eye(2, dtype=torch.complex128), dims=(s2, s2))
        v_r = antiunitary_real_basis(w_t, m_t)
        assert (
            float(torch.linalg.matrix_norm(m_raw @ v_r.data.conj() - v_r.data).item())
            < 1e-13
        )
        assert (
            float(torch.linalg.matrix_norm(v_r.data.mH @ v_r.data - eye_2).item())
            < 1e-13
        )

    # Rejects "kramers" and "non_scalar"
    m_kram = Tensor(
        data=torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.complex128),
        dims=(s2, s2),
    )
    w_id2 = Tensor(data=torch.eye(2, dtype=torch.complex128), dims=(s2, s2))
    with pytest.raises(ValueError, match="classification='real'"):
        antiunitary_real_basis(w_id2, m_kram)
    m_ns = b_sf.sewing(tc4_idx, k_indices=[0]).data[0]
    with pytest.raises(ValueError, match="classification='real'"):
        antiunitary_real_basis(w_id2, Tensor(data=m_ns, dims=(s2, s2)))

    # kramers_canonical_basis: passes on even-dim "kramers", rejects "real", "non_scalar", odd dim
    m_kram4_raw = torch.kron(
        torch.eye(2, dtype=torch.complex128),
        torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.complex128),
    )
    u_rand = _rand_iso(1, 4, 4, seed=51)[0]
    m_kram4 = u_rand @ m_kram4_raw @ u_rand.T
    assert (
        classify_antiunitary_matrix(Tensor(data=m_kram4, dims=(s4, s4))).classification
        == "kramers"
    )
    v_k = kramers_canonical_basis(
        Tensor(data=torch.eye(4, dtype=torch.complex128), dims=(s4, s4)),
        Tensor(data=m_kram4, dims=(s4, s4)),
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                m_kram4 @ v_k.data.conj() - v_k.data @ m_kram4_raw
            ).item()
        )
        < 1e-13
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                v_k.data.mH @ v_k.data - torch.eye(4, dtype=torch.complex128)
            ).item()
        )
        < 1e-13
    )

    with pytest.raises(ValueError, match="classification='kramers'"):
        kramers_canonical_basis(
            w_id2, Tensor(data=torch.eye(2, dtype=torch.complex128), dims=(s2, s2))
        )
    with pytest.raises(ValueError, match="classification='kramers'"):
        kramers_canonical_basis(w_id2, Tensor(data=m_ns, dims=(s2, s2)))
    m_kram3 = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.complex128
    )
    s3 = IndexSpace.linear(3)
    with pytest.raises(ValueError, match="classification='kramers'"):
        kramers_canonical_basis(
            Tensor(data=torch.eye(3, dtype=torch.complex128), dims=(s3, s3)),
            Tensor(data=m_kram3, dims=(s3, s3)),
        )
    # Invariant 1D subspace of a Kramers operator cannot satisfy M M* = -I; check odd-dim guard directly
    w_odd = Tensor(data=torch.eye(4, dtype=torch.complex128)[:, :3], dims=(s4, s3))
    with pytest.raises(ValueError, match="invariant subspace"):
        kramers_canonical_basis(w_odd, Tensor(data=m_kram4, dims=(s4, s4)))


def test_memory_bounded_cache_and_chunk_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square(
        (2, 3),
        {
            "A": ImmutableDenseMatrix.zeros(2, 1),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A", "B"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    mg = MagneticPointGroup.type_ii(pointgroup("C2", plane="xy"))
    bound = mg.fixpoint_at(center).bind(k_space, orb)
    assert isinstance(bound, BoundMagneticAction)

    # Confirm NO dense (N_k, N_orb, N_orb) arrays are cached on BoundMagneticAction
    forbidden = (k_space.dim, orb.dim, orb.dim)
    for attr_name, value in bound.__dict__.items():
        items = value if isinstance(value, (list, tuple)) else (value,)
        for item in items:
            if isinstance(item, (np.ndarray, torch.Tensor)):
                assert tuple(item.shape) != forbidden, (
                    f"Dense sewing cached in {attr_name}"
                )

    h_t = Tensor(
        data=_rand_hermitian(k_space.dim, orb.dim, seed=61), dims=(k_space, orb, orb)
    )
    h_sym = bound.average_operator(h_t, hermitize=True, chunk_k=None)
    h_sym_c = bound.average_operator(h_t, hermitize=True, chunk_k=2)
    assert (
        float(torch.linalg.matrix_norm(h_sym.data - h_sym_c.data).amax().item()) < 1e-13
    )
    assert bound.operator_residual(h_t, chunk_k=None) == pytest.approx(
        bound.operator_residual(h_t, chunk_k=2), abs=1e-13
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                bound.apply_operator(h_t, 1, chunk_k=None).data
                - bound.apply_operator(h_t, 1, chunk_k=2).data
            )
            .amax()
            .item()
        )
        < 1e-13
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                bound.pullback_operator(h_t, 1, chunk_k=None).data
                - bound.pullback_operator(h_t, 1, chunk_k=2).data
            )
            .amax()
            .item()
        )
        < 1e-13
    )

    _ev, evec = torch.linalg.eigh(h_sym.data)
    w_t = Tensor(data=evec[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
    assert (
        float(
            torch.linalg.matrix_norm(
                bound.apply_frame(w_t, 1, chunk_k=None).data
                - bound.apply_frame(w_t, 1, chunk_k=2).data
            )
            .amax()
            .item()
        )
        < 1e-13
    )
    assert bound.subspace_residual(w_t, chunk_k=None) == pytest.approx(
        bound.subspace_residual(w_t, chunk_k=2), abs=1e-13
    )
    assert (
        projector_distance(
            bound.average_subspace(w_t, chunk_k=None),
            bound.average_subspace(w_t, chunk_k=2),
            reduction="max",
        )
        < 1e-13
    )

    sewing = [
        bound.induced_sewing(w_t, m, chunk_k=None) for m in range(bound.group.order)
    ]
    sewing_c = [
        bound.induced_sewing(w_t, m, chunk_k=2) for m in range(bound.group.order)
    ]
    for s0, sc in zip(sewing, sewing_c, strict=True):
        assert float(torch.linalg.matrix_norm(s0.data - sc.data).amax().item()) < 1e-13
    assert bound.frame_residual(w_t, sewing, chunk_k=None) == pytest.approx(
        bound.frame_residual(w_t, sewing, chunk_k=2), abs=1e-13
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                bound.average_frame(w_t, sewing, chunk_k=None).data
                - bound.average_frame(w_t, sewing, chunk_k=2).data
            )
            .amax()
            .item()
        )
        < 1e-13
    )


def test_triangular_non_origin_fixpoint_and_rebase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    basis = ImmutableDenseMatrix([[1, Rational(1, 2)], [0, sy.sqrt(3) / 2]])
    lat = Lattice(
        basis=basis,
        unit_cell={
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
        boundaries=PeriodicBoundary(ImmutableDenseMatrix(sy.diag(4, 4))),
    )
    aff = AffineSpace(basis=lat.basis)
    cart = AffineSpace(basis=ImmutableDenseMatrix.eye(2))
    k_space = brillouin_zone(lat.dual)
    orb = _spinless_space(lat, ["A", "B"])
    center = Offset(ImmutableDenseMatrix([[Rational(1, 2)], [0]]), aff)

    c2_pg = pointgroup("C2", plane="xy")
    id_el = c2_pg.elements()[0]
    c2_el = c2_pg.elements()[1]
    mg = MagneticPointGroup.type_iii([id_el], c2_el)
    placed_fp = mg.fixpoint_at(center)

    # Non-origin C2 on triangular lattice: tau_dir = (I - (-I)) @ (1/2, 0)^T = (1, 0)^T.
    op_tc2 = placed_fp.operations[1]
    assert sy.simplify(
        op_tc2.translation_in(lat) - ImmutableDenseMatrix([[1], [0]])
    ) == sy.zeros(2, 1)
    # Round-trip rebase through Cartesian frame preserves exact non-orthogonal coordinates.
    op_cart = op_tc2.rebase(cart)
    op_back = op_cart.rebase(aff)
    assert sy.simplify(
        op_back.translation_in(lat) - op_tc2.translation_in(lat)
    ) == sy.zeros(2, 1)
    assert sy.simplify(
        op_back.direct_fractional_matrix(lat) - op_tc2.direct_fractional_matrix(lat)
    ) == sy.zeros(2, 2)

    placed_seitz = PlacedMagneticPointGroup.from_seitz(
        [placed_fp.operations[0], op_back],
        center=center,
        lattice=lat,
        canonicalize=False,
    )
    bound = placed_seitz.bind(k_space, orb)
    assert bound.verify_twisted_cocycle() < 1e-13


def test_type_iii_custom_tr_unitary_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square(
        (4, 4),
        {
            "A": ImmutableDenseMatrix.zeros(2, 1),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = _spinless_space(lat, ["A", "B"])
    center = Offset(
        ImmutableDenseMatrix([[Rational(1, 4)], [0]]), AffineSpace(basis=lat.basis)
    )
    c2_pg = pointgroup("C2", plane="xy")
    mg_iii = MagneticPointGroup.type_iii([c2_pg.elements()[0]], c2_pg.elements()[1])
    assert mg_iii.group_type == "III"
    u_bad = Tensor(
        data=torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128),
        dims=(orb, orb),
    )
    with pytest.raises(ValueError, match="distinct stored positions"):
        mg_iii.fixpoint_at(center).bind(k_space, orb, tr_unitary=u_bad, check_tr=True)


def test_real_float64_inputs_promote_to_complex_without_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square(
        (4, 4),
        {
            "A": ImmutableDenseMatrix.zeros(2, 1),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A", "B"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    mg = MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
    bound = mg.fixpoint_at(center).bind(k_space, orb)

    rng = np.random.default_rng(71)
    h_real_raw = rng.normal(size=(k_space.dim, orb.dim, orb.dim))
    h_real_raw = 0.5 * (h_real_raw + np.swapaxes(h_real_raw, -1, -2))
    h_real = Tensor(
        data=torch.tensor(h_real_raw, dtype=torch.float64),
        dims=(k_space, orb, orb),
    )
    # Use a C4 operation (complex SU(2) lift + Bloch phases).
    idx_c4 = next(
        i
        for i, e in enumerate(bound.group.elements)
        if not e.antiunitary and e.element.group_order() == 4
    )
    h_fwd = bound.apply_operator(h_real, idx_c4)
    assert h_fwd.dtype == torch.complex128
    assert float(h_fwd.data.imag.abs().max().item()) > 1e-2
    h_back = bound.pullback_operator(h_fwd, idx_c4)
    assert h_back.dtype == torch.complex128
    assert (
        float(
            torch.linalg.matrix_norm(h_back.data - h_real.data.to(torch.complex128))
            .amax()
            .item()
        )
        < 1e-13
    )

    h_avg = bound.average_operator(h_real, hermitize=True)
    assert h_avg.dtype == torch.complex128
    assert float(h_avg.data.imag.abs().max().item()) > 1e-3
    assert bound.operator_residual(h_avg) < 1e-13

    # Real orthonormal frame: outputs promote to complex128 without dropping imaginary parts.
    _ev, evec_real = torch.linalg.eigh(h_real.data)
    w_real = Tensor(data=evec_real[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
    w_fwd = bound.apply_frame(w_real, idx_c4)
    assert w_fwd.dtype == torch.complex128
    assert float(w_fwd.data.imag.abs().max().item()) > 1e-2
    d_ind = bound.induced_sewing(w_real, idx_c4)
    assert d_ind.dtype == torch.complex128

    w_real_sub = Tensor(
        data=torch.eye(orb.dim, dtype=torch.float64)[:, :2]
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous(),
        dims=(k_space, orb, IndexSpace.linear(2)),
    )
    w_avg_sub = bound.average_subspace(w_real_sub)
    assert w_avg_sub.dtype == torch.complex128
    sewing_a = [bound.induced_sewing(w_real_sub, m) for m in range(bound.group.order)]
    eye2_f = torch.eye(2, dtype=torch.float64)
    w_mix_mat = torch.cat([math.cos(0.3) * eye2_f, math.sin(0.3) * eye2_f], dim=0)
    w_real_mix = Tensor(
        data=w_mix_mat.unsqueeze(0).expand(k_space.dim, -1, -1).contiguous(),
        dims=(k_space, orb, IndexSpace.linear(2)),
    )
    w_avg_fr = bound.average_frame(w_real_mix, sewing_a)
    assert w_avg_fr.dtype == torch.complex128
    assert float(w_avg_fr.data.imag.abs().max().item()) > 1e-3
    w_avg_fr_orth = bound.average_frame(w_real_mix, sewing_a, orthonormalize=True)
    assert w_avg_fr_orth.dtype == torch.complex128
    assert float(w_avg_fr_orth.data.imag.abs().max().item()) > 1e-3


def test_takagi_near_degenerate_rotated_phases() -> None:
    theta = math.pi / 4.0
    o0 = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.complex128,
    )
    diag = torch.diag(
        torch.tensor(
            [np.exp(1j * (math.pi / 2.0 - 1e-9)), np.exp(1j * (math.pi / 2.0 + 1e-9))],
            dtype=torch.complex128,
        )
    )
    s_raw = o0 @ diag @ o0.T
    s2 = IndexSpace.linear(2)
    s_t = Tensor(data=s_raw, dims=(s2, s2))
    w_t = Tensor(data=torch.eye(2, dtype=torch.complex128), dims=(s2, s2))
    v_r = antiunitary_real_basis(w_t, s_t)
    assert (
        float(torch.linalg.matrix_norm(s_raw @ v_r.data.conj() - v_r.data).item())
        < 1e-13
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                v_r.data.mH @ v_r.data - torch.eye(2, dtype=torch.complex128)
            ).item()
        )
        < 1e-14
    )


def test_frame_sewing_symbolic_band_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    band_fwd = HilbertSpace.new([U1Basis.new(Spin.up), U1Basis.new(Spin.down)])
    band_rev = HilbertSpace.new([U1Basis.new(Spin.down), U1Basis.new(Spin.up)])
    band_bad = HilbertSpace.new(
        [U1Basis.new(lat.at("A"), Spin.up), U1Basis.new(lat.at("A"), Spin.down)]
    )

    eye2 = (
        torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )
    w_sym = Tensor(data=eye2, dims=(k_space, orb, band_fwd))
    sewing = [bound.induced_sewing(w_sym, m) for m in range(bound.group.order)]

    # Reverse both symbolic band axes on every sewing matrix (including index 0).
    sewing_rev = [d.align(1, band_rev).align(2, band_rev) for d in sewing]
    assert bound.validate_frame_sewing(sewing_rev, target_band_space=band_fwd) < 1e-13
    assert bound.frame_residual(w_sym, sewing_rev) < 1e-13
    w_avg = bound.average_frame(w_sym, sewing_rev)
    assert float(projector_distance(w_avg, w_sym, reduction="max")) < 1e-13
    assert (
        float(torch.linalg.matrix_norm(w_avg.data - w_sym.data).amax().item()) < 1e-13
    )

    # Mismatched row/col band space on a single sewing matrix still aligns cleanly.
    sewing_mixed = list(sewing)
    sewing_mixed[0] = sewing[0].align(2, band_rev)
    assert bound.validate_frame_sewing(sewing_mixed, target_band_space=band_fwd) < 1e-13
    assert bound.frame_residual(w_sym, sewing_mixed) < 1e-13

    # Same-dimension incompatible symbolic band space raises ValueError.
    with pytest.raises(ValueError, match="incompatible"):
        bound.validate_frame_sewing(sewing, target_band_space=band_bad)
    w_bad_dim = Tensor(data=eye2, dims=(k_space, orb, band_bad))
    with pytest.raises(ValueError, match="incompatible"):
        bound.frame_residual(w_bad_dim, sewing)


def test_nonfinite_inputs_and_tolerances_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_1d_chain(4, {"A": ImmutableDenseMatrix([[0]])})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    aff = AffineSpace(basis=lat.basis)
    center = Offset(ImmutableDenseMatrix([[0]]), aff)
    mg = MagneticPointGroup.type_ii([_id_1d_element(), _inv_1d_element()])
    bound = mg.fixpoint_at(center).bind(k_space, orb)

    h_base = _rand_hermitian(k_space.dim, orb.dim, seed=101)
    band = IndexSpace.linear(1)
    w_base = _rand_iso(k_space.dim, orb.dim, 1, seed=102)
    w_good = Tensor(data=w_base, dims=(k_space, orb, band))
    sewing_good = [bound.induced_sewing(w_good, m) for m in range(bound.group.order)]

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        h_data = h_base.clone()
        h_data[0, 0, 0] = bad_val
        h_bad = Tensor(data=h_data, dims=(k_space, orb, orb))
        for fn in (
            lambda: bound.operator_residual(h_bad),
            lambda: bound.polish_operator(h_bad),
            lambda: bound.apply_operator(h_bad, 0),
            lambda: bound.pullback_operator(h_bad, 0),
            lambda: bound.average_operator(h_bad),
        ):
            with pytest.raises(ValueError, match="non-finite"):
                fn()

        w_data = w_base.clone()
        w_data[0, 0, 0] = bad_val
        w_bad = Tensor(data=w_data, dims=(k_space, orb, band))
        for fn in (
            lambda: bound.apply_frame(w_bad, 0),
            lambda: bound.subspace_residual(w_bad, check_orthonormal=False),
            lambda: bound.average_subspace(w_bad, check_orthonormal=False),
            lambda: bound.induced_sewing(w_bad, 0, check_orthonormal=False),
            lambda: bound.frame_residual(w_bad, sewing_good, validate_sewing=False),
            lambda: bound.average_frame(w_bad, sewing_good, validate_sewing=False),
        ):
            with pytest.raises(ValueError, match="non-finite"):
                fn()

        sewing_bad = list(sewing_good)
        s0 = sewing_bad[0].data.clone()
        s0[0, 0, 0] = bad_val
        sewing_bad[0] = Tensor(data=s0, dims=sewing_good[0].dims)
        for fn in (
            lambda: bound.validate_frame_sewing(sewing_bad),
            lambda: bound.frame_residual(w_good, sewing_bad, validate_sewing=False),
            lambda: bound.average_frame(w_good, sewing_bad, validate_sewing=False),
        ):
            with pytest.raises(ValueError, match="non-finite"):
                fn()

    # Non-finite tr_unitary rejected even when check_tr=False.
    u_nan = torch.eye(2, dtype=torch.complex128)
    u_nan[0, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        mg.fixpoint_at(center).bind(
            k_space, orb, tr_unitary=Tensor(data=u_nan, dims=(orb, orb)), check_tr=False
        )

    # Invalid tolerances rejected across APIs.
    u_eye = Tensor(data=torch.eye(2, dtype=torch.complex128), dims=(orb, orb))
    h_ok = Tensor(data=h_base, dims=(k_space, orb, orb))
    for bad_tol in (float("nan"), float("inf"), -1e-6):
        with pytest.raises(ValueError):
            mg.fixpoint_at(center).bind(k_space, orb, tr_tol=bad_tol)
        with pytest.raises(ValueError):
            classify_antiunitary_matrix(u_eye, tol=bad_tol)
        with pytest.raises(ValueError):
            bound.verify_twisted_cocycle(tol=bad_tol)
        with pytest.raises(ValueError):
            bound.validate_frame_sewing(sewing_good, tol=bad_tol)
        with pytest.raises(ValueError):
            bound.subspace_residual(w_good, orthonormality_tol=bad_tol)
        with pytest.raises(ValueError):
            bound.average_subspace(w_good, min_gap=bad_tol)
        with pytest.raises(ValueError):
            bound.frame_residual(w_good, sewing_good, sewing_tol=bad_tol)
        with pytest.raises(ValueError):
            bound.average_frame(w_good, sewing_good, min_sv=bad_tol)
        with pytest.raises(ValueError):
            bound.classify_antiunitary_square(1, 0, tol=bad_tol)
    for bad_pos in (0.0, -1e-5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            bound.polish_operator(h_ok, max_raw_residual=bad_pos)
        with pytest.raises(ValueError):
            bound.polish_operator(h_ok, target_residual=bad_pos)


def test_offset_free_orbital_space_translation_phases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 1D Type I {E | 1} on offset-free spinful space (orbitals at cell origin).
    lat_1d = _make_1d_chain(4, {"A": ImmutableDenseMatrix([[0]])})
    k_1d = brillouin_zone(lat_1d.dual)
    orb_1d = HilbertSpace.new([U1Basis.new(Spin.up), U1Basis.new(Spin.down)])
    aff_1d = AffineSpace(basis=lat_1d.basis)
    center_1d = Offset(ImmutableDenseMatrix([[0]]), aff_1d)
    op_shift = MagneticOpr(
        PointGroupOpr.seitz(
            _id_1d_element(), Offset(ImmutableDenseMatrix([[1]]), aff_1d)
        ),
        antiunitary=False,
    )
    placed_1d = PlacedMagneticPointGroup.from_seitz(
        [op_shift], center=center_1d, lattice=lat_1d, canonicalize=False
    )
    bound_1d = placed_1d.bind(k_1d, orb_1d)
    assert bound_1d.verify_twisted_cocycle() < 1e-14
    u_i_1d = bound_1d.sewing(0, convention="type_i").data
    u_ii_1d = bound_1d.sewing(0, convention="type_ii").data
    assert float(torch.linalg.matrix_norm(u_i_1d - u_ii_1d).amax().item()) < 1e-14
    eye_k = torch.eye(2, dtype=torch.complex128).unsqueeze(0).expand(k_1d.dim, -1, -1)
    assert float(torch.linalg.matrix_norm(u_ii_1d - eye_k).amax().item()) > 1.0

    # 2D offset-free spinful space: non-origin C4 at (1/4, 0) has fractional tau -> rejected.
    lat_2d = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_2d = brillouin_zone(lat_2d.dual)
    orb_2d = HilbertSpace.new([U1Basis.new(Spin.up), U1Basis.new(Spin.down)])
    aff_2d = AffineSpace(basis=lat_2d.basis)
    c4_center = Offset(ImmutableDenseMatrix([[Rational(1, 4)], [0]]), aff_2d)
    mg_c4 = MagneticPointGroup.type_i(pointgroup("C4", plane="xy"))
    with pytest.raises(ValueError, match="Offset-free orbital_space"):
        mg_c4.fixpoint_at(c4_center).bind(k_2d, orb_2d)

    # Non-origin C2 at (1/2, 1/2) has integer tau=(1, 1) -> accepted with full phase consistency.
    c2_center = Offset(
        ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]), aff_2d
    )
    mg_c2 = MagneticPointGroup.type_i(pointgroup("C2", plane="xy"))
    bound_c2 = mg_c2.fixpoint_at(c2_center).bind(k_2d, orb_2d)
    assert bound_c2.verify_twisted_cocycle() < 1e-14
    for m in range(bound_c2.group.order):
        u_i = bound_c2.sewing(m, convention="type_i").data
        u_ii = bound_c2.sewing(m, convention="type_ii").data
        assert float(torch.linalg.matrix_norm(u_i - u_ii).amax().item()) < 1e-14
    u_c2_ii = bound_c2.sewing(1, convention="type_ii").data
    assert float(torch.linalg.matrix_norm(u_c2_ii - u_c2_ii[0:1]).amax().item()) > 1.0


def test_zero_min_gap_and_min_sv_still_reject_degeneracy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_1d_chain(4, {"A": ImmutableDenseMatrix([[0]])})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix([[0]]), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii([_id_1d_element()])
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    # Rank-1 Kramers partner averages to 0.5 * I_2 (exact gap 0.0).
    w_up = (
        torch.tensor([[1.0], [0.0]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )
    w_kramers = Tensor(data=w_up, dims=(k_space, orb, IndexSpace.linear(1)))
    with pytest.raises(ValueError, match="gapless or ambiguous"):
        bound.average_subspace(w_kramers, min_gap=0.0)

    # 1j * W under antiunitary {E, T} averages identically to zero.
    eye2 = (
        torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )
    w_sym = Tensor(data=eye2, dims=(k_space, orb, IndexSpace.linear(2)))
    sewing = [bound.induced_sewing(w_sym, m) for m in range(bound.group.order)]
    w_zero = Tensor(data=1j * eye2, dims=w_sym.dims)
    with pytest.raises(ValueError, match="rank-deficient"):
        bound.average_frame(w_zero, sewing, orthonormalize=True, min_sv=0.0)


def test_sewing_rejects_non_complex_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_1d_chain(4, {"A": ImmutableDenseMatrix([[0]])})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix([[0]]), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii([_id_1d_element()])
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    for bad_dtype in (torch.float64, torch.float32):
        with pytest.raises(ValueError, match="complex dtype"):
            bound.sewing(0, dtype=bad_dtype)
    assert bound.sewing(0, dtype=torch.complex64).dtype == torch.complex64
    assert bound.sewing(0, dtype=torch.complex128).dtype == torch.complex128


def test_resolve_idx_checks_seitz_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    aff = AffineSpace(basis=lat.basis)
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), aff)
    c4_pg = pointgroup("C4", plane="xy")
    id_el = c4_pg.elements()[0]
    bound = MagneticPointGroup.type_i(c4_pg).fixpoint_at(center).bind(k_space, orb)

    op_exact = MagneticOpr(
        PointGroupOpr.seitz(id_el, Offset(ImmutableDenseMatrix.zeros(2, 1), aff)), False
    )
    op_half = MagneticOpr(
        PointGroupOpr.seitz(
            id_el, Offset(ImmutableDenseMatrix([[Rational(1, 2)], [0]]), aff)
        ),
        False,
    )
    op_one = MagneticOpr(
        PointGroupOpr.seitz(id_el, Offset(ImmutableDenseMatrix([[1], [0]]), aff)),
        False,
    )
    assert bound.k_permutation(op_exact).shape == (k_space.dim,)
    for op_wrong in (op_half, op_one):
        with pytest.raises(KeyError, match="translation"):
            bound.k_permutation(op_wrong)
        with pytest.raises(KeyError, match="translation"):
            bound.sewing(op_wrong)


def test_average_frame_check_rank_default_and_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_1d_chain(4, {"A": ImmutableDenseMatrix([[0]])})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix([[0]]), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii([_id_1d_element()])
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    eye2 = (
        torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )
    w_sym = Tensor(data=eye2, dims=(k_space, orb, IndexSpace.linear(2)))
    sewing = [bound.induced_sewing(w_sym, m) for m in range(bound.group.order)]
    w_bad = Tensor(data=1j * eye2, dims=w_sym.dims)

    with pytest.raises(ValueError, match="rank-deficient"):
        bound.average_frame(w_bad, sewing)
    raw_avg = bound.average_frame(w_bad, sewing, check_rank=False)
    assert float(raw_avg.data.abs().max().item()) < 1e-13


def test_complex64_default_tolerance_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    placed = MagneticPointGroup.type_ii(pointgroup("C4", plane="xy")).fixpoint_at(
        center
    )
    bound = placed.bind(k_space, orb)

    # Complex64 orthonormal frame round-trip: induced_sewing -> validate / residual / average.
    w_exact_mat = torch.tensor([[0.8, 0.6j], [0.6j, 0.8]], dtype=torch.complex64)
    frames_c64 = [
        Tensor(
            data=w_exact_mat.unsqueeze(0).expand(k_space.dim, -1, -1).contiguous(),
            dims=(k_space, orb, IndexSpace.linear(2)),
        ),
        *[
            Tensor(
                data=_rand_iso(k_space.dim, orb.dim, 2, seed=400 + s).to(
                    torch.complex64
                ),
                dims=(k_space, orb, IndexSpace.linear(2)),
            )
            for s in range(3)
        ],
    ]
    saw_above_1e8 = False
    for w64 in frames_c64:
        sewing64 = [bound.induced_sewing(w64, m) for m in range(bound.group.order)]
        assert all(d.dtype == torch.complex64 for d in sewing64)
        sew_err = bound.validate_frame_sewing(sewing64)
        assert sew_err < 1e-5
        if sew_err > 1e-8:
            saw_above_1e8 = True
            with pytest.raises(ValueError):
                bound.validate_frame_sewing(sewing64, tol=1e-9)
            with pytest.raises(ValueError):
                bound.frame_residual(w64, sewing64, sewing_tol=1e-9)
        assert bound.frame_residual(w64, sewing64) < 1e-5
        w_avg = bound.average_frame(w64, sewing64, orthonormalize=True)
        assert w_avg.dtype == torch.complex64
        assert bound.subspace_residual(w64) < 1e-5
        w_sub = bound.average_subspace(w64)
        assert w_sub.dtype == torch.complex64
    assert saw_above_1e8

    # Complex64 symmetric operator polish passes with default target_residual=None,
    # while explicit double-precision target_residual=1e-13 is strictly enforced.
    h_sym128 = bound.average_operator(
        Tensor(
            data=_rand_hermitian(k_space.dim, orb.dim, seed=410),
            dims=(k_space, orb, orb),
        ),
        hermitize=True,
    )
    h_sym64 = Tensor(data=h_sym128.data.to(torch.complex64), dims=h_sym128.dims)
    pol64, stats64 = bound.polish_operator(h_sym64)
    assert pol64.dtype == torch.complex64
    assert stats64["residual"] < 1e-5
    if stats64["residual"] >= 1e-13:
        with pytest.raises(AssertionError):
            bound.polish_operator(h_sym64, target_residual=1e-13)

    # Complex64 tr_unitary binds and passes cocycle check with default tolerances.
    tr_base = build_time_reversal_unitary(orb)
    tr64 = Tensor(
        data=(complex(np.exp(0.37j)) * tr_base.data).to(torch.complex64),
        dims=tr_base.dims,
    )
    bound_tr64 = placed.bind(k_space, orb, tr_unitary=tr64)
    assert bound_tr64.verify_twisted_cocycle() < 1e-5


def test_wide_matrix_rejected_for_rank_and_orthonormalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_1d_chain(4, {"A": ImmutableDenseMatrix([[0]])})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix([[0]]), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_i([_id_1d_element()])
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    band3 = IndexSpace.linear(3)
    w_wide_mat = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.complex128
    )
    w_wide = Tensor(
        data=w_wide_mat.unsqueeze(0).expand(k_space.dim, -1, -1).contiguous(),
        dims=(k_space, orb, band3),
    )
    sewing_id = [
        Tensor(
            data=torch.eye(3, dtype=torch.complex128)
            .unsqueeze(0)
            .expand(k_space.dim, -1, -1)
            .contiguous(),
            dims=(k_space, band3, band3),
        )
    ]

    with pytest.raises(ValueError, match="exceeds orbital dimension"):
        bound.average_frame(w_wide, sewing_id, check_rank=True)
    with pytest.raises(ValueError, match="exceeds orbital dimension"):
        bound.average_frame(w_wide, sewing_id, orthonormalize=True)
    with pytest.raises(ValueError, match="orbital dimension"):
        bound.average_subspace(w_wide, check_orthonormal=False)
    with pytest.raises(ValueError, match="orbital dimension"):
        bound.average_subspace(w_wide, check_orthonormal=True)
    with pytest.raises(ValueError, match="exceeds orbital dimension"):
        bound.induced_sewing(w_wide, 0, check_orthonormal=True)

    # Explicit opt-out allows unnormalized linear averaging of a wide matrix.
    raw = bound.average_frame(w_wide, sewing_id, check_rank=False, orthonormalize=False)
    assert float((raw.data - w_wide.data).abs().max().item()) < 1e-14


def test_average_frame_orthonormalize_backward_at_degenerate_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    band = IndexSpace.linear(2)
    eye2 = (
        torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )
    w_sym = Tensor(data=eye2, dims=(k_space, orb, band))
    sewing = [bound.induced_sewing(w_sym, m) for m in range(bound.group.order)]

    rng = np.random.default_rng(420)
    target = torch.tensor(
        rng.normal(size=(k_space.dim, 2, 2))
        + 1j * rng.normal(size=(k_space.dim, 2, 2)),
        dtype=torch.complex128,
    )
    direction = torch.tensor(
        rng.normal(size=(k_space.dim, 2, 2))
        + 1j * rng.normal(size=(k_space.dim, 2, 2)),
        dtype=torch.complex128,
    )

    def _loss(w_data: torch.Tensor, *, chunk_k: int | None) -> torch.Tensor:
        out = bound.average_frame(
            Tensor(data=w_data, dims=(k_space, orb, band)),
            sewing,
            orthonormalize=True,
            chunk_k=chunk_k,
        )
        return (target.conj() * out.data).real.sum()

    grads: list[torch.Tensor] = []
    for ck in (None, 3):
        w_param = eye2.clone().detach().requires_grad_(True)
        loss = _loss(w_param, chunk_k=ck)
        loss.backward()
        assert w_param.grad is not None
        assert bool(torch.isfinite(w_param.grad).all().item())
        grads.append(w_param.grad.detach().clone())

    assert float((grads[0] - grads[1]).abs().max().item()) < 1e-13

    eps = 1e-6
    with torch.no_grad():
        fd = float(
            (
                _loss(eye2 + eps * direction, chunk_k=None)
                - _loss(eye2 - eps * direction, chunk_k=None)
            ).item()
        ) / (2.0 * eps)
    ad = float((grads[0].conj() * direction).real.sum().item())
    assert abs(ad - fd) < 1e-7 * max(1.0, abs(fd))

    # Double backward through polar orthonormalization explicitly raises NotImplementedError.
    w_param2 = eye2.clone().detach().requires_grad_(True)
    loss2 = _loss(w_param2, chunk_k=None)
    with pytest.raises(NotImplementedError, match="double backward"):
        torch.autograd.grad(loss2, (w_param2,), create_graph=True)


def test_subnormal_and_huge_operator_residual_and_polish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    eye_k = (
        torch.eye(orb.dim, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )
    h_tiny = Tensor(data=1e-310 * eye_k, dims=(k_space, orb, orb))
    assert bound.operator_residual(h_tiny) < 1e-14
    pol_tiny, stats_tiny = bound.polish_operator(h_tiny)
    assert stats_tiny["raw_residual"] < 1e-14
    assert stats_tiny["residual"] < 1e-14
    assert stats_tiny["hermiticity"] < 1e-14
    assert float((pol_tiny.data - h_tiny.data).abs().max().item()) <= 1e-322

    h_huge = Tensor(data=1e305 * eye_k, dims=(k_space, orb, orb))
    assert bound.operator_residual(h_huge) < 1e-14
    h_huge_c = Tensor(data=(1e305 * (1.0 + 1.0j)) * eye_k, dims=(k_space, orb, orb))
    res_huge_c = bound.operator_residual(h_huge_c)
    assert math.isfinite(res_huge_c) and res_huge_c > 0.5


def test_post_cast_overflow_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_3d_cubic((2, 2, 2), {"A": ImmutableDenseMatrix.zeros(3, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(3, 1), AffineSpace(basis=lat.basis))
    x, y, z = sy.symbols("x y z")
    c2_101 = PointGroupElement(
        irrep=ImmutableDenseMatrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]]),
        axes=(x, y, z),
    )
    bound = MagneticPointGroup.type_i([c2_101]).fixpoint_at(center).bind(k_space, orb)
    idx_c2 = 1

    # H = 2.5e38 * [[1, 1], [1, 1]] fits in complex64 (< 3.40e38),
    # while U^H H U has entry 5.0e38 and the group average has entry 3.75e38 (> 3.40e38).
    h_over = Tensor(
        data=torch.full((k_space.dim, 2, 2), 2.5e38 + 0.0j, dtype=torch.complex64),
        dims=(k_space, orb, orb),
    )
    for fn in (
        lambda: bound.apply_operator(h_over, idx_c2),
        lambda: bound.pullback_operator(h_over, idx_c2),
        lambda: bound.average_operator(h_over),
        lambda: bound.polish_operator(h_over, max_raw_residual=2.0),
    ):
        with pytest.raises(ValueError, match="non-finite"):
            fn()

    # Frame W = 3.0e38 * [[1], [1]] fits in complex64, while U W and average_frame overflow.
    band1 = IndexSpace.linear(1)
    w_over = Tensor(
        data=torch.full((k_space.dim, 2, 1), 3.0e38 + 0.0j, dtype=torch.complex64),
        dims=(k_space, orb, band1),
    )
    with pytest.raises(ValueError, match="non-finite"):
        bound.apply_frame(w_over, idx_c2)

    u_c2 = bound.local_matrix(idx_c2).data
    d1_val = complex((u_c2[0, 0] / u_c2[0, 0].abs()).item())
    sewing = [
        Tensor(
            data=torch.ones((k_space.dim, 1, 1), dtype=torch.complex128),
            dims=(k_space, band1, band1),
        ),
        Tensor(
            data=torch.full((k_space.dim, 1, 1), d1_val, dtype=torch.complex128),
            dims=(k_space, band1, band1),
        ),
    ]
    assert bound.validate_frame_sewing(sewing) < 1e-13
    with pytest.raises(ValueError, match="non-finite"):
        bound.average_frame(w_over, sewing, check_rank=False)


def test_low_precision_large_rank_kramers_and_zero_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    from qten.linalg._numerics import (
        default_frobenius_orthonormality_tol,
        default_normalized_symmetry_tol,
    )

    kramers_block = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    for rank in (16, 64, 128):
        space = IndexSpace.linear(rank)
        m_kramers = torch.kron(torch.eye(rank // 2, dtype=torch.float64), kramers_block)
        m_zero = torch.zeros((rank, rank), dtype=torch.float64)

        # bfloat16 defaults must refuse unreliable classification instead of mislabeling Kramers as real.
        t_k_bf16 = Tensor(data=m_kramers.to(torch.bfloat16), dims=(space, space))
        t_z_bf16 = Tensor(data=m_zero.to(torch.bfloat16), dims=(space, space))
        with pytest.raises(ValueError, match="Precision"):
            classify_antiunitary_matrix(t_k_bf16)
        with pytest.raises(ValueError, match="Precision"):
            classify_antiunitary_matrix(t_z_bf16)
        with pytest.raises(ValueError, match="Precision"):
            default_frobenius_orthonormality_tol(torch.bfloat16, rank=rank)

        # Explicit valid tol < 1.0 classifies exact Kramers accurately and still rejects zero.
        info_bf16 = classify_antiunitary_matrix(t_k_bf16, tol=0.1)
        assert info_bf16.classification == "kramers"
        assert info_bf16.sign == -1
        with pytest.raises(ValueError, match="not unitary"):
            classify_antiunitary_matrix(t_z_bf16, tol=0.1)

        # Explicit tol >= 1.0 or unitarity_tol >= 1.0 is strictly forbidden.
        for bad_tol in (1.0, 2.0):
            with pytest.raises(ValueError, match="strictly less than 1"):
                classify_antiunitary_matrix(t_k_bf16, tol=bad_tol)
            with pytest.raises(ValueError, match="strictly less than 1"):
                classify_antiunitary_matrix(t_k_bf16, tol=0.1, unitarity_tol=bad_tol)

        # Unitarity check remains independent of large classification tol (< 1.0).
        t_half = Tensor(
            data=(0.5 * torch.eye(rank, dtype=torch.float64)), dims=(space, space)
        )
        with pytest.raises(ValueError, match="not unitary"):
            classify_antiunitary_matrix(t_half, tol=0.9)
        with pytest.raises(ValueError, match="not unitary"):
            classify_antiunitary_matrix(
                Tensor(data=m_zero, dims=(space, space)), tol=0.9
            )

        # float16 works reliably up to rank 64 and refuses automatic default at rank 128.
        t_k_f16 = Tensor(data=m_kramers.to(torch.float16), dims=(space, space))
        t_z_f16 = Tensor(data=m_zero.to(torch.float16), dims=(space, space))
        if rank <= 64:
            assert default_normalized_symmetry_tol(torch.float16, rank=rank) <= 0.25
            info_f16 = classify_antiunitary_matrix(t_k_f16)
            assert info_f16.classification == "kramers"
            with pytest.raises(ValueError, match="not unitary"):
                classify_antiunitary_matrix(t_z_f16)
        else:
            with pytest.raises(ValueError, match="Precision"):
                classify_antiunitary_matrix(t_k_f16)
            assert (
                classify_antiunitary_matrix(t_k_f16, tol=0.1).classification
                == "kramers"
            )
            with pytest.raises(ValueError, match="not unitary"):
                classify_antiunitary_matrix(t_z_f16, tol=0.1)

        # float32 / complex64 and float64 / complex128 succeed with defaults across all ranks.
        for dt in (torch.float32, torch.complex64, torch.float64, torch.complex128):
            t_k = Tensor(data=m_kramers.to(dt), dims=(space, space))
            t_z = Tensor(data=m_zero.to(dt), dims=(space, space))
            info = classify_antiunitary_matrix(t_k)
            assert info.classification == "kramers"
            assert info.sign == -1
            with pytest.raises(ValueError, match="not unitary"):
                classify_antiunitary_matrix(t_z)

    # Sewing validation also enforces tol < 1.0 and rejects zero sewing matrices.
    lat = _make_1d_chain(4, {"A": ImmutableDenseMatrix([[0]])})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix([[0]]), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_i([_id_1d_element()])
        .fixpoint_at(center)
        .bind(k_space, orb)
    )
    band2 = IndexSpace.linear(2)
    zero_sew = [
        Tensor(
            data=torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128),
            dims=(k_space, band2, band2),
        )
    ]
    with pytest.raises(ValueError, match="not unitary"):
        bound.validate_frame_sewing(zero_sew)
    with pytest.raises(ValueError, match="strictly less than 1"):
        bound.validate_frame_sewing(zero_sew, tol=1.5)


def test_conjugate_view_operator_residual_and_div_real_scalar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    from qten.linalg._numerics import div_real_scalar

    # Direct unit tests on 0-D scalar, conjugate views, Hermitian transpose, and strided slices.
    scalar_c = torch.tensor(1e-310 + 2e-310j, dtype=torch.complex128)
    res_s = div_real_scalar(scalar_c, 1e-310)
    assert torch.allclose(res_s, torch.tensor(1.0 + 2.0j, dtype=torch.complex128))
    res_sc = div_real_scalar(scalar_c.conj(), 1e-310)
    assert torch.allclose(res_sc, torch.tensor(1.0 - 2.0j, dtype=torch.complex128))

    mat = torch.tensor(
        [
            [1e-310 + 2e-310j, 3e-310 - 1e-310j, -2e-310 + 4e-310j],
            [5e-310 + 0.0j, -1e-310 + 3e-310j, 2e-310 - 2e-310j],
        ],
        dtype=torch.complex128,
    )
    for view in (mat.conj(), mat.mH, mat[:, ::2].conj(), mat.conj().neg()):
        out = div_real_scalar(view, 1e-310)
        expected = view.resolve_conj().resolve_neg().real / 1e-310 + 1j * (
            view.resolve_conj().resolve_neg().imag / 1e-310
        )
        assert torch.allclose(out, expected)

    # BoundMagneticAction.operator_residual & polish_operator on unresolved conjugate views.
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
        .fixpoint_at(center)
        .bind(k_space, orb)
    )
    h_raw = Tensor(
        data=_rand_hermitian(k_space.dim, orb.dim, seed=501), dims=(k_space, orb, orb)
    )
    h_conj_view = Tensor(data=h_raw.data.conj(), dims=h_raw.dims)
    assert h_conj_view.data.is_conj()
    res_conj = bound.operator_residual(h_conj_view)
    assert math.isfinite(res_conj) and res_conj >= 0.0

    h_sym = bound.average_operator(h_raw, hermitize=True)
    # Conjugate of a real-valued symmetric operator (here I) stays symmetric and lazy-conjugated.
    eye_c = (
        torch.eye(orb.dim, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )
    h_sym_conj = Tensor(
        data=(h_sym.data.real.to(torch.complex128) + 0.0j * eye_c).conj(),
        dims=h_sym.dims,
    )
    assert h_sym_conj.data.is_conj()
    _ = bound.operator_residual(h_sym_conj)
    h_id_conj = Tensor(data=eye_c.conj(), dims=h_sym.dims)
    assert h_id_conj.data.is_conj()
    _pol, stats = bound.polish_operator(h_id_conj)
    assert stats["residual"] < 1e-14


def test_induced_sewing_gradient_continuity_at_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_2d_square((4, 4), {"A": ImmutableDenseMatrix.zeros(2, 1)})
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A"])
    center = Offset(ImmutableDenseMatrix.zeros(2, 1), AffineSpace(basis=lat.basis))
    bound = (
        MagneticPointGroup.type_ii(pointgroup("C4", plane="xy"))
        .fixpoint_at(center)
        .bind(k_space, orb)
    )

    band = IndexSpace.linear(2)
    eye2 = (
        torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .contiguous()
    )

    # Radial scaling W(s) = s * I_2 at s = 1: polar correction makes sewing invariant in s -> grad == 0.
    s = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    w_s = Tensor(data=s * eye2, dims=(k_space, orb, band))
    d_e = bound.induced_sewing(w_s, 0)
    f_val = d_e.data[0, 0, 0].real
    f_val.backward()
    assert s.grad is not None
    assert abs(float(s.grad.item())) < 1e-14

    eps = 1e-7
    with torch.no_grad():
        f_plus = float(
            bound.induced_sewing(
                Tensor(data=(1.0 + eps) * eye2, dims=(k_space, orb, band)), 0
            )
            .data[0, 0, 0]
            .real.item()
        )
        f_minus = float(
            bound.induced_sewing(
                Tensor(data=(1.0 - eps) * eye2, dims=(k_space, orb, band)), 0
            )
            .data[0, 0, 0]
            .real.item()
        )
    fd_radial = (f_plus - f_minus) / (2.0 * eps)
    assert abs(float(s.grad.item()) - fd_radial) < 1e-12

    # Non-radial complex perturbation on nontrivial C4 element matches central finite differences.
    rng = np.random.default_rng(515)
    target = torch.tensor(
        rng.normal(size=(k_space.dim, 2, 2))
        + 1j * rng.normal(size=(k_space.dim, 2, 2)),
        dtype=torch.complex128,
    )
    direction_raw = torch.tensor(
        rng.normal(size=(k_space.dim, 2, 2))
        + 1j * rng.normal(size=(k_space.dim, 2, 2)),
        dtype=torch.complex128,
    )
    direction = direction_raw / float(
        torch.linalg.matrix_norm(direction_raw).amax().item()
    )
    w_param = eye2.clone().detach().requires_grad_(True)
    d_c4 = bound.induced_sewing(Tensor(data=w_param, dims=(k_space, orb, band)), 1)
    loss = (target.conj() * d_c4.data).real.sum()
    loss.backward()
    assert w_param.grad is not None
    assert bool(torch.isfinite(w_param.grad).all().item())
    ad_dir = float((w_param.grad.conj() * direction).real.sum().item())
    with torch.no_grad():
        l_plus = float(
            (
                target.conj()
                * bound.induced_sewing(
                    Tensor(data=eye2 + eps * direction, dims=(k_space, orb, band)), 1
                ).data
            )
            .real.sum()
            .item()
        )
        l_minus = float(
            (
                target.conj()
                * bound.induced_sewing(
                    Tensor(data=eye2 - eps * direction, dims=(k_space, orb, band)), 1
                ).data
            )
            .real.sum()
            .item()
        )
    fd_dir = (l_plus - l_minus) / (2.0 * eps)
    assert abs(ad_dir - fd_dir) < 1e-7 * max(1.0, abs(fd_dir))
