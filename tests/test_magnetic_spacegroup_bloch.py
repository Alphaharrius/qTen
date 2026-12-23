"""Tests for Bloch representations of exact magnetic space groups.

Covers glides, screws, Type-IV anti-translations (including TRIM square sign
flips), noncanonical identity section-gauge contracts (Scheme A vs raw),
origin-shift gauge covariance, and memory-bounded execution under
``QTEN_FORBID_MOMENTUM_MATERIALIZE=1``. All fixtures use generic toy lattices.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix, Rational

from qten.geometries import AffineSpace, Lattice, Offset, PeriodicBoundary
from qten.linalg.ops import projector_distance
from qten.linalg.tensors import Tensor
from qten.phys.spin import Spin
from qten.pointgroups import (
    BoundMagneticAction,
    MagneticOpr,
    MagneticSpaceGroup,
    PointGroupElement,
    PointGroupOpr,
    pointgroup,
    shift_orbital_space,
)
from qten.symbolics import HilbertSpace, IndexSpace, U1Basis, brillouin_zone


# ---------------------------------------------------------------------------
# Generic toy-lattice and orbital builders
# ---------------------------------------------------------------------------


def _chain_1d(n: int, unit_cell: dict[str, ImmutableDenseMatrix]) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[n]])),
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


def _cubic_3d(
    shape: tuple[int, int, int], unit_cell: dict[str, ImmutableDenseMatrix]
) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell=unit_cell,
    )


def _spinless_space(lat: Lattice, sites: list[str]) -> HilbertSpace:
    return HilbertSpace.new([U1Basis.new(lat.at(s)) for s in sites])


def _spinful_space(lat: Lattice, sites: list[str]) -> HilbertSpace:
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


def _find_k_index(q_mesh: np.ndarray, target: tuple[float, ...]) -> int:
    tgt = np.mod(np.asarray(target, dtype=np.float64), 1.0)
    dists = np.max(np.abs(np.mod(q_mesh - tgt + 0.5, 1.0) - 0.5), axis=1)
    idx = int(np.argmin(dists))
    assert float(dists[idx]) < 1e-12
    return idx


def _rand_hermitian(n_k: int, n_orb: int, *, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_orb, n_orb)) + 1j * rng.normal(
        size=(n_k, n_orb, n_orb)
    )
    t = torch.tensor(raw, dtype=torch.complex128)
    return 0.5 * (t + t.mH)


# ---------------------------------------------------------------------------
# 1. Glides (Type I pg & Type III antiunitary glide)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spinful", [False, True])
def test_2d_glide_type_i_and_type_iii_bloch_actions(
    monkeypatch: pytest.MonkeyPatch, spinful: bool
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = (
        _spinful_space(lat, ["A", "B"]) if spinful else _spinless_space(lat, ["A", "B"])
    )
    c2v = pointgroup("C2v", plane="xy").elements()
    c2z = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(-1, -1))
    my = next(e for e in c2v if e.irrep == ImmutableDenseMatrix.diag(1, -1))

    # Type I glide group pg: {m_y | (1/2, 0)}.
    glide_sg = MagneticSpaceGroup.type_i(lat, [_seitz(my, (Rational(1, 2), 0), lat)])
    bound_i = glide_sg.bind(k_space, orb)
    assert isinstance(bound_i, BoundMagneticAction)
    assert bound_i.placed_group is None
    assert bound_i.group_type == "I"
    assert bound_i.order == 2
    assert bound_i.section_is_canonical
    assert np.array_equal(bound_i.mul_table, glide_sg.mul_table)
    assert np.array_equal(bound_i.inverse_table, glide_sg.inverse_table)
    assert np.array_equal(bound_i.translation_defects, glide_sg.translation_defects)
    assert bound_i.verify_twisted_cocycle() < 1e-13

    # Verify glide^2 = (spin_sign) * exp(-2 pi i q_x) I at Gamma (q_x=0) and X (q_x=1/2).
    idx_g = _find_k_index(q_mesh, (0.0, 0.0))
    idx_x = _find_k_index(q_mesh, (0.5, 0.0))
    u_glide = bound_i.sewing(1).data
    eye = torch.eye(orb.dim, dtype=torch.complex128)
    # m_y^2 = -I on spin-1/2 and +I on spinless.
    spin_sign = -1.0 if spinful else 1.0
    assert (
        float(
            torch.linalg.matrix_norm(
                u_glide[idx_g] @ u_glide[idx_g] - spin_sign * eye
            ).item()
        )
        < 1e-13
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                u_glide[idx_x] @ u_glide[idx_x] + spin_sign * eye
            ).item()
        )
        < 1e-13
    )

    # Type III antiunitary glide: H = {E, C2z}, a0 = {m_y | (1/2, 0)}'.
    # For both spinless and spinful, (Theta m_y)^2 = Theta^2 * m_y^2 = (+1)(+1) or (-1)(-1) = +1 at q_x=0,
    # and flips to -1 ("kramers") at q_x=1/2 due to the half-translation along x!
    sg_iii = MagneticSpaceGroup.type_iii(
        lat,
        [_seitz(c2z, (0, 0), lat)],
        _seitz(my, (Rational(1, 2), 0), lat, antiunitary=True),
    )
    bound_iii = sg_iii.bind(k_space, orb)
    assert bound_iii.group_type == "III"
    assert bound_iii.verify_twisted_cocycle() < 1e-13

    idx_ag = next(
        i
        for i, op in enumerate(bound_iii.operations)
        if op.antiunitary and op.opr.g.irrep == ImmutableDenseMatrix.diag(1, -1)
    )
    info_g = bound_iii.classify_antiunitary_square(idx_ag, idx_g)
    info_x = bound_iii.classify_antiunitary_square(idx_ag, idx_x)
    assert info_g.classification == "real" and info_g.sign == 1
    assert info_x.classification == "kramers" and info_x.sign == -1

    # Symmetrize Hamiltonian & invariant subspace, verify chunk parity and memory bound.
    h_rand = Tensor(
        data=_rand_hermitian(k_space.dim, orb.dim, seed=701), dims=(k_space, orb, orb)
    )
    h_sym = bound_iii.average_operator(h_rand, hermitize=True)
    h_sym_c = bound_iii.average_operator(h_rand, hermitize=True, chunk_k=3)
    assert (
        float(torch.linalg.matrix_norm(h_sym.data - h_sym_c.data).amax().item()) < 1e-13
    )
    assert bound_iii.operator_residual(h_sym) < 1e-13

    _ev, evec = torch.linalg.eigh(h_sym.data)
    r = 2 if spinful else 1
    # At X (kramers), an invariant subspace must be even-dimensional when spinless too -> pick 2 bands if spinful.
    if r == 2:
        w_sym = Tensor(data=evec[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
        assert bound_iii.subspace_residual(w_sym) < 1e-12
        sew = [bound_iii.induced_sewing(w_sym, m) for m in range(bound_iii.order)]
        assert bound_iii.validate_frame_sewing(sew) < 1e-12
        assert bound_iii.frame_residual(w_sym, sew) < 1e-12

    forbidden = (k_space.dim, orb.dim, orb.dim)
    for attr_name, value in bound_iii.__dict__.items():
        items = value if isinstance(value, (list, tuple)) else (value,)
        for item in items:
            if isinstance(item, (np.ndarray, torch.Tensor)):
                assert tuple(item.shape) != forbidden, (
                    f"Dense sewing cached in {attr_name}"
                )


# ---------------------------------------------------------------------------
# 2. 3D Screws (P2_1 1', P2_1 2_1 2_1, and Type-III P2_1' 2_1' 2_1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spinful", [False, True])
def test_3d_screw_p21_grey_and_p212121_bloch_actions(
    monkeypatch: pytest.MonkeyPatch, spinful: bool
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _cubic_3d(
        (2, 2, 2),
        {
            "A": ImmutableDenseMatrix([[0], [0], [0]]),
            "B": ImmutableDenseMatrix([[0], [0], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = (
        _spinful_space(lat, ["A", "B"]) if spinful else _spinless_space(lat, ["A", "B"])
    )

    d2 = pointgroup("D2").elements()
    c2z = next(e for e in d2 if e.irrep == ImmutableDenseMatrix.diag(-1, -1, 1))
    screw_z = _seitz(c2z, (0, 0, Rational(1, 2)), lat)
    sg_p21_grey = MagneticSpaceGroup.type_ii(lat, [screw_z], symbol="P21_1'")
    bound = sg_p21_grey.bind(k_space, orb)
    assert bound.group_type == "II"
    assert bound.order == 4
    assert bound.verify_twisted_cocycle() < 1e-13

    # Antiunitary combination Theta * {C2z | (0, 0, 1/2)} fixes the entire k_z = 0 and k_z = pi planes.
    idx_ts = next(
        i
        for i, op in enumerate(bound.operations)
        if op.antiunitary and op.opr.g.irrep == ImmutableDenseMatrix.diag(-1, -1, 1)
    )
    k_kz0 = _find_k_index(q_mesh, (0.5, 0.0, 0.0))
    k_kzpi = _find_k_index(q_mesh, (0.5, 0.0, 0.5))
    # Both spinless and spinful have (Theta C2z)^2 = +1 at k_z = 0 and flip to -1 at k_z = pi!
    assert bound.classify_antiunitary_square(idx_ts, k_kz0).classification == "real"
    assert bound.classify_antiunitary_square(idx_ts, k_kzpi).classification == "kramers"

    # Non-abelian 4-site 3D P2_1 2_1 2_1 (Type I) and P2_1' 2_1' 2_1 (Type III).
    lat4 = _cubic_3d(
        (2, 2, 2),
        {
            "W0": ImmutableDenseMatrix([[0], [0], [0]]),
            "W1": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)], [0]]),
            "W2": ImmutableDenseMatrix([[0], [Rational(1, 2)], [Rational(1, 2)]]),
            "W3": ImmutableDenseMatrix([[Rational(1, 2)], [0], [Rational(1, 2)]]),
        },
    )
    k4 = brillouin_zone(lat4.dual)
    orb4 = (
        _spinful_space(lat4, ["W0", "W1", "W2", "W3"])
        if spinful
        else _spinless_space(lat4, ["W0", "W1", "W2", "W3"])
    )
    c2x = next(e for e in d2 if e.irrep == ImmutableDenseMatrix.diag(1, -1, -1))
    c2y = next(e for e in d2 if e.irrep == ImmutableDenseMatrix.diag(-1, 1, -1))
    sx = _seitz(c2x, (Rational(1, 2), Rational(1, 2), 0), lat4)
    sy_op = _seitz(c2y, (0, Rational(1, 2), Rational(1, 2)), lat4)

    sg_212121 = MagneticSpaceGroup.type_i(lat4, [sx, sy_op])
    b_212121 = sg_212121.bind(k4, orb4)
    assert b_212121.verify_twisted_cocycle() < 1e-13

    sg_212121_iii = MagneticSpaceGroup.type_iii(
        lat4,
        [_seitz(c2z, (Rational(1, 2), 0, Rational(1, 2)), lat4)],
        _seitz(c2x, (Rational(1, 2), Rational(1, 2), 0), lat4, antiunitary=True),
    )
    b_iii = sg_212121_iii.bind(k4, orb4)
    assert b_iii.group_type == "III"
    assert b_iii.verify_twisted_cocycle() < 1e-13
    h4 = Tensor(data=_rand_hermitian(k4.dim, orb4.dim, seed=709), dims=(k4, orb4, orb4))
    h4_sym = b_iii.average_operator(h4, hermitize=True)
    assert b_iii.operator_residual(h4_sym) < 1e-13


# ---------------------------------------------------------------------------
# 3. Type-IV anti-translation and TRIM square sign flips (1D & 2D checkerboard)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spinful", [False, True])
def test_type_iv_anti_translation_trim_square_sign_flips(
    monkeypatch: pytest.MonkeyPatch, spinful: bool
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1D AFM chain: H = {E, I}, t_0 = (1/2).
    lat1 = _chain_1d(
        4,
        {
            "A": ImmutableDenseMatrix([[0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)]]),
        },
    )
    k1 = brillouin_zone(lat1.dual)
    q1 = k1.fractional_coords()
    orb1 = (
        _spinful_space(lat1, ["A", "B"])
        if spinful
        else _spinless_space(lat1, ["A", "B"])
    )
    inv1 = pointgroup("Cs", plane="x").generators[0]
    sg1 = MagneticSpaceGroup.type_iv(
        lat1, [_seitz(inv1, (0,), lat1)], (Rational(1, 2),)
    )
    b1 = sg1.bind(k1, orb1)
    assert b1.group_type == "IV"
    assert b1.verify_twisted_cocycle() < 1e-13

    a0_idx = sg1.anti_translation_index
    assert a0_idx is not None
    k1_gamma = _find_k_index(q1, (0.0,))
    k1_x = _find_k_index(q1, (0.5,))
    info_g = b1.classify_antiunitary_square(a0_idx, k1_gamma)
    info_x = b1.classify_antiunitary_square(a0_idx, k1_x)
    if spinful:
        assert info_g.classification == "kramers" and info_g.sign == -1
        assert info_x.classification == "real" and info_x.sign == 1
    else:
        assert info_g.classification == "real" and info_g.sign == 1
        assert info_x.classification == "kramers" and info_x.sign == -1

    # 2D square checkerboard AFM: H = C4, t_0 = (1/2, 1/2).
    # Square phase factor exp(-2 pi i q . (2 t_0)) = exp(-2 pi i (q_x + q_y)):
    #   Gamma=(0,0): +1, X=(1/2,0): -1, Y=(0,1/2): -1, M=(1/2,1/2): +1.
    lat2 = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k2 = brillouin_zone(lat2.dual)
    q2 = k2.fractional_coords()
    orb2 = (
        _spinful_space(lat2, ["A", "B"])
        if spinful
        else _spinless_space(lat2, ["A", "B"])
    )
    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    sg2 = MagneticSpaceGroup.type_iv(
        lat2, [_seitz(c4, (0, 0), lat2)], (Rational(1, 2), Rational(1, 2))
    )
    b2 = sg2.bind(k2, orb2)
    assert b2.group_type == "IV"
    assert b2.order == 8
    assert b2.verify_twisted_cocycle() < 1e-13

    a0_2 = sg2.anti_translation_index
    assert a0_2 is not None
    base_sign = -1 if spinful else 1
    expected_trims = {
        (0.0, 0.0): base_sign,  # Gamma: +1
        (0.5, 0.0): -base_sign,  # X: flipped
        (0.0, 0.5): -base_sign,  # Y: flipped
        (0.5, 0.5): base_sign,  # M: double flip -> unflipped
    }
    for q_pt, exp_sign in expected_trims.items():
        k_i = _find_k_index(q2, q_pt)
        info = b2.classify_antiunitary_square(a0_2, k_i)
        assert info.sign == exp_sign
        assert info.classification == ("real" if exp_sign == 1 else "kramers")

    # Cross-check Type-I vs Type-II sewing relation on Type-IV group.
    r_mat = np.array([[0.0, 0.0], [0.5, 0.5]], dtype=np.float64)
    if spinful:
        r_mat = np.repeat(r_mat, 2, axis=0)
    v_q = np.exp(2j * math.pi * (q2 @ r_mat.T))
    for m in range(b2.order):
        kp = b2.k_permutation(m)
        eps = b2.operations[m].antiunitary
        u_ii = b2.sewing(m, convention="type_ii").to_numpy()
        u_i = b2.sewing(m, convention="type_i").to_numpy()
        v_dst_conj = v_q[kp].conj()
        v_src = v_q.conj() if eps else v_q
        assert np.allclose(
            u_i, v_dst_conj[:, :, None] * u_ii * v_src[:, None, :], atol=1e-13
        )


# ---------------------------------------------------------------------------
# 4. Noncanonical identity representative contract (Scheme A vs raw gauge)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spinful", [False, True])
def test_noncanonical_identity_section_gauge_scheme_a_and_raw(
    monkeypatch: pytest.MonkeyPatch, spinful: bool
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = (
        _spinful_space(lat, ["A", "B"]) if spinful else _spinless_space(lat, ["A", "B"])
    )

    # Noncanonical Type-IV: s_raw(e) = {I | (1, 0)}, s_raw(a) = Theta {I | (3/2, 0)}.
    ident2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 1
    )
    op_e_raw = _seitz(ident2, (1, 0), lat, antiunitary=False)
    op_a_raw = _seitz(ident2, (Rational(3, 2), 0), lat, antiunitary=True)
    sg_raw = MagneticSpaceGroup.from_operations(
        lat, [op_e_raw, op_a_raw], canonicalize=False
    )
    assert sg_raw.group_type == "IV"
    assert not sg_raw.is_canonical
    assert sg_raw.identity_translation == (1, 0)

    # Scheme A (default canonicalize_section=True): U_e == I and Omega(e, g) == 1.
    bound_a = sg_raw.bind(k_space, orb)
    assert bound_a.section_is_canonical
    assert bound_a.raw_space_group == sg_raw
    assert bound_a.space_group == sg_raw.canonicalize()
    assert np.array_equal(
        bound_a.section_gauge_shifts, np.array([[1, 0], [1, 0]], dtype=np.int64)
    )
    assert bound_a.verify_twisted_cocycle(representative="canonical") < 1e-13
    assert bound_a.verify_twisted_cocycle(representative="raw") < 1e-13

    eye_k = (
        torch.eye(orb.dim, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
    )
    # Canonical identity sewing is strictly I; raw identity sewing carries exp(-2 pi i q_x) I.
    u_e_can = bound_a.sewing(0, representative="canonical").data
    u_e_raw = bound_a.sewing(0, representative="raw").data
    assert float(torch.linalg.matrix_norm(u_e_can - eye_k).amax().item()) < 1e-14
    exp_phase_e = torch.tensor(
        np.exp(-2j * math.pi * q_mesh[:, 0]), dtype=torch.complex128
    )
    assert (
        float(
            torch.linalg.matrix_norm(u_e_raw - exp_phase_e.view(-1, 1, 1) * eye_k)
            .amax()
            .item()
        )
        < 1e-13
    )

    # Gauge phase relation U_g^raw == section_gauge_phase(g) * U_g^canon holds in both conventions.
    for conv in ("type_ii", "type_i"):
        for g_idx in range(2):
            u_c = bound_a.sewing(
                g_idx, convention=conv, representative="canonical"
            ).data
            u_r = bound_a.sewing(g_idx, convention=conv, representative="raw").data
            ph = bound_a.section_gauge_phase(g_idx).data
            assert (
                float(
                    torch.linalg.matrix_norm(u_r - ph.view(-1, 1, 1) * u_c)
                    .amax()
                    .item()
                )
                < 1e-13
            )

    # Critical noncanonical identity sign check at X = (1/2, 0):
    # U_e^raw(X) = -I, so Omega_raw(a, a; X) has OPPOSITE sign to Omega_canon(a, a; X),
    # while Omega_raw(a, a; X) * U_e^raw(X) == Omega_canon(a, a; X) * I == U_a(X) U_a(X)^*!
    idx_x = _find_k_index(q_mesh, (0.5, 0.0))
    om_can_x = complex(
        bound_a.factor_system(1, 1, k_indices=[idx_x], representative="canonical")
        .data[0]
        .item()
    )
    om_raw_x = complex(
        bound_a.factor_system(1, 1, k_indices=[idx_x], representative="raw")
        .data[0]
        .item()
    )
    assert (
        abs(om_raw_x + om_can_x) < 1e-13
    )  # exact opposite sign due to L_raw(a,a)=(2,0) vs L_can=(1,0)

    sq_can = bound_a.antiunitary_composition(
        1, 1, k_indices=[idx_x], representative="canonical"
    ).data[0]
    sq_raw = bound_a.antiunitary_composition(
        1, 1, k_indices=[idx_x], representative="raw"
    ).data[0]
    u_e_raw_x = bound_a.sewing(0, k_indices=[idx_x], representative="raw").data[0]
    assert float(torch.linalg.matrix_norm(u_e_raw_x + eye_k[0]).item()) < 1e-13
    assert float(torch.linalg.matrix_norm(sq_can - om_can_x * eye_k[0]).item()) < 1e-13
    assert float(torch.linalg.matrix_norm(sq_raw - om_raw_x * u_e_raw_x).item()) < 1e-13
    assert float(torch.linalg.matrix_norm(sq_raw - sq_can).item()) < 1e-13

    # Explicit opt-out canonicalize_section=False binds raw verbatim and still agrees on classification.
    bound_raw = sg_raw.bind(k_space, orb, canonicalize_section=False)
    assert not bound_raw.section_is_canonical
    assert bound_raw.verify_twisted_cocycle(representative="active") < 1e-13
    assert bound_raw.verify_twisted_cocycle(representative="canonical") < 1e-13
    assert (
        float(
            torch.linalg.matrix_norm(bound_raw.sewing(0).data - u_e_raw).amax().item()
        )
        < 1e-14
    )
    assert (
        float(
            torch.linalg.matrix_norm(
                bound_raw.sewing(0, representative="canonical").data - eye_k
            )
            .amax()
            .item()
        )
        < 1e-14
    )
    assert bound_raw.classify_antiunitary_square(1, idx_x).classification == (
        bound_a.classify_antiunitary_square(1, idx_x).classification
    )


# ---------------------------------------------------------------------------
# 5. Synchronous shift_origin and gauge covariance
# ---------------------------------------------------------------------------


def test_shift_origin_synchronous_update_and_gauge_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = _spinful_space(lat, ["A", "B"])

    c4 = next(
        e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
    )
    sg = MagneticSpaceGroup.type_iv(
        lat, [_seitz(c4, (0, 0), lat)], (Rational(1, 2), Rational(1, 2))
    )
    bound_orig = sg.bind(k_space, orb, canonicalize_section=True)

    h_rand = Tensor(
        data=_rand_hermitian(k_space.dim, orb.dim, seed=733), dims=(k_space, orb, orb)
    )
    h_sym = bound_orig.average_operator(h_rand, hermitize=True)
    _ev, evec = torch.linalg.eigh(h_sym.data)
    band2 = IndexSpace.linear(2)
    w_sym = Tensor(data=evec[:, :, :2], dims=(k_space, orb, band2))

    # Non-trivial rational origin shift s = (1/3, 1/5).
    shift = (Rational(1, 3), Rational(1, 5))
    # Case 1: exact unwrapped shift (canonicalize_section=False, fold_orbitals=False) -> U_II identical.
    bound_exact = bound_orig.shift_origin(
        shift, canonicalize_section=False, fold_orbitals=False
    )
    assert bound_exact.verify_twisted_cocycle() < 1e-13
    for m in range(bound_orig.order):
        u0 = bound_orig.sewing(m).data
        u1 = bound_exact.sewing(m).data
        assert float(torch.linalg.matrix_norm(u1 - u0).amax().item()) < 1e-13

    # Case 2: canonicalized section + folded orbitals -> NOT elementwise equal,
    # yet strictly obeys gauge covariance:
    #   U_g^{II,shifted}(q) == exp(+2 pi i [g.q]^T n_g) S([g.q]) U_g^{II,orig}(q) S(q)^{H * eps_g}.
    bound_can_fold = bound_orig.shift_origin(
        shift, canonicalize_section=True, fold_orbitals=True
    )
    assert bound_can_fold.section_is_canonical
    assert bound_can_fold.verify_twisted_cocycle() < 1e-13

    # Compute exact orbital folding integer shifts m_alpha = r'_folded - (r_orig - s) in Z^2
    # and section canonicalization shifts n_g = tau'_raw - tau'_canon in Z^2.
    s_np = np.array([1.0 / 3.0, 1.0 / 5.0], dtype=np.float64)
    r_orig = np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.5, 0.5], [0.5, 0.5]], dtype=np.float64
    )
    r_shifted_folded = np.stack(
        [
            np.array(psi.irrep_of(Offset).rep.evalf(), dtype=np.float64).reshape(-1)
            for psi in bound_can_fold.orbital_space.elements()
        ],
        axis=0,
    )
    m_orb = np.rint(r_shifted_folded - (r_orig - s_np[None, :])).astype(np.int64)
    assert np.allclose(r_shifted_folded - (r_orig - s_np[None, :]), m_orb, atol=1e-13)
    assert np.any(m_orb != 0)
    n_sec = bound_can_fold.section_gauge_shifts
    assert np.any(n_sec != 0)

    s_diag = torch.tensor(
        np.exp(2j * math.pi * (q_mesh @ m_orb.T)), dtype=torch.complex128
    )
    saw_elementwise_diff = False
    for m in range(bound_orig.order):
        kp = bound_orig.k_permutation(m)
        eps = bound_orig.operations[m].antiunitary
        u_old = bound_orig.sewing(m).data
        u_new = bound_can_fold.sewing(m).data
        if float(torch.linalg.matrix_norm(u_new - u_old).amax().item()) > 1e-2:
            saw_elementwise_diff = True
        sec_ph = torch.tensor(
            np.exp(2j * math.pi * (q_mesh[kp] @ n_sec[m].astype(np.float64))),
            dtype=torch.complex128,
        )
        s_dst = s_diag[kp]
        s_src = s_diag if eps else s_diag.conj()
        expected_u = (
            sec_ph.view(-1, 1, 1) * s_dst.unsqueeze(-1) * u_old * s_src.unsqueeze(1)
        )
        assert float(torch.linalg.matrix_norm(u_new - expected_u).amax().item()) < 1e-12
    assert saw_elementwise_diff

    # Physical observables transform covariantly under H' = S H S^H, W' = S W.
    new_orb = bound_can_fold.orbital_space
    h_rand_p = Tensor(
        data=s_diag.unsqueeze(-1) * h_rand.data * s_diag.conj().unsqueeze(1),
        dims=(k_space, new_orb, new_orb),
    )
    h_sym_p = Tensor(
        data=s_diag.unsqueeze(-1) * h_sym.data * s_diag.conj().unsqueeze(1),
        dims=(k_space, new_orb, new_orb),
    )
    w_sym_p = Tensor(
        data=s_diag.unsqueeze(-1) * w_sym.data,
        dims=(k_space, new_orb, band2),
    )
    assert bound_can_fold.operator_residual(h_rand_p) == pytest.approx(
        bound_orig.operator_residual(h_rand), abs=1e-13
    )
    assert bound_can_fold.operator_residual(h_sym_p) < 1e-13
    h_avg_p = bound_can_fold.average_operator(h_rand_p, hermitize=True)
    assert (
        float(torch.linalg.matrix_norm(h_avg_p.data - h_sym_p.data).amax().item())
        < 1e-13
    )
    assert bound_can_fold.subspace_residual(w_sym_p) < 1e-12
    assert (
        projector_distance(
            bound_can_fold.average_subspace(w_sym_p), w_sym_p, reduction="max"
        )
        < 1e-12
    )

    for m in range(bound_orig.order):
        kp = bound_orig.k_permutation(m)
        sec_ph = torch.tensor(
            np.exp(2j * math.pi * (q_mesh[kp] @ n_sec[m].astype(np.float64))),
            dtype=torch.complex128,
        )
        d_old = bound_orig.induced_sewing(w_sym, m).data
        d_new = bound_can_fold.induced_sewing(w_sym_p, m).data
        assert (
            float(
                torch.linalg.matrix_norm(d_new - sec_ph.view(-1, 1, 1) * d_old)
                .amax()
                .item()
            )
            < 1e-12
        )

    # TRIM antiunitary square classifications remain strictly invariant after shift_origin.
    a0 = sg.anti_translation_index
    assert a0 is not None
    for q_pt in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
        k_i = _find_k_index(q_mesh, q_pt)
        assert (
            bound_can_fold.classify_antiunitary_square(a0, k_i).classification
            == bound_orig.classify_antiunitary_square(a0, k_i).classification
        )

    # shift_orbital_space guards: offset-free rejects non-integer shift, accepts integer shift, rejects float.
    orb_no_off = HilbertSpace.new([U1Basis.new(Spin.up), U1Basis.new(Spin.down)])
    assert shift_orbital_space(orb_no_off, (1, -2), frame=lat) == orb_no_off
    with pytest.raises(ValueError, match="non-integer origin shift"):
        shift_orbital_space(orb_no_off, (Rational(1, 2), 0), frame=lat)
    with pytest.raises(ValueError, match="floating-point|Float"):
        shift_orbital_space(orb, (0.25, 0), frame=lat)


# ---------------------------------------------------------------------------
# 6. Non-orthogonal triangular lattice, custom TR, frame covariance, and guards
# ---------------------------------------------------------------------------


def test_triangular_honeycomb_shift_origin_with_custom_tr_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    tri_basis = ImmutableDenseMatrix([[1, Rational(1, 2)], [0, sy.sqrt(3) / 2]])
    lat = Lattice(
        basis=tri_basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(3, 3)),
        unit_cell={
            "A": ImmutableDenseMatrix([[Rational(1, 3)], [Rational(1, 3)]]),
            "B": ImmutableDenseMatrix([[Rational(2, 3)], [Rational(2, 3)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A", "B"])
    c6 = next(
        e for e in pointgroup("C6", plane="xy").elements() if e.group_order() == 6
    )
    sg_p6_grey = MagneticSpaceGroup.type_ii(
        lat, [_seitz(c6, (0, 0), lat)], symbol="p61'"
    )

    # Custom site-diagonal TR unitary (differs by a global phase i from canonical -i sigma_y).
    from qten.pointgroups import build_time_reversal_unitary

    u_tr_canon = build_time_reversal_unitary(orb)
    u_tr_custom = Tensor(data=1j * u_tr_canon.data, dims=u_tr_canon.dims)

    bound = sg_p6_grey.bind(k_space, orb, tr_unitary=u_tr_custom, check_tr=True)
    assert bound.group_type == "II"
    assert bound.order == 12
    assert bound.verify_twisted_cocycle() < 1e-13

    # Shift origin by (1/3, 1/3) so site A moves onto the origin, preserving custom TR unitary.
    bound_sh = bound.shift_origin(
        (Rational(1, 3), Rational(1, 3)),
        canonicalize_section=True,
        fold_orbitals=True,
    )
    assert bound_sh.verify_twisted_cocycle() < 1e-13
    assert bound_sh.tr_unitary is not None
    assert (
        float(
            torch.linalg.matrix_norm(bound_sh.tr_unitary.data - u_tr_custom.data).item()
        )
        < 1e-14
    )

    # Mismatched lattice basis between MagneticSpaceGroup and momentum_space is rejected.
    sq_lat = _square_2d((3, 3), {"A": ImmutableDenseMatrix([[0], [0]])})
    sq_k = brillouin_zone(sq_lat.dual)
    with pytest.raises(ValueError, match="lattice basis does not match"):
        sg_p6_grey.bind(sq_k, orb)

    # Invalid representative argument is rejected.
    with pytest.raises(ValueError, match="Unknown representative"):
        bound.sewing(0, representative="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown representative"):
        bound.factor_system(0, 0, representative="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown representative"):
        bound.verify_twisted_cocycle(representative="bad")  # type: ignore[arg-type]


def test_noncanonical_section_frame_covariance_and_averaging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = _spinful_space(lat, ["A", "B"])
    ident2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 1
    )
    sg_raw = MagneticSpaceGroup.from_operations(
        lat,
        [
            _seitz(ident2, (1, 0), lat, antiunitary=False),
            _seitz(ident2, (Rational(3, 2), 0), lat, antiunitary=True),
        ],
        canonicalize=False,
    )
    b_can = sg_raw.bind(k_space, orb, canonicalize_section=True)
    b_raw = sg_raw.bind(k_space, orb, canonicalize_section=False)

    h_raw = Tensor(
        data=_rand_hermitian(k_space.dim, orb.dim, seed=751), dims=(k_space, orb, orb)
    )
    h_sym = b_can.average_operator(h_raw, hermitize=True)
    assert b_raw.operator_residual(h_sym) < 1e-13

    _ev, evec = torch.linalg.eigh(h_sym.data)
    band2 = IndexSpace.linear(2)
    w_sym = Tensor(data=evec[:, :, :2], dims=(k_space, orb, band2))

    sew_can = [b_can.induced_sewing(w_sym, m) for m in range(2)]
    sew_raw = [b_raw.induced_sewing(w_sym, m) for m in range(2)]
    assert b_can.validate_frame_sewing(sew_can) < 1e-12
    assert b_raw.validate_frame_sewing(sew_raw) < 1e-12
    assert b_can.frame_residual(w_sym, sew_can) < 1e-12
    assert b_raw.frame_residual(w_sym, sew_raw) < 1e-12

    # Induced sewings differ exactly by section_gauge_phase(m).
    for m in range(2):
        ph = b_can.section_gauge_phase(m).data
        assert (
            float(
                torch.linalg.matrix_norm(
                    sew_raw[m].data - ph.view(-1, 1, 1) * sew_can[m].data
                )
                .amax()
                .item()
            )
            < 1e-13
        )

    # Averaging a perturbed frame under canonical vs raw sewing yields identical frames!
    rng = np.random.default_rng(752)
    noise = torch.tensor(
        rng.normal(size=(k_space.dim, orb.dim, 2))
        + 1j * rng.normal(size=(k_space.dim, orb.dim, 2)),
        dtype=torch.complex128,
    )
    w_pert_raw, _ = torch.linalg.qr(w_sym.data + 1e-2 * noise, mode="reduced")
    w_pert = Tensor(data=w_pert_raw, dims=w_sym.dims)

    w_avg_can = b_can.average_frame(w_pert, sew_can, orthonormalize=True)
    w_avg_raw = b_raw.average_frame(w_pert, sew_raw, orthonormalize=True)
    assert (
        float(torch.linalg.matrix_norm(w_avg_can.data - w_avg_raw.data).amax().item())
        < 1e-13
    )
    assert b_can.frame_residual(w_avg_can, sew_can) < 1e-12
    assert b_raw.frame_residual(w_avg_raw, sew_raw) < 1e-12


def test_large_integer_translation_phase_reduction_and_representative_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _chain_1d(4, {"A": ImmutableDenseMatrix([[0]])})
    k_space = brillouin_zone(lat.dual)
    orb = _spinless_space(lat, ["A"])

    ident = next(
        e for e in pointgroup("Cs", plane="x").elements() if e.group_order() == 1
    )
    big_n = 10**15 + 1  # == 1 (mod 4) on a 4-site 1D Brillouin zone!
    op_big = _seitz(ident, (big_n,), lat, antiunitary=False)
    sg_big = MagneticSpaceGroup.from_operations(lat, [op_big], canonicalize=False)
    bound = sg_big.bind(k_space, orb, canonicalize_section=True)

    # Representative-aware lookup: op_big matches under raw, while canonical identity matches under canonical.
    op_can = _seitz(ident, (0,), lat, antiunitary=False)
    u_can = bound.sewing(op_can, representative="canonical").data
    u_raw = bound.sewing(op_big, representative="raw").data
    with pytest.raises(KeyError, match="does not match"):
        bound.sewing(op_big, representative="canonical")

    q = k_space.fractional_coords()[:, 0]
    expected_phase = torch.tensor(
        np.exp(-2j * math.pi * q * 1.0), dtype=torch.complex128
    )
    assert (
        float(torch.linalg.matrix_norm(u_can - torch.ones_like(u_can)).amax().item())
        < 1e-14
    )
    assert float(torch.abs(u_raw[:, 0, 0] - expected_phase).amax().item()) < 1e-14
