"""Tests for symmetry-aware Wannier gauge localization (Types I-IV),
OrbitalEmbedding & ProjectedTransport covariance, Berry curvature symmetry diagnostics,
Wilson loop symmetry diagnostics, symmetry eigenvalues, and topological consistency checks.

Uses only generic toy models (2D square / 3D simple cubic lattices).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational
import torch

from qten.geometries import AffineSpace, Lattice, Offset, PeriodicBoundary
from qten.geometries.transport import OrbitalEmbedding, ProjectedTransport
from qten.linalg.tensors import Tensor
from qten.phys.spin import Spin
from qten.pointgroups import (
    MagneticOpr,
    MagneticSpaceGroup,
    PointGroupElement,
    PointGroupOpr,
    pointgroup,
)
from qten.symbolics import HilbertSpace, IndexSpace, U1Basis, brillouin_zone
from qten.topology import (
    berry_curvature_symmetry_diagnostics,
    frame_chern_number,
    symmetry_eigenvalues,
    topological_symmetry_consistency,
    verify_orbital_embedding_covariance,
    verify_projected_transport_covariance,
    wilson_loop_symmetry_diagnostics,
)
from qten.wannier import optimize_magnetic_gauge, symmetrize_magnetic_algebra


def _square_2d(
    shape: tuple[int, int], unit_cell: dict[str, ImmutableDenseMatrix]
) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell=unit_cell,
    )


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


def _find_k(q_mesh: np.ndarray, target: tuple[float, ...]) -> int:
    t = np.asarray(target, dtype=np.float64)
    diffs = np.mod(q_mesh - t + 0.5, 1.0) - 0.5
    dists = np.max(np.abs(diffs), axis=1)
    idx = int(np.argmin(dists))
    assert float(dists[idx]) < 1e-10
    return idx


def _qwz_hamiltonian(
    q_mesh: np.ndarray,
    mass: float,
    k_space,
    orb: HilbertSpace,
) -> Tensor:
    """Generic 2D two-band Qi-Wu-Zhang Chern insulator on a square lattice.

    H(k) = sin(ky) sx + sin(kx) sy + (mass + cos(kx) + cos(ky)) sz.
    Has Chern number C = +1 for -2 < mass < 0 and respects Type-III magnetic mirror
    Theta * m_x (where m_x ~ -i sx, Theta = -i sy K -> Theta m_x = i sz K,
    which maps (kx, ky) -> (kx, -ky), sx -> -sx, sy -> +sy, sz -> +sz).
    """
    kx = 2.0 * math.pi * q_mesh[:, 0]
    ky = 2.0 * math.pi * q_mesh[:, 1]
    dx = np.sin(ky)
    dy = np.sin(kx)
    dz = mass + np.cos(kx) + np.cos(ky)
    n_k = len(q_mesh)
    h = np.zeros((n_k, 2, 2), dtype=np.complex128)
    h[:, 0, 0] = dz
    h[:, 1, 1] = -dz
    h[:, 0, 1] = dx - 1j * dy
    h[:, 1, 0] = dx + 1j * dy
    return Tensor(data=torch.from_numpy(h), dims=(k_space, orb, orb))


def _smooth_symmetric_hamiltonian(
    q_mesh: np.ndarray,
    action,
    seed: int = 101,
) -> Tensor:
    """Build a smooth k-dependent G-invariant Bloch Hamiltonian via Fourier harmonics."""
    rng = np.random.default_rng(seed)
    n_orb = action.orbital_space.dim
    n_k = len(q_mesh)
    h = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    # On-site + nearest-neighbor harmonics -> smooth across BZ.
    shifts = [(0, 0), (1, 0), (0, 1), (1, 1), (1, -1)]
    for sx, sy_i in shifts:
        mat = rng.normal(size=(n_orb, n_orb)) + 1j * rng.normal(size=(n_orb, n_orb))
        phase = np.exp(2j * math.pi * (q_mesh[:, 0] * sx + q_mesh[:, 1] * sy_i))
        term = phase[:, None, None] * mat[None, :, :]
        h += term + np.swapaxes(term.conj(), -1, -2)
    h_t = Tensor(
        data=torch.from_numpy(h),
        dims=(action.momentum_space, action.orbital_space, action.orbital_space),
    )
    return action.average_operator(h_t, hermitize=True)


# ---------------------------------------------------------------------------
# 1. Symmetry-constrained Wannier MV localization (Types II, III, IV)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_type", ["II", "III", "IV"])
def test_optimize_magnetic_gauge_types_ii_iii_iv(
    monkeypatch: pytest.MonkeyPatch, group_type: str
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _square_2d(
        (6, 6),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = HilbertSpace.new(
        [
            U1Basis.new(lat.at(name), sp)
            for name in ("A", "B")
            for sp in (Spin.up, Spin.down)
        ]
    )

    if group_type == "II":
        c4 = next(
            e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
        )
        sg = MagneticSpaceGroup.type_ii(lat, [_seitz(c4, (0, 0), lat)])
    elif group_type == "III":
        # Type III: unitary C2 + antiunitary magnetic mirror Theta * m_x.
        c2v = pointgroup("C2v", plane="xy")
        c2 = next(
            e
            for e in c2v.elements()
            if e.group_order() == 2 and int(e.irrep.det()) == 1
        )
        mx = next(
            e
            for e in c2v.elements()
            if int(e.irrep.det()) == -1 and int(e.irrep[0, 0]) == -1
        )
        sg = MagneticSpaceGroup.type_iii(
            lat, [_seitz(c2, (0, 0), lat)], _seitz(mx, (0, 0), lat, antiunitary=True)
        )
    else:
        c4 = next(
            e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
        )
        sg = MagneticSpaceGroup.type_iv(
            lat, [_seitz(c4, (0, 0), lat)], (Rational(1, 2), Rational(1, 2))
        )

    bound = sg.bind(k_space, orb)
    # Build a gapped, smooth, G-invariant Hamiltonian with an isolated 2-band subspace.
    h_sym = _smooth_symmetric_hamiltonian(q_mesh, bound, seed=200 + ord(group_type[0]))
    # Add staggered mass separating A vs B sublattices so bottom 2 bands are cleanly gapped!
    diag_shift = torch.diag(
        torch.tensor([-3.0, -3.0, 3.0, 3.0], dtype=torch.complex128)
    )
    if group_type == "IV":
        # Type IV swaps A <-> B under anti-translation, so use spin-preserving hopping gap instead;
        # project a G-invariant symmetric trial subspace by picking bottom 2 bands of a clean gapped H.
        h_sym = Tensor(
            data=h_sym.data,
            dims=h_sym.dims,
        )
        # Ensure clean gap by separating eigenvalues slightly only via symmetric H^2 shift if needed.
        evals, evecs = torch.linalg.eigh(h_sym.data)
        # Verify bottom 2 bands are gapped from top 2 bands across the mesh.
        if float(torch.min(evals[:, 2] - evals[:, 1]).item()) < 0.05:
            h_sym = _smooth_symmetric_hamiltonian(q_mesh, bound, seed=303)
            evals, evecs = torch.linalg.eigh(h_sym.data)
    else:
        h_sym = bound.average_operator(
            Tensor(data=h_sym.data + diag_shift.unsqueeze(0), dims=h_sym.dims),
            hermitize=True,
        )
        evals, evecs = torch.linalg.eigh(h_sym.data)
        assert float(torch.min(evals[:, 2] - evals[:, 1]).item()) > 0.2

    # Construct a symmetry-closed initial gauge (scramble by a random G-equivariant unitary!).
    w_base = Tensor(data=evecs[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
    assert bound.subspace_residual(w_base) < 1e-12
    sew = [bound.induced_sewing(w_base, g) for g in range(bound.order)]

    # Apply a smooth G-equivariant unitary perturbation exp(X_G) so spread is genuinely suboptimal.
    rng = np.random.default_rng(210)
    raw_x = torch.tensor(
        rng.normal(size=(k_space.dim, 2, 2))
        + 1j * rng.normal(size=(k_space.dim, 2, 2)),
        dtype=torch.complex128,
    )
    x_step = Tensor(
        data=0.5 * (raw_x - raw_x.mH),
        dims=(k_space, IndexSpace.linear(2), IndexSpace.linear(2)),
    )
    x_sym = symmetrize_magnetic_algebra(x_step, bound, sew)
    u_pert = torch.linalg.matrix_exp(0.6 * x_sym.data)
    w_init = Tensor(data=torch.matmul(w_base.data, u_pert), dims=w_base.dims)
    assert bound.frame_residual(w_init, sew) < 1e-12

    w_opt, stats = optimize_magnetic_gauge(w_init, bound, max_iter=60)
    assert stats["omega_after"] <= stats["omega_before"] + 1e-10
    assert stats["symmetry_residual"] < 1e-10
    assert stats["frame_symmetry_residual"] < 1e-10
    assert bound.frame_residual(w_opt, sew) < 1e-10


# ---------------------------------------------------------------------------
# 2. OrbitalEmbedding & ProjectedTransport Covariance
# ---------------------------------------------------------------------------


def test_orbital_embedding_and_projected_transport_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 2D nonsymmorphic glide {m_y | (1/2, 0)} + TR (Type II) with 2 sites A=(0, 1/4), B=(1/2, 3/4).
    lat = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [Rational(1, 4)]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(3, 4)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [
            U1Basis.new(lat.at(name), sp)
            for name in ("A", "B")
            for sp in (Spin.up, Spin.down)
        ]
    )
    my = next(
        e
        for e in pointgroup("C2v", plane="xy").elements()
        if int(e.irrep.det()) == -1 and int(e.irrep[1, 1]) == -1
    )
    sg = MagneticSpaceGroup.type_ii(lat, [_seitz(my, (Rational(1, 2), 0), lat)])
    bound = sg.bind(k_space, orb)
    assert bound.verify_twisted_cocycle() < 1e-12

    # Exact physical OrbitalEmbedding from orbital_space -> covariant to machine precision!
    emb_exact = OrbitalEmbedding.from_space(orb)
    rep_ok = verify_orbital_embedding_covariance(emb_exact, bound)
    assert rep_ok.is_covariant is True
    assert rep_ok.max_residual < 1e-12

    # Misplaced orbital embedding breaks covariance -> detected!
    bad_pos = np.array(
        [[0.0, 0.25], [0.0, 0.25], [0.33, 0.75], [0.33, 0.75]], dtype=np.float64
    )
    emb_bad = OrbitalEmbedding(positions=bad_pos, orbital_space=orb)
    rep_bad = verify_orbital_embedding_covariance(emb_bad, bound)
    assert rep_bad.is_covariant is False
    assert rep_bad.max_residual > 1e-2

    # ProjectedTransport from a G-equivariant subspace inherits exact covariance!
    h_sym = _smooth_symmetric_hamiltonian(k_space.fractional_coords(), bound, seed=401)
    _ev, evecs = torch.linalg.eigh(h_sym.data)
    sub_frame = Tensor(data=evecs[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
    assert bound.subspace_residual(sub_frame) < 1e-12
    proj_t = ProjectedTransport(isometry=sub_frame, parent=emb_exact)
    rep_proj = verify_projected_transport_covariance(proj_t, bound)
    assert rep_proj.is_covariant is True
    assert rep_proj.max_residual < 1e-11


# ---------------------------------------------------------------------------
# 3. Berry Curvature Symmetry, Wilson Loop Symmetry, Eigenvalues & Topology Consistency
# ---------------------------------------------------------------------------


def test_berry_wilson_eigenvalues_and_topological_consistency_type_iii_chern(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 2D QWZ Chern insulator (C = +1 at mass = -1.0) with Type-III magnetic mirror Theta * m_x!
    lat = _square_2d((16, 16), {"A": ImmutableDenseMatrix([[0], [0]])})
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = HilbertSpace.new(
        [U1Basis.new(lat.at("A"), sp) for sp in (Spin.up, Spin.down)]
    )

    c2v = pointgroup("C2v", plane="xy")
    mx = next(
        e
        for e in c2v.elements()
        if int(e.irrep.det()) == -1 and int(e.irrep[0, 0]) == -1
    )
    ident = next(e for e in c2v.elements() if e.group_order() == 1)
    sg_iii = MagneticSpaceGroup.type_iii(
        lat, [_seitz(ident, (0, 0), lat)], _seitz(mx, (0, 0), lat, antiunitary=True)
    )
    bound_iii = sg_iii.bind(k_space, orb)
    h_qwz = _qwz_hamiltonian(q_mesh, mass=-1.0, k_space=k_space, orb=orb)
    assert bound_iii.operator_residual(h_qwz) < 1e-13

    _ev, evecs = torch.linalg.eigh(h_qwz.data)
    occ = Tensor(data=evecs[:, :, :1], dims=(k_space, orb, IndexSpace.linear(1)))

    # Type-III Theta * m_x ALLOWS non-zero Chern number C_xy != 0!
    berry_diag = berry_curvature_symmetry_diagnostics(occ, bound_iii)
    assert berry_diag.is_symmetric is True
    assert berry_diag.relative_residual < 1e-12
    assert berry_diag.forbidden_planes == ()
    assert abs(abs(berry_diag.plane_integrals[(0, 1)]) - 1.0) < 0.08
    assert abs(frame_chern_number(occ)["nearest_integer"]) == 1

    # Wilson loop along axis=0 (x) and axis=1 (y): Theta * m_x flips x -> -x, fixes y -> +y!
    wl_x = wilson_loop_symmetry_diagnostics(occ, bound_iii, axis=0)
    wl_y = wilson_loop_symmetry_diagnostics(occ, bound_iii, axis=1)
    assert wl_x.is_symmetric is True and wl_x.max_residual < 1e-10
    assert wl_y.is_symmetric is True and wl_y.max_residual < 1e-10
    assert len(wl_x.checked_operations) == 2

    # Topological consistency check passes (rank=1 is allowed because (Theta * m_x)^2 = +I!).
    topo = topological_symmetry_consistency(occ, bound_iii)
    assert topo.is_consistent is True
    assert topo.kramers_rank_consistent is True


def test_tr_inversion_berry_selection_rule_wilson_and_fu_kane_parities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # 2D square lattice with C2 (= 2D inversion -I_2) + TR (Type II) + spinful 4-band model.
    lat = _square_2d(
        (6, 6),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    q_mesh = k_space.fractional_coords()
    orb = HilbertSpace.new(
        [
            U1Basis.new(lat.at(name), sp)
            for name in ("A", "B")
            for sp in (Spin.up, Spin.down)
        ]
    )
    c2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 2
    )
    sg_ii = MagneticSpaceGroup.type_ii(lat, [_seitz(c2, (0, 0), lat)])
    bound = sg_ii.bind(k_space, orb)

    h_sym = _smooth_symmetric_hamiltonian(q_mesh, bound, seed=505)
    diag_shift = torch.diag(
        torch.tensor([-3.5, -3.5, 3.5, 3.5], dtype=torch.complex128)
    )
    h_sym = bound.average_operator(
        Tensor(data=h_sym.data + diag_shift.unsqueeze(0), dims=h_sym.dims),
        hermitize=True,
    )
    _ev, evecs = torch.linalg.eigh(h_sym.data)
    occ = Tensor(data=evecs[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))

    # Pure TR forces plane (0, 1) Chern number == 0!
    emb = OrbitalEmbedding.from_space(orb)
    berry_diag = berry_curvature_symmetry_diagnostics(occ, bound, transport=emb)
    assert berry_diag.is_symmetric is True
    assert berry_diag.forbidden_planes == ((0, 1),)
    assert berry_diag.forbidden_plane_violation < 1e-11

    # Wilson loop with OrbitalEmbedding respects BOTH C2 (x -> -x) and TR (x -> +x)!
    wl = wilson_loop_symmetry_diagnostics(occ, bound, axis=0, transport=emb)
    assert wl.is_symmetric is True
    assert wl.max_residual < 1e-10
    assert len(wl.checked_operations) == 4

    # Symmetry eigenvalues at Gamma = (0, 0): unitary eigenvalues + Kramers CorepInfo.
    k_g = _find_k(q_mesh, (0.0, 0.0))
    ev_rep = symmetry_eigenvalues(occ, bound, k_g)
    assert ev_rep.decomposition.total_dim == 2
    assert len(ev_rep.unitary_eigenvalues) == 2  # E and C2
    assert len(ev_rep.corep_infos) >= 1

    # 2D C2 has 3D rotation3 = diag(-1, -1, +1) != -I_3, so it is NOT 3D spatial inversion
    # and Fu-Kane parity product must report fu_kane_applicable=False!
    topo = topological_symmetry_consistency(occ, bound, transport=emb)
    assert topo.is_consistent is True
    assert topo.kramers_rank_consistent is True
    assert topo.inversion_index is None
    assert topo.trim_inversion_parities == {}
    assert topo.fu_kane_applicable is False
    assert topo.fu_kane_parity_product is None
    assert "inversion" in topo.fu_kane_reason


def test_p0_3_fu_kane_applicability_counterexamples_and_3d_positive_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fu-Kane criterion requires true inversion, Kramers TR (Theta^2 = -I), and strict tolerance."""
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1. Counterexample: Type-I spinless C2 (no TR, no Kramers), W = I_2 -> [-1, +1] at all 4 TRIMs.
    lat2 = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[Rational(1, 4)], [0]]),
            "B": ImmutableDenseMatrix([[Rational(3, 4)], [0]]),
        },
    )
    k2 = brillouin_zone(lat2.dual)
    orb2 = HilbertSpace.new([U1Basis.new(lat2.at("A")), U1Basis.new(lat2.at("B"))])
    c2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 2
    )
    sg_c2_i = MagneticSpaceGroup.type_i(lat2, [_seitz(c2, (0, 0), lat2)])
    bound_c2_i = sg_c2_i.bind(k2, orb2)
    w_full = Tensor(
        data=torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k2.dim, -1, -1)
        .clone(),
        dims=(k2, orb2, IndexSpace.linear(2)),
    )
    topo_c2 = topological_symmetry_consistency(w_full, bound_c2_i)
    assert topo_c2.is_consistent is True
    assert topo_c2.fu_kane_applicable is False
    assert topo_c2.fu_kane_parity_product is None

    # 2. Positive 3D true spatial inversion P-1 1' (R3 = -I_3) + spinful TR (Theta^2 = -I):
    # Two orbitals at origin: s (parity +1) and p (parity -1), each with Spin up/down -> 4 bands.
    lat3 = Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4, 4)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0], [0]])},
    )
    k3 = brillouin_zone(lat3.dual)
    q3 = k3.fractional_coords()
    x, y, z = sy.symbols("x y z")
    from qten.pointgroups import PointGroupBasis

    s_orb = PointGroupBasis(
        expr=sy.Integer(1), axes=(x, y, z), order=0, rep=ImmutableDenseMatrix([[1]])
    )
    pz_orb = PointGroupBasis(
        expr=z, axes=(x, y, z), order=1, rep=ImmutableDenseMatrix([[0], [0], [1]])
    )
    orb3 = HilbertSpace.new(
        [
            U1Basis.new(lat3.at("A"), bas, sp)
            for bas in (s_orb, pz_orb)
            for sp in (Spin.up, Spin.down)
        ]
    )
    inv_elem = next(e for e in pointgroup("Ci").elements() if e.group_order() == 2)
    assert inv_elem.rotation3 == ImmutableDenseMatrix.diag(-1, -1, -1)

    # 2a. Type I (true 3D inversion WITHOUT TR) -> must still report fu_kane_applicable=False!
    sg_ci_i = MagneticSpaceGroup.type_i(lat3, [_seitz(inv_elem, (0, 0, 0), lat3)])
    bound_ci_i = sg_ci_i.bind(k3, orb3)
    occ_s = Tensor(
        data=torch.eye(4, dtype=torch.complex128)[:, :2]
        .unsqueeze(0)
        .expand(k3.dim, -1, -1)
        .clone(),
        dims=(k3, orb3, IndexSpace.linear(2)),
    )
    topo_no_tr = topological_symmetry_consistency(occ_s, bound_ci_i)
    assert topo_no_tr.inversion_index is not None
    assert len(topo_no_tr.trim_inversion_parities) == 8
    assert topo_no_tr.fu_kane_applicable is False
    assert topo_no_tr.fu_kane_parity_product is None
    assert "time_reversal" in topo_no_tr.fu_kane_reason

    # 2b. Type II P-1 1' (true 3D inversion + spinful TR):
    sg_ci_ii = MagneticSpaceGroup.type_ii(lat3, [_seitz(inv_elem, (0, 0, 0), lat3)])
    bound_ci_ii = sg_ci_ii.bind(k3, orb3)

    # Trivial insulator (s occupied everywhere -> parity +1 at all 8 TRIMs -> Fu-Kane product = +1).
    topo_triv = topological_symmetry_consistency(occ_s, bound_ci_ii)
    assert topo_triv.is_consistent is True
    assert topo_triv.inversion_index is not None
    assert topo_triv.fu_kane_applicable is True
    assert topo_triv.fu_kane_reason == "ok"
    assert topo_triv.fu_kane_parity_product == 1

    # 3D strong TI (band inversion at Gamma only -> p occupied at Gamma, s at other 7 TRIMs -> product = -1)!
    kx = 2.0 * math.pi * q3[:, 0]
    ky = 2.0 * math.pi * q3[:, 1]
    kz = 2.0 * math.pi * q3[:, 2]
    m_k = 2.0 - (
        np.cos(kx) + np.cos(ky) + np.cos(kz)
    )  # < 0 ONLY at Gamma=(0,0,0), > 0 at other 7 TRIMs!
    dx = np.sin(kx)
    dy = np.sin(ky)
    dz = np.sin(kz)
    # H(k) = m(k) tau_z (x) I_2 + tau_x (x) (dx sx + dy sy + dz sz): preserves I = tau_z and Theta = -i sy K!
    n_k3 = k3.dim
    h_ti = np.zeros((n_k3, 4, 4), dtype=np.complex128)
    h_ti[:, 0, 0] = m_k
    h_ti[:, 1, 1] = m_k
    h_ti[:, 2, 2] = -m_k
    h_ti[:, 3, 3] = -m_k
    # Upper-right 2x2 block: dx sx + dy sy + dz sz
    h_ti[:, 0, 2] = dz
    h_ti[:, 1, 3] = -dz
    h_ti[:, 0, 3] = dx - 1j * dy
    h_ti[:, 1, 2] = dx + 1j * dy
    h_ti[:, 2:, :2] = np.swapaxes(h_ti[:, :2, 2:].conj(), -1, -2)
    h_ti_t = Tensor(data=torch.from_numpy(h_ti), dims=(k3, orb3, orb3))
    assert bound_ci_ii.operator_residual(h_ti_t) < 1e-13

    _ev_ti, vec_ti = torch.linalg.eigh(h_ti_t.data)
    occ_ti = Tensor(data=vec_ti[:, :, :2], dims=(k3, orb3, IndexSpace.linear(2)))
    topo_ti = topological_symmetry_consistency(occ_ti, bound_ci_ii)
    assert topo_ti.is_consistent is True
    assert topo_ti.fu_kane_applicable is True
    assert topo_ti.fu_kane_reason == "ok"
    assert topo_ti.fu_kane_parity_product == -1

    # 3. Strict caller tol must not be silently loosened to 1e-5!
    pert = occ_s.data.clone()
    pert[0, 2, 0] = 1e-7  # tiny inversion-breaking perturbation (~1e-7 < 1e-5, > 1e-10)
    q_pert, _ = torch.linalg.qr(pert)
    occ_pert = Tensor(data=q_pert, dims=occ_s.dims)
    topo_strict = topological_symmetry_consistency(occ_pert, bound_ci_ii, tol=1e-10)
    assert topo_strict.subspace_symmetry_residual > 1e-8
    assert topo_strict.is_consistent is False
    assert topo_strict.fu_kane_applicable is False
    assert topo_strict.fu_kane_parity_product is None


def test_berry_curvature_diagnostics_frame_orbital_permutation_and_small_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat2 = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k2 = brillouin_zone(lat2.dual)
    orb2 = HilbertSpace.new([U1Basis.new(lat2.at("A")), U1Basis.new(lat2.at("B"))])
    orb2_swapped = HilbertSpace.new(
        [U1Basis.new(lat2.at("B")), U1Basis.new(lat2.at("A"))]
    )
    e_id = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 1
    )
    sg_tr = MagneticSpaceGroup.type_ii(lat2, [_seitz(e_id, (0, 0), lat2)])
    bound_tr = sg_tr.bind(k2, orb2)

    # 1. Full 2-orbital, 2-band frame has constant projector I -> curvature must be 0
    # regardless of orbital symbolic ordering (must not be misclassified as 2x2 curvature).
    w_orig = Tensor(
        data=torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k2.dim, -1, -1)
        .clone(),
        dims=(k2, orb2, IndexSpace.linear(2)),
    )
    w_perm = w_orig.align(1, orb2_swapped)
    d_orig = berry_curvature_symmetry_diagnostics(w_orig, bound_tr)
    d_perm = berry_curvature_symmetry_diagnostics(w_perm, bound_tr)
    assert float(d_orig.berry_curvature.data.abs().max().item()) < 1e-13
    assert float(d_perm.berry_curvature.data.abs().max().item()) < 1e-13
    assert d_orig.is_symmetric is True
    assert d_perm.is_symmetric is True

    # 2. Small TR-breaking constant antisymmetric curvature 1e-10 * [[0, 1], [-1, 0]]
    # has true relative residual 2.0 and must NOT be masked by a 1.0 denominator floor.
    c_mat = 1e-10 * torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    curv_small = Tensor(
        data=c_mat.unsqueeze(0).expand(k2.dim, -1, -1).clone(),
        dims=(k2, IndexSpace.linear(2), IndexSpace.linear(2)),
    )
    d_small = berry_curvature_symmetry_diagnostics(curv_small, bound_tr, tol=1e-5)
    assert d_small.is_symmetric is False
    assert d_small.relative_residual == pytest.approx(2.0, rel=1e-12)

    # 3. Strict caller tol on forbidden-plane violation must not be silently loosened to 1e-4.
    # For TR-breaking constant curvature 1e-5 * [[0, 1], [-1, 0]], forbidden plane integral is nonzero.
    c_mid = 1e-5 * torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    curv_mid = Tensor(
        data=c_mid.unsqueeze(0).expand(k2.dim, -1, -1).clone(),
        dims=(k2, IndexSpace.linear(2), IndexSpace.linear(2)),
    )
    d_forb = berry_curvature_symmetry_diagnostics(
        curv_mid, bound_tr, tol=10.0, forbidden_tol=1e-7
    )
    assert d_forb.forbidden_planes == ((0, 1),)
    assert d_forb.forbidden_plane_violation > 1e-7
    assert d_forb.is_symmetric is False


def test_wannier_complex_phase_closure_and_magnetic_gauge_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qten.wannier.localization import optimize_gauge, optimize_magnetic_gauge
    from qten.wannier.spread import overlap_map

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat2 = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[Rational(1, 4)], [0]]),
            "B": ImmutableDenseMatrix([[Rational(3, 4)], [0]]),
        },
    )
    k2 = brillouin_zone(lat2.dual)
    orb2 = HilbertSpace.new([U1Basis.new(lat2.at("A")), U1Basis.new(lat2.at("B"))])
    orb2_swapped = HilbertSpace.new(
        [U1Basis.new(lat2.at("B")), U1Basis.new(lat2.at("A"))]
    )
    n_k = k2.dim

    # 1. overlap_map must not truncate exp(-i b . tau) for float64 coefficients
    coeff_f64 = Tensor(
        data=torch.ones((n_k, 1, 1), dtype=torch.float64),
        dims=(k2, HilbertSpace.new([U1Basis.new(lat2.at("A"))]), IndexSpace.linear(1)),
    )
    coeff_c128 = Tensor(data=coeff_f64.data.to(torch.complex128), dims=coeff_f64.dims)
    b_vecs = np.array([[2.0 * math.pi, 0.0]], dtype=float)
    pos = np.array([[0.25, 0.0]], dtype=float)  # b . tau = pi / 2 -> exp(-i pi/2) = -i
    nbrs = np.arange(n_k, dtype=np.int64).reshape(1, -1)
    ov_f64 = overlap_map(coeff_f64, b_vecs, pos, nbrs)
    ov_c128 = overlap_map(coeff_c128, b_vecs, pos, nbrs)
    assert ov_f64.data.dtype == torch.complex128
    assert complex(ov_f64.data[0, 0, 0, 0].item()) == pytest.approx(-1j, abs=1e-14)
    assert float((ov_f64.data - ov_c128.data).abs().max().item()) < 1e-14

    # 2. optimize_gauge and optimize_magnetic_gauge preserve complex phase & orthonormality on float64 input
    e_id = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 1
    )
    c2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 2
    )
    sg = MagneticSpaceGroup.type_ii(
        lat2, [_seitz(e_id, (0, 0), lat2), _seitz(c2, (0, 0), lat2)]
    )
    bound = sg.bind(k2, orb2)

    q_frac = k2.fractional_coords()
    kx = 2.0 * math.pi * q_frac[:, 0]
    ky = 2.0 * math.pi * q_frac[:, 1]
    theta_k = 0.25 * np.sin(kx) + 0.15 * np.sin(ky)
    w_real_data = np.zeros((n_k, 2, 2), dtype=np.float64)
    w_real_data[:, 0, 0] = np.cos(theta_k)
    w_real_data[:, 0, 1] = -np.sin(theta_k)
    w_real_data[:, 1, 0] = np.sin(theta_k)
    w_real_data[:, 1, 1] = np.cos(theta_k)
    g_f64 = Tensor(data=torch.from_numpy(w_real_data), dims=(k2, orb2, orb2))
    g_c128 = Tensor(
        data=torch.from_numpy(w_real_data.astype(np.complex128)), dims=(k2, orb2, orb2)
    )
    eye2 = torch.eye(2, dtype=torch.complex128).unsqueeze(0)

    out_g_f64, st_g_f64 = optimize_gauge(g_f64, max_iter=5, precondition=False)
    out_g_c128, st_g_c128 = optimize_gauge(g_c128, max_iter=5, precondition=False)
    assert out_g_f64.data.dtype == torch.complex128
    orth_g = float(
        torch.linalg.matrix_norm(out_g_f64.data.mH @ out_g_f64.data - eye2, ord="fro")
        .amax()
        .item()
    )
    assert orth_g < 1e-13
    assert st_g_f64["omega_after"] == pytest.approx(st_g_c128["omega_after"], abs=1e-12)

    # Build a strictly C2+TR symmetric real Bloch frame W(k) = I_2 rotated by even angles
    ang_even = 0.3 * np.cos(kx) + 0.2 * np.cos(ky)
    # Using symmetric combinations: u_+ = (1, 1)/sqrt(2), u_- = (1, -1)/sqrt(2)
    sym_real = np.zeros((n_k, 2, 2), dtype=np.float64)
    sym_real[:, 0, 0] = np.cos(ang_even)
    sym_real[:, 1, 1] = np.cos(ang_even)
    sym_real[:, 0, 1] = np.sin(ang_even)
    sym_real[:, 1, 0] = -np.sin(ang_even)
    # Average over C2+TR using symmetric real gauge I_2
    g_sym_f64 = Tensor(
        data=torch.eye(2, dtype=torch.float64).unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k2, orb2, orb2),
    )
    g_sym_c128 = Tensor(data=g_sym_f64.data.to(torch.complex128), dims=(k2, orb2, orb2))
    out_m_f64, st_m_f64 = optimize_magnetic_gauge(
        g_sym_f64, bound, max_iter=5, precondition=False
    )
    out_m_c128, st_m_c128 = optimize_magnetic_gauge(
        g_sym_c128, bound, max_iter=5, precondition=False
    )
    assert out_m_f64.data.dtype == torch.complex128
    orth_m = float(
        torch.linalg.matrix_norm(out_m_f64.data.mH @ out_m_f64.data - eye2, ord="fro")
        .amax()
        .item()
    )
    assert orth_m < 1e-13
    assert st_m_f64["omega_after"] == pytest.approx(st_m_c128["omega_after"], abs=1e-12)

    # 3. Synchronized orbital + orbital_positions permutation yields identical Wannier centers
    pos_orig = np.array([[0.25, 0.0], [0.75, 0.0]], dtype=float)
    pos_swapped = pos_orig[[1, 0]]
    g_swapped = g_sym_c128.align(1, orb2_swapped)
    _o1, st_pos1 = optimize_magnetic_gauge(
        g_sym_c128, bound, orbital_positions=pos_orig, max_iter=5, precondition=False
    )
    _o2, st_pos2 = optimize_magnetic_gauge(
        g_swapped, bound, orbital_positions=pos_swapped, max_iter=5, precondition=False
    )
    assert np.allclose(st_pos1["centers"], st_pos2["centers"], atol=1e-12)

    # 4. Permuted coarse_hamiltonian band axes with h4_weight=0.5 yield identical omega_after
    h_coarse_data = np.zeros((n_k, 2, 2), dtype=np.complex128)
    h_coarse_data[:, 0, 0] = 0.8 + 0.5 * np.cos(kx)
    h_coarse_data[:, 1, 1] = -0.6 + 0.4 * np.cos(ky)
    h_coarse_data[:, 0, 1] = 0.25 * (np.cos(kx) + np.cos(ky))
    h_coarse_data[:, 1, 0] = h_coarse_data[:, 0, 1].conj()
    h_coarse = Tensor(data=torch.from_numpy(h_coarse_data), dims=(k2, orb2, orb2))
    h_coarse_perm = h_coarse.align(1, orb2_swapped).align(2, orb2_swapped)
    _om1, st_h4_1 = optimize_magnetic_gauge(
        g_sym_c128,
        bound,
        coarse_hamiltonian=h_coarse,
        h4_weight=0.5,
        max_iter=5,
        precondition=False,
    )
    _om2, st_h4_2 = optimize_magnetic_gauge(
        g_sym_c128,
        bound,
        coarse_hamiltonian=h_coarse_perm,
        h4_weight=0.5,
        max_iter=5,
        precondition=False,
    )
    assert st_h4_1["omega_after"] == pytest.approx(st_h4_2["omega_after"], abs=1e-12)

    # 5. symmetry_tol rejects negative/NaN and does not silently loosen strict tol to 1e-5
    for bad_tol in (float("nan"), -1e-6, True):
        with pytest.raises(ValueError, match="symmetry_tol"):
            optimize_magnetic_gauge(g_sym_c128, bound, symmetry_tol=bad_tol)
    # 1-band subspace in 2-orbital space: slightly perturbed out of C2-invariant v_+ subspace (~2e-6)
    inv_s2 = 1.0 / math.sqrt(2.0)
    v_sub = (
        torch.tensor([[inv_s2], [inv_s2]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone()
    )
    v_sub[0, 0, 0] += 2e-6
    v_sub[0, 1, 0] -= 2e-6
    v_sub[0] = v_sub[0] / torch.linalg.vector_norm(v_sub[0])
    g_pert = Tensor(data=v_sub, dims=(k2, orb2, IndexSpace.linear(1)))
    with pytest.raises(ValueError, match="not closed under action"):
        optimize_magnetic_gauge(g_pert, bound, symmetry_tol=1e-9)
