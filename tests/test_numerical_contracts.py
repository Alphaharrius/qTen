"""Cross-API numerical contract property tests and counterexample regressions.

Covers five shared mathematical contracts across public ``qten`` routines:
1. Symbolic basis permutation covariance (momentum, row, column).
2. Real-to-complex phase closure (identical physics for real vs complex inputs).
3. Positive scale covariance and tolerance validation (rejecting NaN/Inf/bool).
4. Exact lattice minimum-image geometry under unimodular shears.
5. Exact group, TRIM bit-normalization, and transport provenance invariants.
"""

from __future__ import annotations

from collections import OrderedDict
import math

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational
import torch

from qten.bands import bandfillings, nearest_bands, svd_projection, upsample
from qten.bands.transform import _momentum_map, _momentum_match_indices
from qten.gaussian import (
    bond_svd_to_kernel,
    cayley_generator,
    cayley_unitary,
    slater_fidelity,
)
from qten.geometries import Lattice, Momentum, Offset, PeriodicBoundary
from qten.geometries.fourier import fourier_restrict_columns, fourier_sandwich
from qten.geometries.transport import (
    OrbitalEmbedding,
    PeriodicTransport,
    ProjectedTransport,
)
from qten.linalg import (
    eigh,
    eigvalsh,
    lowdin_orthonormalize,
    matrix_exp,
    slogdet,
    solve,
    spectral_projector,
)
from qten.linalg.symmetry import symmetry_preserving_svd
from qten.linalg.tensors import Tensor
from qten.phys import Spin
from qten.pointgroups import (
    MagneticOpr,
    MagneticSpaceGroup,
    PointGroupOpr,
    SpaceGroup,
    pointgroup,
)
from qten.pointgroups.ops import inversion_indicators
from qten.pointgroups.wyckoff import MagneticOrbitalRep, site_symmetry_group
from qten.symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumSpace,
    U1Basis,
    brillouin_zone,
)
from qten.topology.symmetry import wilson_loop_symmetry_diagnostics


def _make_2d_square(shape: tuple[int, int] = (4, 4)):
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [
            U1Basis.new(lat.at("A"), Spin.up),
            U1Basis.new(lat.at("A"), Spin.down),
            U1Basis.new(lat.at("B"), Spin.up),
            U1Basis.new(lat.at("B"), Spin.down),
        ]
    )
    return lat, k_space, orb


def _seitz(elem, frac_tau, lat: Lattice) -> PointGroupOpr:
    offset = Offset(
        rep=ImmutableDenseMatrix([[sy.nsimplify(c)] for c in frac_tau]),
        space=lat,
    )
    return PointGroupOpr._from_parts(elem, offset)


# ---------------------------------------------------------------------------
# 1. Gaussian module: symbolic covariance, NaN rejection, parameter validation
# ---------------------------------------------------------------------------


def test_gaussian_symbolic_covariance_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb = _make_2d_square((4, 4))
    orb_perm = orb[[2, 0, 3, 1]]
    n_k = k_space.dim

    # 1a. slater_fidelity on identical rank-1 projector with permuted row/col basis == 1.0
    p_mat = torch.diag(torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.complex128))
    p_exact = Tensor(
        data=p_mat.unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k_space, orb, orb),
    )
    p_perm = p_exact.align(1, orb_perm).align(2, orb_perm)
    assert slater_fidelity(p_exact, p_perm) == pytest.approx(1.0, abs=1e-13)

    # Orthogonal rank-1 projector gives exact 0.0
    p_orth_mat = torch.diag(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.complex128))
    p_orth = Tensor(
        data=p_orth_mat.unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k_space, orb, orb),
    )
    assert slater_fidelity(p_exact, p_orth) == 0.0

    # NaN projector MUST raise ValueError (never silently return 0.0)
    p_nan_data = p_exact.data.clone()
    p_nan_data[0, 0, 0] = complex(float("nan"), 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        slater_fidelity(p_exact, Tensor(data=p_nan_data, dims=p_exact.dims))

    # 1b. cayley_generator & cayley_unitary on identity with swapped columns
    eye_k = Tensor(
        data=torch.eye(4, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_space, orb, orb),
    )
    eye_swapped = eye_k.align(2, orb_perm)
    k_gen, smin = cayley_generator(eye_swapped)
    assert smin == pytest.approx(2.0, abs=1e-13)
    assert float(k_gen.align(2, orb).data.abs().max().item()) < 1e-13

    u_back = cayley_unitary(k_gen)
    assert float((u_back.align(2, orb).data - eye_k.data).abs().max().item()) < 1e-13

    # 1c. bond_svd_to_kernel on B_0 = I with swapped columns preserves Q_cc == I
    b0_eye = Tensor(data=torch.eye(4, dtype=torch.complex128), dims=(orb, orb))
    b0_swapped = b0_eye.align(1, orb_perm)
    k_ref = bond_svd_to_kernel(b0_eye, {}, alpha=1j)
    k_sw = bond_svd_to_kernel(b0_swapped, {}, alpha=1j)
    assert torch.allclose(k_sw.Q_cc.align(1, orb).data, k_ref.Q_cc.data, atol=1e-13)

    # Parameter validation: alpha=0, alpha=NaN, svd_tol=NaN/-1/True all raise ValueError
    with pytest.raises(ValueError, match="alpha"):
        bond_svd_to_kernel(b0_eye, {}, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        bond_svd_to_kernel(b0_eye, {}, alpha=complex(float("nan"), 1.0))
    for bad_tol in (float("nan"), float("inf"), -1e-6, True):
        with pytest.raises(ValueError, match="svd_tol"):
            bond_svd_to_kernel(b0_eye, {}, svd_tol=bad_tol)


# ---------------------------------------------------------------------------
# 2. Upsample sublattice restoration: spin preservation & sheared WS geometry
# ---------------------------------------------------------------------------


def test_upsample_preserves_spin_under_sublattice_permutation_and_sheared_ws() -> None:
    # 2a. 1D two-sublattice (0, 3/4) spinful Zeeman H = I_site (x) sigma_z, scale=3
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4)),
        unit_cell={
            "A": ImmutableDenseMatrix([[0]]),
            "B": ImmutableDenseMatrix([[Rational(3, 4)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    a_up = U1Basis.new(lat.at("A"), Spin.up)
    a_dn = U1Basis.new(lat.at("A"), Spin.down)
    b_up = U1Basis.new(lat.at("B"), Spin.up)
    b_dn = U1Basis.new(lat.at("B"), Spin.down)

    sp_std = HilbertSpace.new([a_up, a_dn, b_up, b_dn])
    sp_flip_b = HilbertSpace.new([a_up, a_dn, b_dn, b_up])

    h_diag = torch.diag(torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.complex128))
    h_std = Tensor(
        data=h_diag.unsqueeze(0).expand(k_space.dim, -1, -1).clone(),
        dims=(k_space, sp_std, sp_std),
    )
    h_flip_b = h_std.align(1, sp_flip_b).align(2, sp_flip_b)

    up_std = upsample(h_std, (3,))
    up_flip_b = upsample(h_flip_b, (3,))

    # Align both upsampled outputs onto the same canonical basis and compare diagonals.
    up_flip_aligned = up_flip_b.align(1, up_std.dims[1]).align(2, up_std.dims[2])
    expected_diag = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.complex128)
    assert torch.allclose(
        torch.diagonal(up_std.data, dim1=-2, dim2=-1),
        expected_diag.expand(up_std.data.shape[0], -1),
        atol=1e-13,
    )
    assert torch.allclose(up_flip_aligned.data, up_std.data, atol=1e-13)

    # 2b. Sheared 2D basis B = [[1, 6], [0, 1]] — PeriodicBoundary.distance & upsample WS plan
    sheared_basis = ImmutableDenseMatrix([[1, 6], [0, 1]])
    pb = PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4))
    delta = ImmutableDenseMatrix([[-2], [-2]])
    # Shift m = (3, 0): delta + (12, 0) = (10, -2) -> B @ (10, -2) = (-2, -2), norm = sqrt(8) = 2.828427...
    dist = pb.distance(delta, sheared_basis)
    assert dist == pytest.approx(math.sqrt(8.0), abs=1e-12)

    lat_sh = Lattice(
        basis=sheared_basis,
        boundaries=pb,
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    k_sh = brillouin_zone(lat_sh.dual)
    orb_sh = HilbertSpace.new([U1Basis.new(lat_sh.at("A"))])
    h_sh = Tensor(
        data=torch.ones((k_sh.dim, 1, 1), dtype=torch.complex128),
        dims=(k_sh, orb_sh, orb_sh),
    )
    up_sh = upsample(h_sh, (2, 2))
    assert up_sh.data.shape == (64, 1, 1)
    assert torch.allclose(up_sh.data, torch.ones_like(up_sh.data), atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Inversion indicators: canonical TRIM bit normalization mod 1
# ---------------------------------------------------------------------------


def test_inversion_indicators_trim_mod1_and_strict_counts() -> None:
    # 3D weak TI with (nu0=0, weak=(1,0,0), z4=2): odd=2 at kx=pi, ky=0, kz=0 and kx=pi, ky=pi, kz=0?
    # Use a valid parity table whose sum(odd - even) % 4 == 0 and weak = (1, 0, 0).
    # 4 occupied bands: odd=2 (delta=-1) at (1/2, 0, 0) and (1/2, 1/2, 1/2)?
    # Even simpler: 4 bands, at (1/2, 0, 0) -> (2, 2) [delta=-1],
    # at (0, 0, 0) -> (2, 2) [delta=-1]; all other 6 TRIMs -> (4, 0) [delta=+1].
    # Check: strong = (-1)(-1) = +1 (nu0=0);
    # kx=pi plane has (1/2, 0, 0) only -> product=-1 => weak[0]=1;
    # ky=pi plane has none -> weak[1]=0; kz=pi plane has none -> weak[2]=0;
    # z4_sum = 2*(0) + 6*(-4) = -24, z4_sum/4 = -6 == 2 (mod 4)!
    bits_list = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ]
    counts = {
        (0, 0, 0): (2, 2),
        (1, 0, 0): (2, 2),
    }
    trim_pos = [
        (tuple(Rational(b, 2) for b in bits), *counts.get(bits, (4, 0)))
        for bits in bits_list
    ]
    trim_neg = [
        (tuple(Rational(-b, 2) for b in bits), *counts.get(bits, (4, 0)))
        for bits in bits_list
    ]
    ind_pos = inversion_indicators(trim_pos)
    ind_neg = inversion_indicators(trim_neg)
    assert ind_pos.z4 == 2 and ind_pos.nu0 == 0 and ind_pos.weak == (1, 0, 0)
    assert ind_neg == ind_pos

    # Duplicate TRIM modulo 1: [(0,), (1,)] must be rejected
    with pytest.raises(ValueError, match="distinct"):
        inversion_indicators([((0,), 2, 0), ((1,), 2, 0)])

    # Non-integer / bool counts must be rejected
    with pytest.raises(ValueError, match="integers"):
        inversion_indicators([((0,), 2.9, 0), ((Rational(1, 2),), 2, 0)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="integers"):
        inversion_indicators([((0,), True, 0), ((Rational(1, 2),), 2, 0)])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# 4. Wilson loop symmetry diagnostics: ProjectedTransport provenance
# ---------------------------------------------------------------------------


def test_wilson_loop_diagnostics_projected_transport_and_skipped_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [
            U1Basis.new(lat.at("A"), ("s", 0)),
            U1Basis.new(lat.at("A"), ("s", 1)),
            U1Basis.new(lat.at("B"), ("s", 0)),
            U1Basis.new(lat.at("B"), ("s", 1)),
        ]
    )
    # Type-II glide group: {m_y | (1/2, 0)} + TR (order 4)
    my = next(
        e
        for e in pointgroup("D2", plane="xy").elements()
        if e.irrep == ImmutableDenseMatrix([[1, 0], [0, -1]])
    )
    sg = MagneticSpaceGroup.type_ii(lat, [_seitz(my, (Rational(1, 2), 0), lat)])
    bound = sg.bind(k_space, orb)

    # Frame supported solely on site A (breaks glide exchanging A <-> B!)
    w_a = torch.zeros((k_space.dim, 4, 2), dtype=torch.complex128)
    w_a[:, 0, 0] = 1.0
    w_a[:, 1, 1] = 1.0
    frame_broken = Tensor(data=w_a, dims=(k_space, orb, IndexSpace.linear(2)))

    emb = OrbitalEmbedding.from_space(orb)
    eye_iso = Tensor(
        data=torch.eye(4, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .clone(),
        dims=(k_space, orb, orb),
    )
    proj_emb = ProjectedTransport(isometry=eye_iso, parent=emb)

    diag_emb = wilson_loop_symmetry_diagnostics(
        frame_broken, bound, axis=0, transport=emb
    )
    diag_proj = wilson_loop_symmetry_diagnostics(
        frame_broken, bound, axis=0, transport=proj_emb
    )
    assert diag_emb.checked_operations == (0, 1, 2, 3)
    assert diag_proj.checked_operations == diag_emb.checked_operations
    assert diag_proj.uses_embedding is True
    assert diag_emb.is_symmetric is False
    assert diag_proj.is_symmetric is False
    assert diag_proj.max_residual == pytest.approx(diag_emb.max_residual, abs=1e-12)

    # PeriodicTransport (no embedding) skips nonsymmorphic glide operations and MUST NOT report is_symmetric=True
    diag_per = wilson_loop_symmetry_diagnostics(
        frame_broken, bound, axis=0, transport=PeriodicTransport()
    )
    assert len(diag_per.skipped_operations) > 0
    assert diag_per.uses_embedding is False
    assert diag_per.is_symmetric is False


# ---------------------------------------------------------------------------
# 5. Wyckoff MagneticOrbitalRep alignment & tol validation
# ---------------------------------------------------------------------------


def test_wyckoff_magnetic_orbital_rep_tr_alignment_and_tol_validation() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    e_id = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 1
    )
    sg = MagneticSpaceGroup.type_ii(lat, [_seitz(e_id, (0, 0), lat)])
    site_sym = site_symmetry_group(sg, (0, 0))

    loc = HilbertSpace.new([U1Basis.new(Spin.up), U1Basis.new(Spin.down)])
    loc_swap = HilbertSpace.new([U1Basis.new(Spin.down), U1Basis.new(Spin.up)])
    isy = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.complex128)
    tr_std = Tensor(data=isy, dims=(loc, loc))
    tr_col_swap = tr_std.align(1, loc_swap)
    tr_both_swap = tr_std.align(0, loc_swap).align(1, loc_swap)

    rep_std = MagneticOrbitalRep.from_local_hilbert_space(
        site_sym, loc, tr_unitary=tr_std, spinful=True
    )
    rep_col = MagneticOrbitalRep.from_local_hilbert_space(
        site_sym, loc, tr_unitary=tr_col_swap, spinful=True
    )
    rep_both = MagneticOrbitalRep.from_local_hilbert_space(
        site_sym, loc, tr_unitary=tr_both_swap, spinful=True
    )
    for m0, m1, m2 in zip(rep_std.matrices, rep_col.matrices, rep_both.matrices):
        assert torch.allclose(m1, m0, atol=1e-14)
        assert torch.allclose(m2, m0, atol=1e-14)

    # Non-unitary 2I with tol=NaN MUST be rejected
    bad_rep = MagneticOrbitalRep(
        site_symmetry=site_sym,
        dim=2,
        matrices=(
            2.0 * torch.eye(2, dtype=torch.complex128),
            2.0 * isy,
        ),
        spinful=True,
    )
    with pytest.raises(ValueError, match="tol"):
        bad_rep.verify(tol=float("nan"))
    with pytest.raises(ValueError, match="not unitary"):
        bad_rep.verify(tol=1e-8)


# ---------------------------------------------------------------------------
# 6. Momentum mapping off-grid preservation vs valid folding
# ---------------------------------------------------------------------------


def test_momentum_mapping_preserves_off_grid_points_and_allows_folding() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    recip = lat.dual
    q1 = Momentum(rep=ImmutableDenseMatrix([[Rational(1, 100)], [0]]), space=recip)
    q2 = Momentum(rep=ImmutableDenseMatrix([[Rational(2, 100)], [0]]), space=recip)
    k_off = MomentumSpace(structure=OrderedDict([(q1, 0), (q2, 1)]))

    # Identity map on off-grid points must NOT collapse both onto Gamma
    idx_t = _momentum_match_indices(k_off, k_off, np.eye(2))
    assert idx_t.data.tolist() == [0, 1]

    mapped = _momentum_map(k_off, lambda k: k)
    assert mapped.dim == 2
    assert np.allclose(
        mapped.fractional_coords(), np.array([[0.01, 0.0], [0.02, 0.0]]), atol=1e-12
    )

    # Legitimate 2x2 folding (many-to-one) continues to work cleanly
    k_fine = brillouin_zone(lat.dual)
    lat_coarse = Lattice(
        basis=ImmutableDenseMatrix.diag(2, 2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    k_coarse = brillouin_zone(lat_coarse.dual)
    fold_idx = _momentum_match_indices(k_fine, k_coarse, 2.0 * np.eye(2))
    assert fold_idx.data.shape == (16,)
    assert set(fold_idx.data.tolist()) == {0, 1, 2, 3}


# ---------------------------------------------------------------------------
# 7. SpaceGroup.from_generators distinguishes rotation3 in 2D
# ---------------------------------------------------------------------------


def test_spacegroup_distinguishes_rotation3_in_2d() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    c2x = next(
        e
        for e in pointgroup("D2", plane="xy").elements()
        if e.rotation3 == ImmutableDenseMatrix.diag(1, -1, -1)
    )
    s_xz = next(
        e
        for e in pointgroup("C2v", plane="xy").elements()
        if e.rotation3 == ImmutableDenseMatrix.diag(1, -1, 1)
    )
    g1 = _seitz(c2x, (0, 0), lat)
    g2 = _seitz(s_xz, (0, 0), lat)
    sg = SpaceGroup.from_generators([g1, g2])
    msg = MagneticSpaceGroup.from_generators(
        lat, [MagneticOpr(g1, False), MagneticOpr(g2, False)]
    )
    assert sg.order == 4
    assert msg.order == 4


# ---------------------------------------------------------------------------
# 8. Cross-API parameterized property matrix (covariance & real/complex closure)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "api_name",
    [
        "eigh",
        "eigvalsh",
        "slogdet",
        "matrix_exp",
        "cayley_generator",
        "cayley_unitary",
        "spectral_projector",
        "fourier_sandwich",
        "nearest_bands",
        "symmetry_preserving_svd",
    ],
)
def test_cross_api_symbolic_permutation_covariance(
    api_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat, k_space, orb = _make_2d_square((2, 2))
    orb_r = orb[[2, 0, 3, 1]]
    orb_c = orb[[1, 3, 0, 2]]
    n_k = k_space.dim

    rng = torch.Generator().manual_seed(2026)
    raw = torch.complex(
        torch.randn(n_k, 4, 4, dtype=torch.float64, generator=rng),
        torch.randn(n_k, 4, 4, dtype=torch.float64, generator=rng),
    )
    # Well-gapped Hermitian operator with spectrum away from 0
    h_mat = 0.5 * (raw + raw.mH)
    ev, vec = torch.linalg.eigh(h_mat)
    shifted_ev = torch.tensor([-3.0, -2.0, 2.0, 3.0], dtype=torch.float64)
    h_gapped = (vec * shifted_ev.unsqueeze(0).unsqueeze(0)) @ vec.mH
    op = Tensor(data=h_gapped, dims=(k_space, orb, orb))
    op_perm = op.align(1, orb_r).align(2, orb_c)

    if api_name == "eigh":
        r0 = eigh(op)
        r1 = eigh(op_perm)
        assert torch.allclose(r1.eigenvalues.data, r0.eigenvalues.data, atol=1e-12)
    elif api_name == "eigvalsh":
        assert torch.allclose(eigvalsh(op_perm).data, eigvalsh(op).data, atol=1e-12)
    elif api_name == "slogdet":
        s0, s1 = slogdet(op), slogdet(op_perm)
        assert torch.allclose(s1.sign.data, s0.sign.data, atol=1e-12)
        assert torch.allclose(s1.logabsdet.data, s0.logabsdet.data, atol=1e-12)
    elif api_name == "matrix_exp":
        e0 = matrix_exp(op)
        e1 = matrix_exp(op_perm).align(1, orb).align(2, orb)
        assert torch.allclose(e1.data, e0.data, atol=1e-11, rtol=1e-11)
    elif api_name == "cayley_generator":
        u_t = matrix_exp(Tensor(data=0.3j * op.data, dims=op.dims))
        u_p = u_t.align(1, orb_r).align(2, orb_c)
        k0, _ = cayley_generator(u_t)
        k1, _ = cayley_generator(u_p)
        assert torch.allclose(k1.align(1, orb).align(2, orb).data, k0.data, atol=1e-12)
    elif api_name == "cayley_unitary":
        u0 = cayley_unitary(op)
        u1 = cayley_unitary(op_perm).align(1, orb).align(2, orb)
        assert torch.allclose(u1.data, u0.data, atol=1e-12)
    elif api_name == "spectral_projector":
        p0 = spectral_projector(op, n_occ=2)
        p1 = spectral_projector(op_perm, n_occ=2).align(1, orb).align(2, orb)
        assert torch.allclose(p1.data, p0.data, atol=1e-12)
    elif api_name == "fourier_sandwich":
        region = HilbertSpace.new(
            [
                U1Basis.new(lat.at("A"), Spin.up),
                U1Basis.new(lat.at("A"), Spin.down),
                U1Basis.new(lat.at("B"), Spin.up),
                U1Basis.new(lat.at("B"), Spin.down),
            ]
        )
        f0 = fourier_sandwich(op, region)
        f1 = fourier_sandwich(op_perm, region)
        assert torch.allclose(f1.data, f0.data, atol=1e-12)
    elif api_name == "nearest_bands":
        nb0 = nearest_bands(op, close_to=-2.5, tol=1.0)
        nb1 = nearest_bands(op_perm, close_to=-2.5, tol=1.0)
        assert nb1.dims[1].dim == nb0.dims[1].dim == 2
        assert torch.allclose(
            torch.linalg.eigvalsh(nb1.data), torch.linalg.eigvalsh(nb0.data), atol=1e-12
        )
    elif api_name == "symmetry_preserving_svd":
        e_id = next(
            e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 1
        )
        sg = MagneticSpaceGroup.type_i(lat, [_seitz(e_id, (0, 0), lat)])
        bound = sg.bind(k_space, orb)
        _u0, s0, _v0 = symmetry_preserving_svd(op, bound)
        _u1, s1, _v1 = symmetry_preserving_svd(op_perm, bound)
        assert torch.allclose(s1.data, s0.data, atol=1e-12)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_cross_api_positive_scale_invariance(scale: float) -> None:
    o2 = IndexSpace.linear(2)
    eye2 = torch.eye(2, dtype=torch.float64)
    t_s = Tensor(data=scale * eye2, dims=(o2, o2))
    assert torch.allclose(
        lowdin_orthonormalize(t_s, rank_tolerance=0.0, method="svd").data,
        eye2,
        atol=1e-14,
    )
    assert torch.allclose(
        lowdin_orthonormalize(t_s, rank_tolerance=0.0, method="eigh").data,
        eye2,
        atol=1e-14,
    )
    assert torch.allclose(solve(t_s, t_s).data, eye2, atol=1e-14)

    # Real vs complex phase closure check for fourier_restrict_columns
    lat, k_space, orb = _make_2d_square((2, 2))
    region = HilbertSpace.new(list(orb.elements()))
    r_data = torch.ones((k_space.dim, 4, 1), dtype=torch.float64)
    out_r = fourier_restrict_columns(
        Tensor(data=r_data, dims=(k_space, orb, IndexSpace.linear(1))), region
    )
    out_c = fourier_restrict_columns(
        Tensor(
            data=r_data.to(torch.complex128), dims=(k_space, orb, IndexSpace.linear(1))
        ),
        region,
    )
    assert out_r.data.dtype == torch.complex128
    assert torch.allclose(out_r.data, out_c.data, atol=1e-14)
    # Scale invariance on bandfillings (for scales within float64 normal spectrum)
    if 1e-100 <= scale <= 1e100:
        h_2 = Tensor(
            data=(
                scale
                * torch.diag(torch.tensor([-1.0, -0.5, 0.5, 1.0], dtype=torch.float64))
            )
            .unsqueeze(0)
            .expand(k_space.dim, -1, -1)
            .clone(),
            dims=(k_space, orb, orb),
        )
        assert bandfillings(h_2, 0.5).dims[2].dim == 2
        assert svd_projection(
            Tensor(
                data=torch.eye(4, dtype=torch.complex128)
                .unsqueeze(0)
                .expand(k_space.dim, -1, -1)
                .clone(),
                dims=(k_space, orb, IndexSpace.linear(4)),
            ),
            Tensor(
                data=(scale * torch.eye(4, dtype=torch.complex128)[:, :2])
                .unsqueeze(0)
                .expand(k_space.dim, -1, -1)
                .clone(),
                dims=(k_space, orb, IndexSpace.linear(2)),
            ),
            svd_threshold=0.0,
            infer_lattice=False,
        ).data.abs().max().item() == pytest.approx(1.0, abs=1e-13)
