"""Tests for symmetry-adapted linear algebra, intertwiners,
equivariant decompositions, Stiefel/Grassmann optimization, and symmetry-preserving SMV.

Uses only generic toy models (2D square / 3D cubic lattices).
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational
import torch

from qten.geometries import AffineSpace, Lattice, Offset, PeriodicBoundary
from qten.linalg import (
    align_representation_basis,
    antiunitary_intertwiner,
    classify_frobenius_schur_structure,
    irrep_projector,
    isotypic_decomposition,
    optimize_grassmann_symmetric,
    optimize_stiefel_symmetric,
    symmetry_adapted_basis,
    symmetry_preserving_complement,
    symmetry_preserving_polar,
    symmetry_preserving_qr,
    symmetry_preserving_svd,
    symmetrize_grassmann_tangent,
    symmetrize_stiefel_tangent,
    unitary_intertwiner,
)
from qten.linalg.tensors import Tensor
from qten.wannier import disentangle_subspace_symmetric
from qten.phys.spin import Spin
from qten.pointgroups import (
    MagneticOpr,
    MagneticSpaceGroup,
    PointGroupElement,
    PointGroupOpr,
    pointgroup,
)
from qten.symbolics import HilbertSpace, IndexSpace, U1Basis, brillouin_zone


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


def _rand_hermitian(n_k: int, n_orb: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_orb, n_orb)) + 1j * rng.normal(
        size=(n_k, n_orb, n_orb)
    )
    h = 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2))
    return torch.tensor(h, dtype=torch.complex128)


def _build_square_c4v_action(
    *, shape: tuple[int, int] = (4, 4), spinful: bool = True, group_type: str = "II"
):
    lat = _square_2d(
        shape,
        {
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
            "C": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
            "D": ImmutableDenseMatrix([[0], [Rational(1, 2)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    if spinful:
        orb = HilbertSpace.new(
            [
                U1Basis.new(lat.at(name), sp)
                for name in ("A", "B", "C", "D")
                for sp in (Spin.up, Spin.down)
            ]
        )
    else:
        orb = HilbertSpace.new(
            [U1Basis.new(lat.at(name)) for name in ("A", "B", "C", "D")]
        )

    if group_type == "II":
        c4v = pointgroup("C4v", plane="xy")
        sg = MagneticSpaceGroup.type_ii(
            lat, [_seitz(g, (0, 0), lat) for g in c4v.generators]
        )
    elif group_type == "IV":
        c4 = next(
            e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
        )
        sg = MagneticSpaceGroup.type_iv(
            lat, [_seitz(c4, (0, 0), lat)], (Rational(1, 2), Rational(1, 2))
        )
    else:
        c4 = next(
            e for e in pointgroup("C4", plane="xy").elements() if e.group_order() == 4
        )
        sg = MagneticSpaceGroup.type_i(lat, [_seitz(c4, (0, 0), lat)])

    return lat, k_space, orb, sg, sg.bind(k_space, orb)


# ---------------------------------------------------------------------------
# 1. Irrep projectors, isotypic decomposition, Frobenius-Schur, symmetry-adapted basis
# ---------------------------------------------------------------------------


def test_isotypic_decomposition_frobenius_schur_and_symmetry_adapted_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_square_c4v_action(
        shape=(2, 2), spinful=True, group_type="II"
    )
    q_mesh = k_space.fractional_coords()
    lg_g = bound.little_group(_find_k(q_mesh, (0.0, 0.0)))
    irreps = lg_g.unitary_irreps()
    u_mats = [lg_g.sewing(i) for i in range(lg_g.n_unitary)]

    # Individual irrep projectors are Hermitian idempotents.
    for irr in irreps:
        p = irrep_projector(u_mats, irr)
        assert float(torch.linalg.matrix_norm(p.data - p.data.mH).item()) < 1e-13
        assert float(torch.linalg.matrix_norm(p.data @ p.data - p.data).item()) < 1e-12

    decomp = isotypic_decomposition(u_mats, irreps)
    assert decomp.total_dim == orb.dim
    assert decomp.completeness_residual < 1e-12
    assert decomp.orthogonality_residual < 1e-12
    assert sum(b.subspace_dim for b in decomp.blocks) == orb.dim

    # Frobenius-Schur classification across CorepInfo, Tensor, and ProjectiveIrrep.
    tr_mat = lg_g.sewing(
        lg_g.n_unitary
    )  # pure TR on spinful space -> Kramers (-I) -> quaternionic
    assert classify_frobenius_schur_structure(tr_mat) == "quaternionic"
    real_mat = Tensor(
        data=torch.eye(4, dtype=torch.complex128),
        dims=(IndexSpace.linear(4), IndexSpace.linear(4)),
    )
    assert classify_frobenius_schur_structure(real_mat) == "real"

    # Symmetry-adapted basis produces exact orthogonal isotypic blocks + canonical Kramers blocks.
    sab = symmetry_adapted_basis(lg_g)
    assert sab.basis.data.shape == (orb.dim, orb.dim)
    assert sab.max_orthogonality_error < 1e-12
    # In the symmetry-adapted basis, every unitary little-group element is block-diagonal!
    q_b = sab.basis.data
    for i in range(lg_g.n_unitary):
        d_rot = q_b.mH @ lg_g.sewing(i).data @ q_b
        for _lbl1, s1, _fs1 in sab.block_slices:
            for _lbl2, s2, _fs2 in sab.block_slices:
                if s1 != s2:
                    assert float(torch.linalg.matrix_norm(d_rot[s1, s2]).item()) < 1e-12


# ---------------------------------------------------------------------------
# 2. Unitary & antiunitary intertwiners and full representation basis alignment
# ---------------------------------------------------------------------------


def test_unitary_antiunitary_intertwiners_and_basis_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_square_c4v_action(
        shape=(2, 2), spinful=True, group_type="II"
    )
    q_mesh = k_space.fractional_coords()
    lg_g = bound.little_group(_find_k(q_mesh, (0.0, 0.0)))
    irreps = lg_g.unitary_irreps()
    # Spinful C4v has 2D irreps; take one with multiplicity >= 2 in 8D orbital space!
    u_mats = [lg_g.sewing(i) for i in range(lg_g.n_unitary)]
    decomp = isotypic_decomposition(u_mats, irreps)
    blk = next(b for b in decomp.blocks if b.multiplicity >= 2)
    assert blk.irrep.dim == 2

    # Construct two independent copies of the same 2D irrep inside blk (with arbitrary gauge + phase!).
    # Split blk into two invariant 2D subspaces using a random symmetric Hermitian operator.
    h_sym = bound.average_operator(
        Tensor(
            data=_rand_hermitian(k_space.dim, orb.dim, seed=31),
            dims=(k_space, orb, orb),
        ),
        hermitize=True,
    )
    q_blk = blk.basis.data  # (8, sub_dim)
    h_blk = q_blk.mH @ h_sym.data[lg_g.k_index] @ q_blk
    _ev, evec = torch.linalg.eigh(0.5 * (h_blk + h_blk.mH))
    v1_raw = q_blk @ evec[:, :2]
    v2_raw = q_blk @ evec[:, 2:4]

    # Scramble v2 with a random 2x2 unitary (including nontrivial U(1) Kramers phase!).
    rng = np.random.default_rng(32)
    rand2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q_scram, _ = np.linalg.qr(rand2)
    v2_scram = v2_raw @ torch.tensor(q_scram, dtype=torch.complex128)

    sp2 = IndexSpace.linear(2)
    v1_t = Tensor(data=v1_raw, dims=(orb, sp2))
    v2_t = Tensor(data=v2_scram, dims=(orb, sp2))
    u_tr = lg_g.sewing(lg_g.n_unitary)

    # Align v2 to v1 under BOTH all unitary C4v operators AND antiunitary TR!
    v2_aligned = align_representation_basis(v1_t, v2_t, u_mats, tr_operator=u_tr)

    # Check exact unitary matrix equality D_2'(g) == D_1(g) AND Kramers matrix equality T_2' == T_1!
    for op_t in u_mats:
        d1 = v1_t.data.mH @ op_t.data @ v1_t.data
        d2 = v2_aligned.data.mH @ op_t.data @ v2_aligned.data
        assert float(torch.linalg.matrix_norm(d1 - d2).item()) < 1e-12

    t1 = v1_t.data.mH @ u_tr.data @ v1_t.data.conj()
    t2 = v2_aligned.data.mH @ u_tr.data @ v2_aligned.data.conj()
    assert float(torch.linalg.matrix_norm(t1 - t2).item()) < 1e-12

    # Direct unitary_intertwiner & antiunitary_intertwiner standalone checks.
    rho1 = [v1_t.data.mH @ op_t.data @ v1_t.data for op_t in u_mats]
    rho2 = [v2_t.data.mH @ op_t.data @ v2_t.data for op_t in u_mats]
    u_int = unitary_intertwiner(rho1, rho2)
    for r1, r2 in zip(rho1, rho2, strict=True):
        assert (
            float(torch.linalg.matrix_norm(r2 @ u_int.data - u_int.data @ r1).item())
            < 1e-12
        )

    # Non-proportional antiunitary intertwiner test on random Kramers matrices.
    j2 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.complex128)
    u_rand = torch.tensor(q_scram, dtype=torch.complex128)
    t_b = u_rand @ j2 @ u_rand.T
    u_a = antiunitary_intertwiner(j2, t_b)
    assert (
        float(torch.linalg.matrix_norm(u_a.data @ j2 @ u_a.data.T - t_b).item()) < 1e-12
    )


# ---------------------------------------------------------------------------
# 3. Symmetry-preserving Polar, QR, SVD, and Orthogonal Complement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_type", ["II", "IV"])
def test_symmetry_preserving_polar_qr_svd_and_complement(
    monkeypatch: pytest.MonkeyPatch, group_type: str
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_square_c4v_action(
        shape=(2, 2), spinful=True, group_type=group_type
    )
    h_sym = bound.average_operator(
        Tensor(
            data=_rand_hermitian(k_space.dim, orb.dim, seed=41),
            dims=(k_space, orb, orb),
        ),
        hermitize=True,
    )
    _ev, evec = torch.linalg.eigh(h_sym.data)
    # Take bottom 4 bands as symmetric outer frame and bottom 2 bands as symmetric inner subspace!
    # (On spinful Type II / IV at generic/TRIM k, bands come in Kramers pairs -> rank 2 & 4 are gapped.)
    outer = Tensor(data=evec[:, :, :4], dims=(k_space, orb, IndexSpace.linear(4)))
    inner = Tensor(data=evec[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
    assert bound.subspace_residual(outer) < 1e-12
    assert bound.subspace_residual(inner) < 1e-12

    sew_in = [bound.induced_sewing(inner, g) for g in range(bound.order)]
    rng = np.random.default_rng(42)
    noise = torch.tensor(
        rng.normal(size=inner.data.shape) + 1j * rng.normal(size=inner.data.shape),
        dtype=torch.complex128,
    )
    noisy = Tensor(data=inner.data + 0.05 * noise, dims=inner.dims)

    # Polar (with sewings -> exact frame equivariance!).
    q_pol, h_pol = symmetry_preserving_polar(noisy, bound, sew_in, return_factor=True)
    assert bound.frame_residual(q_pol, sew_in) < 1e-12
    assert (
        float(torch.linalg.matrix_norm(h_pol.data - h_pol.data.mH).amax().item())
        < 1e-13
    )

    # QR (mode="qr" preserves subspace equivariance; mode="polar" preserves frame equivariance).
    q_qr, r_qr = symmetry_preserving_qr(noisy, bound, sew_in, mode="qr")
    assert bound.subspace_residual(q_qr) < 1e-12
    avg_noisy = bound.average_frame(noisy, sew_in, orthonormalize=False)
    assert (
        float(
            torch.linalg.matrix_norm(q_qr.data @ r_qr.data - avg_noisy.data)
            .amax()
            .item()
        )
        < 1e-12
    )

    q_pqr, r_pqr = symmetry_preserving_qr(noisy, bound, sew_in, mode="polar")
    assert bound.frame_residual(q_pqr, sew_in) < 1e-12
    assert (
        float(
            torch.linalg.matrix_norm(q_pqr.data @ r_pqr.data - avg_noisy.data)
            .amax()
            .item()
        )
        < 1e-12
    )

    # SVD on noisy square Bloch operator -> G-orbit-invariant singular values!
    raw_op = Tensor(
        data=_rand_hermitian(k_space.dim, orb.dim, seed=43), dims=(k_space, orb, orb)
    )
    u_s, s_s, vh_s = symmetry_preserving_svd(raw_op, bound)
    op_sym = bound.average_operator(raw_op, hermitize=False)
    recon = (u_s.data * s_s.data.unsqueeze(-2)) @ vh_s.data
    assert float(torch.linalg.matrix_norm(recon - op_sym.data).amax().item()) < 1e-12
    for g in range(bound.order):
        kp = bound.k_permutation(g)
        assert float(torch.max(torch.abs(s_s.data[kp] - s_s.data)).item()) < 1e-12

    # Symmetry-preserving orthogonal complement inside outer (rank 4 - 2 = 2) and full ambient (8 - 2 = 6).
    comp_in_outer = symmetry_preserving_complement(inner, bound, outer=outer)
    assert comp_in_outer.data.shape == (k_space.dim, orb.dim, 2)
    assert bound.subspace_residual(comp_in_outer) < 1e-12
    assert (
        float(
            torch.linalg.matrix_norm(inner.data.mH @ comp_in_outer.data).amax().item()
        )
        < 1e-12
    )
    leak = comp_in_outer.data - outer.data @ (outer.data.mH @ comp_in_outer.data)
    assert float(torch.linalg.matrix_norm(leak).amax().item()) < 1e-12

    comp_full = symmetry_preserving_complement(inner, bound)
    assert comp_full.data.shape == (k_space.dim, orb.dim, orb.dim - 2)
    assert bound.subspace_residual(comp_full) < 1e-12
    assert (
        float(torch.linalg.matrix_norm(inner.data.mH @ comp_full.data).amax().item())
        < 1e-12
    )


# ---------------------------------------------------------------------------
# 4. Symmetry-constrained Stiefel & Grassmann optimization + Symmetric SMV
# ---------------------------------------------------------------------------


def test_symmetry_constrained_stiefel_grassmann_and_smv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_square_c4v_action(
        shape=(4, 4), spinful=True, group_type="II"
    )
    # Build two distinct G-invariant Hermitian Hamiltonians H_init and H_target.
    h_init = bound.average_operator(
        Tensor(
            data=_rand_hermitian(k_space.dim, orb.dim, seed=61),
            dims=(k_space, orb, orb),
        ),
        hermitize=True,
    )
    h_target = bound.average_operator(
        Tensor(
            data=_rand_hermitian(k_space.dim, orb.dim, seed=62),
            dims=(k_space, orb, orb),
        ),
        hermitize=True,
    )
    _ev0, vec0 = torch.linalg.eigh(h_init.data)
    outer = Tensor(data=vec0[:, :, :6], dims=(k_space, orb, IndexSpace.linear(6)))
    frozen = Tensor(data=vec0[:, :, :2], dims=(k_space, orb, IndexSpace.linear(2)))
    init_sub = Tensor(data=vec0[:, :, :4], dims=(k_space, orb, IndexSpace.linear(4)))
    sew_init = [bound.induced_sewing(init_sub, g) for g in range(bound.order)]

    # 4a. Stiefel optimization minimizing Tr(W^H H_target W) + linear alignment -Re Tr(A^H W).
    a_sym = bound.average_frame(
        Tensor(data=vec0[:, :, :4] * 0.3, dims=init_sub.dims),
        sew_init,
        orthonormalize=False,
    )

    def stiefel_obj(w: Tensor) -> torch.Tensor:
        e_quad = torch.einsum(
            "kia,kij,kja->", w.data.conj(), h_target.data, w.data
        ).real
        e_lin = -torch.einsum("kia,kia->", a_sym.data.conj(), w.data).real
        return (e_quad + e_lin) / float(k_space.dim)

    # Tangent projection sanity check.
    fake_grad = Tensor(
        data=torch.matmul(h_target.data, init_sub.data), dims=init_sub.dims
    )
    z_st = symmetrize_stiefel_tangent(init_sub, fake_grad, bound, sew_init)
    w_z = init_sub.data.mH @ z_st.data
    assert float(torch.linalg.matrix_norm(w_z + w_z.mH).amax().item()) < 1e-12
    assert bound.frame_residual(z_st, sew_init) < 1e-12

    res_st = optimize_stiefel_symmetric(
        init_sub, bound, sew_init, stiefel_obj, max_iter=30, grad_tol=1e-6
    )
    assert res_st["loss_after"] < res_st["loss_before"] - 1e-4
    assert res_st["max_orth_error"] < 1e-12
    assert res_st["max_symmetry_residual"] < 1e-12

    # 4b. Grassmann optimization inside outer minimizing Tr(P H_target).
    z_gr = symmetrize_grassmann_tangent(init_sub, fake_grad, bound, outer=outer)
    assert (
        float(torch.linalg.matrix_norm(init_sub.data.mH @ z_gr.data).amax().item())
        < 1e-12
    )

    def grassmann_obj(w: Tensor) -> torch.Tensor:
        return torch.einsum(
            "kia,kij,kja->", w.data.conj(), h_target.data, w.data
        ).real / float(k_space.dim)

    res_gr = optimize_grassmann_symmetric(
        init_sub, bound, grassmann_obj, outer=outer, max_iter=30, grad_tol=1e-6
    )
    assert res_gr["loss_after"] < res_gr["loss_before"] - 1e-4
    assert res_gr["max_orth_error"] < 1e-12
    assert res_gr["max_symmetry_residual"] < 1e-12

    # 4c. Symmetry-preserving SMV disentanglement with outer (rank 6) & frozen (rank 2) -> rank 4!
    res_smv = disentangle_subspace_symmetric(
        outer,
        init_sub,
        bound,
        frozen_frame=frozen,
        max_iter=30,
        grad_tol=1e-6,
    )
    assert res_smv["omega_i_after"] <= res_smv["omega_i_before"] + 1e-12
    assert res_smv["changed"] is True
    assert res_smv["omega_i_after"] < res_smv["omega_i_before"] - 1e-4
    assert res_smv["max_orth_error"] < 1e-12
    assert res_smv["max_outer_leakage"] < 1e-12
    assert res_smv["max_frozen_leakage"] < 1e-12
    assert res_smv["max_symmetry_residual"] < 1e-12


# ---------------------------------------------------------------------------
# 5. Subspace Decomposition & SMV Inclusion Constraint Tests
# ---------------------------------------------------------------------------


def _build_spinless_c2_swapped_orbitals():
    lat = _square_2d(
        (4, 4),
        {
            "A": ImmutableDenseMatrix([[Rational(1, 4)], [0]]),
            "B": ImmutableDenseMatrix([[Rational(3, 4)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new([U1Basis.new(lat.at("A")), U1Basis.new(lat.at("B"))])
    c2 = next(
        e for e in pointgroup("C2", plane="xy").elements() if e.group_order() == 2
    )
    sg = MagneticSpaceGroup.type_i(lat, [_seitz(c2, (0, 0), lat)])
    bound = sg.bind(k_space, orb)
    return lat, k_space, orb, sg, bound


def test_p0_1_subspace_symmetric_qr_polar_svd_exact_spectral_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-idempotent averaged projector P_bar must use its leading spectral subspace Q_s."""
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_spinless_c2_swapped_orbitals()
    n_k = k_space.dim
    # Counterexample: A = (0.8, 0.6)^T gives P_bar = [[0.5, 0.48], [0.48, 0.5]]
    # with eigenvalues 0.98, 0.02 (spectral gap 0.96).
    a_vec = (
        torch.tensor([[0.8], [0.6]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone()
    )
    a_t = Tensor(data=a_vec, dims=(k_space, orb, IndexSpace.linear(1)))

    q_qr, r_qr = symmetry_preserving_qr(a_t, bound, sewings=None)
    assert bound.subspace_residual(q_qr) < 1e-13
    assert r_qr.data.shape == (n_k, 1, 1)

    q_pol = symmetry_preserving_polar(a_t, bound, sewings=None)
    assert bound.subspace_residual(q_pol) < 1e-13

    u_svd, s_svd, vh_svd = symmetry_preserving_svd(a_t, bound, sewings=None)
    assert bound.subspace_residual(u_svd) < 1e-13
    assert s_svd.data.shape == (n_k, 1) and vh_svd.data.shape == (n_k, 1, 1)

    # Gapless averaged projector A = (1, 0)^T -> P_bar = 0.5 * I_2 must be rejected cleanly.
    gapless = (
        torch.tensor([[1.0], [0.0]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone()
    )
    gapless_t = Tensor(data=gapless, dims=(k_space, orb, IndexSpace.linear(1)))
    with pytest.raises(ValueError, match="gap"):
        symmetry_preserving_polar(gapless_t, bound, sewings=None)


def test_p0_2_symmetric_smv_strict_inclusion_and_real_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject orthogonal outer/initial/frozen constraint violations and verify telemetry."""
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_spinless_c2_swapped_orbitals()
    n_k = k_space.dim
    inv_sqrt2 = 1.0 / float(np.sqrt(2.0))
    v_plus = Tensor(
        data=torch.tensor([[inv_sqrt2], [inv_sqrt2]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_space, orb, IndexSpace.linear(1)),
    )
    v_minus = Tensor(
        data=torch.tensor([[inv_sqrt2], [-inv_sqrt2]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_space, orb, IndexSpace.linear(1)),
    )
    eye_2 = Tensor(
        data=torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_space, orb, IndexSpace.linear(2)),
    )
    assert bound.subspace_residual(v_plus) < 1e-14
    assert bound.subspace_residual(v_minus) < 1e-14
    assert bound.subspace_residual(eye_2) < 1e-14

    # Counterexample A: outer = v_+, initial = v_- (outer leakage == 1) MUST raise!
    with pytest.raises(ValueError, match="outer"):
        disentangle_subspace_symmetric(v_plus, v_minus, bound)

    # Counterexample B: outer = I_2, initial = v_-, frozen = v_+ (frozen leakage == 1) MUST raise!
    with pytest.raises(ValueError, match="frozen"):
        disentangle_subspace_symmetric(eye_2, v_minus, bound, frozen_frame=v_plus)

    # Rank violation r > M MUST raise!
    with pytest.raises(ValueError, match="Rank ordering|exceeds|cannot"):
        disentangle_subspace_symmetric(v_plus, eye_2, bound)

    # Non-orthonormal initial frame MUST raise!
    non_orth = Tensor(data=2.0 * v_plus.data, dims=v_plus.dims)
    with pytest.raises(ValueError, match="orthonormal"):
        disentangle_subspace_symmetric(eye_2, non_orth, bound)

    # Valid edge cases: p == r (zero free dims), r == M, and max_iter == 0 all report real telemetry.
    res_pr = disentangle_subspace_symmetric(eye_2, v_plus, bound, frozen_frame=v_plus)
    assert res_pr["converged"] is True
    assert res_pr["changed"] is False
    assert res_pr["max_outer_leakage"] < 1e-13
    assert res_pr["max_frozen_leakage"] < 1e-13
    assert res_pr["max_orth_error"] < 1e-13
    assert res_pr["max_symmetry_residual"] < 1e-13

    res_rm = disentangle_subspace_symmetric(eye_2, eye_2, bound)
    assert res_rm["converged"] is True
    assert res_rm["changed"] is False
    assert res_rm["max_outer_leakage"] < 1e-13

    res_zero_iter = disentangle_subspace_symmetric(eye_2, v_plus, bound, max_iter=0)
    assert res_zero_iter["accepted_steps"] == 0
    assert res_zero_iter["changed"] is False
    assert res_zero_iter["max_outer_leakage"] < 1e-13
    assert res_zero_iter["max_symmetry_residual"] < 1e-13


def test_symmetric_smv_complex64_post_cast_gradient_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: complex64 returned frame must recompute final_grad_norm and converged post-cast."""
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_square_c4v_action(
        shape=(4, 4), spinful=True, group_type="II"
    )
    h_init = bound.average_operator(
        Tensor(
            data=_rand_hermitian(k_space.dim, orb.dim, seed=71),
            dims=(k_space, orb, orb),
        ),
        hermitize=True,
    )
    _ev0, vec0 = torch.linalg.eigh(h_init.data)
    outer64 = Tensor(
        data=vec0[:, :, :6].to(dtype=torch.complex64),
        dims=(k_space, orb, IndexSpace.linear(6)),
    )
    frozen64 = Tensor(
        data=vec0[:, :, :2].to(dtype=torch.complex64),
        dims=(k_space, orb, IndexSpace.linear(2)),
    )
    init64 = Tensor(
        data=vec0[:, :, :4].to(dtype=torch.complex64),
        dims=(k_space, orb, IndexSpace.linear(4)),
    )
    # Run in complex64 with a tight grad_tol near complex64 rounding noise.
    grad_tol = 2.5e-8
    res = disentangle_subspace_symmetric(
        outer64,
        init64,
        bound,
        frozen_frame=frozen64,
        max_iter=80,
        grad_tol=grad_tol,
        orthonormality_tol=1e-5,
        sym_tol=1e-5,
    )
    assert res["subspace"].data.dtype == torch.complex64
    # Re-evaluating the returned complex64 frame with max_iter=0 must report identical final_grad_norm!
    recheck = disentangle_subspace_symmetric(
        outer64,
        res["subspace"],
        bound,
        frozen_frame=frozen64,
        max_iter=0,
        grad_tol=grad_tol,
        orthonormality_tol=1e-5,
        sym_tol=1e-5,
    )
    assert abs(res["final_grad_norm"] - recheck["final_grad_norm"]) < 1e-12
    assert res["converged"] is (res["final_grad_norm"] <= grad_tol)


def test_projective_frobenius_schur_real_vs_complex_cocycle() -> None:
    from qten.pointgroups.corep import ProjectiveIrrep

    # 1. Z_2 with real cocycle Omega(g, g) = -1 and 1D irrep rho(g) = i -> indicator 0 ("complex")
    mul_z2 = np.array([[0, 1], [1, 0]], dtype=np.int64)
    irr_z2 = ProjectiveIrrep(
        label="z2_proj",
        dim=1,
        matrices=(
            torch.tensor([[1.0 + 0.0j]], dtype=torch.complex128),
            torch.tensor([[1.0j]], dtype=torch.complex128),
        ),
        characters=(1.0 + 0.0j, 1.0j),
        unitary_group_indices=(0, 1),
    )
    assert classify_frobenius_schur_structure(irr_z2, mul_table=mul_z2) == "complex"

    # 2. D_2 spinorial representation {I, i sx, i sy, i sz} -> real cocycle, indicator -1 ("quaternionic")
    mul_d2 = np.array(
        [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]], dtype=np.int64
    )
    i2 = torch.eye(2, dtype=torch.complex128)
    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    sy_m = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128)
    sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128)
    d2_mats = (i2, 1j * sx, 1j * sy_m, 1j * sz)
    irr_d2 = ProjectiveIrrep(
        label="d2_spin",
        dim=2,
        matrices=d2_mats,
        characters=tuple(complex(torch.trace(m).item()) for m in d2_mats),
        unitary_group_indices=(0, 1, 2, 3),
    )
    assert (
        classify_frobenius_schur_structure(irr_d2, mul_table=mul_d2) == "quaternionic"
    )

    # 3. Non-real complex factor system (Omega(g, g) = i) must be rejected as gauge-dependent
    phase_4 = np.exp(1j * np.pi / 4.0)
    irr_cplx_cocycle = ProjectiveIrrep(
        label="z2_cplx_omega",
        dim=1,
        matrices=(
            torch.tensor([[1.0 + 0.0j]], dtype=torch.complex128),
            torch.tensor([[complex(phase_4)]], dtype=torch.complex128),
        ),
        characters=(1.0 + 0.0j, complex(phase_4)),
        unitary_group_indices=(0, 1),
    )
    with pytest.raises(ValueError, match="non-real complex factor system"):
        classify_frobenius_schur_structure(irr_cplx_cocycle, mul_table=mul_z2)


def test_symmetry_preserving_svd_square_operator_column_permutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_spinless_c2_swapped_orbitals()
    orb_swapped = orb[[1, 0]]
    n_k = k_space.dim

    # Non-symmetric 2x2 Hermitian operator whose C2 average has exact singular values (3.0, 2.0)
    h_raw = torch.tensor([[3.0, 0.5], [0.5, 2.0]], dtype=torch.complex128)
    h_t = Tensor(
        data=h_raw.unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k_space, orb, orb),
    )
    h_swapped = h_t.align(2, orb_swapped)
    h_avg_ref = bound.average_operator(h_t, hermitize=False)

    u_ref, s_ref, vh_ref = symmetry_preserving_svd(h_t, bound, symmetrize=True)
    u_sw, s_sw, vh_sw = symmetry_preserving_svd(h_swapped, bound, symmetrize=True)

    assert torch.allclose(s_sw.data, s_ref.data, atol=1e-13, rtol=1e-13)
    rec_sw = u_sw.data @ (s_sw.data.unsqueeze(-1).to(torch.complex128) * vh_sw.data)
    assert float((rec_sw - h_avg_ref.data).abs().max().item()) < 1e-13


def test_align_representation_basis_joint_unitary_and_antiunitary() -> None:
    torch.manual_seed(13)
    raw = torch.randn(4, 4, dtype=torch.complex128) + 1j * torch.randn(
        4, 4, dtype=torch.complex128
    )
    u_rot, _ = torch.linalg.qr(raw)

    eye4 = torch.eye(4, dtype=torch.complex128)
    o_diag = torch.diag(torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.complex128))
    isy = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.complex128)
    t_diag = torch.block_diag(isy, isy)

    # Apply a general complex unitary basis rotation: O' = U O U^H, T' = U T U^T
    o_rot = u_rot @ o_diag @ u_rot.mH
    t_rot = u_rot @ t_diag @ u_rot.T

    amb = IndexSpace.linear(4)
    v1 = Tensor(data=eye4, dims=(amb, IndexSpace.linear(4)))
    v2 = Tensor(data=u_rot.clone(), dims=(amb, IndexSpace.linear(4)))

    aligned = align_representation_basis(
        v1, v2, [eye4, o_rot], tr_operator=t_rot, seed=0, tol=1e-10
    )
    va = aligned.data
    u_res = float(
        torch.linalg.matrix_norm(
            va.mH @ o_rot @ va - v1.data.mH @ o_rot @ v1.data
        ).item()
    )
    tr_res = float(
        torch.linalg.matrix_norm(
            va.mH @ t_rot @ va.conj() - v1.data.mH @ t_rot @ v1.data.conj()
        ).item()
    )
    assert u_res < 1e-12
    assert tr_res < 1e-12


def test_manifold_optimizers_validation_outer_contract_and_complex64_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qten.pointgroups.corep import compute_projective_irreps

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orb, _sg, bound = _build_spinless_c2_swapped_orbitals()
    n_k = k_space.dim
    inv_sqrt2 = 1.0 / float(np.sqrt(2.0))
    v_plus = Tensor(
        data=torch.tensor([[inv_sqrt2], [inv_sqrt2]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_space, orb, IndexSpace.linear(1)),
    )
    v_minus = Tensor(
        data=torch.tensor([[inv_sqrt2], [-inv_sqrt2]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_space, orb, IndexSpace.linear(1)),
    )
    eye2 = Tensor(
        data=torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_space, orb, IndexSpace.linear(2)),
    )
    sew = [bound.induced_sewing(v_plus, g) for g in range(bound.order)]

    def _quad_loss(w: Tensor) -> torch.Tensor:
        return (w.data.abs() ** 2).sum() * 0.0 + (w.data[:, 0, :].abs() ** 2).mean()

    # 1. Reject NaN/invalid sym_tol, grad_tol, step_size, and non-orthonormal/incompatible outer
    for bad_tol in (float("nan"), float("inf"), -1e-6, True):
        with pytest.raises(ValueError):
            optimize_grassmann_symmetric(v_plus, bound, _quad_loss, sym_tol=bad_tol)
        with pytest.raises(ValueError):
            optimize_stiefel_symmetric(v_plus, bound, sew, _quad_loss, sym_tol=bad_tol)

    bad_outer = Tensor(data=2.0 * eye2.data, dims=eye2.dims)
    with pytest.raises(ValueError, match="orthonormal"):
        optimize_grassmann_symmetric(v_plus, bound, _quad_loss, outer=bad_outer)

    with pytest.raises(ValueError, match="contained in outer"):
        optimize_grassmann_symmetric(v_minus, bound, _quad_loss, outer=v_plus)

    # 2. compute_projective_irreps rejects NaN tol
    lg = bound.little_group(0)
    with pytest.raises(ValueError, match="tol"):
        compute_projective_irreps(lg, tol=float("nan"))

    # 3. complex64 post-cast telemetry matches actual returned frame
    v64 = Tensor(data=v_plus.data.to(torch.complex64), dims=v_plus.dims)
    sew64 = [bound.induced_sewing(v64, g) for g in range(bound.order)]
    res_gr = optimize_grassmann_symmetric(
        v64, bound, _quad_loss, outer=eye2, max_iter=3, grad_tol=1e-7, sym_tol=1e-4
    )
    assert res_gr["frame"].data.dtype == torch.complex64
    w_ret = res_gr["frame"].data.to(torch.complex128)
    eye1 = torch.eye(1, dtype=torch.complex128).unsqueeze(0)
    actual_orth = float(
        torch.linalg.matrix_norm(w_ret.mH @ w_ret - eye1, ord="fro").amax().item()
    )
    assert abs(res_gr["max_orth_error"] - actual_orth) < 1e-13
    assert res_gr["converged"] is (res_gr["final_grad_norm"] <= 1e-7)

    res_st = optimize_stiefel_symmetric(
        v64, bound, sew64, _quad_loss, max_iter=3, grad_tol=1e-7, sym_tol=1e-4
    )
    assert res_st["frame"].data.dtype == torch.complex64
    w_st = res_st["frame"].data.to(torch.complex128)
    actual_orth_st = float(
        torch.linalg.matrix_norm(w_st.mH @ w_st - eye1, ord="fro").amax().item()
    )
    assert abs(res_st["max_orth_error"] - actual_orth_st) < 1e-13
    assert res_st["converged"] is (res_st["final_grad_norm"] <= 1e-7)
