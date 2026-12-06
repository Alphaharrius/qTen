from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix
import torch

from qten.bands import bandfold
from qten.gaussian import (
    GaussianKernel,
    block_gaussian_kernel,
    bond_svd_to_kernel,
    cayley_generator,
    cayley_unitary,
    compose_gaussian_kernels,
    factor_onsite_unitary,
    gaussian_kernel_to_fock,
    pade_unitary_roots,
    schur_complement,
    slater_fidelity,
    unitary_winding,
)
from qten.geometries.basis_transform import BasisTransform
from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice, Offset
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, MomentumSpace, brillouin_zone


@dataclass(frozen=True)
class _Orb:
    name: str


def _make_lattice(basis: ImmutableDenseMatrix, periods: tuple[int, ...]) -> Lattice:
    return Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*periods)),
        unit_cell={"r": ImmutableDenseMatrix([0] * len(periods))},
    )


def _make_hilbert(lat: Lattice, n_orb: int) -> HilbertSpace:
    origin = Offset(rep=ImmutableDenseMatrix([0] * lat.dim), space=lat)
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(origin, _Orb(f"o{i}")))
        for i in range(n_orb)
    )


def _fourier_hermitian(
    k_space: MomentumSpace,
    space: HilbertSpace,
    k0: torch.Tensor,
    bonds: dict[tuple[int, ...], torch.Tensor],
) -> Tensor:
    k_frac = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    n_k = int(k_space.dim)
    n_orb = space.dim
    h_k = k0.unsqueeze(0).expand(n_k, n_orb, n_orb).clone()
    for delta, mat in bonds.items():
        d_np = np.asarray(delta, dtype=np.float64)
        phase = torch.from_numpy(np.exp(2j * np.pi * (k_frac @ d_np))).to(
            dtype=torch.complex128, device=k0.device
        )
        h_k = h_k + phase[:, None, None] * mat.unsqueeze(0)
    h_k = 0.5 * (h_k + h_k.mH)
    return Tensor(data=h_k, dims=(k_space, space, space))


@pytest.fixture(autouse=True)
def _forbid_momentum_materialize(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")


def test_schur_complement_2d_c3_and_3d_d3d() -> None:
    rng = np.random.default_rng(1234)

    # 2D triangular lattice (C3-symmetric nearest-neighbor generator).
    lat2 = _make_lattice(
        ImmutableDenseMatrix([[1, sy.Rational(1, 2)], [0, sy.sqrt(3) / 2]]),
        (6, 6),
    )
    k2 = brillouin_zone(lat2.dual)
    h2 = _make_hilbert(lat2, 3)

    # Cyclic C3 permutation on 3 orbitals.
    c3 = torch.tensor(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=torch.complex128
    )
    raw0 = torch.from_numpy(
        rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    ).to(torch.complex128)
    raw0 = 0.25 * (raw0 + raw0.mH)
    k0_2d = (raw0 + c3 @ raw0 @ c3.mH + (c3 @ c3) @ raw0 @ (c3 @ c3).mH) / 3.0

    seed_b = torch.from_numpy(
        rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    ).to(torch.complex128) * 0.2
    b1 = seed_b
    b2 = c3 @ b1 @ c3.mH
    b3 = c3 @ b2 @ c3.mH
    orbit_2d = ((1, 0), (0, 1), (-1, -1))
    bonds_2d = {
        (1, 0): b1,
        (0, 1): b2,
        (-1, -1): b3,
        (-1, 0): b1.mH,
        (0, -1): b2.mH,
        (1, 1): b3.mH,
    }
    k_tilde_2d = _fourier_hermitian(k2, h2, k0_2d, bonds_2d)
    u_exact_2d = cayley_unitary(k_tilde_2d, alpha=1j)

    eye2 = torch.eye(3, dtype=torch.complex128)
    b0_2d = Tensor(data=eye2 - 1j * k0_2d, dims=(h2, h2))
    b_deltas_2d = {
        d: Tensor(data=-1j * m, dims=(h2, h2)) for d, m in bonds_2d.items()
    }
    kernel_2d = bond_svd_to_kernel(
        b0_2d,
        b_deltas_2d,
        alpha=1j,
        sym_groups=[orbit_2d, tuple((-d[0], -d[1]) for d in orbit_2d)],
    )
    u_schur_2d = schur_complement(kernel_2d, k2)

    assert torch.max(torch.abs(u_schur_2d.data - u_exact_2d.data)).item() < 1e-13
    eye_batch_2d = eye2.unsqueeze(0).expand_as(u_schur_2d.data)
    assert (
        torch.max(
            torch.abs(u_schur_2d.data.mH @ u_schur_2d.data - eye_batch_2d)
        ).item()
        < 1e-13
    )

    # 3D D3d-symmetric generator (C3 around [111] + inversion).
    lat3 = _make_lattice(ImmutableDenseMatrix.eye(3), (4, 4, 4))
    k3 = brillouin_zone(lat3.dual)
    h3 = _make_hilbert(lat3, 3)

    raw0_3d = torch.from_numpy(
        rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    ).to(torch.complex128)
    raw0_3d = 0.2 * (raw0_3d + raw0_3d.mH)
    k0_3d = (raw0_3d + c3 @ raw0_3d @ c3.mH + (c3 @ c3) @ raw0_3d @ (c3 @ c3).mH) / 3.0

    seed_3d = torch.from_numpy(rng.normal(size=(3, 3))).to(torch.complex128) * 0.15
    seed_3d = 0.5 * (seed_3d + seed_3d.mH)
    bx = seed_3d
    by = c3 @ bx @ c3.mH
    bz = c3 @ by @ c3.mH
    bonds_3d = {
        (1, 0, 0): bx,
        (0, 1, 0): by,
        (0, 0, 1): bz,
        (-1, 0, 0): bx.mH,
        (0, -1, 0): by.mH,
        (0, 0, -1): bz.mH,
    }
    k_tilde_3d = _fourier_hermitian(k3, h3, k0_3d, bonds_3d)
    u_exact_3d = cayley_unitary(k_tilde_3d, alpha=1j)

    b0_3d = Tensor(data=eye2 - 1j * k0_3d, dims=(h3, h3))
    b_deltas_3d = {
        d: Tensor(data=-1j * m, dims=(h3, h3)) for d, m in bonds_3d.items()
    }
    kernel_3d = bond_svd_to_kernel(
        b0_3d,
        b_deltas_3d,
        alpha=1j,
        sym_groups=[
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            ((-1, 0, 0), (0, -1, 0), (0, 0, -1)),
        ],
    )
    u_schur_3d = schur_complement(kernel_3d, k3)

    assert torch.max(torch.abs(u_schur_3d.data - u_exact_3d.data)).item() < 1e-13
    eye_batch_3d = eye2.unsqueeze(0).expand_as(u_schur_3d.data)
    assert (
        torch.max(
            torch.abs(u_schur_3d.data.mH @ u_schur_3d.data - eye_batch_3d)
        ).item()
        < 1e-13
    )


def test_compose_gaussian_kernels_exact() -> None:
    rng = np.random.default_rng(7)
    lat = _make_lattice(ImmutableDenseMatrix.eye(2), (5, 5))
    k_space = brillouin_zone(lat.dual)
    h = _make_hilbert(lat, 2)
    eye = torch.eye(2, dtype=torch.complex128)

    def _random_kernel(seed_scale: float) -> GaussianKernel:
        k0 = torch.from_numpy(
            rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        ).to(torch.complex128)
        k0 = 0.2 * (k0 + k0.mH)
        bx = (
            torch.from_numpy(
                rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            ).to(torch.complex128)
            * seed_scale
        )
        by = (
            torch.from_numpy(
                rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            ).to(torch.complex128)
            * seed_scale
        )
        b0 = Tensor(data=eye - 1j * k0, dims=(h, h))
        b_deltas = {
            (1, 0): Tensor(data=-1j * bx, dims=(h, h)),
            (-1, 0): Tensor(data=-1j * bx.mH, dims=(h, h)),
            (0, 1): Tensor(data=-1j * by, dims=(h, h)),
            (0, -1): Tensor(data=-1j * by.mH, dims=(h, h)),
        }
        return bond_svd_to_kernel(b0, b_deltas, alpha=1j)

    ka = _random_kernel(0.15)
    kb = _random_kernel(0.12)
    kab = compose_gaussian_kernels(ka, kb)

    ua = schur_complement(ka, k_space)
    ub = schur_complement(kb, k_space)
    uab = schur_complement(kab, k_space)
    expected = ua @ ub

    assert torch.max(torch.abs(uab.data - expected.data)).item() < 1e-13


def test_compose_gaussian_kernels_permuted_inner_space() -> None:
    rng = np.random.default_rng(17)
    lat = _make_lattice(ImmutableDenseMatrix.eye(2), (4, 4))
    k_space = brillouin_zone(lat.dual)
    h = _make_hilbert(lat, 3)
    h_perm = HilbertSpace.new(reversed(list(h)))
    eye3 = torch.eye(3, dtype=torch.complex128)

    def _rand_hermitian() -> torch.Tensor:
        m = torch.from_numpy(
            rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        ).to(torch.complex128)
        return 0.15 * (m + m.mH)

    def _rand_mat() -> torch.Tensor:
        return (
            torch.from_numpy(
                rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
            ).to(torch.complex128)
            * 0.1
        )

    bx_a = _rand_mat()
    ka = bond_svd_to_kernel(
        Tensor(data=eye3 - 1j * _rand_hermitian(), dims=(h, h)),
        {
            (1, 0): Tensor(data=-1j * bx_a, dims=(h, h)),
            (-1, 0): Tensor(data=-1j * bx_a.mH, dims=(h, h)),
        },
        alpha=1j,
    )

    by_b = _rand_mat()
    kb_perm = bond_svd_to_kernel(
        Tensor(data=eye3 - 1j * _rand_hermitian(), dims=(h_perm, h_perm)),
        {
            (0, 1): Tensor(data=-1j * by_b, dims=(h_perm, h_perm)),
            (0, -1): Tensor(data=-1j * by_b.mH, dims=(h_perm, h_perm)),
        },
        alpha=1j,
    )

    kab = compose_gaussian_kernels(ka, kb_perm)
    uab = schur_complement(kab, k_space)
    expected = schur_complement(ka, k_space) @ schur_complement(kb_perm, k_space)

    assert uab.dims == expected.dims
    assert torch.max(torch.abs(uab.data - expected.data)).item() < 1e-13


def test_block_gaussian_kernel_2d_and_3d_matches_bandfold() -> None:
    rng = np.random.default_rng(99)

    # 2D 2x2 supercell (and non-diagonal shear supercell)
    lat2 = _make_lattice(ImmutableDenseMatrix.eye(2), (6, 6))
    k2 = brillouin_zone(lat2.dual)
    h2 = _make_hilbert(lat2, 2)
    eye2 = torch.eye(2, dtype=torch.complex128)
    k0_2 = torch.tensor([[0.2, 0.1j], [-0.1j, -0.2]], dtype=torch.complex128)
    bx_2 = torch.from_numpy(
        rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ).to(torch.complex128) * 0.15
    by_2 = torch.from_numpy(
        rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ).to(torch.complex128) * 0.15
    kernel_2d = bond_svd_to_kernel(
        Tensor(data=eye2 - 1j * k0_2, dims=(h2, h2)),
        {
            (1, 0): Tensor(data=-1j * bx_2, dims=(h2, h2)),
            (-1, 0): Tensor(data=-1j * bx_2.mH, dims=(h2, h2)),
            (0, 1): Tensor(data=-1j * by_2, dims=(h2, h2)),
            (0, -1): Tensor(data=-1j * by_2.mH, dims=(h2, h2)),
        },
        alpha=1j,
    )
    u_fine_2d = schur_complement(kernel_2d, k2)

    for m_mat in ([[2, 0], [0, 2]], [[1, 1], [-1, 1]]):
        t2 = BasisTransform(ImmutableDenseMatrix(m_mat))
        u_fold_2d = bandfold(t2, u_fine_2d)
        k2_coarse = u_fold_2d.dims[0]
        assert isinstance(k2_coarse, MomentumSpace)
        blocked_2d = block_gaussian_kernel(kernel_2d, m_mat)
        u_block_2d = schur_complement(blocked_2d, k2_coarse)
        assert (
            torch.max(torch.abs(u_block_2d.data - u_fold_2d.data)).item() < 1e-13
        )

    # 3D 2x2x2 supercell
    lat3 = _make_lattice(ImmutableDenseMatrix.eye(3), (4, 4, 4))
    k3 = brillouin_zone(lat3.dual)
    h3 = _make_hilbert(lat3, 2)
    bx_3 = torch.from_numpy(
        rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ).to(torch.complex128) * 0.1
    by_3 = torch.from_numpy(
        rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ).to(torch.complex128) * 0.1
    bz_3 = torch.from_numpy(
        rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ).to(torch.complex128) * 0.1
    kernel_3d = bond_svd_to_kernel(
        Tensor(data=eye2 - 1j * k0_2, dims=(h3, h3)),
        {
            (1, 0, 0): Tensor(data=-1j * bx_3, dims=(h3, h3)),
            (-1, 0, 0): Tensor(data=-1j * bx_3.mH, dims=(h3, h3)),
            (0, 1, 0): Tensor(data=-1j * by_3, dims=(h3, h3)),
            (0, -1, 0): Tensor(data=-1j * by_3.mH, dims=(h3, h3)),
            (0, 0, 1): Tensor(data=-1j * bz_3, dims=(h3, h3)),
            (0, 0, -1): Tensor(data=-1j * bz_3.mH, dims=(h3, h3)),
        },
        alpha=1j,
    )
    u_fine_3d = schur_complement(kernel_3d, k3)
    m3 = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    u_fold_3d = bandfold(BasisTransform(ImmutableDenseMatrix(m3)), u_fine_3d)
    k3_coarse = u_fold_3d.dims[0]
    assert isinstance(k3_coarse, MomentumSpace)
    blocked_3d = block_gaussian_kernel(kernel_3d, m3)
    u_block_3d = schur_complement(blocked_3d, k3_coarse)
    assert torch.max(torch.abs(u_block_3d.data - u_fold_3d.data)).item() < 1e-13


def test_pade_fallback_near_minus_one() -> None:
    # Construct a Hermitian H with eigenvalues near pi, so exp(i H) has
    # eigenvalues near -1 and Cayley generator V -> -I is singular.
    lat = _make_lattice(ImmutableDenseMatrix.eye(1), (4,))
    h_space = _make_hilbert(lat, 3)
    rng = np.random.default_rng(42)
    q_raw = torch.from_numpy(
        rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    ).to(torch.complex128)
    vec, _ = torch.linalg.qr(q_raw)
    eigvals = torch.tensor([np.pi - 1e-4, -np.pi + 2e-4, 0.7], dtype=torch.float64)
    h_mat = vec @ torch.diag(eigvals.to(torch.complex128)) @ vec.mH
    h_tensor = Tensor(data=h_mat, dims=(h_space, h_space))

    u_exact = torch.linalg.matrix_exp(1j * h_mat)
    _, sigma_min = cayley_generator(Tensor(data=u_exact, dims=(h_space, h_space)))
    assert sigma_min < 1e-3

    alphas = pade_unitary_roots(order=10)
    assert len(alphas) == 10
    assert all(a.imag > 0.0 for a in alphas)

    u_pade = torch.eye(3, dtype=torch.complex128)
    for alpha_q in alphas:
        factor = cayley_unitary(h_tensor, alpha=alpha_q)
        u_pade = u_pade @ factor.data

    assert torch.max(torch.abs(u_pade - u_exact)).item() < 1e-13
    assert (
        torch.max(
            torch.abs(u_pade.mH @ u_pade - torch.eye(3, dtype=torch.complex128))
        ).item()
        < 1e-13
    )


def test_gaussian_kernel_to_fock_rdm_cross_check() -> None:
    # 2-orbital, 2-virtual-mode (4-mode total) kernel.
    lat = _make_lattice(ImmutableDenseMatrix.eye(1), (4,))
    k_space = brillouin_zone(lat.dual)
    h = _make_hilbert(lat, 2)
    eye2 = torch.eye(2, dtype=torch.complex128)

    k0 = torch.tensor([[0.15, 0.08j], [-0.08j, -0.15]], dtype=torch.complex128)
    b_plus = torch.tensor([[0.1, 0.05], [0.0, 0.0]], dtype=torch.complex128)
    kernel = bond_svd_to_kernel(
        Tensor(data=eye2 - 1j * k0, dims=(h, h)),
        {
            (1,): Tensor(data=-1j * b_plus, dims=(h, h)),
            (-1,): Tensor(data=-1j * b_plus.mH, dims=(h, h)),
        },
        alpha=1j,
    )
    assert sum(kernel.bond_ranks) == 2

    # 1. Verify Fock blocks on a 4-mode unitary kernel (exact U(1) Slater minor).
    rng = np.random.default_rng(77)
    raw_u = torch.from_numpy(
        rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    ).to(torch.complex128)
    u4, _ = torch.linalg.qr(raw_u)
    s2 = IndexSpace.linear(2)
    u_kernel = GaussianKernel(
        Q_cc=Tensor(data=u4[:2, :2], dims=(h, h)),
        Q_cv=Tensor(data=u4[:2, 2:], dims=(h, s2)),
        Q_vc=Tensor(data=u4[2:, :2], dims=(s2, h)),
        Q_vv=Tensor(data=u4[2:, 2:], dims=(s2, s2)),
        bond_deltas=((1,), (-1,)),
        bond_ranks=(1, 1),
    )
    fock_u = gaussian_kernel_to_fock(u_kernel)
    # 2-particle sector: prepare |psi_0> = c_0^\dagger c_1^\dagger |0> (index 0)
    combos_2 = list(combinations(range(4), 2))
    psi_fock = fock_u[2][:, 0]  # U_Fock |0, 1>
    rho_fock = torch.zeros((4, 4), dtype=torch.complex128)
    for idx_bra, bra in enumerate(combos_2):
        for idx_ket, ket in enumerate(combos_2):
            amp = psi_fock[idx_bra].conj() * psi_fock[idx_ket]
            for pos_i, i in enumerate(bra):
                rem_bra = bra[:pos_i] + bra[pos_i + 1 :]
                for pos_j, j in enumerate(ket):
                    rem_ket = ket[:pos_j] + ket[pos_j + 1 :]
                    if rem_bra == rem_ket:
                        sign = (-1) ** (pos_i + pos_j)
                        rho_fock[i, j] += sign * amp

    p0_4 = torch.diag(torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.complex128))
    rho_expected_4 = u4 @ p0_4 @ u4.mH
    assert torch.max(torch.abs(rho_fock.T - rho_expected_4)).item() < 1e-12

    # 2. Cross-check 1-body density matrix after virtual-mode Schur contraction
    # against schur_complement(kernel, k_space) at 1-particle filling.
    fock_blocks = gaussian_kernel_to_fock(kernel)
    u_k = schur_complement(kernel, k_space)
    p0_2 = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.complex128))
    rho_schur_k = u_k.data @ p0_2.unsqueeze(0) @ u_k.data.mH

    # From fock_blocks[1] (= Q_loc), contract virtual modes with Lambda(k)
    k_frac = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    deltas = np.asarray(kernel.bond_deltas, dtype=np.float64)
    phases = torch.from_numpy(np.exp(-2j * np.pi * (k_frac @ deltas.T))).to(
        torch.complex128
    )
    q_1 = fock_blocks[1]
    q_cc_1, q_cv_1 = q_1[:2, :2], q_1[:2, 2:]
    q_vc_1, q_vv_1 = q_1[2:, :2], q_1[2:, 2:]
    v_k = torch.linalg.solve(
        q_vv_1.unsqueeze(0) + torch.diag_embed(phases),
        q_vc_1.unsqueeze(0).expand(len(k_space), 2, 2),
    )
    u_from_fock1 = q_cc_1.unsqueeze(0) - torch.matmul(q_cv_1.unsqueeze(0), v_k)
    rho_from_fock1 = u_from_fock1 @ p0_2.unsqueeze(0) @ u_from_fock1.mH
    assert torch.max(torch.abs(rho_from_fock1 - rho_schur_k)).item() < 1e-12


def test_winding_onsite_fidelity_and_autograd() -> None:
    # Winding number in 2D: diag(exp(i 2pi k_x), exp(-i 2*2pi k_y))
    lat = _make_lattice(ImmutableDenseMatrix.eye(2), (8, 8))
    k_space = brillouin_zone(lat.dual)
    h = _make_hilbert(lat, 2)
    k_frac = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    w_data = torch.zeros((len(k_space), 2, 2), dtype=torch.complex128)
    w_data[:, 0, 0] = torch.from_numpy(np.exp(2j * np.pi * k_frac[:, 0]))
    w_data[:, 1, 1] = torch.from_numpy(np.exp(-4j * np.pi * k_frac[:, 1]))
    w_k = Tensor(data=w_data, dims=(k_space, h, h))

    assert unitary_winding(w_k) == (1, -2)

    # factor_onsite_unitary: K(k) = K1 * cos(2pi k_x) has zero mean and
    # positive-definite mean of cayley_unitary(K(k)), so polar factor is u_onsite.
    u_onsite = torch.tensor(
        [[0.0, 1.0], [1j, 0.0]], dtype=torch.complex128
    )
    k1 = torch.tensor([[0.1, 0.05], [0.05, -0.1]], dtype=torch.complex128)
    cos_kx = torch.from_numpy(np.cos(2.0 * np.pi * k_frac[:, 0])).to(
        torch.complex128
    )
    k_odd = Tensor(
        data=cos_kx[:, None, None] * k1.unsqueeze(0),
        dims=(k_space, h, h),
    )
    w_fact = Tensor(
        data=u_onsite.unsqueeze(0) @ cayley_unitary(k_odd).data,
        dims=(k_space, h, h),
    )
    u0_est, w_tilde = factor_onsite_unitary(w_fact)
    assert torch.max(torch.abs(u0_est.data - u_onsite)).item() < 1e-12
    assert (
        torch.max(
            torch.abs(u0_est.data @ w_tilde.data - w_fact.data)
        ).item()
        < 1e-13
    )

    # slater_fidelity
    p_exact = Tensor(
        data=torch.diag(torch.tensor([1.0, 0.0], dtype=torch.complex128))
        .unsqueeze(0)
        .expand(len(k_space), 2, 2)
        .clone(),
        dims=(k_space, h, h),
    )
    assert abs(slater_fidelity(p_exact, p_exact) - 1.0) < 1e-13

    # Autograd through cayley_unitary
    k_param = torch.tensor(
        [[0.2, 0.1j], [-0.1j, -0.2]], dtype=torch.complex128, requires_grad=True
    )
    u_grad = cayley_unitary(Tensor(data=k_param, dims=(h, h)))
    loss = torch.real(torch.sum(u_grad.data * u_grad.data.conj()))
    loss.backward()
    assert k_param.grad is not None

    # Strict complex128 check
    bad = Tensor(
        data=torch.eye(2, dtype=torch.complex64), dims=(h, h)
    )
    with pytest.raises(TypeError, match="complex128"):
        cayley_unitary(bad)
