"""Pure-math tests for transport-aware FHS Chern, slice Chern, QGT, metric, and curvature."""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

from qten.geometries import (
    AffineSpace,
    BoundGeometryTransport,
    GeometryTransport,
    Lattice,
    Offset,
    OrbitalEmbedding,
    PeriodicBoundary,
    PeriodicTransport,
    ProjectedTransport,
)
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import (
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    brillouin_zone,
)
from qten.topology import (
    berry_curvature,
    chern_number,
    frame_berry_curvature,
    frame_chern_number,
    frame_fubini_study_metric,
    frame_quantum_geometric_tensor,
    fubini_study_metric,
    quantum_geometric_tensor,
    slice_chern_numbers,
)


def _random_isometry(n_k: int, n_row: int, n_col: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_row, n_col)) + 1j * rng.normal(
        size=(n_k, n_row, n_col)
    )
    q, _r = np.linalg.qr(raw)
    return torch.tensor(np.ascontiguousarray(q), dtype=torch.complex128)


def _two_band_chern_ham(
    shape: tuple[int, int],
    *,
    mass: float = -1.0,
    sublattice: tuple[tuple[sy.Expr, sy.Expr], ...] = (
        (sy.Integer(0), sy.Integer(0)),
        (sy.Rational(1, 2), sy.Rational(1, 3)),
    ),
    boundary: ImmutableDenseMatrix | None = None,
) -> tuple[Tensor, Lattice, MomentumSpace, HilbertSpace, np.ndarray]:
    b_mat = ImmutableDenseMatrix.diag(*shape) if boundary is None else boundary
    unit_cell = {
        f"s{i}": ImmutableDenseMatrix([rx, ry]) for i, (rx, ry) in enumerate(sublattice)
    }
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(b_mat),
        unit_cell=unit_cell,
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [
            U1Basis.new(Offset(unit_cell[f"s{i}"], lat), ("orb", i))
            for i in range(len(sublattice))
        ]
    )
    coords = torch.tensor(np.asarray(k_space.fractional_coords(), dtype=np.float64))
    kx = 2.0 * math.pi * coords[:, 0]
    ky = 2.0 * math.pi * coords[:, 1]
    dx = torch.sin(kx)
    dy = torch.sin(ky)
    dz = mass + torch.cos(kx) + torch.cos(ky)
    h = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
    h[:, 0, 0] = dz
    h[:, 1, 1] = -dz
    h[:, 0, 1] = dx - 1j * dy
    h[:, 1, 0] = dx + 1j * dy
    pos = np.array([[float(rx), float(ry)] for rx, ry in sublattice], dtype=np.float64)
    return Tensor(data=h, dims=(k_space, orb, orb)), lat, k_space, orb, pos


def _explicit_lifted_qgt_fd(
    psi_canon: torch.Tensor,
    grid_shape: tuple[int, ...],
    step_basis: np.ndarray,
    positions: np.ndarray | None,
) -> torch.Tensor:
    """Reference Type-I projector central-difference QGT in flat Cartesian coords."""
    d = len(grid_shape)
    n_k, n_orb, _n_band = psi_canon.shape
    canon = np.stack(np.unravel_index(np.arange(n_k), grid_shape), axis=1)
    lookup = {tuple(int(v) for v in row): i for i, row in enumerate(canon)}
    p0 = psi_canon @ psi_canon.mH
    dp_list: list[torch.Tensor] = []
    for axis in range(d):
        fwd_idx = []
        bwd_idx = []
        for row in canon:
            rp = list(row)
            rb = list(row)
            rp[axis] = (int(rp[axis]) + 1) % grid_shape[axis]
            rb[axis] = (int(rb[axis]) - 1) % grid_shape[axis]
            fwd_idx.append(lookup[tuple(int(v) for v in rp)])
            bwd_idx.append(lookup[tuple(int(v) for v in rb)])
        pf = p0[fwd_idx]
        pb = p0[bwd_idx]
        if positions is not None:
            b_vec = step_basis[:, axis]
            ep = torch.from_numpy(np.exp(-1j * (b_vec @ positions.T))).to(
                dtype=torch.complex128
            )
            pf = ep.view(1, n_orb, 1) * pf * ep.conj().view(1, 1, n_orb)
            pb = ep.conj().view(1, n_orb, 1) * pb * ep.view(1, 1, n_orb)
        dp_list.append(0.5 * (pf - pb))
    qgt = torch.empty((n_k, d, d), dtype=torch.complex128)
    for i in range(d):
        for j in range(d):
            qgt[:, i, j] = torch.einsum("kab,kbc,kca->k", p0, dp_list[i], dp_list[j])
    return qgt


class _NonLiftCustomTransport(GeometryTransport):
    @property
    def is_unitary(self) -> bool:
        return True

    @property
    def is_flat(self) -> bool:
        return False

    def bind(
        self,
        k_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: HilbertSpace | IndexSpace,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> BoundGeometryTransport:
        return PeriodicTransport().bind(
            k_space, orbital_space, device=device, dtype=dtype
        )


def test_integer_orbital_relabeling_invariance_vs_periodic_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    ham, lat, k_space, orb, pos = _two_band_chern_ham((16, 16), mass=-1.0)
    idx1 = IndexSpace.linear(1)
    _ev, vec = torch.linalg.eigh(ham.data)
    u0 = vec[:, :, :1]
    frame0 = Tensor(data=u0, dims=(k_space, orb, idx1))

    # Apply integer primitive-cell relabeling r_alpha -> r_alpha + R_alpha
    r_shifts = np.array([[0.0, 0.0], [1.0, 0.0]])
    recip_np = np.array(lat.dual.basis.evalf(), dtype=np.float64)
    k_cart = np.asarray(k_space.fractional_coords(), dtype=np.float64) @ recip_np.T
    rel_phase = torch.from_numpy(np.exp(1j * (k_cart @ r_shifts.T)))
    u1 = rel_phase.unsqueeze(-1) * u0
    h1 = rel_phase.unsqueeze(-1) * ham.data * rel_phase.conj().unsqueeze(-2)

    pos_shifted = pos + r_shifts
    aff = AffineSpace(ImmutableDenseMatrix.eye(2))
    orb_shifted = HilbertSpace.new(
        [
            U1Basis.new(
                Offset(
                    ImmutableDenseMatrix(
                        [
                            sy.Rational(str(pos_shifted[i, 0])),
                            sy.Rational(str(pos_shifted[i, 1])),
                        ]
                    ),
                    aff,
                ),
                ("orb", i),
            )
            for i in range(2)
        ]
    )
    ham1 = Tensor(data=h1, dims=(k_space, orb_shifted, orb_shifted))
    frame1 = Tensor(data=u1, dims=(k_space, orb_shifted, idx1))

    # Embedded transport preserves Chern, local flux, min_sv, QGT, metric, and curvature
    emb0 = OrbitalEmbedding(pos, orbital_space=orb)
    emb1 = OrbitalEmbedding.from_space(orb_shifted, wrap_to_unit_cell=False)

    fhs0 = chern_number(ham, n_occupied=1, method="fhs", transport=emb0)
    fhs1 = chern_number(ham1, n_occupied=1, method="fhs", transport=emb1)
    assert fhs0["nearest_integer"] == fhs1["nearest_integer"] == -1
    assert torch.allclose(fhs0["berry_flux"].data, fhs1["berry_flux"].data, atol=1e-13)

    ff0 = frame_chern_number(frame0, transport=emb0)
    ff1 = frame_chern_number(frame1, transport=emb1)
    assert ff0["nearest_integer"] == ff1["nearest_integer"] == -1
    assert torch.allclose(ff0["berry_flux"].data, ff1["berry_flux"].data, atol=1e-13)
    assert ff0["min_link_singular_value"] == pytest.approx(
        ff1["min_link_singular_value"], rel=1e-13, abs=1e-13
    )

    qgt0 = quantum_geometric_tensor(ham, 1, transport=emb0)
    qgt1 = quantum_geometric_tensor(ham1, 1, transport=emb1)
    assert torch.allclose(qgt0.data, qgt1.data, atol=1e-13)
    assert torch.allclose(
        fubini_study_metric(ham, 1, transport=emb0).data,
        fubini_study_metric(ham1, 1, transport=emb1).data,
        atol=1e-13,
    )
    assert torch.allclose(
        berry_curvature(ham, 1, transport=emb0).data,
        berry_curvature(ham1, 1, transport=emb1).data,
        atol=1e-13,
    )
    assert torch.allclose(
        frame_quantum_geometric_tensor(frame0, transport=emb0).data,
        frame_quantum_geometric_tensor(frame1, transport=emb1).data,
        atol=1e-13,
    )
    assert torch.allclose(
        frame_fubini_study_metric(frame0, transport=emb0).data,
        frame_fubini_study_metric(frame1, transport=emb1).data,
        atol=1e-13,
    )
    assert torch.allclose(
        frame_berry_curvature(frame0, transport=emb0).data,
        frame_berry_curvature(frame1, transport=emb1).data,
        atol=1e-13,
    )

    # Periodic transport exhibits significant local Berry flux and min_sv shift
    fp0 = frame_chern_number(frame0, transport="periodic")
    fp1 = frame_chern_number(frame1, transport="periodic")
    assert fp0["nearest_integer"] == fp1["nearest_integer"] == -1
    assert (
        float((fp0["berry_flux"].data - fp1["berry_flux"].data).abs().amax().item())
        > 1e-2
    )
    assert abs(fp0["min_link_singular_value"] - fp1["min_link_singular_value"]) > 1e-3


def test_gauge_origin_sheared_boundary_and_n2_extreme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    ham, lat, k_space, orb, pos = _two_band_chern_ham((8, 8), mass=-1.0)
    idx1 = IndexSpace.linear(1)
    _ev, vec = torch.linalg.eigh(ham.data)
    u0 = vec[:, :, :1]
    emb = OrbitalEmbedding(pos, orbital_space=orb)
    frame0 = Tensor(data=u0, dims=(k_space, orb, idx1))

    # 1. Gauge invariance under random k-dependent U(1)
    rng = np.random.default_rng(7)
    phases = torch.exp(
        1j * torch.tensor(rng.uniform(-math.pi, math.pi, size=(k_space.dim, 1, 1)))
    )
    frame_g = Tensor(data=u0 * phases, dims=(k_space, orb, idx1))
    for tr in (PeriodicTransport(), emb):
        assert torch.allclose(
            frame_chern_number(frame_g, transport=tr)["berry_flux"].data,
            frame_chern_number(frame0, transport=tr)["berry_flux"].data,
            atol=1e-13,
        )
        assert torch.allclose(
            frame_quantum_geometric_tensor(frame_g, transport=tr).data,
            frame_quantum_geometric_tensor(frame0, transport=tr).data,
            atol=1e-13,
        )

    # 2. Overall origin translation r -> r + c leaves invariants unchanged
    emb_shift = OrbitalEmbedding(pos + np.array([1.7, -0.9]), orbital_space=orb)
    res_o0 = frame_chern_number(frame0, transport=emb)
    res_o1 = frame_chern_number(frame0, transport=emb_shift)
    assert torch.allclose(
        res_o0["berry_flux"].data, res_o1["berry_flux"].data, atol=1e-13
    )
    assert res_o0["min_link_singular_value"] == pytest.approx(
        res_o1["min_link_singular_value"], rel=1e-13
    )
    assert torch.allclose(
        frame_quantum_geometric_tensor(frame0, transport=emb).data,
        frame_quantum_geometric_tensor(frame0, transport=emb_shift).data,
        atol=1e-13,
    )

    # 3. Sheared 2D boundary cell matches explicit Type-I boundary sewing with materialize forbidden
    ham_sh, lat_sh, k_sh, orb_sh, pos_sh = _two_band_chern_ham(
        (6, 6), boundary=ImmutableDenseMatrix([[6, 2], [0, 6]])
    )
    emb_sh = OrbitalEmbedding(pos_sh, orbital_space=orb_sh)
    fhs_sh_emb = chern_number(ham_sh, 1, method="fhs", transport=emb_sh)
    fhs_sh_per = chern_number(ham_sh, 1, method="fhs", transport="periodic")
    assert fhs_sh_emb["nearest_integer"] == -1
    assert fhs_sh_per["nearest_integer"] == -1
    assert (
        float(
            (fhs_sh_emb["berry_flux"].data - fhs_sh_per["berry_flux"].data)
            .abs()
            .amax()
            .item()
        )
        > 1e-3
    )

    # Explicit Type-I plaquette reference with diag(exp(-i G · r)) boundary sewing
    recip_sh = lat_sh.dual
    recip_b_sh = np.array(recip_sh.basis.evalf(), dtype=np.float64)
    b_dir_sh = np.array(lat_sh.boundaries.basis.evalf(), dtype=np.float64)
    step_sh = np.linalg.solve(b_dir_sh, recip_b_sh.T).T
    f_sh = np.asarray(k_sh.fractional_coords(), dtype=np.float64)
    k_cart_sh = f_sh @ recip_b_sh.T
    df_steps = np.linalg.solve(
        recip_b_sh, step_sh
    ).T  # (2, 2) rows are primitive steps in frac coords
    _ev_sh, vec_sh = torch.linalg.eigh(ham_sh.data)
    u_sh_t2 = vec_sh[:, :, :1]
    v_sh = torch.from_numpy(np.exp(1j * (k_cart_sh @ pos_sh.T))).to(
        dtype=torch.complex128
    )
    u_sh_t1 = v_sh.conj().unsqueeze(-1) * u_sh_t2

    def _quant(row: np.ndarray) -> tuple[int, int]:
        w = np.mod(row, 1.0)
        w = np.where(w >= 1.0 - 1e-9, 0.0, w)
        w = np.where(w <= 1e-9, 0.0, w)
        return (
            int(np.rint(w[0] * 1e9)) % 1_000_000_000,
            int(np.rint(w[1] * 1e9)) % 1_000_000_000,
        )

    k_lookup = {_quant(row): i for i, row in enumerate(f_sh)}
    nb_sh = []
    link_sh = []
    for axis in range(2):
        dst_idx = np.array(
            [k_lookup[_quant(row + df_steps[axis])] for row in f_sh], dtype=np.int64
        )
        nb_sh.append(dst_idx)
        g_vec = (k_cart_sh + step_sh[None, :, axis]) - k_cart_sh[dst_idx]
        sew = torch.from_numpy(
            np.exp(-1j * np.sum(g_vec[:, None, :] * pos_sh[None, :, :], axis=-1))
        ).to(dtype=torch.complex128)
        ov = (
            torch.matmul(u_sh_t1.mH, sew.unsqueeze(-1) * u_sh_t1[dst_idx])
            .squeeze(-1)
            .squeeze(-1)
        )
        link_sh.append(ov / ov.abs())
    plaq_sh_ref = (
        link_sh[0]
        * link_sh[1][nb_sh[0]]
        * link_sh[0][nb_sh[1]].conj()
        * link_sh[1].conj()
    )
    assert torch.allclose(
        fhs_sh_emb["berry_flux"].data, torch.angle(plaq_sh_ref), atol=1e-13, rtol=0.0
    )

    qgt_sh = quantum_geometric_tensor(ham_sh, 1, transport=emb_sh)
    assert torch.allclose(qgt_sh.data, qgt_sh.data.mH, atol=1e-13)
    assert bool((torch.linalg.eigvalsh(qgt_sh.data) >= -1e-12).all())
    del lat_sh, k_sh

    # 4. Extreme N_i = 2 grid QGT matches explicit projector finite difference
    _ham2, lat2, k2, orb2, pos2 = _two_band_chern_ham((2, 2), mass=-1.0)
    u2 = _random_isometry(k2.dim, 2, 1, seed=19)
    f2 = Tensor(data=u2, dims=(k2, orb2, idx1))
    emb2 = OrbitalEmbedding(pos2, orbital_space=orb2)
    step2 = np.array(lat2.dual.basis.evalf(), dtype=np.float64) / 2.0
    q2_got = frame_quantum_geometric_tensor(f2, transport=emb2)
    # Canonical ordering on (2, 2)
    coords2 = np.asarray(k2.fractional_coords(), dtype=np.float64)
    grid2 = np.rint(coords2 * 2.0).astype(np.int64) % 2
    flat2 = np.ravel_multi_index(np.ascontiguousarray(grid2.T), (2, 2))
    order2 = np.empty(4, dtype=np.int64)
    order2[flat2] = np.arange(4, dtype=np.int64)
    q2_ref = _explicit_lifted_qgt_fd(u2[order2], (2, 2), step2, pos2)
    assert torch.allclose(q2_got.data[order2], q2_ref, atol=1e-13)
    del lat


def test_projected_nested_qgt_psd_metric_curvature_and_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1. Multi-level nested random rectangular embedding C^6 <- C^4 <- C^3 <- C^2
    shape = (4, 4)
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    k_space = brillouin_zone(lat.dual)
    n_k = k_space.dim
    s6, s4, s3, s2 = (
        IndexSpace.linear(6),
        IndexSpace.linear(4),
        IndexSpace.linear(3),
        IndexSpace.linear(2),
    )
    pos6 = np.array(
        [[0.0, 0.0], [0.2, 0.1], [0.5, 0.3], [0.1, 0.7], [0.8, 0.2], [0.4, 0.9]],
        dtype=np.float64,
    )
    emb6 = OrbitalEmbedding(pos6)
    w64 = Tensor(data=_random_isometry(n_k, 6, 4, seed=41), dims=(k_space, s6, s4))
    w43 = Tensor(data=_random_isometry(n_k, 4, 3, seed=42), dims=(k_space, s4, s3))
    u32 = _random_isometry(n_k, 3, 2, seed=43)
    f32 = Tensor(data=u32, dims=(k_space, s3, s2))

    t64 = ProjectedTransport(w64, parent=emb6)
    t43 = ProjectedTransport(w43, parent=t64)
    lifted = Tensor(
        data=torch.matmul(torch.matmul(w64.data, w43.data), u32),
        dims=(k_space, s6, s2),
    )

    q_proj = frame_quantum_geometric_tensor(f32, transport=t43)
    q_lift = frame_quantum_geometric_tensor(lifted, transport=emb6)
    assert torch.allclose(q_proj.data, q_lift.data, atol=1e-13)
    assert torch.allclose(q_proj.data, q_proj.data.mH, atol=1e-13)
    assert bool((torch.linalg.eigvalsh(q_proj.data) >= -1e-13).all())

    g_proj = frame_fubini_study_metric(f32, transport=t43)
    om_proj = frame_berry_curvature(f32, transport=t43)
    assert torch.allclose(g_proj.data, q_proj.data.real, atol=1e-14)
    assert torch.allclose(om_proj.data, 2.0 * q_proj.data.imag, atol=1e-14)

    # Compare with explicit projector finite-difference reference
    coords = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    grid = np.rint(coords * 4.0).astype(np.int64) % 4
    flat = np.ravel_multi_index(np.ascontiguousarray(grid.T), shape)
    order = np.empty(n_k, dtype=np.int64)
    order[flat] = np.arange(n_k, dtype=np.int64)
    step_basis = np.array(lat.dual.basis.evalf(), dtype=np.float64) / 4.0
    q_fd_ref = _explicit_lifted_qgt_fd(lifted.data[order], shape, step_basis, pos6)
    assert torch.allclose(q_proj.data[order], q_fd_ref, atol=1e-13)

    # Frame Chern parity with lifted frame
    c_proj = frame_chern_number(f32, transport=t43)
    c_lift = frame_chern_number(lifted, transport=emb6)
    assert c_proj["chern"] == pytest.approx(c_lift["chern"], abs=1e-13)
    assert torch.allclose(
        c_proj["berry_flux"].data, c_lift["berry_flux"].data, atol=1e-13
    )

    # 2. 1D rotating subspace: W(k) = (cos k, sin k)^T, u(k) = 1
    lat1 = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        unit_cell={"A": ImmutableDenseMatrix([0])},
        shape=(16,),
    )
    k1 = brillouin_zone(lat1.dual)
    frac1 = np.asarray(k1.fractional_coords(), dtype=np.float64)[:, 0]
    th = torch.tensor(2.0 * math.pi * frac1, dtype=torch.float64)
    w_rot = Tensor(
        data=torch.stack((torch.cos(th), torch.sin(th)), dim=-1).unsqueeze(-1),
        dims=(k1, IndexSpace.linear(2), IndexSpace.linear(1)),
    )
    u1 = Tensor(
        data=torch.ones((k1.dim, 1, 1), dtype=torch.float64),
        dims=(k1, IndexSpace.linear(1), IndexSpace.linear(1)),
    )
    dk = 2.0 * math.pi / 16.0
    t_rot = ProjectedTransport(w_rot, parent=PeriodicTransport())
    assert torch.allclose(
        frame_fubini_study_metric(u1, transport="periodic", units="cartesian").data,
        torch.zeros((k1.dim, 1, 1), dtype=torch.float64),
        atol=1e-14,
    )
    g_qgt_1d = frame_fubini_study_metric(
        u1, transport=t_rot, units="cartesian", method="qgt"
    )
    g_ov_1d = frame_fubini_study_metric(
        u1, transport=t_rot, units="cartesian", method="overlap"
    )
    assert torch.allclose(
        g_qgt_1d.data,
        torch.full(
            (k1.dim, 1, 1), (math.sin(2.0 * dk) / (2.0 * dk)) ** 2, dtype=torch.float64
        ),
        atol=1e-12,
    )
    assert torch.allclose(
        g_ov_1d.data,
        torch.full((k1.dim, 1, 1), (math.sin(dk) / dk) ** 2, dtype=torch.float64),
        atol=1e-12,
    )

    # 3. Non-PSD finite-grid counterexample for method="overlap" vs PSD method="qgt"
    lat_c = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
        shape=(5, 5),
    )
    k_c = brillouin_zone(lat_c.dual)
    coords_c = np.asarray(k_c.fractional_coords(), dtype=np.float64)
    grid_c = np.rint(coords_c * 5.0).astype(np.int64) % 5
    u_c = torch.zeros((k_c.dim, 2, 1), dtype=torch.complex128)
    u_c[:, 0, 0] = 1.0
    k0_idx = -1
    for i, (gx, gy) in enumerate(grid_c):
        if (gx, gy) == (0, 0):
            k0_idx = i
        if (gx, gy) in ((1, 1), (4, 4)):
            u_c[i, 0, 0] = 0.0
            u_c[i, 1, 0] = 1.0
    f_c = Tensor(data=u_c, dims=(k_c, IndexSpace.linear(2), IndexSpace.linear(1)))
    g_ov_c = frame_fubini_study_metric(f_c, method="overlap")
    ev_ov = torch.linalg.eigvalsh(g_ov_c.data[k0_idx])
    assert torch.allclose(
        ev_ov, torch.tensor([-0.25, 0.25], dtype=torch.float64), atol=1e-13
    )
    g_qgt_c = frame_fubini_study_metric(f_c)  # default method="qgt"
    assert torch.allclose(
        g_qgt_c.data, frame_quantum_geometric_tensor(f_c).data.real, atol=1e-14
    )
    assert bool((torch.linalg.eigvalsh(g_qgt_c.data) >= -1e-13).all())

    # 4. Non-lift custom transport rejected by QGT/curvature/qgt-metric, allowed by overlap metric
    non_lift = _NonLiftCustomTransport()
    with pytest.raises(ValueError, match="has_hilbert_space_lift"):
        frame_quantum_geometric_tensor(f_c, transport=non_lift)
    with pytest.raises(ValueError, match="has_hilbert_space_lift"):
        frame_fubini_study_metric(f_c, transport=non_lift, method="qgt")
    with pytest.raises(ValueError, match="has_hilbert_space_lift"):
        frame_berry_curvature(f_c, transport=non_lift)
    g_nl = frame_fubini_study_metric(f_c, transport=non_lift, method="overlap")
    assert torch.allclose(g_nl.data, g_ov_c.data, atol=1e-14)


def test_slice_chern_transport_streaming_and_svd_fallback_without_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    shape = (4, 4, 4)
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={
            "A": ImmutableDenseMatrix([0, 0, 0]),
            "B": ImmutableDenseMatrix(
                [sy.Rational(1, 2), sy.Rational(1, 3), sy.Rational(1, 4)]
            ),
        },
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [
            U1Basis.new(Offset(ImmutableDenseMatrix([0, 0, 0]), lat), ("o", 0)),
            U1Basis.new(
                Offset(
                    ImmutableDenseMatrix(
                        [sy.Rational(1, 2), sy.Rational(1, 3), sy.Rational(1, 4)]
                    ),
                    lat,
                ),
                ("o", 1),
            ),
            U1Basis.new(Offset(ImmutableDenseMatrix([0, 0, 0]), lat), ("o", 2)),
            U1Basis.new(
                Offset(
                    ImmutableDenseMatrix(
                        [sy.Rational(1, 2), sy.Rational(1, 3), sy.Rational(1, 4)]
                    ),
                    lat,
                ),
                ("o", 3),
            ),
        ]
    )
    s2 = IndexSpace.linear(2)
    s1 = IndexSpace.linear(1)
    emb = OrbitalEmbedding.from_space(orb)
    w42 = Tensor(
        data=_random_isometry(k_space.dim, 4, 2, seed=91), dims=(k_space, orb, s2)
    )
    u21 = _random_isometry(k_space.dim, 2, 1, seed=92)
    f21 = Tensor(data=u21, dims=(k_space, s2, s1))
    lifted = Tensor(data=torch.matmul(w42.data, u21), dims=(k_space, orb, s1))

    t42 = ProjectedTransport(w42, parent=emb)
    res_lift = slice_chern_numbers(lifted, axis=2, transport=emb, chunk_slices=1)
    for chunk in (1, 3):
        res_p = slice_chern_numbers(f21, axis=2, transport=t42, chunk_slices=chunk)
        assert np.allclose(res_p["cherns"], res_lift["cherns"], atol=1e-13)
        assert torch.allclose(
            res_p["berry_flux"].data, res_lift["berry_flux"].data, atol=1e-13
        )
        assert np.allclose(
            res_p["min_link_singular_value"],
            res_lift["min_link_singular_value"],
            atol=1e-13,
        )

    # Unchecked & inference-mode ProjectedTransport (log_norm_bound=None) trigger full SVD fallback
    # and still accurately catch a singular link even when W has norm > 1.
    w_big = w42.data.clone()
    w_big = 2.0 * w_big
    t_unchecked = ProjectedTransport(
        Tensor(data=w_big, dims=(k_space, orb, s2)),
        parent=emb,
        check_orthonormal=False,
    )
    assert t_unchecked.log_norm_bound is None

    # Inject a single orthogonal link in slice kz = 1 on the lifted frame
    u_canon = u21[res_lift["canonical_order"]].reshape(4, 4, 4, 2, 1).clone()
    # Set u(1, 0, 1) orthogonal to (T_42(0,0,1 -> 1,0,1) u(0,0,1))
    order_t = torch.from_numpy(res_lift["canonical_order"]).reshape(4, 4, 4)
    k0_i = order_t[0, 0, 1]
    k1_i = order_t[1, 0, 1]
    step_x = np.array(lat.dual.basis.evalf(), dtype=np.float64)[:, 0] / 4.0
    t_link = t_unchecked.bind(k_space, s2).link_matrix(
        step_x, src_indices=k0_i.reshape(1), dst_indices=k1_i.reshape(1)
    )[0]
    v_tar = t_link.mH @ u_canon[0, 0, 1, :, 0]
    ortho = torch.tensor([-v_tar[1].conj(), v_tar[0].conj()], dtype=torch.complex128)
    ortho = ortho / torch.linalg.vector_norm(ortho)
    u_canon[1, 0, 1, :, 0] = ortho
    u_sing = torch.empty_like(u21)
    u_sing[res_lift["canonical_order"]] = u_canon.reshape(-1, 2, 1)
    f_sing = Tensor(data=u_sing, dims=(k_space, s2, s1))

    res_sing = slice_chern_numbers(
        f_sing, axis=2, transport=t_unchecked, on_singular="nan"
    )
    assert bool(res_sing["singular_slices"][1]) is True
    assert res_sing["min_link_singular_value"][1] < 1e-12
    assert res_sing["nearest_integers"][1] is None
    with pytest.raises(
        RuntimeError, match="Slice 1 along axis 2 has a singular overlap"
    ):
        slice_chern_numbers(f_sing, axis=2, transport=t_unchecked, on_singular="raise")

    with torch.inference_mode():
        t_inf = ProjectedTransport(
            Tensor(data=w42.data.clone(), dims=(k_space, orb, s2)),
            parent=emb,
            check_orthonormal=True,
        )
        assert t_inf.log_norm_bound is None
        res_inf = slice_chern_numbers(f21, axis=2, transport=t_inf, chunk_slices=2)
        assert np.allclose(res_inf["cherns"], res_lift["cherns"], atol=1e-13)


def test_lifted_gram_qgt_small_step_stability_and_no_dead_projectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    from qten.topology import chern as chern_mod

    assert "projectors" not in chern_mod._Grid.__dataclass_fields__
    assert not hasattr(chern_mod._Grid, "projectors")

    # 1. Analytic 1D 2-orbital constant frame at extreme cell sizes L in (1, 1e6, 1e8, 1e9)
    n_k_1d = 8
    pos_1d = np.array([[0.0], [1.0]], dtype=np.float64)
    idx1 = IndexSpace.linear(1)
    u_const = torch.tensor([[[1.0], [1.0]]], dtype=torch.complex128).expand(
        n_k_1d, -1, -1
    ).clone() / math.sqrt(2.0)
    for l_int in (1, 10**6, 10**8, 10**9):
        lat_1 = Lattice(
            basis=ImmutableDenseMatrix([[sy.Integer(l_int)]]),
            unit_cell={
                "A": ImmutableDenseMatrix([0]),
                "B": ImmutableDenseMatrix([sy.Rational(1, l_int)]),
            },
            shape=(n_k_1d,),
        )
        k_1 = brillouin_zone(lat_1.dual)
        orb_1 = HilbertSpace.new(
            [
                U1Basis.new(Offset(ImmutableDenseMatrix([0]), lat_1), ("orb", 0)),
                U1Basis.new(
                    Offset(ImmutableDenseMatrix([sy.Rational(1, l_int)]), lat_1),
                    ("orb", 1),
                ),
            ]
        )
        emb_1 = OrbitalEmbedding(pos_1d, orbital_space=orb_1)
        frame_1 = Tensor(data=u_const, dims=(k_1, orb_1, idx1))
        b_step = 2.0 * math.pi / (n_k_1d * float(l_int))
        expected = 0.25 * (math.sin(b_step) / b_step) ** 2
        g_1 = frame_fubini_study_metric(frame_1, transport=emb_1, units="cartesian")
        q_1 = frame_quantum_geometric_tensor(
            frame_1, transport=emb_1, units="cartesian"
        )
        assert np.allclose(g_1.data.numpy(), expected, rtol=1e-12, atol=0.0)
        assert np.allclose(q_1.data.real.numpy(), expected, rtol=1e-12, atol=0.0)
        if l_int >= 10**8:
            assert np.allclose(g_1.data.numpy(), 0.25, rtol=1e-12, atol=0.0)

    # 2. Constant projector + random U(2) gauge at L = 1e8 stays PSD and zero
    l_big = 10**8
    lat_big = Lattice(
        basis=ImmutableDenseMatrix.diag(sy.Integer(l_big), sy.Integer(l_big)),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={"A": ImmutableDenseMatrix([0, 0])},
    )
    k_big = brillouin_zone(lat_big.dual)
    s4 = IndexSpace.linear(4)
    s2 = IndexSpace.linear(2)
    base_u = (
        torch.eye(4, 2, dtype=torch.complex128).unsqueeze(0).expand(k_big.dim, -1, -1)
    )
    u_gauge = _random_isometry(k_big.dim, 2, 2, seed=202)
    frame_flat = Tensor(data=torch.matmul(base_u, u_gauge), dims=(k_big, s4, s2))
    q_flat = frame_quantum_geometric_tensor(
        frame_flat, transport="periodic", units="cartesian"
    )
    g_flat = q_flat.data.real
    assert float(torch.linalg.eigvalsh(q_flat.data).min().item()) >= -1e-12
    assert float(g_flat.abs().amax().item()) <= 1e-12


def test_slice_chern_noncubic_nested_all_axes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    shape = (3, 4, 5)
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"A": ImmutableDenseMatrix([0, 0, 0])},
    )
    k_space = brillouin_zone(lat.dual)
    s6, s4, s2 = IndexSpace.linear(6), IndexSpace.linear(4), IndexSpace.linear(2)
    pos6 = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.1, 0.3],
            [0.5, 0.3, 0.1],
            [0.1, 0.7, 0.4],
            [0.8, 0.2, 0.6],
            [0.4, 0.9, 0.2],
        ],
        dtype=np.float64,
    )
    emb6 = OrbitalEmbedding(pos6)
    w64 = Tensor(
        data=_random_isometry(k_space.dim, 6, 4, seed=301), dims=(k_space, s6, s4)
    )
    u42 = _random_isometry(k_space.dim, 4, 2, seed=302)
    f42 = Tensor(data=u42, dims=(k_space, s4, s2))
    lifted = Tensor(data=torch.matmul(w64.data, u42), dims=(k_space, s6, s2))
    t64 = ProjectedTransport(w64, parent=emb6)

    for axis in (0, 1, 2):
        res_p = slice_chern_numbers(f42, axis=axis, transport=t64, chunk_slices=2)
        res_l = slice_chern_numbers(lifted, axis=axis, transport=emb6, chunk_slices=2)
        assert res_p["grid_shape"] == shape
        assert res_p["plane_axes"] == ((axis + 1) % 3, (axis + 2) % 3)
        assert np.allclose(res_p["cherns"], res_l["cherns"], atol=1e-13, rtol=0.0)
        assert torch.allclose(
            res_p["berry_flux"].data, res_l["berry_flux"].data, atol=1e-13, rtol=0.0
        )
        assert np.allclose(
            res_p["min_link_singular_value"],
            res_l["min_link_singular_value"],
            atol=1e-13,
            rtol=0.0,
        )


def test_match_momentum_indices_rejects_duplicate_wrapped_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qten.geometries.transport as tr_mod

    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 1)),
    )
    recip = lat.dual
    k_src = MomentumSpace.from_rational_grid(
        recip, np.array([[0, 0], [1, 0]], dtype=np.int64), (2, 1)
    )
    k_dup = MomentumSpace.from_rational_grid(
        recip, np.array([[1, 0], [0, 0]], dtype=np.int64), (2, 1)
    )

    def _fake_extract(space: object) -> tuple[np.ndarray, object]:
        if space is k_dup:
            return np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64), recip
        return np.array([[0.0, 0.0], [0.5, 0.0]], dtype=np.float64), recip

    monkeypatch.setattr(tr_mod, "_extract_momentum_mesh", _fake_extract)
    with pytest.raises(ValueError, match="duplicate"):
        tr_mod._match_momentum_indices(k_src, k_dup)

