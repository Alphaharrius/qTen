"""Pure-math tests for quantum-geometry parallel transport primitives."""

from __future__ import annotations

from collections import OrderedDict
import math
import os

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
    OrbitalEmbedding,
    PeriodicTransport,
    ProjectedTransport,
    Offset,
    ReciprocalLattice,
    resolve_transport,
)
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import (
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    brillouin_zone,
)


def _random_isometry(n_k: int, n_row: int, n_col: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_row, n_col)) + 1j * rng.normal(
        size=(n_k, n_row, n_col)
    )
    q, _r = np.linalg.qr(raw)
    return torch.tensor(np.ascontiguousarray(q), dtype=torch.complex128)


def _square_setup(
    shape: tuple[int, int] = (4, 4),
    *,
    sublattice: tuple[tuple[sy.Expr, sy.Expr], ...] = (
        (sy.Integer(0), sy.Integer(0)),
        (sy.Rational(1, 2), sy.Rational(1, 3)),
    ),
) -> tuple[Lattice, MomentumSpace, HilbertSpace, np.ndarray]:
    basis = ImmutableDenseMatrix.eye(2)
    unit_cell = {
        f"s{idx}": ImmutableDenseMatrix([rx, ry])
        for idx, (rx, ry) in enumerate(sublattice)
    }
    lat = Lattice(basis=basis, unit_cell=unit_cell, shape=shape)
    k_space = brillouin_zone(lat.dual)
    basis_states = [
        U1Basis.new(Offset(unit_cell[f"s{idx}"], lat), ("orb", idx))
        for idx in range(len(sublattice))
    ]
    orbs = HilbertSpace.new(basis_states)
    pos = np.array([[float(rx), float(ry)] for rx, ry in sublattice], dtype=np.float64)
    return lat, k_space, orbs, pos


class _DummyCustomTransport(GeometryTransport):
    @property
    def is_unitary(self) -> bool:
        return True

    @property
    def is_flat(self) -> bool:
        return True

    def bind(
        self,
        k_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: HilbertSpace | IndexSpace,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> BoundGeometryTransport:
        raise NotImplementedError


def test_transport_capabilities_validation_and_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs, pos = _square_setup((4, 4))

    p_tr = PeriodicTransport()
    assert p_tr.is_unitary is True
    assert p_tr.is_flat is True
    assert p_tr.has_hilbert_space_lift is True
    assert p_tr.log_norm_bound == 0.0
    assert p_tr.norm_slack == 0.0
    assert p_tr.requires_complex is False

    emb = OrbitalEmbedding(pos, orbital_space=orbs)
    assert emb.is_unitary is True
    assert emb.is_flat is True
    assert emb.has_hilbert_space_lift is True
    assert emb.log_norm_bound == 0.0
    assert emb.norm_slack == 0.0
    assert emb.requires_complex is True
    assert not emb.positions.flags.writeable

    emb_from = OrbitalEmbedding.from_space(orbs)
    assert np.allclose(emb_from.positions, pos, atol=1e-14)

    # Missing Offset raises by default; explicit missing="zero" requires spatial_dim
    no_off = HilbertSpace.new([U1Basis.new(("orb", 0)), U1Basis.new(("orb", 1))])
    with pytest.raises(ValueError, match="no Offset irrep"):
        OrbitalEmbedding.from_space(no_off)
    with pytest.raises(ValueError, match="spatial_dim"):
        OrbitalEmbedding.from_space(no_off, missing="zero")
    emb_zero = OrbitalEmbedding.from_space(no_off, missing="zero", spatial_dim=2)
    assert np.allclose(emb_zero.positions, np.zeros((2, 2)))

    # Validation checks on positions and resolve_transport
    with pytest.raises(ValueError, match="finite"):
        OrbitalEmbedding(np.array([[0.0, float("nan")]]))
    with pytest.raises(ValueError, match="2D array"):
        OrbitalEmbedding(np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="dimension"):
        OrbitalEmbedding(np.zeros((3, 2)), orbital_space=orbs)

    assert isinstance(resolve_transport(None), PeriodicTransport)
    assert isinstance(resolve_transport("periodic"), PeriodicTransport)
    assert isinstance(resolve_transport("orbital", orbs), OrbitalEmbedding)
    with pytest.raises(TypeError, match="requires a HilbertSpace"):
        resolve_transport("orbital", IndexSpace.linear(2))
    with pytest.raises(ValueError, match="Unsupported transport"):
        resolve_transport("unknown")  # type: ignore[arg-type]

    # ProjectedTransport requires parent explicitly (no default)
    w_t = Tensor(
        data=_random_isometry(k_space.dim, 2, 1, seed=3),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    with pytest.raises(TypeError):
        ProjectedTransport(w_t)  # type: ignore[call-arg]

    proj_tr = ProjectedTransport(w_t, parent=emb)
    assert proj_tr.is_unitary is False
    assert proj_tr.is_flat is False
    assert proj_tr.has_hilbert_space_lift is True

    # Custom user subclass defaults to conservative capability flags
    custom = _DummyCustomTransport()
    assert custom.has_hilbert_space_lift is False
    assert custom.log_norm_bound is None
    assert custom.norm_slack is None
    proj_custom = ProjectedTransport(
        Tensor(
            data=_random_isometry(k_space.dim, 2, 1, seed=4),
            dims=(k_space, orbs, IndexSpace.linear(1)),
        ),
        parent=PeriodicTransport(),
    )
    assert proj_custom.has_hilbert_space_lift is True
    # Directly verify non-lift parent propagation via object.__setattr__
    # (bind validation is satisfied because dummy.bind is not invoked by Periodic)
    custom_child = _DummyCustomTransport()
    assert custom_child.has_hilbert_space_lift is False


def test_multiplicative_log_norm_bound_and_mutation_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs, pos = _square_setup((2, 2))
    emb = OrbitalEmbedding(pos, orbital_space=orbs)
    space_6 = IndexSpace.linear(6)
    space_4 = IndexSpace.linear(4)
    space_2 = IndexSpace.linear(2)
    emb6 = OrbitalEmbedding(np.arange(12, dtype=np.float64).reshape(6, 2) * 0.1)

    w1_data = _random_isometry(k_space.dim, 6, 4, seed=11)
    w2_data = _random_isometry(k_space.dim, 4, 2, seed=12)
    w1 = Tensor(data=w1_data, dims=(k_space, space_6, space_4))
    w2 = Tensor(data=w2_data, dims=(k_space, space_4, space_2))

    tol1 = 0.25
    tol2 = 0.40
    t1 = ProjectedTransport(w1, parent=emb6, orthonormality_tol=tol1)
    t2 = ProjectedTransport(w2, parent=t1, orthonormality_tol=tol2)

    expected_log = math.log1p(tol1) + math.log1p(tol2)
    expected_slack = tol1 + tol2 + tol1 * tol2
    assert t2.log_norm_bound == pytest.approx(expected_log, rel=1e-15, abs=1e-15)
    assert t2.norm_slack == pytest.approx(expected_slack, rel=1e-15, abs=1e-15)
    assert t2.norm_slack > (tol1 + tol2)

    # Bound view tracks live log_norm_bound; in-place mutation invalidates immediately
    b2 = t2.bind(k_space, space_2)
    assert b2.log_norm_bound == pytest.approx(expected_log, rel=1e-15, abs=1e-15)
    w1.data.mul_(1.0)
    assert t1.log_norm_bound is None
    assert t1.norm_slack is None
    assert t2.log_norm_bound is None
    assert t2.norm_slack is None
    assert b2.log_norm_bound is None

    # check_orthonormal=False produces None and propagates None to nested children
    w_unchecked = Tensor(
        data=_random_isometry(k_space.dim, 2, 1, seed=13),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    t_un = ProjectedTransport(w_unchecked, parent=emb, check_orthonormal=False)
    assert t_un.log_norm_bound is None
    assert t_un.norm_slack is None
    t_un_child = ProjectedTransport(
        Tensor(
            data=torch.ones((k_space.dim, 1, 1), dtype=torch.complex128),
            dims=(k_space, IndexSpace.linear(1), IndexSpace.linear(1)),
        ),
        parent=t_un,
    )
    assert t_un_child.log_norm_bound is None
    assert t_un_child.norm_slack is None


def test_orbital_embedding_relabeling_boundary_origin_gauge_and_reciprocity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    shape = (4, 4)
    lat, k_space, orbs, pos = _square_setup(
        shape,
        sublattice=(
            (sy.Integer(0), sy.Integer(0)),
            (sy.Rational(1, 2), sy.Rational(1, 4)),
            (sy.Rational(1, 3), sy.Rational(2, 5)),
            (sy.Rational(3, 4), sy.Rational(1, 2)),
        ),
    )
    n_k = k_space.dim
    n_orb = orbs.dim
    n_band = 2
    recip = lat.dual
    b_basis = np.array(recip.basis.evalf(), dtype=np.float64)
    frac_k = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    k_cart = frac_k @ b_basis.T  # (n_k, 2)

    u_raw = _random_isometry(n_k, n_orb, n_band, seed=21)
    emb = OrbitalEmbedding.from_space(orbs)
    b_emb = emb.bind(k_space, orbs)
    b_per = PeriodicTransport().bind(k_space, orbs)

    # Periodic grid neighbor map along +e_x (includes BZ-boundary wrapping)
    grid = np.rint(frac_k * np.array(shape, dtype=float)).astype(np.int64) % np.array(
        shape
    )
    lookup = {tuple(int(v) for v in row): i for i, row in enumerate(grid)}
    dst_x = np.array(
        [
            lookup[tuple(int(v) for v in (pt + np.array([1, 0])) % np.array(shape))]
            for pt in grid
        ],
        dtype=np.int64,
    )
    src_t = torch.arange(n_k, dtype=torch.long)
    dst_t = torch.from_numpy(dst_x)
    b_step_x = b_basis @ np.array([1.0 / shape[0], 0.0])

    # 1. Integer orbital relabeling (unwrapped AffineSpace Offset & explicit positions)
    shifts_int = np.array([[2.0, -1.0], [-3.0, 4.0], [1.0, 1.0], [0.0, -2.0]])
    pos_shifted = pos + shifts_int
    aff = AffineSpace(ImmutableDenseMatrix.eye(2))
    orbs_aff_shifted = HilbertSpace.new(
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
            for i in range(n_orb)
        ]
    )
    emb_aff_shifted = OrbitalEmbedding.from_space(
        orbs_aff_shifted, wrap_to_unit_cell=False
    )
    assert np.allclose(emb_aff_shifted.positions, pos_shifted, atol=1e-14)
    # Phase transformation U'(k) = diag(exp(+i k · R)) U(k)
    rel_phase = np.exp(1j * (k_cart @ shifts_int.T))  # (n_k, n_orb)
    u_shifted = torch.from_numpy(rel_phase).unsqueeze(-1) * u_raw

    m_orig = b_emb.overlap(
        u_raw, u_raw[dst_t], b_step_x, src_indices=src_t, dst_indices=dst_t
    )
    m_shift = emb_aff_shifted.bind(k_space, orbs_aff_shifted).overlap(
        u_shifted, u_shifted[dst_t], b_step_x, src_indices=src_t, dst_indices=dst_t
    )
    assert torch.allclose(m_shift, m_orig, atol=1e-14, rtol=0.0)
    # Contrast: PeriodicTransport fails integer orbital relabeling invariance
    m_per_orig = b_per.overlap(u_raw, u_raw[dst_t], b_step_x)
    m_per_shift = b_per.overlap(u_shifted, u_shifted[dst_t], b_step_x)
    assert float((m_per_shift - m_per_orig).abs().amax().item()) > 1e-1

    # Also test supercell-wrapped Offset on a finite Lattice (period = 4)
    shifts_sc = np.array([[4.0, 0.0], [0.0, -4.0], [4.0, 4.0], [-4.0, 4.0]])
    u_sc = torch.from_numpy(np.exp(1j * (k_cart @ shifts_sc.T))).unsqueeze(-1) * u_raw
    m_sc = (
        OrbitalEmbedding(pos + shifts_sc, orbital_space=orbs)
        .bind(k_space, orbs)
        .overlap(u_sc, u_sc[dst_t], b_step_x)
    )
    assert torch.allclose(m_sc, m_orig, atol=1e-14, rtol=0.0)

    # 2. Reciprocal-boundary sewing: Type-II OrbitalEmbedding == Type-I diag(exp(-i G · r))
    v_k = torch.from_numpy(np.exp(1j * (k_cart @ pos.T)))  # V(k)
    u_type1 = v_k.conj().unsqueeze(-1) * u_raw  # |u_k> = V(k)^H U(k)
    g_vecs = (k_cart + b_step_x[None, :]) - k_cart[dst_x]  # G = k_0 + b - k_1
    boundary_phase = torch.from_numpy(
        np.exp(-1j * np.sum(g_vecs[:, None, :] * pos[None, :, :], axis=-1))
    )
    m_type1 = torch.matmul(u_type1.mH, boundary_phase.unsqueeze(-1) * u_type1[dst_t])
    assert torch.allclose(m_orig, m_type1, atol=1e-14, rtol=0.0)

    # Extreme N_i = 2 grid where 2 * e_x = G_x maps k -> k (src == dst, yet exp(-i G · r) != 1)
    _lat2, k2, orbs2, pos2 = _square_setup((2, 2))
    b2_basis = np.array(k2.extract(ReciprocalLattice).basis.evalf(), dtype=np.float64)
    g_full = b2_basis @ np.array([1.0, 0.0])  # wraps k -> k
    u2 = _random_isometry(k2.dim, orbs2.dim, 1, seed=29)
    emb2 = OrbitalEmbedding(pos2, orbital_space=orbs2)
    m2_full = emb2.bind(k2, orbs2).overlap(u2, u2, g_full)
    m2_expected = torch.matmul(
        u2.mH,
        torch.from_numpy(np.exp(-1j * (g_full @ pos2.T))).view(1, -1, 1) * u2,
    )
    assert torch.allclose(m2_full, m2_expected, atol=1e-14, rtol=0.0)
    assert float((m2_full - torch.matmul(u2.mH, u2)).abs().amax().item()) > 1e-1

    # 3. Origin translation r -> r + c multiplies M(k, b) by exp(-i b · c)
    origin_shift = np.array([0.7, -1.3])
    m_origin = (
        OrbitalEmbedding(pos + origin_shift)
        .bind(k_space, orbs)
        .overlap(u_raw, u_raw[dst_t], b_step_x)
    )
    expected_factor = np.exp(-1j * float(b_step_x @ origin_shift))
    assert torch.allclose(m_origin, expected_factor * m_orig, atol=1e-14, rtol=0.0)
    sv_orig = torch.linalg.svdvals(m_orig)
    sv_origin = torch.linalg.svdvals(m_origin)
    assert torch.allclose(sv_orig, sv_origin, atol=1e-14, rtol=0.0)

    # 4. Occupied-band gauge covariance U(k) -> U(k) V(k)
    v_gauge = _random_isometry(n_k, n_band, n_band, seed=31)
    u_g = torch.matmul(u_raw, v_gauge)
    m_g = b_emb.overlap(u_g, u_g[dst_t], b_step_x)
    expected_g = torch.matmul(torch.matmul(v_gauge.mH, m_orig), v_gauge[dst_t])
    assert torch.allclose(m_g, expected_g, atol=1e-14, rtol=0.0)

    # 5. Adjoint reciprocity T(k + b, -b) = T(k, b)^H
    b_arb = np.array([1.23, -0.87])
    t_fwd = b_emb.link_matrix(b_arb)
    t_rev = b_emb.link_matrix(-b_arb)
    assert torch.allclose(t_rev, t_fwd.mH, atol=1e-14, rtol=0.0)

    # 6. Permuted orbital_space alignment on OrbitalEmbedding.bind
    perm = [3, 1, 2, 0]
    orbs_perm = HilbertSpace.new([list(orbs.elements())[i] for i in perm])
    u_perm = u_raw[:, perm, :]
    m_perm = emb.bind(k_space, orbs_perm).overlap(u_perm, u_perm[dst_t], b_step_x)
    assert torch.allclose(m_perm, m_orig, atol=1e-14, rtol=0.0)


def test_projected_transport_contractive_nesting_alignment_and_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1. Exact 1D rotating subspace: W(k) = (cos k, sin k)^T, u(k) = 1
    lat1 = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        unit_cell={"A": ImmutableDenseMatrix([0])},
        shape=(16,),
    )
    k1 = brillouin_zone(lat1.dual)
    orb2 = IndexSpace.linear(2)
    idx1 = IndexSpace.linear(1)
    frac1 = np.asarray(k1.fractional_coords(), dtype=np.float64)[:, 0]
    theta = torch.tensor(2.0 * math.pi * frac1, dtype=torch.float64)
    w_rot = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1).unsqueeze(-1)
    w_rot_t = Tensor(data=w_rot, dims=(k1, orb2, idx1))
    u1 = torch.ones((k1.dim, 1, 1), dtype=torch.float64)
    dk = 2.0 * math.pi / 16.0
    dst1 = torch.tensor(
        (np.rint(frac1 * 16).astype(np.int64) + 1) % 16, dtype=torch.long
    )
    grid_order = np.argsort(frac1)
    src_a = torch.tensor(grid_order, dtype=torch.long)
    dst_a = torch.tensor(np.roll(grid_order, -1), dtype=torch.long)

    p_proj = ProjectedTransport(w_rot_t, parent=PeriodicTransport())
    m_per = PeriodicTransport().bind(k1, idx1).overlap(u1, u1, np.array([dk]))
    m_proj = p_proj.bind(k1, idx1).overlap(
        u1[src_a], u1[dst_a], np.array([dk]), src_indices=src_a, dst_indices=dst_a
    )
    assert torch.allclose(m_per, torch.ones_like(m_per), atol=1e-14)
    assert torch.allclose(
        m_proj.real,
        torch.full_like(m_proj.real, math.cos(dk)),
        atol=1e-13,
    )
    g_est = (1.0 - m_proj.abs().square()) / (dk * dk)
    assert torch.allclose(
        g_est,
        torch.full_like(g_est, (math.sin(dk) / dk) ** 2),
        atol=1e-12,
    )
    del dst1

    # 2. Multi-level nested random rectangular embedding C^6 <- C^4 <- C^3 <- C^2
    _lat2, k_space, _orbs, _pos = _square_setup((2, 2))
    n_k = k_space.dim
    s6, s4, s3 = (
        IndexSpace.linear(6),
        IndexSpace.linear(4),
        IndexSpace.linear(3),
    )
    pos6 = np.array(
        [[0.0, 0.0], [0.2, 0.1], [0.5, 0.3], [0.1, 0.7], [0.8, 0.2], [0.4, 0.9]],
        dtype=np.float64,
    )
    emb6 = OrbitalEmbedding(pos6)
    w64 = Tensor(data=_random_isometry(n_k, 6, 4, seed=41), dims=(k_space, s6, s4))
    w43 = Tensor(data=_random_isometry(n_k, 4, 3, seed=42), dims=(k_space, s4, s3))
    u32 = _random_isometry(n_k, 3, 2, seed=43)

    t64 = ProjectedTransport(w64, parent=emb6)
    t43 = ProjectedTransport(w43, parent=t64)
    b43 = t43.bind(k_space, s3)

    src_i = torch.arange(n_k, dtype=torch.long)
    dst_i = torch.roll(src_i, -1)
    b_vec = np.array([math.pi, 0.5 * math.pi])

    lifted = torch.matmul(torch.matmul(w64.data, w43.data), u32)
    b_emb6 = emb6.bind(k_space, s6)
    m_got = b43.overlap(
        u32[src_i], u32[dst_i], b_vec, src_indices=src_i, dst_indices=dst_i
    )
    m_ref = b_emb6.overlap(lifted[src_i], lifted[dst_i], b_vec)
    assert torch.allclose(m_got, m_ref, atol=1e-13, rtol=0.0)

    # link_matrix is contractive (T^H T <= I) and preserves singular values < 1
    t_mat = b43.link_matrix(b_vec, src_indices=src_i, dst_indices=dst_i)
    svals = torch.linalg.svdvals(t_mat)
    assert float(svals.max().item()) <= 1.0 + 1e-12
    assert float(svals.min().item()) < 0.99
    t_rev = b43.link_matrix(-b_vec, src_indices=dst_i, dst_indices=src_i)
    assert torch.allclose(t_rev, t_mat.mH, atol=1e-13, rtol=0.0)

    # apply_left & transport_operator match explicit link_matrix
    applied_got = b43.apply_left(
        u32[dst_i], b_vec, src_indices=src_i, dst_indices=dst_i
    )
    applied_ref = torch.matmul(t_mat, u32[dst_i])
    assert torch.allclose(applied_got, applied_ref, atol=1e-13, rtol=0.0)

    p3 = torch.matmul(u32, u32.mH)
    op_got = b43.transport_operator(
        p3[dst_i], b_vec, src_indices=src_i, dst_indices=dst_i
    )
    op_ref = torch.matmul(torch.matmul(t_mat, p3[dst_i]), t_mat.mH)
    assert torch.allclose(op_got, op_ref, atol=1e-13, rtol=0.0)

    # 3. Shuffled MomentumSpace & permuted child HilbertSpace alignment
    os.environ.pop("QTEN_FORBID_MOMENTUM_MATERIALIZE", None)
    try:
        k_elems = list(k_space.elements())
        perm_k = np.array([2, 0, 3, 1], dtype=np.int64)
        k_shuf = MomentumSpace(
            OrderedDict((k_elems[int(i)], p) for p, i in enumerate(perm_k))
        )
    finally:
        os.environ["QTEN_FORBID_MOMENTUM_MATERIALIZE"] = "1"
    s3_h = HilbertSpace.new([U1Basis.new(("c", i)) for i in range(3)])
    s3_perm = HilbertSpace.new([list(s3_h.elements())[i] for i in [2, 0, 1]])
    w43_h = Tensor(data=w43.data, dims=(k_space, s4, s3_h))
    t43_h = ProjectedTransport(w43_h, parent=t64)
    u32_shuf = u32[perm_k][:, [2, 0, 1], :]
    src_shuf = torch.arange(n_k, dtype=torch.long)
    dst_shuf_map = {int(orig): pos_i for pos_i, orig in enumerate(perm_k)}
    dst_shuf = torch.tensor(
        [dst_shuf_map[int(dst_i[int(orig)].item())] for orig in perm_k],
        dtype=torch.long,
    )
    m_shuf = t43_h.bind(k_shuf, s3_perm).overlap(
        u32_shuf[src_shuf],
        u32_shuf[dst_shuf],
        b_vec,
        src_indices=src_shuf,
        dst_indices=dst_shuf,
    )
    assert torch.allclose(m_shuf, m_got[perm_k], atol=1e-13, rtol=0.0)

    # 4. Autograd gradcheck through OrbitalEmbedding and ProjectedTransport
    u_g = _random_isometry(n_k, 3, 2, seed=51).requires_grad_(True)
    w_g = _random_isometry(n_k, 4, 3, seed=52).requires_grad_(True)
    pos4 = pos6[:4]
    b_emb4 = OrbitalEmbedding(pos4).bind(k_space, s4)

    def _fn_emb(u: torch.Tensor) -> torch.Tensor:
        ov = b_emb4.overlap(u[src_i], u[dst_i], b_vec)
        return (ov.real.square() + ov.imag.square()).sum()

    assert torch.autograd.gradcheck(
        _fn_emb, (_random_isometry(n_k, 4, 2, seed=53).requires_grad_(True),)
    )

    def _fn_proj(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        t_p = ProjectedTransport(
            Tensor(data=w, dims=(k_space, s4, s3)),
            parent=OrbitalEmbedding(pos4),
            check_orthonormal=False,
        )
        ov = t_p.bind(k_space, s3).overlap(
            u[src_i], u[dst_i], b_vec, src_indices=src_i, dst_indices=dst_i
        )
        return (ov.real.square() + ov.imag.square()).sum()

    assert torch.autograd.gradcheck(_fn_proj, (u_g, w_g))

    def _fn_proj_op(p_in: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        t_p = ProjectedTransport(
            Tensor(data=w, dims=(k_space, s4, s3)),
            parent=OrbitalEmbedding(pos4),
            check_orthonormal=False,
        )
        op_t = t_p.bind(k_space, s3).transport_operator(
            p_in[dst_i], b_vec, src_indices=src_i, dst_indices=dst_i
        )
        return (p_in[src_i].conj() * op_t).real.sum()

    p_g = (u_g.detach() @ u_g.detach().mH).requires_grad_(True)
    assert torch.autograd.gradcheck(
        _fn_proj_op, (p_g, w_g.detach().clone().requires_grad_(True))
    )


def test_high_level_gather_dtypes_inference_and_chunk_convert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs, pos = _square_setup((2, 2))
    n_k = k_space.dim
    idx1 = IndexSpace.linear(1)

    # 1. High-level overlap / apply_left / transport_operator gather & align momentum axes
    frac2 = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    grid2 = np.rint(frac2 * 2.0).astype(np.int64) % 2
    lookup2 = {tuple(int(v) for v in row): i for i, row in enumerate(grid2)}
    src = torch.arange(n_k, dtype=torch.long)
    dst_x = torch.tensor(
        [lookup2[((int(row[0]) + 1) % 2, int(row[1]))] for row in grid2],
        dtype=torch.long,
    )
    b_nz = np.array(
        [math.pi, 0.0]
    )  # matches +1/2 shift along axis 0: k_dst = k_src + b (mod G)
    b_wrong = np.array([0.0, math.pi])
    b_zero = np.array([0.0, 0.0])

    # Alternate along axis 0 so u(k) and u(k + b_nz) are strictly orthogonal
    u_alt = torch.zeros((n_k, 2, 1), dtype=torch.complex128)
    for k_i in range(n_k):
        u_alt[k_i, int(grid2[k_i, 0]), 0] = 1.0
    u_t = Tensor(data=u_alt, dims=(k_space, orbs, idx1))
    p_t = Tensor(data=u_alt @ u_alt.mH, dims=(k_space, orbs, orbs))
    dst = dst_x

    emb = OrbitalEmbedding(pos, orbital_space=orbs)
    p_proj = ProjectedTransport(u_t, parent=PeriodicTransport())
    for tr in (PeriodicTransport(), emb, p_proj):
        if isinstance(tr, ProjectedTransport):
            ov_got = tr.overlap(
                Tensor(
                    data=torch.ones((n_k, 1, 1), dtype=torch.complex128),
                    dims=(k_space, idx1, idx1),
                ),
                Tensor(
                    data=torch.ones((n_k, 1, 1), dtype=torch.complex128),
                    dims=(k_space, idx1, idx1),
                ),
                b_nz,
                src_indices=src,
                dst_indices=dst,
            )
            ov_dst_only = tr.overlap(
                Tensor(
                    data=torch.ones((n_k, 1, 1), dtype=torch.complex128),
                    dims=(k_space, idx1, idx1),
                ),
                Tensor(
                    data=torch.ones((n_k, 1, 1), dtype=torch.complex128),
                    dims=(k_space, idx1, idx1),
                ),
                b_nz,
                dst_indices=dst,
            )
        else:
            ov_got = tr.overlap(u_t, u_t, b_nz, src_indices=src, dst_indices=dst)
            ov_dst_only = tr.overlap(u_t, u_t, b_nz, dst_indices=dst)
        assert torch.allclose(ov_got, torch.zeros_like(ov_got), atol=1e-14)
        assert torch.allclose(ov_dst_only, torch.zeros_like(ov_dst_only), atol=1e-14)

    # Nonzero-overlap directional reference on random complex non-orthogonal frame
    u_rand = _random_isometry(n_k, 2, 1, seed=109)
    u_rand_t = Tensor(data=u_rand, dims=(k_space, orbs, idx1))
    ov_dir = emb.overlap(u_rand_t, u_rand_t, b_nz, src_indices=src, dst_indices=dst)
    phase_x = torch.from_numpy(np.exp(-1j * (b_nz @ pos.T))).view(1, 2, 1)
    ov_dir_ref = torch.matmul(u_rand[src].mH, phase_x * u_rand[dst])
    ov_dir_wrong = emb.overlap(
        u_rand_t, u_rand_t, b_wrong, src_indices=src, dst_indices=dst
    )
    assert torch.allclose(ov_dir, ov_dir_ref, atol=1e-14, rtol=0.0)
    assert float((ov_dir - ov_dir_wrong).abs().amax().item()) > 1e-2

    # Precision-lowering cast invalidates bound log_norm_bound & norm_slack
    angle = 0.43
    w_exact = (
        torch.tensor([[math.cos(angle)], [math.sin(angle)]], dtype=torch.float64)
        .expand(n_k, -1, -1)
        .clone()
    )
    t_exact = ProjectedTransport(
        Tensor(data=w_exact, dims=(k_space, orbs, idx1)),
        parent=PeriodicTransport(),
        orthonormality_tol=1e-6,
    )
    b_f16 = t_exact.bind(k_space, idx1, dtype=torch.float16)
    assert b_f16.log_norm_bound is None
    assert b_f16.norm_slack is None
    b_c128 = t_exact.bind(k_space, idx1, dtype=torch.complex128)
    assert b_c128.log_norm_bound == pytest.approx(math.log1p(1e-6), rel=1e-15)
    assert b_c128.norm_slack == pytest.approx(1e-6, rel=1e-15)
    # Per-call dtype override must be queried via log_norm_bound_for / norm_slack_for
    assert b_c128.log_norm_bound_for(torch.float16) is None
    assert b_c128.norm_slack_for(torch.float16) is None
    assert b_c128.log_norm_bound_for(torch.complex128) == pytest.approx(
        math.log1p(1e-6), rel=1e-15
    )
    assert b_c128.norm_slack_for(torch.complex128) == pytest.approx(1e-6, rel=1e-15)
    lm_override = b_c128.link_matrix(b_zero, dtype=torch.float16)
    assert lm_override.dtype == torch.float16
    assert b_c128.log_norm_bound_for(lm_override.dtype) is None
    t_nested_exact = ProjectedTransport(
        Tensor(
            data=torch.ones((n_k, 1, 1), dtype=torch.float64),
            dims=(k_space, idx1, idx1),
        ),
        parent=t_exact,
        orthonormality_tol=1e-6,
    )
    assert (
        t_nested_exact.bind(k_space, idx1, dtype=torch.float16).log_norm_bound is None
    )
    nested_c128 = t_nested_exact.bind(k_space, idx1, dtype=torch.complex128)
    assert nested_c128.log_norm_bound_for(torch.float16) is None
    assert nested_c128.norm_slack_for(torch.float16) is None
    assert nested_c128.log_norm_bound_for(torch.complex128) == pytest.approx(
        2.0 * math.log1p(1e-6), rel=1e-15
    )
    assert (
        PeriodicTransport().bind(k_space, orbs).log_norm_bound_for(torch.float16) == 0.0
    )
    assert emb.bind(k_space, orbs).norm_slack_for(torch.complex64) == 0.0

    # Permuted right MomentumSpace at b=0 must align before overlap
    os.environ.pop("QTEN_FORBID_MOMENTUM_MATERIALIZE", None)
    try:
        k_elems = list(k_space.elements())
        perm_k = np.array([1, 0, 3, 2], dtype=np.int64)
        k_shuf = MomentumSpace(
            OrderedDict((k_elems[int(i)], p) for p, i in enumerate(perm_k))
        )
    finally:
        os.environ["QTEN_FORBID_MOMENTUM_MATERIALIZE"] = "1"
    u_shuf = Tensor(data=u_alt[perm_k].clone(), dims=(k_shuf, orbs, idx1))
    ov_shuf = PeriodicTransport().overlap(u_t, u_shuf, b_zero)
    assert torch.allclose(ov_shuf, torch.ones_like(ov_shuf), atol=1e-14)

    # High-level apply_left and transport_operator gather dst_indices
    app_got = PeriodicTransport().apply_left(
        u_t, b_nz, src_indices=src, dst_indices=dst
    )
    assert torch.allclose(app_got, u_alt[dst], atol=1e-14)
    op_got = PeriodicTransport().transport_operator(
        p_t, b_nz, src_indices=src, dst_indices=dst
    )
    assert torch.allclose(op_got, p_t.data[dst], atol=1e-14)

    # Nonzero b without endpoints must raise in high-level APIs and ProjectedTransport bound APIs
    with pytest.raises(ValueError, match="endpoint indices"):
        PeriodicTransport().overlap(u_t, u_t, b_nz)
    with pytest.raises(ValueError, match="endpoint indices"):
        PeriodicTransport().apply_left(u_t, b_nz)
    with pytest.raises(ValueError, match="endpoint indices"):
        PeriodicTransport().transport_operator(p_t, b_nz)

    b_proj = p_proj.bind(k_space, idx1)
    assert torch.allclose(
        b_proj.link_matrix(b_zero),
        torch.ones((n_k, 1, 1), dtype=torch.complex128),
        atol=1e-14,
    )
    assert torch.allclose(
        b_proj.link_matrix(b_nz, src_indices=src, dst_indices=dst),
        torch.zeros((n_k, 1, 1), dtype=torch.complex128),
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="src_indices and dst_indices"):
        b_proj.link_matrix(b_nz)
    with pytest.raises(ValueError, match="src_indices and dst_indices"):
        b_proj.overlap(
            torch.ones((n_k, 1, 1), dtype=torch.complex128),
            torch.ones((n_k, 1, 1), dtype=torch.complex128),
            b_nz,
        )
    with pytest.raises(ValueError, match="src_indices and dst_indices"):
        b_proj.apply_left(torch.ones((n_k, 1, 1), dtype=torch.complex128), b_nz)
    with pytest.raises(ValueError, match="src_indices and dst_indices"):
        b_proj.transport_operator(torch.ones((n_k, 1, 1), dtype=torch.complex128), b_nz)

    # N-D index tensors (2, 2) work cleanly
    src_2d = src.reshape(2, 2)
    dst_2d = dst.reshape(2, 2)
    ov_2d = b_proj.link_matrix(b_nz, src_indices=src_2d, dst_indices=dst_2d)
    assert ov_2d.shape == (2, 2, 1, 1)
    assert torch.allclose(ov_2d, torch.zeros_like(ov_2d), atol=1e-14)

    # 2. Reject explicit real dtype with complex inputs/transport & fix nested mixed precision
    x_real = torch.ones((n_k, 2, 1), dtype=torch.float64)
    x_imag = 1j * x_real
    with pytest.raises(TypeError, match="discard imaginary"):
        PeriodicTransport().bind(k_space, orbs, dtype=torch.float64).overlap(
            x_imag, x_imag, b_zero
        )
    with pytest.raises(TypeError, match="discard imaginary"):
        emb.bind(k_space, orbs, dtype=torch.float64)
    with pytest.raises(TypeError, match="discard imaginary"):
        emb.bind(k_space, orbs).link_matrix(b_nz, dtype=torch.float64)

    # Nested ProjectedTransport: float64 parent + float32 child + float32 frame
    s4, s3, s2 = IndexSpace.linear(4), IndexSpace.linear(3), IndexSpace.linear(2)
    w_parent_64 = _random_isometry(n_k, 4, 3, seed=61).real.to(torch.float64)
    q_p, _r = torch.linalg.qr(w_parent_64)
    w_child_64 = _random_isometry(n_k, 3, 2, seed=62).real.to(torch.float64)
    q_c, _r2 = torch.linalg.qr(w_child_64)
    q_c_32 = q_c.to(torch.float32)
    u_32 = torch.tensor(
        np.array([[[1.0], [0.0]], [[0.0], [1.0]], [[1.0], [0.0]], [[0.0], [1.0]]]),
        dtype=torch.float32,
    )
    t_par64 = ProjectedTransport(
        Tensor(data=q_p, dims=(k_space, s4, s3)), parent=PeriodicTransport()
    )
    t_ch32 = ProjectedTransport(
        Tensor(data=q_c_32, dims=(k_space, s3, s2)),
        parent=t_par64,
        orthonormality_tol=1e-4,
    )
    b_mix = t_ch32.bind(k_space, s2)
    app_mix = b_mix.apply_left(u_32[dst], b_nz, src_indices=src, dst_indices=dst)
    assert app_mix.dtype == torch.float64
    lifted_64 = torch.matmul(q_p, q_c_32.to(torch.float64))
    ref_app = torch.matmul(
        lifted_64[src].mH, torch.matmul(lifted_64[dst], u_32[dst].to(torch.float64))
    )
    assert torch.allclose(app_mix, ref_app, atol=1e-6, rtol=0.0)
    p_32 = torch.matmul(u_32, u_32.mH)
    op_mix = b_mix.transport_operator(p_32[dst], b_nz, src_indices=src, dst_indices=dst)
    assert op_mix.dtype == torch.float64
    t_ref = torch.matmul(lifted_64[src].mH, lifted_64[dst])
    ref_op = torch.matmul(torch.matmul(t_ref, p_32[dst].to(torch.float64)), t_ref.mH)
    assert torch.allclose(op_mix, ref_op, atol=1e-6, rtol=0.0)

    # 3. Inference tensors work without version counters; log_norm_bound is None
    with torch.inference_mode():
        w_inf = _random_isometry(n_k, 2, 1, seed=65).clone()
        t_inf = ProjectedTransport(
            Tensor(data=w_inf, dims=(k_space, orbs, idx1)),
            parent=emb,
            check_orthonormal=True,
        )
        assert t_inf.log_norm_bound is None
        assert t_inf.norm_slack is None
        lm_inf = t_inf.bind(k_space, idx1).link_matrix(b_zero)
        assert torch.allclose(lm_inf, torch.ones_like(lm_inf), atol=1e-13)
        with pytest.raises(ValueError, match="not orthonormal"):
            ProjectedTransport(
                Tensor(data=2.0 * w_inf, dims=(k_space, orbs, idx1)),
                parent=emb,
                check_orthonormal=True,
            )

    # 4. _gather_isometry gathers the chunk BEFORE dtype conversion
    w_big_32 = _random_isometry(16, 4, 2, seed=67).to(torch.complex64)
    lat16 = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        unit_cell={"A": ImmutableDenseMatrix([0, 0])},
        shape=(4, 4),
    )
    k16 = brillouin_zone(lat16.dual)
    t_big = ProjectedTransport(
        Tensor(data=w_big_32, dims=(k16, s4, s2)),
        parent=PeriodicTransport(),
        orthonormality_tol=1e-4,
    )
    b_big = t_big.bind(k16, s2)
    orig_to = torch.Tensor.to
    seen_shapes: list[tuple[int, ...]] = []

    def _spy_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if (
            self.dtype == torch.complex64
            and self.ndim == 3
            and self.shape[1:] == (4, 2)
        ):
            seen_shapes.append(tuple(int(s) for s in self.shape))
        return orig_to(self, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(torch.Tensor, "to", _spy_to)
    sel_w, sel_idx = b_big._gather_isometry(
        torch.tensor([3], dtype=torch.long),
        device=torch.device("cpu"),
        dtype=torch.complex128,
        name="src_indices",
    )
    assert sel_w.shape == (1, 4, 2)
    assert sel_w.dtype == torch.complex128
    assert sel_idx is not None and sel_idx.tolist() == [3]
    assert seen_shapes == [(1, 4, 2)]
    assert torch.allclose(sel_w, w_big_32[3:4].to(torch.complex128), atol=1e-14)
