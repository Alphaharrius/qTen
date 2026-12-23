"""Tests for NeighborStencil, shortest_shell_neighbors, and gauge_invariant_spread."""

from __future__ import annotations

from collections import OrderedDict
import math
import os
import warnings

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

from qten.geometries import (
    AffineSpace,
    OrbitalEmbedding,
    PeriodicTransport,
    ProjectedTransport,
)
from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice, Offset
from qten.linalg.tensors import Tensor
from qten.pointgroups import pointgroup
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, MomentumSpace, brillouin_zone
from qten.wannier import (
    NeighborStencil,
    _orbital_positions,
    build_neighbor_stencil,
    gauge_invariant_spread,
    overlap_map,
    shortest_shell_neighbors,
    spread_and_gradient,
)


def _cubic_setup(
    shape: tuple[int, ...] = (4, 4, 4),
    *,
    distinct_offsets: bool = True,
) -> tuple[Lattice, MomentumSpace, HilbertSpace]:
    half = sy.Rational(1, 2)
    if len(shape) == 3:
        basis = ImmutableDenseMatrix.eye(3)
        unit_cell = (
            {
                "A": ImmutableDenseMatrix([0, 0, 0]),
                "B": ImmutableDenseMatrix([half, half, 0]),
            }
            if distinct_offsets
            else {"A": ImmutableDenseMatrix([0, 0, 0])}
        )
    elif len(shape) == 2:
        basis = ImmutableDenseMatrix.eye(2)
        unit_cell = (
            {
                "A": ImmutableDenseMatrix([0, 0]),
                "B": ImmutableDenseMatrix([half, 0]),
            }
            if distinct_offsets
            else {"A": ImmutableDenseMatrix([0, 0])}
        )
    else:
        basis = ImmutableDenseMatrix([[1]])
        unit_cell = {"A": ImmutableDenseMatrix([0])}

    lat = Lattice(basis=basis, unit_cell=unit_cell, shape=shape)
    k_space = brillouin_zone(lat.dual)
    if len(unit_cell) == 1:
        off_a = Offset(unit_cell["A"], lat)
        orbs = HilbertSpace.new(
            [U1Basis.new(off_a, ("orb", 0)), U1Basis.new(off_a, ("orb", 1))]
        )
    else:
        off_a = Offset(unit_cell["A"], lat)
        off_b = Offset(unit_cell["B"], lat)
        orbs = HilbertSpace.new(
            [
                U1Basis.new(off_a, ("orb", 0)),
                U1Basis.new(off_a, ("orb", 1)),
                U1Basis.new(off_b, ("orb", 0)),
                U1Basis.new(off_b, ("orb", 1)),
            ]
        )
    return lat, k_space, orbs


def _random_orthonormal_frame(
    n_k: int, n_orb: int, n_band: int, seed: int = 0
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_orb, n_band)) + 1j * rng.normal(
        size=(n_k, n_orb, n_band)
    )
    q, _r = np.linalg.qr(raw)
    return torch.tensor(np.ascontiguousarray(q), dtype=torch.complex128)


def test_neighbor_stencil_schemes_rank_anisotropy_and_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    for shape in ((6,), (4, 4), (3, 3, 3)):
        lat, k_space, orbs = _cubic_setup(shape)
        dim = len(shape)

        mv = build_neighbor_stencil(k_space, orbs, scheme="marzari_vanderbilt")
        assert isinstance(mv, NeighborStencil)
        assert mv.units == "length^2"
        assert mv.span_rank == dim
        assert np.allclose(mv.second_moment, np.eye(dim), atol=1e-11)
        assert mv.orbital_phases is not None
        assert mv.orbital_phases.shape == (mv.weights.shape[0], orbs.dim)
        assert not mv.weights.flags.writeable
        assert not mv.neighbors.flags.writeable

        ss = build_neighbor_stencil(
            k_space,
            orbs,
            scheme="shortest_shell",
            include_orbital_phase=False,
            require_full_rank=True,
        )
        assert ss.units == "dimensionless"
        assert ss.span_rank == dim
        assert ss.orbital_phases is None
        assert float(np.sum(ss.weights)) == pytest.approx(1.0, rel=1e-14)
        norms = np.linalg.norm(ss.b_vectors, axis=1)
        assert np.allclose(norms, norms[0], rtol=1e-6, atol=1e-12)

    # Non-uniform mesh B * diag(1 / N_i): (8, 4) with B = 2*pi*I_2 picks shortest (±1, 0) only -> rank 1
    b_iso = 2.0 * math.pi * np.eye(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b_vecs, weights, shifts = shortest_shell_neighbors(b_iso, (8, 4))
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert shifts.tolist() in ([[-1, 0], [1, 0]], [[1, 0], [-1, 0]])
    assert np.allclose(weights, np.array([0.5, 0.5]))

    # Anisotropic reciprocal cell B = diag(1, 10) must warn by default and raise when require_full_rank=True
    b_aniso = np.diag([1.0, 10.0])
    with pytest.warns(RuntimeWarning, match="rank 1 < 2"):
        _bv, _w, sh = shortest_shell_neighbors(b_aniso, (4, 4))
    assert sh.shape == (2, 2)
    with pytest.raises(ValueError, match="rank 1 < 2"):
        shortest_shell_neighbors(b_aniso, (4, 4), require_full_rank=True)

    # Tiny isotropic scale must still report full rank (scale invariance of span_rank)
    b_tiny, w_tiny, _s_tiny = shortest_shell_neighbors(
        1e-8 * np.eye(2), (4, 4), require_full_rank=True
    )
    assert b_tiny.shape == (4, 2) and float(w_tiny.sum()) == pytest.approx(1.0)

    # Sheared boundary cell must be rejected cleanly by build_neighbor_stencil
    lat_sheared = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[3, 1], [0, 3]])),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    with pytest.raises(ValueError, match="diagonal periodic"):
        build_neighbor_stencil(
            brillouin_zone(lat_sheared.dual), include_orbital_phase=False
        )

    with pytest.raises(ValueError, match="singular"):
        shortest_shell_neighbors(np.diag([1.0, 0.0]), (4, 4))
    with pytest.raises(ValueError, match="finite"):
        shortest_shell_neighbors(np.diag([1.0, float("nan")]), (4, 4))


def test_gauge_invariant_spread_equivalence_invariance_and_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat, k_space, orbs = _cubic_setup((3, 3, 3), distinct_offsets=True)
    n_k = k_space.dim
    n_orb = orbs.dim
    band_idx = IndexSpace.linear(2)

    u_raw = _random_orthonormal_frame(n_k, n_orb, 2, seed=17)
    frame = Tensor(data=u_raw, dims=(k_space, orbs, band_idx))
    proj = Tensor(data=u_raw @ u_raw.mH, dims=(k_space, orbs, orbs))

    # 1. Frame vs Projector equivalence & exact agreement with wannier.spread_and_gradient
    for scheme in ("marzari_vanderbilt", "shortest_shell"):
        for incl_phase in (True, False):
            st = build_neighbor_stencil(
                frame, scheme=scheme, include_orbital_phase=incl_phase
            )
            om_frame = gauge_invariant_spread(frame, stencil=st, input_kind="frame")
            om_proj = gauge_invariant_spread(
                proj, stencil=st, input_kind="projector", n_bands=2
            )
            om_proj_auto = gauge_invariant_spread(
                proj, stencil=st, input_kind="projector"
            )
            assert om_frame.dims == ()
            assert float(om_frame.data.item()) == pytest.approx(
                float(om_proj.data.item()), rel=1e-13, abs=1e-13
            )
            assert float(om_frame.data.item()) == pytest.approx(
                float(om_proj_auto.data.item()), rel=1e-13, abs=1e-13
            )
            om_chunk = gauge_invariant_spread(
                frame, stencil=st, input_kind="frame", chunk_k=7
            )
            assert float(om_chunk.data.item()) == pytest.approx(
                float(om_frame.data.item()), rel=1e-13, abs=1e-13
            )

    # Exact parity with legacy spread_and_gradient (with MV + orbital phases)
    st_mv = build_neighbor_stencil(
        frame, scheme="marzari_vanderbilt", include_orbital_phase=True
    )
    positions = _orbital_positions(orbs, lat)
    m0 = overlap_map(
        frame,
        np.array(st_mv.b_vectors, copy=True),
        positions,
        np.array(st_mv.neighbors, copy=True),
    )
    ident = Tensor(
        data=torch.eye(2, dtype=torch.complex128).expand(n_k, -1, -1).clone(),
        dims=(k_space, band_idx, band_idx),
    )
    _om, om_i_ref, _ctr, _grad = spread_and_gradient(
        ident,
        m0,
        Tensor(
            data=torch.tensor(np.array(st_mv.neighbors, copy=True)),
            dims=(IndexSpace.linear(st_mv.neighbors.shape[0]), k_space),
        ),
        Tensor(
            data=torch.tensor(np.array(st_mv.b_vectors, copy=True)),
            dims=(IndexSpace.linear(st_mv.b_vectors.shape[0]), IndexSpace.linear(3)),
        ),
        Tensor(
            data=torch.tensor(np.array(st_mv.weights, copy=True)),
            dims=(IndexSpace.linear(st_mv.weights.shape[0]),),
        ),
    )
    om_i_new = gauge_invariant_spread(frame, stencil=st_mv, input_kind="frame")
    assert float(om_i_new.data.item()) == pytest.approx(
        float(om_i_ref.data.item()), rel=1e-13, abs=1e-13
    )

    # 2. Orbital embedding matters numerically whenever sublattices differ
    om_with_emb = gauge_invariant_spread(frame, include_orbital_phase=True)
    om_no_emb = gauge_invariant_spread(frame, include_orbital_phase=False)
    assert abs(float(om_with_emb.data.item()) - float(om_no_emb.data.item())) > 1e-3

    # Whereas when all orbitals share the origin (0,0,0), both match identically
    _lat0, k_space0, orbs0 = _cubic_setup((3, 3, 3), distinct_offsets=False)
    u0_raw = _random_orthonormal_frame(k_space0.dim, orbs0.dim, 1, seed=21)
    frame0 = Tensor(data=u0_raw, dims=(k_space0, orbs0, IndexSpace.linear(1)))
    assert float(
        gauge_invariant_spread(frame0, include_orbital_phase=True).data.item()
    ) == pytest.approx(
        float(gauge_invariant_spread(frame0, include_orbital_phase=False).data.item()),
        rel=1e-13,
        abs=1e-13,
    )

    # 3. Band-space gauge invariance U(k) -> U(k) V(k) and point-group stencil closure
    v_rot = _random_orthonormal_frame(n_k, 2, 2, seed=99)
    frame_rot = Tensor(data=u_raw @ v_rot, dims=(k_space, orbs, band_idx))
    assert float(
        gauge_invariant_spread(frame_rot, stencil=st_mv).data.item()
    ) == pytest.approx(float(om_i_new.data.item()), rel=1e-13, abs=1e-13)

    st_pg = build_neighbor_stencil(
        frame, scheme="shortest_shell", point_group=pointgroup("4/mmm")
    )
    assert st_pg.span_rank == 3
    st_cubic = build_neighbor_stencil(
        frame, scheme="shortest_shell", point_group=pointgroup("m-3m")
    )
    assert st_cubic.span_rank == 3

    # 4. Permuted orbital axis alignment against cached stencil
    perm_idx = [3, 1, 2, 0]
    orbs_perm = HilbertSpace.new([list(orbs.elements())[i] for i in perm_idx])
    frame_perm = Tensor(data=u_raw[:, perm_idx, :], dims=(k_space, orbs_perm, band_idx))
    assert float(
        gauge_invariant_spread(
            frame_perm, stencil=st_mv, input_kind="frame"
        ).data.item()
    ) == pytest.approx(float(om_i_new.data.item()), rel=1e-13, abs=1e-13)

    # 5. Shuffled MomentumSpace invariance
    os.environ.pop("QTEN_FORBID_MOMENTUM_MATERIALIZE", None)
    try:
        k_elems = list(k_space.elements())
        perm_k = np.random.default_rng(7).permutation(n_k)
        k_shuf = MomentumSpace(
            OrderedDict((k_elems[int(i)], p) for p, i in enumerate(perm_k))
        )
    finally:
        os.environ["QTEN_FORBID_MOMENTUM_MATERIALIZE"] = "1"
    frame_shuf = Tensor(data=u_raw[perm_k], dims=(k_shuf, orbs, band_idx))
    assert float(gauge_invariant_spread(frame_shuf).data.item()) == pytest.approx(
        float(om_i_new.data.item()), rel=1e-13, abs=1e-13
    )
    with pytest.raises(ValueError, match="momentum_space"):
        gauge_invariant_spread(frame_shuf, stencil=st_mv, input_kind="frame")

    # 6. Orthonormality guard and PyTorch autograd (gradcheck on small 2D grid)
    bad_frame = Tensor(data=0.5 * u_raw, dims=(k_space, orbs, band_idx))
    with pytest.raises(ValueError, match="not orthonormal"):
        gauge_invariant_spread(bad_frame, check_orthonormal=True)
    nan_raw = u_raw.clone()
    nan_raw[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="not orthonormal"):
        gauge_invariant_spread(
            Tensor(data=nan_raw, dims=(k_space, orbs, band_idx)),
            check_orthonormal=True,
        )

    _lat2, k2, orb2 = _cubic_setup((2, 2), distinct_offsets=True)
    st2 = build_neighbor_stencil(k2, orb2, scheme="marzari_vanderbilt")
    u2_raw = _random_orthonormal_frame(k2.dim, orb2.dim, 2, seed=5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda u: gauge_invariant_spread(
            Tensor(data=u, dims=(k2, orb2, band_idx)),
            stencil=st2,
            input_kind="frame",
        ).data,
        (u2_raw,),
    )
    p2_raw = (u2_raw.detach() @ u2_raw.detach().mH).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda p: gauge_invariant_spread(
            Tensor(data=p, dims=(k2, orb2, orb2)),
            stencil=st2,
            input_kind="projector",
            n_bands=2,
        ).data,
        (p2_raw,),
    )


def _sort_vectors(arr: np.ndarray) -> np.ndarray:
    rows = [tuple(round(float(x), 12) for x in row) for row in arr]
    order = sorted(range(len(rows)), key=lambda i: rows[i])
    return arr[order]


def test_shortest_shell_unimodular_singular_and_nbands_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1. Unimodular basis invariance in 2D and 3D (short vectors outside {-1, 0, 1}^D)
    b1_2d = np.eye(2, dtype=float)
    vecs_1, w_1, _s1 = shortest_shell_neighbors(b1_2d, (8, 8), require_full_rank=True)
    assert vecs_1.shape == (4, 2)
    for b_uni in (
        np.array([[1.0, 2.0], [0.0, 1.0]]),
        np.array([[1.0, 50.0], [0.0, 1.0]]),
    ):
        vecs_u, w_u, _su = shortest_shell_neighbors(
            b_uni, (8, 8), require_full_rank=True
        )
        assert vecs_u.shape == (4, 2)
        assert np.allclose(w_u, w_1, atol=1e-14)
        assert np.allclose(_sort_vectors(vecs_u), _sort_vectors(vecs_1), atol=1e-12)

    b1_3d = np.eye(3, dtype=float)
    vecs3_1, w3_1, _s3_1 = shortest_shell_neighbors(
        b1_3d, (6, 6, 6), require_full_rank=True
    )
    b_uni_3d = np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]])
    vecs3_u, w3_u, _s3_u = shortest_shell_neighbors(
        b_uni_3d, (6, 6, 6), require_full_rank=True
    )
    assert vecs3_u.shape == (6, 3)
    assert np.allclose(w3_u, w3_1, atol=1e-14)
    assert np.allclose(_sort_vectors(vecs3_u), _sort_vectors(vecs3_1), atol=1e-12)

    # End-to-end unimodular Lattice -> build_neighbor_stencil + gauge_invariant_spread parity
    lat_a = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        unit_cell={"A": ImmutableDenseMatrix([0, 0])},
        shape=(4, 4),
    )
    # Dual of [[1, 0], [-2, 1]] is B = 2*pi * [[1, 2], [0, 1]], generating the same square mesh
    lat_b = Lattice(
        basis=ImmutableDenseMatrix([[1, 0], [-2, 1]]),
        unit_cell={"A": ImmutableDenseMatrix([0, 0])},
        shape=(4, 4),
    )
    st_a = build_neighbor_stencil(
        brillouin_zone(lat_a.dual),
        scheme="shortest_shell",
        include_orbital_phase=False,
        require_full_rank=True,
    )
    st_b = build_neighbor_stencil(
        brillouin_zone(lat_b.dual),
        scheme="shortest_shell",
        include_orbital_phase=False,
        require_full_rank=True,
    )
    assert np.allclose(
        _sort_vectors(st_a.b_vectors), _sort_vectors(st_b.b_vectors), atol=1e-12
    )
    ka = brillouin_zone(lat_a.dual)
    kb = brillouin_zone(lat_b.dual)
    orbs2 = HilbertSpace.new(
        [U1Basis(coef=sy.Integer(1), base=(("o", i),)) for i in range(2)]
    )
    idx1 = IndexSpace.linear(1)

    def _plane_wave_frame(k_sp: MomentumSpace, u_mat: np.ndarray) -> Tensor:
        frac = np.asarray(k_sp.fractional_coords(), dtype=float)
        k_phys = frac @ u_mat.T
        kx = torch.tensor(2.0 * math.pi * k_phys[:, 0], dtype=torch.float64)
        vec = torch.stack((torch.cos(kx), torch.sin(kx)), dim=-1).unsqueeze(-1)
        return Tensor(data=vec.to(torch.complex128), dims=(k_sp, orbs2, idx1))

    fa = _plane_wave_frame(ka, np.eye(2))
    fb = _plane_wave_frame(kb, np.array([[1.0, 2.0], [0.0, 1.0]]))
    om_a = float(gauge_invariant_spread(fa, stencil=st_a).data.item())
    om_b = float(gauge_invariant_spread(fb, stencil=st_b).data.item())
    assert om_a == pytest.approx(om_b, rel=1e-12, abs=1e-12)

    # 2. Singular reciprocal bases must always raise ValueError (even if null vector is outside {-1,0,1}^D)
    for bad_basis in (
        np.array([[1.0, 2.0], [0.0, 0.0]]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        np.zeros((2, 2), dtype=float),
        np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
    ):
        bad_shape = (8,) * bad_basis.shape[0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="singular"):
                shortest_shell_neighbors(bad_basis, bad_shape)
        assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    # 3. n_bands consistency & projector validation in gauge_invariant_spread
    _lat_id, k_id, orbs_id = _cubic_setup((4, 4), distinct_offsets=False)
    st_ss = build_neighbor_stencil(
        k_id, orbs_id, scheme="shortest_shell", include_orbital_phase=False
    )
    eye2 = torch.eye(2, dtype=torch.complex128).expand(k_id.dim, -1, -1).clone()
    frame_id = Tensor(data=eye2, dims=(k_id, orbs_id, IndexSpace.linear(2)))
    assert float(
        gauge_invariant_spread(
            frame_id, stencil=st_ss, check_orthonormal=True
        ).data.item()
    ) == pytest.approx(0.0, abs=1e-14)
    assert float(
        gauge_invariant_spread(
            frame_id, stencil=st_ss, n_bands=2, check_orthonormal=True
        ).data.item()
    ) == pytest.approx(0.0, abs=1e-14)
    for check_orth in (False, True):
        with pytest.raises(ValueError, match="match the frame column count"):
            gauge_invariant_spread(
                frame_id, stencil=st_ss, n_bands=1, check_orthonormal=check_orth
            )

    proj_id = Tensor(data=eye2, dims=(k_id, orbs_id, orbs_id))
    assert float(
        gauge_invariant_spread(
            proj_id,
            stencil=st_ss,
            input_kind="projector",
            n_bands=2,
            check_orthonormal=True,
        ).data.item()
    ) == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(ValueError, match="exceed the orbital dimension"):
        gauge_invariant_spread(
            proj_id, stencil=st_ss, input_kind="projector", n_bands=3
        )
    with pytest.raises(ValueError, match="trace deviates"):
        gauge_invariant_spread(
            proj_id,
            stencil=st_ss,
            input_kind="projector",
            n_bands=1,
            check_orthonormal=True,
        )
    bad_proj = Tensor(data=0.5 * eye2, dims=(k_id, orbs_id, orbs_id))
    with pytest.raises(ValueError, match="Hermitian idempotent"):
        gauge_invariant_spread(
            bad_proj, stencil=st_ss, input_kind="projector", check_orthonormal=True
        )


def test_spread_transport_integration_guards_relabeling_and_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat, k_space, orbs = _cubic_setup((3, 3), distinct_offsets=True)
    n_k = k_space.dim
    n_orb = orbs.dim
    band_idx = IndexSpace.linear(2)
    u_raw = _random_orthonormal_frame(n_k, n_orb, 2, seed=71)
    frame = Tensor(data=u_raw, dims=(k_space, orbs, band_idx))
    proj = Tensor(data=u_raw @ u_raw.mH, dims=(k_space, orbs, orbs))

    # 1. Explicit transport matches legacy flags for both periodic and orbital
    st_per = build_neighbor_stencil(frame, transport="periodic")
    st_no = build_neighbor_stencil(frame, include_orbital_phase=False)
    assert isinstance(st_per.transport, PeriodicTransport)
    assert st_per.include_orbital_phase is False
    assert float(
        gauge_invariant_spread(frame, stencil=st_per).data.item()
    ) == pytest.approx(
        float(gauge_invariant_spread(frame, stencil=st_no).data.item()),
        rel=1e-13,
        abs=1e-13,
    )

    st_orb = build_neighbor_stencil(frame, transport="orbital")
    st_def = build_neighbor_stencil(frame)
    assert isinstance(st_orb.transport, OrbitalEmbedding)
    assert st_orb.include_orbital_phase is True
    om_orb = float(gauge_invariant_spread(frame, stencil=st_orb).data.item())
    om_def = float(gauge_invariant_spread(frame, stencil=st_def).data.item())
    assert om_orb == pytest.approx(om_def, rel=1e-13, abs=1e-13)

    # Periodic geometry-only stencil may accept explicit OrbitalEmbedding without conflict
    emb_explicit = OrbitalEmbedding.from_space(orbs)
    om_comb = float(
        gauge_invariant_spread(
            frame, stencil=st_per, transport=emb_explicit
        ).data.item()
    )
    assert om_comb == pytest.approx(om_orb, rel=1e-13, abs=1e-13)

    # 2. Conflict & double-counting guards
    with pytest.raises(ValueError, match="not both"):
        build_neighbor_stencil(frame, transport="orbital", include_orbital_phase=True)
    with pytest.raises(ValueError, match="not both"):
        gauge_invariant_spread(frame, transport="periodic", include_orbital_phase=False)
    with pytest.raises(ValueError, match="prebuilt 'stencil'"):
        gauge_invariant_spread(frame, stencil=st_per, include_orbital_phase=False)
    with pytest.raises(ValueError, match="double-count|conflict"):
        gauge_invariant_spread(frame, stencil=st_orb, transport="orbital")
    with pytest.raises(ValueError, match="double-count|conflict"):
        gauge_invariant_spread(frame, stencil=st_orb, transport="periodic")
    # Also reject a legacy manually constructed stencil carrying orbital_phases
    st_legacy_emb = NeighborStencil(
        scheme=st_orb.scheme,
        units=st_orb.units,
        b_vectors=st_orb.b_vectors,
        weights=st_orb.weights,
        shifts=st_orb.shifts,
        neighbors=st_orb.neighbors,
        second_moment=st_orb.second_moment,
        span_rank=st_orb.span_rank,
        include_orbital_phase=True,
        orbital_phases=st_orb.orbital_phases,
        shape=st_orb.shape,
        orbital_space=st_orb.orbital_space,
        momentum_space=st_orb.momentum_space,
        transport=None,
    )
    with pytest.raises(ValueError, match="double-count|conflict"):
        gauge_invariant_spread(frame, stencil=st_legacy_emb, transport=emb_explicit)

    # No silent zero fallback when Offset is missing
    no_off = HilbertSpace.new([U1Basis.new(("o", i)) for i in range(n_orb)])
    frame_no_off = Tensor(data=u_raw, dims=(k_space, no_off, band_idx))
    with pytest.raises(ValueError, match="no Offset irrep"):
        build_neighbor_stencil(frame_no_off)
    with pytest.raises(ValueError, match="no Offset irrep"):
        build_neighbor_stencil(frame_no_off, transport="orbital")

    # 3. Integer orbital relabeling invariance via unwrapped AffineSpace Offsets
    basis_np = np.array(lat.basis.evalf(), dtype=np.float64)
    recip_np = np.array(lat.dual.basis.evalf(), dtype=np.float64)
    k_cart = np.asarray(k_space.fractional_coords(), dtype=np.float64) @ recip_np.T
    int_shifts = np.array([[1.0, 0.0], [0.0, -2.0], [2.0, 1.0], [-1.0, 1.0]])
    pos_shifted = emb_explicit.positions + int_shifts @ basis_np.T
    aff = AffineSpace(ImmutableDenseMatrix.eye(2))
    orbs_shifted = HilbertSpace.new(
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
    u_shifted = (
        torch.from_numpy(np.exp(1j * (k_cart @ int_shifts.T))).unsqueeze(-1) * u_raw
    )
    frame_shifted = Tensor(data=u_shifted, dims=(k_space, orbs_shifted, band_idx))
    assert float(
        gauge_invariant_spread(frame_shifted, transport="orbital").data.item()
    ) == pytest.approx(om_orb, rel=1e-13, abs=1e-13)
    assert (
        abs(
            float(
                gauge_invariant_spread(frame_shifted, transport="periodic").data.item()
            )
            - float(gauge_invariant_spread(frame, transport="periodic").data.item())
        )
        > 1e-3
    )

    # 4. ProjectedTransport (single and nested) parity with explicit lifted Psi = W U
    s3 = IndexSpace.linear(3)
    s2 = IndexSpace.linear(2)
    s1 = IndexSpace.linear(1)
    w43 = Tensor(
        data=_random_orthonormal_frame(n_k, n_orb, 3, seed=81), dims=(k_space, orbs, s3)
    )
    w32 = Tensor(
        data=_random_orthonormal_frame(n_k, 3, 2, seed=82), dims=(k_space, s3, s2)
    )
    u21 = _random_orthonormal_frame(n_k, 2, 1, seed=83)
    f21 = Tensor(data=u21, dims=(k_space, s2, s1))
    p22 = Tensor(data=u21 @ u21.mH, dims=(k_space, s2, s2))
    lifted = Tensor(
        data=torch.matmul(torch.matmul(w43.data, w32.data), u21),
        dims=(k_space, orbs, s1),
    )

    t43 = ProjectedTransport(w43, parent=emb_explicit)
    t32 = ProjectedTransport(w32, parent=t43)
    st_nested = build_neighbor_stencil(f21, transport=t32)
    assert isinstance(st_nested.transport, ProjectedTransport)
    assert st_nested.include_orbital_phase is False
    om_lifted = float(gauge_invariant_spread(lifted, stencil=st_orb).data.item())
    om_proj_f = float(
        gauge_invariant_spread(f21, stencil=st_nested, input_kind="frame").data.item()
    )
    om_proj_p = float(
        gauge_invariant_spread(
            p22, stencil=st_nested, input_kind="projector", n_bands=1
        ).data.item()
    )
    assert om_proj_f == pytest.approx(om_lifted, rel=1e-13, abs=1e-13)
    assert om_proj_p == pytest.approx(om_lifted, rel=1e-13, abs=1e-13)
    # Must differ from naive periodic spread in the 2-band effective space
    assert (
        abs(
            om_proj_f
            - float(gauge_invariant_spread(f21, transport="periodic").data.item())
        )
        > 1e-3
    )

    # Autograd through ProjectedTransport in gauge_invariant_spread
    _lat2, k2, orbs2 = _cubic_setup((2, 2), distinct_offsets=True)
    w_a = _random_orthonormal_frame(k2.dim, orbs2.dim, 2, seed=91).requires_grad_(True)
    u_a = _random_orthonormal_frame(k2.dim, 2, 1, seed=92).requires_grad_(True)
    emb2 = OrbitalEmbedding.from_space(orbs2)

    def _om_proj_fn(u_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        t_p = ProjectedTransport(
            Tensor(data=w_in, dims=(k2, orbs2, s2)),
            parent=emb2,
            check_orthonormal=False,
        )
        return gauge_invariant_spread(
            Tensor(data=u_in, dims=(k2, s2, s1)),
            transport=t_p,
            input_kind="frame",
        ).data

    assert torch.autograd.gradcheck(_om_proj_fn, (u_a, w_a))

    # Keep proj unused-warning free
    assert float(
        gauge_invariant_spread(proj, stencil=st_orb, input_kind="projector").data.item()
    ) == pytest.approx(om_orb, rel=1e-13, abs=1e-13)


def test_spread_reuses_stencil_with_unlabeled_orbital_embedding_under_permutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _cubic_setup((4, 4), distinct_offsets=True)
    # Use the first two distinct-offset basis states (2 orbitals, 1 occupied band)
    elems = list(orbs.elements())
    orbs2 = HilbertSpace.new([elems[0], elems[2]])
    orbs2_perm = HilbertSpace.new([elems[2], elems[0]])
    pos2 = OrbitalEmbedding.from_space(orbs2).positions
    emb_unlabeled = OrbitalEmbedding(pos2)
    assert emb_unlabeled.orbital_space is None

    idx1 = IndexSpace.linear(1)
    u_raw = _random_orthonormal_frame(k_space.dim, 2, 1, seed=101)
    frame = Tensor(data=u_raw, dims=(k_space, orbs2, idx1))
    frame_perm = Tensor(
        data=u_raw[:, [1, 0], :].clone(), dims=(k_space, orbs2_perm, idx1)
    )
    proj_perm = Tensor(
        data=frame_perm.data @ frame_perm.data.mH,
        dims=(k_space, orbs2_perm, orbs2_perm),
    )

    st_unlabeled = build_neighbor_stencil(frame, transport=emb_unlabeled)
    assert isinstance(st_unlabeled.transport, OrbitalEmbedding)
    assert st_unlabeled.transport.orbital_space == orbs2

    om_ref = float(gauge_invariant_spread(frame, stencil=st_unlabeled).data.item())
    om_perm_f = float(
        gauge_invariant_spread(
            frame_perm, stencil=st_unlabeled, input_kind="frame"
        ).data.item()
    )
    om_perm_p = float(
        gauge_invariant_spread(
            proj_perm, stencil=st_unlabeled, input_kind="projector", n_bands=1
        ).data.item()
    )
    om_perm_chunk = float(
        gauge_invariant_spread(
            frame_perm, stencil=st_unlabeled, input_kind="frame", chunk_k=5
        ).data.item()
    )
    assert om_perm_f == pytest.approx(om_ref, rel=1e-13, abs=1e-13)
    assert om_perm_p == pytest.approx(om_ref, rel=1e-13, abs=1e-13)
    assert om_perm_chunk == pytest.approx(om_ref, rel=1e-13, abs=1e-13)

    # Manually constructed stencil carrying unlabeled OrbitalEmbedding + orbital_space
    st_manual = NeighborStencil(
        scheme=st_unlabeled.scheme,
        units=st_unlabeled.units,
        b_vectors=st_unlabeled.b_vectors,
        weights=st_unlabeled.weights,
        shifts=st_unlabeled.shifts,
        neighbors=st_unlabeled.neighbors,
        second_moment=st_unlabeled.second_moment,
        span_rank=st_unlabeled.span_rank,
        include_orbital_phase=True,
        orbital_phases=None,
        shape=st_unlabeled.shape,
        orbital_space=orbs2,
        momentum_space=k_space,
        transport=emb_unlabeled,
    )
    assert float(
        gauge_invariant_spread(
            frame_perm, stencil=st_manual, input_kind="frame"
        ).data.item()
    ) == pytest.approx(om_ref, rel=1e-13, abs=1e-13)
    assert float(
        gauge_invariant_spread(
            proj_perm, stencil=st_manual, input_kind="projector", n_bands=1
        ).data.item()
    ) == pytest.approx(om_ref, rel=1e-13, abs=1e-13)

    # Replacing stencil.transport must override stale stencil.orbital_phases
    import dataclasses

    emb_zero = OrbitalEmbedding(np.zeros_like(pos2), orbital_space=orbs2)
    st_replaced = dataclasses.replace(st_unlabeled, transport=emb_zero)
    st_zero_fresh = build_neighbor_stencil(frame, transport=emb_zero)
    om_replaced = float(gauge_invariant_spread(frame, stencil=st_replaced).data.item())
    om_zero_fresh = float(
        gauge_invariant_spread(frame, stencil=st_zero_fresh).data.item()
    )
    assert om_replaced == pytest.approx(om_zero_fresh, rel=1e-13, abs=1e-13)
    assert abs(om_replaced - om_ref) > 1e-3
