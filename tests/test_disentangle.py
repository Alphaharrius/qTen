"""Public tests for hard-subspace SMV and Grassmann disentanglement."""

from __future__ import annotations

import json
import math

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
from qten.geometries.spatials import Lattice, Offset
from qten.linalg.complement import orthogonal_complement
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, MomentumSpace, brillouin_zone
from qten.wannier import (
    DisentangleStep,
    NeighborStencil,
    build_neighbor_stencil,
    disentangle_subspace,
    gauge_invariant_spread,
)
from qten.wannier._constraints import (
    _bind_transport_and_phases,
    _post_cast_gate_ok,
    _resolve_stencil_and_transport,
)
from qten.wannier._objective import (
    _eval_m_tot_and_omega,
    _eval_m_tot_and_omega_comp,
    _eval_omega_and_grad,
    _eval_omega_and_grad_comp,
    _eval_omega_only,
    _grassmann_retract_polar,
    _pair_adjoint_edges,
    _polar_align_frame,
    _precompute_complement_bias,
    _precompute_frozen_frozen_overlap,
    _precompute_frozen_operator,
)
from qten.wannier._preconditioner import (
    _apply_psd_preconditioner,
    _prepare_psd_preconditioner,
)


def _setup_lattice(
    shape: tuple[int, ...] = (4, 3),
    *,
    distinct_offsets: bool = True,
    n_orb_per_site: int = 2,
) -> tuple[Lattice, MomentumSpace, HilbertSpace]:
    half = sy.Rational(1, 2)
    quarter = sy.Rational(1, 4)
    dim = len(shape)
    if dim == 1:
        basis = ImmutableDenseMatrix([[1]])
        unit_cell = (
            {
                "A": ImmutableDenseMatrix([0]),
                "B": ImmutableDenseMatrix([quarter]),
            }
            if distinct_offsets
            else {"A": ImmutableDenseMatrix([0])}
        )
    elif dim == 2:
        basis = ImmutableDenseMatrix.eye(2)
        unit_cell = (
            {
                "A": ImmutableDenseMatrix([0, 0]),
                "B": ImmutableDenseMatrix([half, quarter]),
            }
            if distinct_offsets
            else {"A": ImmutableDenseMatrix([0, 0])}
        )
    else:
        basis = ImmutableDenseMatrix.eye(3)
        unit_cell = (
            {
                "A": ImmutableDenseMatrix([0, 0, 0]),
                "B": ImmutableDenseMatrix([half, quarter, 0]),
            }
            if distinct_offsets
            else {"A": ImmutableDenseMatrix([0, 0, 0])}
        )
    lat = Lattice(basis=basis, unit_cell=unit_cell, shape=shape)
    k_space = brillouin_zone(lat.dual)
    basis_states = []
    for label, pos in unit_cell.items():
        off = Offset(pos, lat)
        for oi in range(n_orb_per_site):
            basis_states.append(U1Basis.new(off, (label, oi)))
    return lat, k_space, HilbertSpace.new(basis_states)


def _rand_iso(
    n_k: int,
    n_row: int,
    n_col: int,
    *,
    seed: int,
    is_complex: bool = True,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_k, n_row, n_col))
    if is_complex:
        raw = raw + 1j * rng.normal(size=(n_k, n_row, n_col))
    q, _r = np.linalg.qr(raw)
    dt = (
        dtype
        if dtype is not None
        else (torch.complex128 if is_complex else torch.float64)
    )
    return torch.tensor(np.ascontiguousarray(q), dtype=dt)


def _rand_unitary(
    n_k: int,
    n: int,
    *,
    seed: int,
    is_complex: bool = True,
) -> torch.Tensor:
    return _rand_iso(n_k, n, n, seed=seed, is_complex=is_complex)


def _nested_frames(
    k_space: MomentumSpace,
    orb_space: HilbertSpace,
    m_outer: int,
    r_init: int,
    p_frz: int = 0,
    *,
    seed: int = 0,
    is_complex: bool = True,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    n_k = k_space.dim
    n_orb = orb_space.dim
    dt = (
        dtype
        if dtype is not None
        else (torch.complex128 if is_complex else torch.float64)
    )
    f_raw = _rand_iso(
        n_k,
        n_orb,
        m_outer,
        seed=seed,
        is_complex=is_complex,
        dtype=torch.complex128 if is_complex else torch.float64,
    )
    v_init = _rand_iso(
        n_k,
        m_outer,
        r_init,
        seed=seed + 101,
        is_complex=is_complex,
        dtype=torch.complex128 if is_complex else torch.float64,
    )
    q0_raw = torch.matmul(f_raw, v_init)
    outer_t = Tensor(
        data=f_raw.to(dtype=dt),
        dims=(k_space, orb_space, IndexSpace.linear(m_outer)),
    )
    init_t = Tensor(
        data=q0_raw.to(dtype=dt),
        dims=(k_space, orb_space, IndexSpace.linear(r_init)),
    )
    if p_frz == 0:
        return outer_t, init_t, None
    u_frz = _rand_iso(
        n_k,
        r_init,
        p_frz,
        seed=seed + 202,
        is_complex=is_complex,
        dtype=torch.complex128 if is_complex else torch.float64,
    )
    ff_raw = torch.matmul(q0_raw, u_frz)
    frz_t = Tensor(
        data=ff_raw.to(dtype=dt),
        dims=(k_space, orb_space, IndexSpace.linear(p_frz)),
    )
    return outer_t, init_t, frz_t


def _proj_diff(a: Tensor, b: Tensor) -> float:
    qa = a.data.to(torch.complex128)
    qb = b.data.to(torch.complex128)
    pa = torch.matmul(qa, qa.mH)
    pb = torch.matmul(qb, qb.mH)
    return float(torch.linalg.matrix_norm(pa - pb, ord="fro").amax().item())


def _custom_stencil(
    k_space: MomentumSpace,
    orb_space: HilbertSpace,
    *,
    neighbors: np.ndarray,
    b_vectors: np.ndarray,
    weights: np.ndarray,
    transport: object | None = None,
    orbital_phases: np.ndarray | None = None,
    shape: tuple[int, ...] = (1,),
) -> NeighborStencil:
    dim = b_vectors.shape[1]
    sm = np.einsum("b,bi,bj->ij", weights, b_vectors, b_vectors)
    shifts = np.zeros((weights.shape[0], dim), dtype=np.int64)
    return NeighborStencil(
        scheme="shortest_shell",
        units="dimensionless",
        b_vectors=b_vectors,
        weights=weights,
        shifts=shifts,
        neighbors=neighbors,
        second_moment=sm,
        span_rank=int(np.linalg.matrix_rank(sm)),
        include_orbital_phase=orbital_phases is not None,
        orbital_phases=orbital_phases,
        shape=shape,
        orbital_space=orb_space,
        momentum_space=k_space,
        transport=transport,  # type: ignore[arg-type]
    )


def _check_fd_gradient(
    outer_t: Tensor,
    init_t: Tensor,
    frz_t: Tensor | None,
    stencil: NeighborStencil,
    *,
    seed: int = 7,
    compare_public_spread: bool = False,
) -> float:
    outer_al, init_al, frz_al, eff_stencil, eff_t, use_legacy, _k0, _o0, _c0 = (
        _resolve_stencil_and_transport(
            outer_t,
            init_t,
            frz_t,
            stencil=stencil,
            transport=None,
            scheme="marzari_vanderbilt",
        )
    )
    dev = outer_al.data.device
    outer_w = outer_al.data.to(torch.complex128)
    init_w = init_al.data.to(torch.complex128)
    frz_w = None if frz_al is None else frz_al.data.to(torch.complex128)
    n_k = outer_w.shape[0]
    m_outer = outer_w.shape[2]
    r_tot = init_w.shape[2]
    p_frz = 0 if frz_w is None else frz_w.shape[2]
    bound_t, eb_t = _bind_transport_and_phases(
        outer_al,
        eff_stencil,
        eff_t,
        use_legacy,
        device=dev,
        work_dtype=torch.complex128,
    )
    nb_t = torch.from_numpy(
        np.array(eff_stencil.neighbors, dtype=np.int64, copy=True)
    ).to(dev)
    b_vecs = eff_stencil.b_vectors
    weights = eff_stencil.weights
    w_sum = float(np.sum(weights))

    if frz_w is not None and p_frz > 0:
        f_free_t = orthogonal_complement(
            Tensor(
                data=frz_w,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(p_frz)),
            ),
            ambient=Tensor(
                data=outer_w,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(m_outer)),
            ),
            method="eigh",
        )
        x0_t = orthogonal_complement(
            Tensor(
                data=frz_w,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(p_frz)),
            ),
            ambient=Tensor(
                data=init_w,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(r_tot)),
            ),
            method="eigh",
        )
        f_free = f_free_t.data
        y0 = _grassmann_retract_polar(
            torch.matmul(f_free.mH, x0_t.data), None, 0.0, None
        )
        e_ff = _precompute_frozen_frozen_overlap(
            frz_w, b_vecs, weights, nb_t, bound_t, eb_t, None
        )
    else:
        f_free = outer_w
        y0 = _grassmann_retract_polar(torch.matmul(f_free.mH, init_w), None, 0.0, None)
        e_ff = 0.0
    assert y0 is not None

    _om, grad, gnorm = _eval_omega_and_grad(
        y0,
        f_free,
        frz_w,
        e_ff,
        b_vecs,
        weights,
        nb_t,
        bound_t,
        eb_t,
        weight_sum=w_sum,
        total_rank=r_tot,
        chunk_k=None,
    )
    rng = np.random.default_rng(seed)
    z_np = rng.normal(size=y0.shape) + 1j * rng.normal(size=y0.shape)
    z = torch.tensor(z_np, dtype=torch.complex128)
    # Project onto horizontal tangent space (I - Y Y^H) Z and normalize in <.,.>_avg
    xi = z - torch.matmul(y0, torch.matmul(y0.mH, z))
    xi_norm = math.sqrt(float((xi.conj() * xi).real.sum().item()) / float(n_k))
    xi = xi / xi_norm

    eps = 1e-6
    y_p = _grassmann_retract_polar(y0, xi, eps, None)
    y_m = _grassmann_retract_polar(y0, xi, -eps, None)
    assert y_p is not None and y_m is not None
    if compare_public_spread:

        def _lift(y_val: torch.Tensor) -> Tensor:
            x_val = torch.matmul(f_free, y_val)
            q_val = x_val if frz_w is None else torch.cat((frz_w, x_val), dim=-1)
            return Tensor(
                data=q_val,
                dims=(outer_al.dims[0], outer_al.dims[1], IndexSpace.linear(r_tot)),
            )

        om_p = float(gauge_invariant_spread(_lift(y_p), stencil=eff_stencil).item())
        om_m = float(gauge_invariant_spread(_lift(y_m), stencil=eff_stencil).item())
    else:
        om_p = _eval_omega_only(
            y_p,
            f_free,
            frz_w,
            b_vecs,
            weights,
            nb_t,
            bound_t,
            eb_t,
            weight_sum=w_sum,
            total_rank=r_tot,
            chunk_k=None,
        )
        om_m = _eval_omega_only(
            y_m,
            f_free,
            frz_w,
            b_vecs,
            weights,
            nb_t,
            bound_t,
            eb_t,
            weight_sum=w_sum,
            total_rank=r_tot,
            chunk_k=None,
        )
    fd_dir = (om_p - om_m) / (2.0 * eps)
    an_dir = float((grad.conj() * xi).real.sum().item()) / float(n_k)
    assert gnorm > 0.0
    return abs(an_dir - fd_dir)


def test_normalized_metric_finite_difference_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=3
    )
    parent_outer, parent_init, parent_frz = _nested_frames(
        k_space, orbs, 5, 3, 1, seed=11
    )
    # Non-unitary projected transport from 6-orb parent down to 4-orb child
    child_space = IndexSpace.linear(4)
    w_proj = Tensor(
        data=_rand_iso(k_space.dim, orbs.dim, 4, seed=29),
        dims=(k_space, orbs, child_space),
    )
    proj_t = ProjectedTransport(w_proj, parent=OrbitalEmbedding.from_space(orbs))
    child_outer = Tensor(
        data=_rand_iso(k_space.dim, 4, 3, seed=31),
        dims=(k_space, child_space, IndexSpace.linear(3)),
    )
    child_v = _rand_iso(k_space.dim, 3, 2, seed=32)
    child_init = Tensor(
        data=torch.matmul(child_outer.data, child_v),
        dims=(k_space, child_space, IndexSpace.linear(2)),
    )
    child_u = _rand_iso(k_space.dim, 2, 1, seed=33)
    child_frz = Tensor(
        data=torch.matmul(child_init.data, child_u),
        dims=(k_space, child_space, IndexSpace.linear(1)),
    )

    for frz in (None, parent_frz):
        for tspec in ("periodic", "orbital"):
            st = build_neighbor_stencil(parent_outer, orbs, transport=tspec)
            err = _check_fd_gradient(parent_outer, parent_init, frz, st, seed=41)
            assert err < 1e-9

    for frz in (None, child_frz):
        st_p = build_neighbor_stencil(child_outer, child_space, transport=proj_t)
        err_p = _check_fd_gradient(child_outer, child_init, frz, st_p, seed=43)
        assert err_p < 1e-9


def test_grid_size_replication_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat1, k1, orbs1 = _setup_lattice((6,), distinct_offsets=True, n_orb_per_site=2)
    _lat4, k4, orbs4 = _setup_lattice((24,), distinct_offsets=True, n_orb_per_site=2)
    o1, q1, _ = _nested_frames(k1, orbs1, 3, 2, seed=5)
    # Replicate frame 4x with decoupled identical neighbor graphs
    o4 = Tensor(data=o1.data.repeat(4, 1, 1), dims=(k4, orbs4, o1.dims[2]))
    q4 = Tensor(data=q1.data.repeat(4, 1, 1), dims=(k4, orbs4, q1.dims[2]))

    base_nb = np.array(
        [[(i + 1) % 6 for i in range(6)], [(i - 1) % 6 for i in range(6)]],
        dtype=np.int64,
    )
    rep_nb = np.concatenate([base_nb + 6 * r for r in range(4)], axis=1)
    b_vecs = np.array([[1.0], [-1.0]], dtype=np.float64)
    weights = np.array([0.5, 0.5], dtype=np.float64)
    emb = OrbitalEmbedding.from_space(orbs1)
    phases = emb.phases_numpy(b_vecs)

    st1 = _custom_stencil(
        k1,
        orbs1,
        neighbors=base_nb,
        b_vectors=b_vecs,
        weights=weights,
        orbital_phases=phases,
        shape=(6,),
    )
    st4 = _custom_stencil(
        k4,
        orbs4,
        neighbors=rep_nb,
        b_vectors=b_vecs,
        weights=weights,
        orbital_phases=phases,
        shape=(24,),
    )

    for method in ("grassmann", "fixed_point"):
        r1 = disentangle_subspace(
            o1, initial_frame=q1, stencil=st1, method=method, max_iter=15
        )
        r4 = disentangle_subspace(
            o4, initial_frame=q4, stencil=st4, method=method, max_iter=15
        )
        assert r1["omega_i_before"] == pytest.approx(r4["omega_i_before"], abs=1e-12)
        assert r1["omega_i_after"] == pytest.approx(r4["omega_i_after"], abs=1e-12)
        assert r1["final_grad_norm"] == pytest.approx(r4["final_grad_norm"], abs=1e-12)
        assert r1["accepted_steps"] == r4["accepted_steps"]
        assert r1["stop_reason"] == r4["stop_reason"]
        assert (
            _proj_diff(
                Tensor(
                    data=r1["subspace"].data.repeat(4, 1, 1), dims=r4["subspace"].dims
                ),
                r4["subspace"],
            )
            < 1e-11
        )


def test_asymmetric_directed_stencil_gradient_and_descent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((5,), distinct_offsets=True, n_orb_per_site=2)
    outer, init, frz = _nested_frames(k_space, orbs, 3, 2, 1, seed=19)
    # Non-centrosymmetric directed edges with unequal weights
    nb = np.array(
        [
            [(i + 1) % 5 for i in range(5)],
            [(i + 2) % 5 for i in range(5)],
            [(i - 1) % 5 for i in range(5)],
        ],
        dtype=np.int64,
    )
    b_vecs = np.array([[0.3], [0.7], [-0.4]], dtype=np.float64)
    weights = np.array([1.3, 0.4, 0.25], dtype=np.float64)
    phases = OrbitalEmbedding.from_space(orbs).phases_numpy(b_vecs)
    st = _custom_stencil(
        k_space,
        orbs,
        neighbors=nb,
        b_vectors=b_vecs,
        weights=weights,
        orbital_phases=phases,
        shape=(5,),
    )

    assert (
        _check_fd_gradient(outer, init, None, st, seed=21, compare_public_spread=True)
        < 1e-9
    )
    assert (
        _check_fd_gradient(outer, init, frz, st, seed=22, compare_public_spread=True)
        < 1e-9
    )
    # Confirm legacy orbital_phases genuinely differ from PeriodicTransport
    st_per = _custom_stencil(
        k_space,
        orbs,
        neighbors=nb,
        b_vectors=b_vecs,
        weights=weights,
        orbital_phases=None,
        shape=(5,),
    )
    assert (
        abs(
            float(gauge_invariant_spread(init, stencil=st).item())
            - float(gauge_invariant_spread(init, stencil=st_per).item())
        )
        > 1e-3
    )

    res = disentangle_subspace(
        outer, initial_frame=init, frozen_frame=frz, stencil=st, max_iter=30
    )
    assert res["omega_i_after"] < res["omega_i_before"]
    ext = float(gauge_invariant_spread(res["subspace"], stencil=st).item())
    assert res["omega_i_after"] == pytest.approx(ext, abs=1e-12)


def test_outer_frame_gauge_covariance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 3, 2, 1, seed=55)
    u_rot = _rand_unitary(k_space.dim, 3, seed=56)
    outer_rot = Tensor(data=torch.matmul(outer.data, u_rot), dims=outer.dims)

    for method in ("grassmann", "fixed_point"):
        r1 = disentangle_subspace(
            outer, initial_frame=init, frozen_frame=frz, method=method, max_iter=15
        )
        r2 = disentangle_subspace(
            outer_rot, initial_frame=init, frozen_frame=frz, method=method, max_iter=15
        )
        assert r1["omega_i_after"] == pytest.approx(r2["omega_i_after"], abs=1e-11)
        assert _proj_diff(r1["subspace"], r2["subspace"]) < 1e-10


def test_initial_frame_gauge_covariance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 4, 2, 1, seed=61)
    r_mat = _rand_unitary(k_space.dim, 2, seed=62)
    init_rot = Tensor(data=torch.matmul(init.data, r_mat), dims=init.dims)

    # Unconstrained Grassmann: exact U(r) column-gauge covariance
    g1 = disentangle_subspace(
        outer, initial_frame=init, method="grassmann", max_iter=12
    )
    g2 = disentangle_subspace(
        outer, initial_frame=init_rot, method="grassmann", max_iter=12
    )
    expected_rot = torch.matmul(g1["subspace"].data, r_mat)
    assert float((g2["subspace"].data - expected_rot).abs().amax().item()) < 1e-10
    assert _proj_diff(g1["subspace"], g2["subspace"]) < 1e-11

    # Frozen + rotated initial mixing frozen/free columns: projector invariance
    gf1 = disentangle_subspace(
        outer, initial_frame=init, frozen_frame=frz, method="grassmann", max_iter=12
    )
    gf2 = disentangle_subspace(
        outer, initial_frame=init_rot, frozen_frame=frz, method="grassmann", max_iter=12
    )
    assert _proj_diff(gf1["subspace"], gf2["subspace"]) < 1e-10

    # Fixed-point: projector invariance
    fp1 = disentangle_subspace(
        outer, initial_frame=init, method="fixed_point", max_iter=12
    )
    fp2 = disentangle_subspace(
        outer, initial_frame=init_rot, method="fixed_point", max_iter=12
    )
    assert _proj_diff(fp1["subspace"], fp2["subspace"]) < 1e-10


def test_frozen_subspace_preservation_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 4, 2, 1, seed=71)
    assert frz is not None

    for method in ("grassmann", "fixed_point"):
        res = disentangle_subspace(
            outer, initial_frame=init, frozen_frame=frz, method=method, max_iter=20
        )
        assert res["max_frozen_leakage"] < 1e-12
        assert res["max_outer_leakage"] < 1e-12
        assert res["max_orth_error"] < 1e-12
        assert res["omega_i_after"] <= res["omega_i_before"] + 1e-12

    # Invalid dimensions: p > r and r > M
    too_wide_frz = Tensor(
        data=outer.data[..., :3], dims=(k_space, orbs, IndexSpace.linear(3))
    )
    with pytest.raises(ValueError, match="frozen_frame rank"):
        disentangle_subspace(outer, initial_frame=init, frozen_frame=too_wide_frz)
    too_wide_init = Tensor(
        data=_rand_iso(k_space.dim, orbs.dim, 4, seed=73),
        dims=(k_space, orbs, IndexSpace.linear(4)),
    )
    small_outer = Tensor(
        data=outer.data[..., :3], dims=(k_space, orbs, IndexSpace.linear(3))
    )
    with pytest.raises(ValueError, match="initial_frame rank"):
        disentangle_subspace(small_outer, initial_frame=too_wide_init)

    # Frozen not contained in initial
    bad_frz = Tensor(
        data=outer.data[..., :1], dims=(k_space, orbs, IndexSpace.linear(1))
    )
    with pytest.raises(
        ValueError, match="frozen_frame is not contained in initial_frame"
    ):
        disentangle_subspace(outer, initial_frame=init, frozen_frame=bad_frz)

    # Initial not contained in outer
    bad_init = Tensor(
        data=_rand_iso(k_space.dim, orbs.dim, 2, seed=77),
        dims=(k_space, orbs, IndexSpace.linear(2)),
    )
    with pytest.raises(
        ValueError, match="initial_frame is not contained in outer_frame"
    ):
        disentangle_subspace(small_outer, initial_frame=bad_init)


def test_no_free_dimensions_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer3, init2, _ = _nested_frames(k_space, orbs, 3, 2, seed=81)
    # p == r < M
    for method in ("grassmann", "fixed_point"):
        r1 = disentangle_subspace(
            outer3, initial_frame=init2, frozen_frame=init2, method=method
        )
        assert r1["stop_reason"] == "no_free_dimensions"
        assert r1["converged"] is True
        assert r1["changed"] is False
        assert r1["rolled_back"] is False
        assert r1["attempted_steps"] == 0
        assert r1["accepted_steps"] == 0
        assert r1["final_grad_norm"] == 0.0
        assert r1["last_accepted_step"] is None
        assert r1["omega_i_after"] == pytest.approx(r1["omega_i_before"], abs=1e-13)

        # p == 0, r == M
        r2 = disentangle_subspace(outer3, initial_frame=outer3, method=method)
        assert r2["stop_reason"] == "no_free_dimensions"
        assert r2["converged"] is True and r2["changed"] is False

        # p == r == M
        r3 = disentangle_subspace(
            outer3, initial_frame=outer3, frozen_frame=outer3, method=method
        )
        assert r3["stop_reason"] == "no_free_dimensions"
        assert r3["converged"] is True and r3["changed"] is False


def test_spread_parity_with_gauge_invariant_spread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=91)
    proj_t = ProjectedTransport(outer, parent=OrbitalEmbedding.from_space(orbs))

    # Default transport=None matches gauge_invariant_spread default (orbital embedding)
    for scheme in ("marzari_vanderbilt", "shortest_shell"):
        res = disentangle_subspace(
            outer, initial_frame=init, scheme=scheme, max_iter=10
        )
        s0 = float(gauge_invariant_spread(init, scheme=scheme).item())
        s1 = float(gauge_invariant_spread(res["subspace"], scheme=scheme).item())
        assert res["omega_i_before"] == pytest.approx(s0, abs=1e-12)
        assert res["omega_i_after"] == pytest.approx(s1, abs=1e-12)

    for tspec in ("periodic", "orbital"):
        res = disentangle_subspace(
            outer, initial_frame=init, transport=tspec, max_iter=10
        )
        s0 = float(gauge_invariant_spread(init, transport=tspec).item())
        s1 = float(gauge_invariant_spread(res["subspace"], transport=tspec).item())
        assert res["omega_i_before"] == pytest.approx(s0, abs=1e-12)
        assert res["omega_i_after"] == pytest.approx(s1, abs=1e-12)

    # Prebuilt stencil
    st = build_neighbor_stencil(
        outer, orbs, scheme="shortest_shell", transport="orbital"
    )
    res_st = disentangle_subspace(outer, initial_frame=init, stencil=st, max_iter=10)
    s_st = float(gauge_invariant_spread(res_st["subspace"], stencil=st).item())
    assert res_st["omega_i_after"] == pytest.approx(s_st, abs=1e-12)

    # Conflicting stencil + transport must raise
    with pytest.raises(ValueError, match="Cannot pass 'transport'"):
        disentangle_subspace(
            outer, initial_frame=init, stencil=st, transport="periodic"
        )

    # ProjectedTransport parity
    child_space = IndexSpace.linear(3)
    w_proj = Tensor(data=outer.data, dims=(k_space, orbs, child_space))
    pt = ProjectedTransport(w_proj, parent=OrbitalEmbedding.from_space(orbs))
    c_out = Tensor(
        data=torch.eye(3, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, 3, 3)
        .clone(),
        dims=(k_space, child_space, IndexSpace.linear(3)),
    )
    c_init = Tensor(
        data=_rand_iso(k_space.dim, 3, 2, seed=92),
        dims=(k_space, child_space, IndexSpace.linear(2)),
    )
    res_pt = disentangle_subspace(
        c_out, initial_frame=c_init, transport=pt, max_iter=10
    )
    s_pt = float(gauge_invariant_spread(res_pt["subspace"], transport=pt).item())
    assert res_pt["omega_i_after"] == pytest.approx(s_pt, abs=1e-12)
    assert proj_t.is_unitary is False


def test_projected_non_unitary_transport_and_parent_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=3
    )
    w_data = _rand_iso(k_space.dim, orbs.dim, 4, seed=111)
    child_space = IndexSpace.linear(4)
    w_t = Tensor(data=w_data, dims=(k_space, orbs, child_space))
    pt = ProjectedTransport(w_t, parent=OrbitalEmbedding.from_space(orbs))

    c_outer_d = _rand_iso(k_space.dim, 4, 3, seed=112)
    c_v = _rand_iso(k_space.dim, 3, 2, seed=113)
    c_init_d = torch.matmul(c_outer_d, c_v)
    c_outer = Tensor(data=c_outer_d, dims=(k_space, child_space, IndexSpace.linear(3)))
    c_init = Tensor(data=c_init_d, dims=(k_space, child_space, IndexSpace.linear(2)))

    p_outer = Tensor(
        data=torch.matmul(w_data, c_outer_d), dims=(k_space, orbs, IndexSpace.linear(3))
    )
    p_init = Tensor(
        data=torch.matmul(w_data, c_init_d), dims=(k_space, orbs, IndexSpace.linear(2))
    )

    for method in ("grassmann", "fixed_point"):
        r_child = disentangle_subspace(
            c_outer, initial_frame=c_init, transport=pt, method=method, max_iter=15
        )
        r_parent = disentangle_subspace(
            p_outer,
            initial_frame=p_init,
            transport="orbital",
            method=method,
            max_iter=15,
        )
        lifted = Tensor(
            data=torch.matmul(w_data, r_child["subspace"].data),
            dims=r_parent["subspace"].dims,
        )
        assert r_child["omega_i_after"] == pytest.approx(
            r_parent["omega_i_after"], abs=1e-11
        )
        assert _proj_diff(lifted, r_parent["subspace"]) < 1e-10


def test_max_iter_zero_and_stationary_init(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=121)

    for method in ("grassmann", "fixed_point"):
        r0 = disentangle_subspace(outer, initial_frame=init, method=method, max_iter=0)
        assert r0["converged"] is False
        assert r0["stop_reason"] == "max_iters"
        assert r0["changed"] is False
        assert r0["attempted_steps"] == 0
        assert r0["accepted_steps"] == 0
        assert r0["last_accepted_step"] is None

        # Constant k-independent subspace under PeriodicTransport is exactly stationary
        n_k = k_space.dim
        o_const = Tensor(
            data=torch.eye(4, 3, dtype=torch.complex128)
            .unsqueeze(0)
            .expand(n_k, 4, 3)
            .clone(),
            dims=(k_space, orbs, IndexSpace.linear(3)),
        )
        q_const = Tensor(
            data=torch.eye(4, 2, dtype=torch.complex128)
            .unsqueeze(0)
            .expand(n_k, 4, 2)
            .clone(),
            dims=(k_space, orbs, IndexSpace.linear(2)),
        )
        rs = disentangle_subspace(
            o_const, initial_frame=q_const, transport="periodic", method=method
        )
        assert rs["converged"] is True
        assert rs["stop_reason"] == "grad_tol"
        assert rs["changed"] is False
        assert rs["accepted_steps"] == 0
        assert rs["final_grad_norm"] < 1e-14


def test_grassmann_line_search_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=131)
    res = disentangle_subspace(
        outer,
        initial_frame=init,
        method="grassmann",
        step_size=1e6,
        max_backtrack=1,
        max_iter=5,
    )
    assert res["stop_reason"] == "line_search_failed"
    assert res["converged"] is False
    assert res["changed"] is False
    assert res["accepted_steps"] == 0
    assert res["attempted_steps"] == 1
    assert res["last_accepted_step"] is None
    assert float((res["subspace"].data - init.data).abs().amax().item()) == 0.0


def test_fixed_point_final_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((3,), distinct_offsets=False, n_orb_per_site=2)
    # Analytically verified overshoot: angles [0.0, 0.8, -0.8] on 3-point periodic ring
    # increases Omega_I from ~1.3522 to ~1.4744 in one full Jacobi step (mix=1.0).
    angles = np.array([0.0, 0.8, -0.8], dtype=np.float64)
    q_np = np.stack([np.cos(angles), np.sin(angles)], axis=-1)[:, :, None]
    o_np = np.broadcast_to(np.eye(2, dtype=np.float64), (3, 2, 2)).copy()
    outer = Tensor(data=torch.tensor(o_np), dims=(k_space, orbs, IndexSpace.linear(2)))
    init = Tensor(data=torch.tensor(q_np), dims=(k_space, orbs, IndexSpace.linear(1)))

    res = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        method="fixed_point",
        mix=1.0,
        max_iter=1,
    )
    assert len(res["omega_i_history"]) == 2
    assert res["omega_i_history"][-1] > res["omega_i_before"] + 1e-3
    assert res["rolled_back"] is True
    assert res["changed"] is False
    assert res["converged"] is False
    assert res["stop_reason"] == "stalled"
    assert res["last_accepted_step"] is None
    assert res["omega_i_after"] == pytest.approx(res["omega_i_before"], abs=1e-13)
    assert float((res["subspace"].data - init.data).abs().amax().item()) == 0.0


def test_chunked_vs_unchunked_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 3), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 4, 2, 1, seed=141)
    for method in ("grassmann", "fixed_point"):
        r_full = disentangle_subspace(
            outer,
            initial_frame=init,
            frozen_frame=frz,
            method=method,
            max_iter=12,
            chunk_k=None,
        )
        r_chk = disentangle_subspace(
            outer,
            initial_frame=init,
            frozen_frame=frz,
            method=method,
            max_iter=12,
            chunk_k=4,
        )
        assert r_full["omega_i_after"] == pytest.approx(
            r_chk["omega_i_after"], abs=1e-12
        )
        assert r_full["final_grad_norm"] == pytest.approx(
            r_chk["final_grad_norm"], abs=1e-12
        )
        assert _proj_diff(r_full["subspace"], r_chk["subspace"]) < 1e-12


def test_orbital_cell_shift_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat, k_space, orbs = _setup_lattice((3, 2), distinct_offsets=True, n_orb_per_site=2)
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=151)

    aff = AffineSpace(lat.basis)
    shifts_frac = np.array([[0, 0], [0, 0], [1, -2], [1, -2]], dtype=np.float64)
    basis_np = np.array(lat.basis.evalf(), dtype=np.float64)
    shifts_cart = shifts_frac @ basis_np.T
    k_frac = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    recip_b = np.array(lat.dual.basis.evalf(), dtype=np.float64)
    k_cart = k_frac @ recip_b.T
    phase = torch.tensor(np.exp(1j * (k_cart @ shifts_cart.T)), dtype=torch.complex128)

    orig_pos = OrbitalEmbedding.from_space(orbs).positions
    emb_shifted = OrbitalEmbedding(orig_pos + shifts_cart, orbital_space=orbs)
    outer_sh = Tensor(data=phase.unsqueeze(-1) * outer.data, dims=outer.dims)
    init_sh = Tensor(data=phase.unsqueeze(-1) * init.data, dims=init.dims)
    _ = aff  # ensure explicit AffineSpace compatibility check isn't unused

    r0 = disentangle_subspace(
        outer, initial_frame=init, transport="orbital", max_iter=15
    )
    r1 = disentangle_subspace(
        outer_sh, initial_frame=init_sh, transport=emb_shifted, max_iter=15
    )
    assert r0["omega_i_after"] == pytest.approx(r1["omega_i_after"], abs=1e-11)
    unshifted = Tensor(
        data=phase.conj().unsqueeze(-1) * r1["subspace"].data,
        dims=r0["subspace"].dims,
    )
    assert _proj_diff(r0["subspace"], unshifted) < 1e-11


def test_dtype_promotion_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    cases = [
        (torch.float32, "periodic", torch.float32),
        (torch.float64, "periodic", torch.float64),
        (torch.float32, "orbital", torch.complex64),
        (torch.float64, "orbital", torch.complex128),
        (torch.complex64, "periodic", torch.complex64),
        (torch.complex128, "orbital", torch.complex128),
    ]
    for in_dt, tspec, exp_out in cases:
        o, q, _ = _nested_frames(
            k_space, orbs, 3, 2, seed=161, is_complex=in_dt.is_complex, dtype=in_dt
        )
        res = disentangle_subspace(
            o,
            initial_frame=q,
            transport=tspec,
            max_iter=5,
            orthonormality_tol=1e-4
            if in_dt in (torch.float32, torch.complex64)
            else 1e-8,
        )
        assert res["subspace"].data.dtype == exp_out
        s_ext = float(gauge_invariant_spread(res["subspace"], transport=tspec).item())
        assert res["omega_i_after"] == pytest.approx(
            s_ext, abs=1e-6 if exp_out in (torch.float32, torch.complex64) else 1e-12
        )
        if exp_out in (torch.float32, torch.complex64):
            assert res["max_orth_error"] < 1e-5
        else:
            assert res["max_orth_error"] < 1e-12

    # Mixed float32 outer + float64 initial promotes to float64
    o32, q64, _ = _nested_frames(
        k_space, orbs, 3, 2, seed=162, is_complex=False, dtype=torch.float64
    )
    o32 = Tensor(data=o32.data.to(torch.float32), dims=o32.dims)
    rm = disentangle_subspace(
        o32,
        initial_frame=q64,
        transport="periodic",
        max_iter=3,
        orthonormality_tol=1e-4,
    )
    assert rm["subspace"].data.dtype == torch.float64


def test_self_loop_and_n2_multiplicity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (2, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 3, 2, 1, seed=171)
    # On (2,2), +e_x and -e_x hit the same neighbor index with distinct phases; add a self-loop too
    n_k = k_space.dim
    coords = (
        np.rint(np.asarray(k_space.fractional_coords(), dtype=np.float64) * 2.0).astype(
            int
        )
        % 2
    )
    idx_map = {(int(r[0]), int(r[1])): i for i, r in enumerate(coords)}
    nb_px = np.array(
        [idx_map[((int(r[0]) + 1) % 2, int(r[1]))] for r in coords], dtype=np.int64
    )
    nb_py = np.array(
        [idx_map[(int(r[0]), (int(r[1]) + 1) % 2)] for r in coords], dtype=np.int64
    )
    nb_self = np.arange(n_k, dtype=np.int64)
    nb = np.stack([nb_px, nb_px, nb_py, nb_self], axis=0)
    b_vecs = np.array(
        [[math.pi, 0.0], [-math.pi, 0.0], [0.0, math.pi], [0.0, 0.0]], dtype=np.float64
    )
    weights = np.array([0.3, 0.45, 0.2, 0.15], dtype=np.float64)
    phases = OrbitalEmbedding.from_space(orbs).phases_numpy(b_vecs)
    st = _custom_stencil(
        k_space,
        orbs,
        neighbors=nb,
        b_vectors=b_vecs,
        weights=weights,
        orbital_phases=phases,
        shape=(2, 2),
    )

    assert _check_fd_gradient(outer, init, None, st, seed=172) < 1e-9
    assert _check_fd_gradient(outer, init, frz, st, seed=173) < 1e-9
    res = disentangle_subspace(
        outer, initial_frame=init, frozen_frame=frz, stencil=st, max_iter=15
    )
    ext = float(gauge_invariant_spread(res["subspace"], stencil=st).item())
    assert res["omega_i_after"] == pytest.approx(ext, abs=1e-12)


def test_rank_deficient_and_invalid_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=181)

    dup = outer.data.clone()
    dup[..., 1] = dup[..., 0]
    with pytest.raises(ValueError, match="orthonormality"):
        disentangle_subspace(Tensor(data=dup, dims=outer.dims), initial_frame=init)

    zero_o = outer.data.clone()
    zero_o[0, :, 0] = 0.0
    with pytest.raises(ValueError, match="orthonormality"):
        disentangle_subspace(Tensor(data=zero_o, dims=outer.dims), initial_frame=init)

    nan_o = outer.data.clone()
    nan_o[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        disentangle_subspace(Tensor(data=nan_o, dims=outer.dims), initial_frame=init)

    with pytest.raises(TypeError, match="floating or complex"):
        disentangle_subspace(
            Tensor(
                data=torch.ones((k_space.dim, 4, 2), dtype=torch.int64),
                dims=(k_space, orbs, IndexSpace.linear(2)),
            ),
            initial_frame=init,
        )
    with pytest.raises(TypeError, match="bool"):
        disentangle_subspace(outer, initial_frame=init, max_iter=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mix"):
        disentangle_subspace(outer, initial_frame=init, mix=0.0)
    with pytest.raises(ValueError, match="step_size"):
        disentangle_subspace(outer, initial_frame=init, step_size=-1.0)
    with pytest.raises(ValueError, match="chunk_k"):
        disentangle_subspace(outer, initial_frame=init, chunk_k=0)


def test_degenerate_eigenspace_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=False, n_orb_per_site=2
    )
    # Build two identical decoupled 2-orbital copies inside a 4-orbital space
    aff_orbs = HilbertSpace.new(
        [U1Basis.new((f"copy_{c}", o)) for c in range(2) for o in range(2)]
    )
    q_single = _rand_iso(k_space.dim, 2, 1, seed=191)
    outer_blk = (
        torch.eye(4, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(k_space.dim, 4, 4)
        .clone()
    )
    init_blk = torch.zeros((k_space.dim, 4, 2), dtype=torch.complex128)
    init_blk[:, :2, :1] = q_single
    init_blk[:, 2:, 1:] = q_single
    outer_t = Tensor(data=outer_blk, dims=(k_space, aff_orbs, IndexSpace.linear(4)))
    init_t = Tensor(data=init_blk, dims=(k_space, aff_orbs, IndexSpace.linear(2)))

    for method in ("grassmann", "fixed_point"):
        res = disentangle_subspace(
            outer_t,
            initial_frame=init_t,
            transport="periodic",
            method=method,
            max_iter=20,
        )
        assert math.isfinite(res["omega_i_after"])
        assert res["omega_i_after"] <= res["omega_i_before"] + 1e-12
        assert res["max_orth_error"] < 1e-12


def test_permuted_orbital_alignment_and_no_momentum_materialize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 4, 2, 1, seed=201)
    assert frz is not None

    perm = [2, 0, 3, 1]
    orbs_perm = HilbertSpace.new([list(orbs.elements())[i] for i in perm])
    init_perm = Tensor(
        data=init.data[:, perm, :].clone(), dims=(k_space, orbs_perm, init.dims[2])
    )
    frz_perm = Tensor(
        data=frz.data[:, [3, 1, 2, 0], :].clone(),
        dims=(
            k_space,
            HilbertSpace.new([list(orbs.elements())[i] for i in [3, 1, 2, 0]]),
            frz.dims[2],
        ),
    )
    st_perm = build_neighbor_stencil(k_space, orbs_perm, transport="orbital")

    r_ref = disentangle_subspace(
        outer, initial_frame=init, frozen_frame=frz, transport="orbital", max_iter=15
    )
    r_perm = disentangle_subspace(
        outer,
        initial_frame=init_perm,
        frozen_frame=frz_perm,
        stencil=st_perm,
        max_iter=15,
    )
    assert r_ref["omega_i_after"] == pytest.approx(r_perm["omega_i_after"], abs=1e-11)
    assert _proj_diff(r_ref["subspace"], r_perm["subspace"]) < 1e-11


def test_fixed_point_two_site_swap_not_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((2,), distinct_offsets=False, n_orb_per_site=2)
    theta = 0.4
    o_np = np.broadcast_to(np.eye(2, dtype=np.float64), (2, 2, 2)).copy()
    q_np = np.array(
        [[[1.0], [0.0]], [[math.cos(theta)], [math.sin(theta)]]],
        dtype=np.float64,
    )
    outer = Tensor(data=torch.tensor(o_np), dims=(k_space, orbs, IndexSpace.linear(2)))
    init = Tensor(data=torch.tensor(q_np), dims=(k_space, orbs, IndexSpace.linear(1)))

    res = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        method="fixed_point",
        mix=1.0,
        stall_steps=3,
        max_iter=20,
    )
    assert res["converged"] is False
    assert res["stop_reason"] == "stalled"
    assert res["final_grad_norm"] > 1e-2
    assert res["omega_i_after"] == pytest.approx(res["omega_i_before"], abs=1e-13)


def test_near_orthonormal_initial_spread_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((3,), distinct_offsets=False, n_orb_per_site=2)
    eps = 2e-7
    f_mat = np.diag([1.0 - eps, 1.0]).astype(np.float64)
    q_mat = np.array([[1.0], [0.0]], dtype=np.float64)
    outer = Tensor(
        data=torch.tensor(np.broadcast_to(f_mat, (3, 2, 2)).copy()),
        dims=(k_space, orbs, IndexSpace.linear(2)),
    )
    init = Tensor(
        data=torch.tensor(np.broadcast_to(q_mat, (3, 2, 1)).copy()),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    raw_spread = float(gauge_invariant_spread(init, transport="periodic").item())

    for method in ("grassmann", "fixed_point"):
        res = disentangle_subspace(
            outer,
            initial_frame=init,
            transport="periodic",
            method=method,
            max_iter=0,
            orthonormality_tol=1e-6,
        )
        assert res["omega_i_before"] == pytest.approx(raw_spread, abs=1e-14)
        assert res["omega_i_after"] == pytest.approx(res["omega_i_before"], abs=1e-14)
        assert res["changed"] is False


def test_post_cast_final_acceptance_and_grad_honesty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    # Direct deterministic coverage of every failure mode of the post-cast gate
    base = dict(
        omega_before=1.0,
        omega_after=0.9,
        grad_norm_after=0.01,
        orth_err=1e-8,
        outer_leak=1e-8,
        frz_leak=1e-8,
        has_frozen=True,
        output_omega_tol=1e-6,
        output_orth_tol=1e-5,
        output_constraint_tol=1e-5,
    )
    assert _post_cast_gate_ok(**base) is True
    assert _post_cast_gate_ok(**{**base, "omega_after": 1.0 + 2e-6}) is False
    assert _post_cast_gate_ok(**{**base, "orth_err": 2e-5}) is False
    assert _post_cast_gate_ok(**{**base, "outer_leak": 2e-5}) is False
    assert _post_cast_gate_ok(**{**base, "frz_leak": 2e-5}) is False
    assert _post_cast_gate_ok(**{**base, "frz_leak": 2e-5, "has_frozen": False}) is True
    assert _post_cast_gate_ok(**{**base, "omega_after": float("nan")}) is False

    # End-to-end float32/complex64 verification: post-cast rollback triggered cleanly when gate fails
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(
        k_space, orbs, 3, 2, seed=211, is_complex=False, dtype=torch.float32
    )
    for tspec in ("periodic", "orbital"):
        res = disentangle_subspace(
            outer,
            initial_frame=init,
            transport=tspec,
            method="grassmann",
            max_iter=40,
            grad_tol=1e-12,
            orthonormality_tol=1e-4,
        )
        ext_after = float(
            gauge_invariant_spread(res["subspace"], transport=tspec).item()
        )
        assert res["omega_i_after"] == pytest.approx(ext_after, abs=1e-6)
        assert res["omega_i_after"] <= res["omega_i_before"] + 1e-4
        assert res["stop_reason"] != "grad_tol" or res["final_grad_norm"] <= 1e-12

    # Force a post-cast gate failure end-to-end and verify full rollback contract
    monkeypatch.setattr(
        "qten.wannier.disentangle._post_cast_gate_ok", lambda **_kw: False
    )
    r_rb = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        method="grassmann",
        max_iter=5,
        orthonormality_tol=1e-4,
    )
    assert r_rb["rolled_back"] is True
    assert r_rb["changed"] is False
    assert r_rb["converged"] is False
    assert r_rb["stop_reason"] == "stalled"
    assert float((r_rb["subspace"].data - init.data).abs().amax().item()) == 0.0


def test_grassmann_tiny_step_stalled_not_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=221)
    res = disentangle_subspace(
        outer,
        initial_frame=init,
        method="grassmann",
        step_size=1e-13,
        relative_drop_tol=1e-11,
        stall_steps=3,
        max_iter=10,
    )
    assert res["converged"] is False
    assert res["stop_reason"] in ("stalled", "line_search_failed")
    assert res["final_grad_norm"] > 1e-2


def test_custom_stencil_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((3,), distinct_offsets=False, n_orb_per_site=2)
    outer, init, _ = _nested_frames(k_space, orbs, 2, 1, seed=231)
    good_nb = np.array([[1, 2, 0]], dtype=np.int64)
    good_b = np.array([[1.0]], dtype=np.float64)
    good_w = np.array([1.0], dtype=np.float64)

    def _mk(
        *,
        nb: np.ndarray = good_nb,
        b: np.ndarray = good_b,
        w: np.ndarray = good_w,
        shifts: np.ndarray | None = None,
    ) -> NeighborStencil:
        sh = np.zeros_like(b, dtype=np.int64) if shifts is None else shifts
        sm = np.zeros((1, 1), dtype=np.float64)
        return NeighborStencil(
            scheme="shortest_shell",
            units="dimensionless",
            b_vectors=b,
            weights=w,
            shifts=sh,
            neighbors=nb,
            second_moment=sm,
            span_rank=0,
            include_orbital_phase=False,
            orbital_phases=None,
            shape=(3,),
            orbital_space=orbs,
            momentum_space=k_space,
            transport=PeriodicTransport(),
        )

    bad_stencils = [
        _mk(w=np.array([float("nan")])),
        _mk(w=np.array([float("inf")])),
        _mk(b=np.array([[float("nan")]])),
        _mk(nb=np.array([[-1, 0, 1]], dtype=np.int64)),
        _mk(nb=np.array([[0, 1, 3]], dtype=np.int64)),
        _mk(
            nb=np.zeros((0, 3), dtype=np.int64),
            b=np.zeros((0, 1), dtype=np.float64),
            w=np.zeros((0,), dtype=np.float64),
        ),
        _mk(shifts=np.zeros((2, 1), dtype=np.int64)),
    ]
    for st in bad_stencils:
        with pytest.raises(ValueError):
            gauge_invariant_spread(init, stencil=st)
        with pytest.raises(ValueError):
            disentangle_subspace(outer, initial_frame=init, stencil=st)

    # Pre-conversion dtype checks: reject float/bool neighbors and shifts at construction
    for bad_nb in (
        np.array([[0.9, 1.2, 2.8]]),
        np.array([[True, False, True]]),
    ):
        with pytest.raises(TypeError):
            _mk(nb=bad_nb)
    for bad_sh in (
        np.array([[0.5]]),
        np.array([[True]]),
    ):
        with pytest.raises(TypeError):
            _mk(shifts=bad_sh)


def test_fixed_point_chunked_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 4, 2, 1, seed=241)
    for use_frz in (None, frz):
        r_full = disentangle_subspace(
            outer,
            initial_frame=init,
            frozen_frame=use_frz,
            method="fixed_point",
            max_iter=8,
        )
        r_chk = disentangle_subspace(
            outer,
            initial_frame=init,
            frozen_frame=use_frz,
            method="fixed_point",
            max_iter=8,
            chunk_k=2,
        )
        assert r_full["omega_i_after"] == pytest.approx(
            r_chk["omega_i_after"], abs=1e-12
        )
        assert r_full["final_grad_norm"] == pytest.approx(
            r_chk["final_grad_norm"], abs=1e-12
        )
        assert _proj_diff(r_full["subspace"], r_chk["subspace"]) < 1e-12


def test_fixed_point_tiny_mix_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((2,), distinct_offsets=False, n_orb_per_site=2)
    theta = 0.4
    o_np = np.broadcast_to(np.eye(2, dtype=np.float64), (2, 2, 2)).copy()
    q_np = np.array(
        [[[1.0], [0.0]], [[math.cos(theta)], [math.sin(theta)]]],
        dtype=np.float64,
    )
    outer = Tensor(data=torch.tensor(o_np), dims=(k_space, orbs, IndexSpace.linear(2)))
    init = Tensor(data=torch.tensor(q_np), dims=(k_space, orbs, IndexSpace.linear(1)))
    nb = np.array([[1, 0]], dtype=np.int64)
    st = _custom_stencil(
        k_space,
        orbs,
        neighbors=nb,
        b_vectors=np.array([[1.0]], dtype=np.float64),
        weights=np.array([1.0], dtype=np.float64),
        shape=(2,),
    )
    res = disentangle_subspace(
        outer,
        initial_frame=init,
        stencil=st,
        method="fixed_point",
        mix=1e-13,
        relative_drop_tol=1e-12,
        stall_steps=3,
        max_iter=15,
    )
    assert res["converged"] is False
    assert res["stop_reason"] == "stalled"
    assert res["final_grad_norm"] > 1.0


def test_preconditioner_identity_matches_grassmann(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, frz = _nested_frames(k_space, orbs, 3, 2, 1, seed=301)
    n_k, n_orb, m_outer = outer.data.shape

    d_diag = Tensor(
        data=torch.ones((n_k, m_outer), dtype=torch.float64),
        dims=(k_space, outer.dims[2]),
    )
    d_orb = Tensor(
        data=torch.eye(n_orb, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, n_orb, n_orb)
        .clone(),
        dims=(k_space, orbs, orbs),
    )
    d_col = Tensor(
        data=torch.eye(m_outer, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, m_outer, m_outer)
        .clone(),
        dims=(k_space, outer.dims[2], outer.dims[2]),
    )

    for use_frz in (None, frz):
        ref = disentangle_subspace(
            outer, initial_frame=init, frozen_frame=use_frz, max_iter=15
        )
        for p in (d_diag, d_orb, d_col):
            got = disentangle_subspace(
                outer,
                initial_frame=init,
                frozen_frame=use_frz,
                preconditioner=p,
                max_iter=15,
            )
            assert got["omega_i_after"] == pytest.approx(
                ref["omega_i_after"], abs=1e-12
            )
            assert got["final_grad_norm"] == pytest.approx(
                ref["final_grad_norm"], abs=1e-12
            )
            assert got["preconditioned_grad_norm"] == pytest.approx(
                ref["final_grad_norm"], abs=1e-12
            )
            assert got["directional_derivative"] == pytest.approx(
                -(ref["final_grad_norm"] ** 2), abs=1e-12
            )
            assert got["last_accepted_step"] == pytest.approx(
                ref["last_accepted_step"], abs=1e-12
            )
            assert _proj_diff(got["subspace"], ref["subspace"]) < 1e-11
            assert got["preconditioner_null"] is False


def test_preconditioner_zero_detects_null_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=311)
    n_k, _n_orb, m_outer = outer.data.shape
    d_zero = Tensor(
        data=torch.zeros((n_k, m_outer), dtype=torch.float64),
        dims=(k_space, outer.dims[2]),
    )
    res = disentangle_subspace(
        outer, initial_frame=init, preconditioner=d_zero, max_iter=10
    )
    assert res["stop_reason"] == "preconditioner_null"
    assert res["preconditioner_null"] is True
    assert res["converged"] is False
    assert res["changed"] is False
    assert res["accepted_steps"] == 0
    assert res["final_grad_norm"] > 1e-2
    assert res["preconditioned_grad_norm"] == 0.0
    assert res["directional_derivative"] == 0.0


def test_preconditioner_rank_deficient_preserves_frozen_in_k_dependent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((4,), distinct_offsets=True, n_orb_per_site=2)
    n_k = k_space.dim
    outer = Tensor(
        data=_rand_unitary(n_k, 4, seed=321),
        dims=(k_space, orbs, IndexSpace.linear(4)),
    )
    # k-dependent kernel: k=0 locks 1 column inside Q0; k=1 locks 2 columns inside Q0; k>=2 locks 0
    w_diag = torch.ones((n_k, 4), dtype=torch.float64)
    w_diag[0, 0] = 0.0
    w_diag[1, 0] = 0.0
    w_diag[1, 1] = 0.0
    d_t = Tensor(data=w_diag, dims=(k_space, outer.dims[2]))
    init = Tensor(
        data=outer.data[:, :, :2].clone(),
        dims=(k_space, orbs, IndexSpace.linear(2)),
    )
    res = disentangle_subspace(
        outer, initial_frame=init, preconditioner=d_t, max_iter=20
    )
    assert res["omega_i_after"] < res["omega_i_before"]
    assert res["preconditioner_null"] is False
    # Verify frozen-in kernel vectors remain strictly inside col(subspace)
    for k_idx, cols in ((0, [0]), (1, [0, 1])):
        q_k = res["subspace"].data[k_idx]
        for c in cols:
            u_k = outer.data[k_idx, :, c : c + 1]
            leak = float(torch.linalg.norm(u_k - q_k @ (q_k.mH @ u_k)).item())
            assert leak < 1e-12


def test_preconditioner_rank_deficient_preserves_frozen_out_k_dependent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((4,), distinct_offsets=True, n_orb_per_site=2)
    n_k = k_space.dim
    outer = Tensor(
        data=_rand_unitary(n_k, 4, seed=331),
        dims=(k_space, orbs, IndexSpace.linear(4)),
    )
    # k-dependent frozen-out kernel vectors (columns 2, 3 orthogonal to Q0 = cols 0, 1)
    w_diag = torch.ones((n_k, 4), dtype=torch.float64)
    w_diag[0, 3] = 0.0
    w_diag[2, 2] = 0.0
    w_diag[2, 3] = 0.0
    d_t = Tensor(data=w_diag, dims=(k_space, outer.dims[2]))
    init = Tensor(
        data=outer.data[:, :, :2].clone(),
        dims=(k_space, orbs, IndexSpace.linear(2)),
    )
    res = disentangle_subspace(
        outer, initial_frame=init, preconditioner=d_t, max_iter=20
    )
    assert res["omega_i_after"] < res["omega_i_before"]
    for k_idx, cols in ((0, [3]), (2, [2, 3])):
        q_k = res["subspace"].data[k_idx]
        for c in cols:
            u_k = outer.data[k_idx, :, c : c + 1]
            ov = float(torch.linalg.norm(q_k.mH @ u_k).item())
            assert ov < 1e-12


def test_preconditioner_incompatible_kernel_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((3,), distinct_offsets=False, n_orb_per_site=2)
    o_np = np.broadcast_to(np.eye(2, dtype=np.float64), (3, 2, 2)).copy()
    angles = np.array([math.pi / 4.0, 0.2, -0.3], dtype=np.float64)
    q_np = np.stack([np.cos(angles), np.sin(angles)], axis=-1)[:, :, None]
    outer = Tensor(data=torch.tensor(o_np), dims=(k_space, orbs, IndexSpace.linear(2)))
    init = Tensor(data=torch.tensor(q_np), dims=(k_space, orbs, IndexSpace.linear(1)))
    d_t = Tensor(
        data=torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64),
        dims=(k_space, outer.dims[2]),
    )
    with pytest.raises(ValueError, match="incompatible with preconditioner kernel"):
        disentangle_subspace(outer, initial_frame=init, preconditioner=d_t)

    res = disentangle_subspace(
        outer,
        initial_frame=init,
        preconditioner=d_t,
        check_kernel_compatibility=False,
        max_iter=10,
    )
    assert res["omega_i_after"] <= res["omega_i_before"] + 1e-12
    assert res["directional_derivative"] <= 1e-14


def test_preconditioner_positive_scaling_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=341)
    n_k, _n_orb, m_outer = outer.data.shape
    rng = np.random.default_rng(342)
    w_raw = torch.tensor(
        rng.uniform(0.2, 1.5, size=(n_k, m_outer)), dtype=torch.float64
    )
    scale = 3.7
    d1 = Tensor(data=w_raw, dims=(k_space, outer.dims[2]))
    d2 = Tensor(data=w_raw * scale, dims=(k_space, outer.dims[2]))

    # Explicit step_size scaled by 1 / c^2
    r1 = disentangle_subspace(
        outer, initial_frame=init, preconditioner=d1, step_size=0.5, max_iter=10
    )
    r2 = disentangle_subspace(
        outer,
        initial_frame=init,
        preconditioner=d2,
        step_size=0.5 / (scale * scale),
        max_iter=10,
    )
    assert r1["omega_i_after"] == pytest.approx(r2["omega_i_after"], abs=1e-12)
    assert r2["preconditioned_grad_norm"] == pytest.approx(
        r1["preconditioned_grad_norm"] * (scale * scale), rel=1e-11
    )
    assert r2["directional_derivative"] == pytest.approx(
        r1["directional_derivative"] * (scale * scale), rel=1e-11
    )
    assert _proj_diff(r1["subspace"], r2["subspace"]) < 1e-11

    # Auto step_size=None also preserves identical trajectory under D -> c D
    a1 = disentangle_subspace(outer, initial_frame=init, preconditioner=d1, max_iter=10)
    a2 = disentangle_subspace(outer, initial_frame=init, preconditioner=d2, max_iter=10)
    assert a1["omega_i_after"] == pytest.approx(a2["omega_i_after"], abs=1e-12)
    assert _proj_diff(a1["subspace"], a2["subspace"]) < 1e-11


def test_preconditioner_directional_derivative_vs_fd_and_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=3
    )
    outer, init, frz = _nested_frames(k_space, orbs, 5, 3, 1, seed=351)
    assert frz is not None
    n_k, n_orb, m_outer = outer.data.shape

    rng = np.random.default_rng(352)
    a_orb = rng.normal(size=(n_k, n_orb, n_orb)) + 1j * rng.normal(
        size=(n_k, n_orb, n_orb)
    )
    d_orb = Tensor(
        data=torch.tensor(
            np.matmul(a_orb, a_orb.conj().transpose(0, 2, 1)), dtype=torch.complex128
        ),
        dims=(k_space, orbs, orbs),
    )
    a_col = rng.normal(size=(n_k, m_outer, m_outer)) + 1j * rng.normal(
        size=(n_k, m_outer, m_outer)
    )
    d_col = Tensor(
        data=torch.tensor(
            np.matmul(a_col, a_col.conj().transpose(0, 2, 1)), dtype=torch.complex128
        ),
        dims=(k_space, outer.dims[2], outer.dims[2]),
    )
    d_diag = Tensor(
        data=torch.tensor(
            rng.uniform(0.1, 2.0, size=(n_k, m_outer)), dtype=torch.float64
        ),
        dims=(k_space, outer.dims[2]),
    )

    # Check FD directional derivative, tangency, descent, and U(r) covariance for each form
    st = build_neighbor_stencil(outer, orbs, transport="orbital")
    b_t, eb_t = _bind_transport_and_phases(
        outer,
        st,
        st.transport,
        False,
        device=outer.data.device,
        work_dtype=torch.complex128,
    )
    nb_t = torch.from_numpy(np.array(st.neighbors, dtype=np.int64, copy=True))
    w_sum = float(np.sum(st.weights))
    f_free = orthogonal_complement(frz, ambient=outer, method="eigh").data.to(
        torch.complex128
    )
    x0 = orthogonal_complement(frz, ambient=init, method="eigh").data.to(
        torch.complex128
    )
    y0 = _grassmann_retract_polar(torch.matmul(f_free.mH, x0), None, 0.0, None)
    assert y0 is not None
    frz_w = frz.data.to(torch.complex128)
    e_ff = _precompute_frozen_frozen_overlap(
        frz_w, st.b_vectors, st.weights, nb_t, b_t, eb_t, None
    )
    _om, grad, _gn = _eval_omega_and_grad(
        y0,
        f_free,
        frz_w,
        e_ff,
        st.b_vectors,
        st.weights,
        nb_t,
        b_t,
        eb_t,
        weight_sum=w_sum,
        total_rank=3,
        chunk_k=None,
    )
    u_gauge = _rand_unitary(n_k, 2, seed=355)

    for p in (d_diag, d_orb, d_col):
        df, d_is_diag, _dm = _prepare_psd_preconditioner(
            p,
            outer,
            outer.data,
            f_free,
            y0,
            n_frozen=1,
            work_dtype=torch.complex128,
            preconditioner_tol=1e-10,
            orth_tol_val=1e-6,
            check_kernel_compatibility=True,
            chunk_k=None,
        )
        xi, p_gn, dd = _apply_psd_preconditioner(y0, grad, df, d_is_diag, None)
        # Tangency: Y^H Xi == 0
        assert float(torch.matmul(y0.mH, xi).abs().amax().item()) < 1e-12
        # Descent: <G, Xi>_avg <= 0
        assert dd < 0.0 and p_gn > 0.0
        # Finite difference along Xi matches dd (scale eps by ||Xi|| for O(eps^2) accuracy)
        eps = 1e-6 / max(p_gn, 1.0)
        yp = _grassmann_retract_polar(y0, xi, eps, None)
        ym = _grassmann_retract_polar(y0, xi, -eps, None)
        assert yp is not None and ym is not None
        omp = _eval_omega_only(
            yp,
            f_free,
            frz_w,
            st.b_vectors,
            st.weights,
            nb_t,
            b_t,
            eb_t,
            weight_sum=w_sum,
            total_rank=3,
            chunk_k=None,
        )
        omm = _eval_omega_only(
            ym,
            f_free,
            frz_w,
            st.b_vectors,
            st.weights,
            nb_t,
            b_t,
            eb_t,
            weight_sum=w_sum,
            total_rank=3,
            chunk_k=None,
        )
        assert abs(dd - (omp - omm) / (2.0 * eps)) / max(abs(dd), 1.0) < 1e-9
        # Gauge covariance: Y -> Y U => Xi -> Xi U
        y_rot = torch.matmul(y0, u_gauge)
        g_rot = torch.matmul(grad, u_gauge)
        xi_rot, _pr, _dr = _apply_psd_preconditioner(y_rot, g_rot, df, d_is_diag, None)
        assert float((xi_rot - torch.matmul(xi, u_gauge)).abs().amax().item()) < 1e-12

    # Non-unitary ProjectedTransport with preconditioner works end-to-end
    child_sp = IndexSpace.linear(4)
    w_proj = Tensor(
        data=_rand_iso(n_k, orbs.dim, 4, seed=361), dims=(k_space, orbs, child_sp)
    )
    pt = ProjectedTransport(w_proj, parent=OrbitalEmbedding.from_space(orbs))
    c_out = Tensor(
        data=_rand_iso(n_k, 4, 3, seed=362),
        dims=(k_space, child_sp, IndexSpace.linear(3)),
    )
    c_init = Tensor(
        data=torch.matmul(c_out.data, _rand_iso(n_k, 3, 2, seed=363)),
        dims=(k_space, child_sp, IndexSpace.linear(2)),
    )
    c_d = Tensor(
        data=torch.tensor(rng.uniform(0.2, 1.5, size=(n_k, 3)), dtype=torch.float64),
        dims=(k_space, c_out.dims[2]),
    )
    r_pt = disentangle_subspace(
        c_out, initial_frame=c_init, transport=pt, preconditioner=c_d, max_iter=15
    )
    assert r_pt["omega_i_after"] < r_pt["omega_i_before"]

    # Reject non-Hermitian, indefinite, and fixed_point preconditioners
    bad_nh = d_col.data.clone()
    bad_nh[0, 0, 1] += 1.0
    with pytest.raises(ValueError, match="Hermitian"):
        disentangle_subspace(
            outer,
            initial_frame=init,
            preconditioner=Tensor(data=bad_nh, dims=d_col.dims),
        )
    bad_indef = d_diag.data.clone()
    bad_indef[0, 0] = -0.5
    with pytest.raises(ValueError, match="nonnegative"):
        disentangle_subspace(
            outer,
            initial_frame=init,
            preconditioner=Tensor(data=bad_indef, dims=d_diag.dims),
        )
    with pytest.raises(ValueError, match="grassmann"):
        disentangle_subspace(
            outer, initial_frame=init, method="fixed_point", preconditioner=d_diag
        )


def test_preconditioner_extreme_positive_scaling_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=2
    )
    outer, init, _ = _nested_frames(k_space, orbs, 3, 2, seed=371)
    n_k, _n_orb, m_outer = outer.data.shape
    w_base = np.tile(np.array([1.0, 0.05, 0.4], dtype=np.float64), (n_k, 1))
    u_rot = _rand_unitary(n_k, m_outer, seed=372)
    d_base_diag = torch.tensor(w_base, dtype=torch.float64)
    d_base_dense = torch.matmul(
        u_rot * d_base_diag.to(dtype=torch.complex128).unsqueeze(-2),
        u_rot.mH,
    )
    scales = (1e-12, 1e-9, 1.0, 3.7, 1e9, 1e12)

    for is_dense in (False, True):
        if is_dense:
            p_ref = Tensor(
                data=d_base_dense, dims=(k_space, outer.dims[2], outer.dims[2])
            )
        else:
            p_ref = Tensor(data=d_base_diag, dims=(k_space, outer.dims[2]))

        # Non-commuting initial_frame must stay kernel-rank 0 at every positive scale
        ref_auto = disentangle_subspace(
            outer,
            initial_frame=init,
            preconditioner=p_ref,
            check_kernel_compatibility=True,
            max_iter=8,
        )
        ref_exp = disentangle_subspace(
            outer,
            initial_frame=init,
            preconditioner=p_ref,
            check_kernel_compatibility=True,
            step_size=0.25,
            max_iter=8,
        )
        assert ref_auto["last_accepted_step"] is not None
        assert ref_exp["last_accepted_step"] is not None

        for scale in scales:
            if is_dense:
                p_s = Tensor(
                    data=d_base_dense * scale,
                    dims=(k_space, outer.dims[2], outer.dims[2]),
                )
            else:
                p_s = Tensor(data=d_base_diag * scale, dims=(k_space, outer.dims[2]))

            got_auto = disentangle_subspace(
                outer,
                initial_frame=init,
                preconditioner=p_s,
                check_kernel_compatibility=True,
                max_iter=8,
            )
            assert got_auto["stop_reason"] == ref_auto["stop_reason"]
            assert got_auto["accepted_steps"] == ref_auto["accepted_steps"]
            assert got_auto["omega_i_after"] == pytest.approx(
                ref_auto["omega_i_after"], abs=1e-12
            )
            assert got_auto["omega_i_history"] == pytest.approx(
                ref_auto["omega_i_history"], abs=1e-12
            )
            assert _proj_diff(got_auto["subspace"], ref_auto["subspace"]) < 1e-11
            assert got_auto["last_accepted_step"] is not None
            assert (got_auto["last_accepted_step"] * scale) * scale == pytest.approx(
                ref_auto["last_accepted_step"], rel=1e-11
            )
            assert (
                got_auto["preconditioned_grad_norm"] / scale
            ) / scale == pytest.approx(ref_auto["preconditioned_grad_norm"], rel=1e-11)
            assert (
                got_auto["directional_derivative"] / scale
            ) / scale == pytest.approx(ref_auto["directional_derivative"], rel=1e-11)

            got_exp = disentangle_subspace(
                outer,
                initial_frame=init,
                preconditioner=p_s,
                check_kernel_compatibility=True,
                step_size=(0.25 / scale) / scale,
                max_iter=8,
            )
            assert got_exp["omega_i_after"] == pytest.approx(
                ref_exp["omega_i_after"], abs=1e-12
            )
            assert _proj_diff(got_exp["subspace"], ref_exp["subspace"]) < 1e-11
            assert got_exp["last_accepted_step"] is not None
            assert (got_exp["last_accepted_step"] * scale) * scale == pytest.approx(
                ref_exp["last_accepted_step"], rel=1e-11
            )

    # Exact unit-weight identity scaling: D = I vs D' = 1e-9 * I => step ratio == 1e18
    nb = np.array([[(i + 1) % n_k for i in range(n_k)]], dtype=np.int64)
    st_unit = _custom_stencil(
        k_space,
        orbs,
        neighbors=nb,
        b_vectors=np.array([[1.0, 0.0]], dtype=np.float64),
        weights=np.array([1.0], dtype=np.float64),
        shape=(3, 2),
    )
    d_id = Tensor(
        data=torch.ones((n_k, m_outer), dtype=torch.float64),
        dims=(k_space, outer.dims[2]),
    )
    d_tiny = Tensor(
        data=torch.full((n_k, m_outer), 1e-9, dtype=torch.float64),
        dims=(k_space, outer.dims[2]),
    )
    r_id = disentangle_subspace(
        outer, initial_frame=init, stencil=st_unit, preconditioner=d_id, max_iter=1
    )
    r_tiny = disentangle_subspace(
        outer, initial_frame=init, stencil=st_unit, preconditioner=d_tiny, max_iter=1
    )
    assert (
        r_id["last_accepted_step"] is not None
        and r_tiny["last_accepted_step"] is not None
    )
    assert r_tiny["last_accepted_step"] / r_id["last_accepted_step"] == pytest.approx(
        1e18, rel=1e-11
    )

    # Scale-invariant PSD rejection on tiny negative operators (diagonal and dense)
    for bad_diag in (
        torch.tensor([[1.0, -0.5, 0.4]] * n_k, dtype=torch.float64) * 1e-12,
        torch.full((n_k, m_outer), -1e-12, dtype=torch.float64),
    ):
        with pytest.raises(ValueError, match="nonnegative"):
            disentangle_subspace(
                outer,
                initial_frame=init,
                preconditioner=Tensor(data=bad_diag, dims=(k_space, outer.dims[2])),
            )
        bad_dense = torch.diag_embed(bad_diag.to(dtype=torch.complex128))
        with pytest.raises(ValueError, match="positive semidefinite"):
            disentangle_subspace(
                outer,
                initial_frame=init,
                preconditioner=Tensor(
                    data=bad_dense, dims=(k_space, outer.dims[2], outer.dims[2])
                ),
            )


def test_preconditioner_kernel_mode_exact_vs_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((4,), distinct_offsets=True, n_orb_per_site=2)
    n_k = k_space.dim
    outer = Tensor(
        data=_rand_unitary(n_k, 4, seed=381)[:, :, :3].contiguous(),
        dims=(k_space, orbs, IndexSpace.linear(3)),
    )
    u_rot = _rand_unitary(n_k, 3, seed=382)
    eigs = torch.tensor([1.0, 1e-12, 0.0], dtype=torch.float64)
    w_diag = eigs.unsqueeze(0).expand(n_k, 3).contiguous()
    d_diag = Tensor(data=w_diag, dims=(k_space, outer.dims[2]))
    d_dense_plain = Tensor(
        data=torch.diag_embed(w_diag.to(dtype=torch.complex128)),
        dims=(k_space, outer.dims[2], outer.dims[2]),
    )
    # Rotated dense matrix with [1.0, 1e-12, 0.0] suffers Davis-Kahan eigenvector
    # mixing ~eps / gap ~ 1e-4 from O(eps) rounding; verify rotated dense with both:
    # (a) [1.0, 1e-8, 0.0] at tol=1e-6 (gap >> eps / tol) and
    # (b) [1.0, 1e-12, 0.0] with exact 0.0 separated in the (0, 2) vs (1) test below.
    eigs_rot = torch.tensor([1.0, 1e-8, 0.0], dtype=torch.float64)
    d_dense_rot = Tensor(
        data=torch.matmul(
            u_rot * eigs_rot.to(dtype=torch.complex128).view(1, 1, 3), u_rot.mH
        ),
        dims=(k_space, outer.dims[2], outer.dims[2]),
    )

    # Frame mixing cols 0 and 1 (strictly orthogonal to exact-zero col 2)
    angles = np.array([0.4, -0.5, 0.7, 0.3], dtype=np.float64)
    c_mix = torch.zeros((n_k, 3, 1), dtype=torch.complex128)
    c_mix[:, 0, 0] = torch.tensor(np.cos(angles), dtype=torch.complex128)
    c_mix[:, 1, 0] = torch.tensor(np.sin(angles), dtype=torch.complex128)
    init_mix = Tensor(
        data=torch.matmul(outer.data, c_mix),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    init_mix_rot = Tensor(
        data=torch.matmul(outer.data, torch.matmul(u_rot, c_mix)),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    # Commuting frame strictly along col 0
    c_col0 = torch.zeros((n_k, 3, 1), dtype=torch.complex128)
    c_col0[:, 0, 0] = 1.0
    init_col0 = Tensor(
        data=torch.matmul(outer.data, c_col0),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    init_col0_rot = Tensor(
        data=torch.matmul(outer.data, torch.matmul(u_rot, c_col0)),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )

    st = build_neighbor_stencil(outer, orbs, transport="orbital")
    b_t, eb_t = _bind_transport_and_phases(
        outer,
        st,
        st.transport,
        False,
        device=outer.data.device,
        work_dtype=torch.complex128,
    )
    nb_t = torch.from_numpy(np.array(st.neighbors, dtype=np.int64, copy=True))
    w_sum = float(np.sum(st.weights))

    cases = (
        ("diag", d_diag, init_mix, init_col0, None, 1e-10),
        ("dense_plain", d_dense_plain, init_mix, init_col0, None, 1e-10),
        ("dense_rot", d_dense_rot, init_mix_rot, init_col0_rot, u_rot, 1e-6),
    )
    for _label, p_t, q_mix, q_col0, rot, p_tol in cases:
        # kernel_mode="exact" preserves soft weight and locks only exact 0.0
        r_ex = disentangle_subspace(
            outer,
            initial_frame=q_mix,
            stencil=st,
            preconditioner=p_t,
            preconditioner_tol=p_tol,
            kernel_mode="exact",
            check_kernel_compatibility=True,
            max_iter=15,
        )
        assert r_ex["omega_i_after"] <= r_ex["omega_i_before"] + 1e-12
        basis_k = outer.data if rot is None else torch.matmul(outer.data, rot)
        col2 = basis_k[:, :, 2:3]
        assert float(
            torch.matmul(r_ex["subspace"].data.mH, col2).abs().amax().item()
        ) < (1e-12 if rot is None else 1e-7)

        # Direct tangent check: col-1 component of Xi is strictly nonzero in exact mode
        y_mix = torch.matmul(outer.data.mH, q_mix.data)
        _om, grad_mix, _gn = _eval_omega_and_grad(
            y_mix,
            outer.data,
            None,
            0.0,
            st.b_vectors,
            st.weights,
            nb_t,
            b_t,
            eb_t,
            weight_sum=w_sum,
            total_rank=1,
            chunk_k=None,
        )
        d_ex, d_is_diag, _dm = _prepare_psd_preconditioner(
            p_t,
            outer,
            outer.data,
            outer.data,
            y_mix,
            n_frozen=0,
            work_dtype=torch.complex128,
            preconditioner_tol=p_tol,
            orth_tol_val=1e-6,
            check_kernel_compatibility=True,
            kernel_mode="exact",
            chunk_k=None,
        )
        xi_ex, _pgn, _dd = _apply_psd_preconditioner(
            y_mix, grad_mix, d_ex, d_is_diag, None
        )
        e1 = torch.zeros((n_k, 3, 1), dtype=torch.complex128)
        e1[:, 1, 0] = 1.0
        if rot is not None:
            e1 = torch.matmul(rot, e1)
        assert float(torch.matmul(e1.mH, xi_ex).abs().amax().item()) > 1e-16

        # kernel_mode="threshold" rejects incompatible soft weight
        with pytest.raises(ValueError, match="incompatible with preconditioner kernel"):
            disentangle_subspace(
                outer,
                initial_frame=q_mix,
                stencil=st,
                preconditioner=p_t,
                preconditioner_tol=p_tol,
                kernel_mode="threshold",
                check_kernel_compatibility=True,
            )

        # kernel_mode="threshold" with commuting frame synchronously zeros soft weight in updates
        y_c0 = torch.matmul(outer.data.mH, q_col0.data)
        d_th, th_is_diag, _dm_th = _prepare_psd_preconditioner(
            p_t,
            outer,
            outer.data,
            outer.data,
            y_c0,
            n_frozen=0,
            work_dtype=torch.complex128,
            preconditioner_tol=p_tol,
            orth_tol_val=1e-6,
            check_kernel_compatibility=True,
            kernel_mode="threshold",
            chunk_k=None,
        )
        _om0, grad_c0, _gn0 = _eval_omega_and_grad(
            y_c0,
            outer.data,
            None,
            0.0,
            st.b_vectors,
            st.weights,
            nb_t,
            b_t,
            eb_t,
            weight_sum=w_sum,
            total_rank=1,
            chunk_k=None,
        )
        xi_th, _pgn_th, _dd_th = _apply_psd_preconditioner(
            y_c0, grad_c0, d_th, th_is_diag, None
        )
        assert float(torch.matmul(e1.mH, xi_th).abs().amax().item()) < 1e-15

        r_th = disentangle_subspace(
            outer,
            initial_frame=q_col0,
            stencil=st,
            preconditioner=p_t,
            preconditioner_tol=p_tol,
            kernel_mode="threshold",
            check_kernel_compatibility=True,
            max_iter=20,
        )
        col1 = basis_k[:, :, 1:2]
        assert (
            float(torch.matmul(r_th["subspace"].data.mH, col1).abs().amax().item())
            < 1e-12
        )

    # Also verify rotated dense [1.0, 1e-12, 1e-12] (no exact 0.0) stays kernel-rank 0 in exact mode
    eigs_soft = torch.tensor([1.0, 1e-12, 1e-12], dtype=torch.float64)
    d_rot_soft = Tensor(
        data=torch.matmul(
            u_rot * eigs_soft.to(dtype=torch.complex128).view(1, 1, 3), u_rot.mH
        ),
        dims=(k_space, outer.dims[2], outer.dims[2]),
    )
    r_soft_ex = disentangle_subspace(
        outer,
        initial_frame=init_mix_rot,
        stencil=st,
        preconditioner=d_rot_soft,
        preconditioner_tol=1e-10,
        kernel_mode="exact",
        check_kernel_compatibility=True,
        max_iter=10,
    )
    assert r_soft_ex["omega_i_after"] <= r_soft_ex["omega_i_before"] + 1e-12
    with pytest.raises(ValueError, match="incompatible with preconditioner kernel"):
        disentangle_subspace(
            outer,
            initial_frame=init_mix_rot,
            stencil=st,
            preconditioner=d_rot_soft,
            preconditioner_tol=1e-10,
            kernel_mode="threshold",
            check_kernel_compatibility=True,
        )


def test_preconditioner_basis_disambiguation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, _orbs = _setup_lattice(
        (3, 2), distinct_offsets=False, n_orb_per_site=3
    )
    sq_space = IndexSpace.linear(3)
    n_k = k_space.dim
    f_data = _rand_unitary(n_k, 3, seed=391)
    outer = Tensor(data=f_data, dims=(k_space, sq_space, sq_space))
    init = Tensor(
        data=torch.matmul(f_data, _rand_iso(n_k, 3, 2, seed=392)),
        dims=(k_space, sq_space, IndexSpace.linear(2)),
    )
    rng = np.random.default_rng(393)
    a_mat = rng.normal(size=(n_k, 3, 3)) + 1j * rng.normal(size=(n_k, 3, 3))
    d_mat = torch.tensor(
        np.matmul(a_mat, a_mat.conj().transpose(0, 2, 1)), dtype=torch.complex128
    )
    d_t = Tensor(data=d_mat, dims=(k_space, sq_space, sq_space))
    d_pulled = Tensor(
        data=torch.matmul(f_data.mH, torch.matmul(d_mat, f_data)),
        dims=(k_space, sq_space, sq_space),
    )

    with pytest.raises(ValueError, match="ambiguous"):
        disentangle_subspace(
            outer, initial_frame=init, transport="periodic", preconditioner=d_t
        )

    r_orb = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        preconditioner=d_t,
        preconditioner_basis="orbital",
        max_iter=10,
    )
    r_pulled = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        preconditioner=d_pulled,
        preconditioner_basis="outer",
        max_iter=10,
    )
    r_out = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        preconditioner=d_t,
        preconditioner_basis="outer",
        max_iter=10,
    )
    assert _proj_diff(r_orb["subspace"], r_pulled["subspace"]) < 1e-11
    assert r_orb["omega_i_after"] == pytest.approx(r_pulled["omega_i_after"], abs=1e-12)
    assert _proj_diff(r_orb["subspace"], r_out["subspace"]) > 1e-3

    d_diag = Tensor(
        data=torch.ones((n_k, 3), dtype=torch.float64), dims=(k_space, sq_space)
    )
    with pytest.raises(ValueError, match="orbital"):
        disentangle_subspace(
            outer,
            initial_frame=init,
            transport="periodic",
            preconditioner=d_diag,
            preconditioner_basis="orbital",
        )


def test_preconditioner_validated_on_no_free_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, _orbs = _setup_lattice(
        (3,), distinct_offsets=False, n_orb_per_site=3
    )
    sq_space = IndexSpace.linear(3)
    n_k = k_space.dim
    f_data = _rand_unitary(n_k, 3, seed=401)
    outer = Tensor(data=f_data, dims=(k_space, sq_space, sq_space))
    init_full = Tensor(
        data=f_data.clone(), dims=(k_space, sq_space, IndexSpace.linear(3))
    )
    init_sub = Tensor(
        data=f_data[:, :, :2].clone(), dims=(k_space, sq_space, IndexSpace.linear(2))
    )
    frz_eq = Tensor(
        data=f_data[:, :, :2].clone(), dims=(k_space, sq_space, IndexSpace.linear(2))
    )

    good_d = Tensor(
        data=torch.ones((n_k, 3), dtype=torch.float64), dims=(k_space, sq_space)
    )
    nan_d = Tensor(
        data=torch.tensor([[float("nan"), 1.0, 1.0]] * n_k, dtype=torch.float64),
        dims=(k_space, sq_space),
    )
    neg_d = Tensor(
        data=torch.tensor([[1.0, -0.5, 1.0]] * n_k, dtype=torch.float64),
        dims=(k_space, sq_space),
    )
    wrong_shape_d = Tensor(
        data=torch.ones((n_k, 2), dtype=torch.float64),
        dims=(k_space, IndexSpace.linear(2)),
    )
    nh_mat = torch.eye(3, dtype=torch.complex128).unsqueeze(0).expand(n_k, 3, 3).clone()
    nh_mat[0, 0, 1] = 2.0
    nh_d = Tensor(data=nh_mat, dims=(k_space, sq_space, sq_space))
    ambig_d = Tensor(
        data=torch.eye(3, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, 3, 3)
        .clone(),
        dims=(k_space, sq_space, sq_space),
    )

    for init_t, frz_t in ((init_full, None), (init_sub, frz_eq)):
        r_ok = disentangle_subspace(
            outer,
            initial_frame=init_t,
            frozen_frame=frz_t,
            transport="periodic",
            preconditioner=good_d,
        )
        assert r_ok["stop_reason"] == "no_free_dimensions"
        with pytest.raises(ValueError, match="non-finite"):
            disentangle_subspace(
                outer,
                initial_frame=init_t,
                frozen_frame=frz_t,
                transport="periodic",
                preconditioner=nan_d,
            )
        with pytest.raises(ValueError, match="nonnegative"):
            disentangle_subspace(
                outer,
                initial_frame=init_t,
                frozen_frame=frz_t,
                transport="periodic",
                preconditioner=neg_d,
            )
        with pytest.raises(ValueError, match="cannot be aligned|match"):
            disentangle_subspace(
                outer,
                initial_frame=init_t,
                frozen_frame=frz_t,
                transport="periodic",
                preconditioner=wrong_shape_d,
            )
        with pytest.raises(ValueError, match="Hermitian"):
            disentangle_subspace(
                outer,
                initial_frame=init_t,
                frozen_frame=frz_t,
                transport="periodic",
                preconditioner=nh_d,
                preconditioner_basis="outer",
            )
        with pytest.raises(ValueError, match="ambiguous"):
            disentangle_subspace(
                outer,
                initial_frame=init_t,
                frozen_frame=frz_t,
                transport="periodic",
                preconditioner=ambig_d,
            )


def test_preconditioner_unprojected_diagonal_rank3_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((4,), distinct_offsets=True, n_orb_per_site=2)
    n_k = k_space.dim
    outer = Tensor(
        data=_rand_unitary(n_k, 4, seed=411)[:, :, :3].contiguous(),
        dims=(k_space, orbs, IndexSpace.linear(3)),
    )
    eigs = torch.tensor([1.0, 1e-15, 0.0], dtype=torch.float64)
    w_diag = eigs.unsqueeze(0).expand(n_k, 3).contiguous()
    d_r2 = Tensor(data=w_diag, dims=(k_space, outer.dims[2]))
    d_r3 = Tensor(
        data=torch.diag_embed(w_diag.to(dtype=torch.complex128)),
        dims=(k_space, outer.dims[2], outer.dims[2]),
    )
    angles = np.array([0.4, -0.5, 0.7, 0.3], dtype=np.float64)
    c_mix = torch.zeros((n_k, 3, 1), dtype=torch.complex128)
    c_mix[:, 0, 0] = torch.tensor(np.cos(angles), dtype=torch.complex128)
    c_mix[:, 1, 0] = torch.tensor(np.sin(angles), dtype=torch.complex128)
    init = Tensor(
        data=torch.matmul(outer.data, c_mix),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    st = build_neighbor_stencil(outer, orbs, transport="orbital")
    b_t, eb_t = _bind_transport_and_phases(
        outer,
        st,
        st.transport,
        False,
        device=outer.data.device,
        work_dtype=torch.complex128,
    )
    nb_t = torch.from_numpy(np.array(st.neighbors, dtype=np.int64, copy=True))
    y_mix = torch.matmul(outer.data.mH, init.data)
    _om, grad_mix, _gn = _eval_omega_and_grad(
        y_mix,
        outer.data,
        None,
        0.0,
        st.b_vectors,
        st.weights,
        nb_t,
        b_t,
        eb_t,
        weight_sum=float(np.sum(st.weights)),
        total_rank=1,
        chunk_k=None,
    )
    d2, diag2, _m2 = _prepare_psd_preconditioner(
        d_r2,
        outer,
        outer.data,
        outer.data,
        y_mix,
        n_frozen=0,
        work_dtype=torch.complex128,
        preconditioner_tol=1e-10,
        orth_tol_val=1e-6,
        check_kernel_compatibility=True,
        kernel_mode="exact",
        chunk_k=None,
    )
    d3, diag3, _m3 = _prepare_psd_preconditioner(
        d_r3,
        outer,
        outer.data,
        outer.data,
        y_mix,
        n_frozen=0,
        work_dtype=torch.complex128,
        preconditioner_tol=1e-10,
        orth_tol_val=1e-6,
        check_kernel_compatibility=True,
        kernel_mode="exact",
        chunk_k=None,
    )
    assert diag2 is True and diag3 is True
    xi2, _p2, _dd2 = _apply_psd_preconditioner(y_mix, grad_mix, d2, diag2, None)
    xi3, _p3, _dd3 = _apply_psd_preconditioner(y_mix, grad_mix, d3, diag3, None)
    assert float(xi2[:, 1, 0].abs().amax().item()) > 1e-18
    assert float((xi2 - xi3).abs().amax().item()) == 0.0

    r2 = disentangle_subspace(
        outer,
        initial_frame=init,
        stencil=st,
        preconditioner=d_r2,
        kernel_mode="exact",
        max_iter=15,
    )
    r3 = disentangle_subspace(
        outer,
        initial_frame=init,
        stencil=st,
        preconditioner=d_r3,
        kernel_mode="exact",
        max_iter=15,
    )
    assert r2["omega_i_after"] == pytest.approx(r3["omega_i_after"], abs=1e-14)
    assert _proj_diff(r2["subspace"], r3["subspace"]) < 1e-13
    assert (
        float(
            torch.matmul(r3["subspace"].data.mH, outer.data[:, :, 2:3])
            .abs()
            .amax()
            .item()
        )
        < 1e-12
    )


def test_preconditioner_null_semantics_and_rollback_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((3,), distinct_offsets=False, n_orb_per_site=2)
    n_k = k_space.dim
    outer = Tensor(
        data=torch.eye(2, dtype=torch.float64).unsqueeze(0).expand(n_k, 2, 2).clone(),
        dims=(k_space, orbs, IndexSpace.linear(2)),
    )
    # Gradient lies purely along dim 1 where weight is 1e-12 (strictly positive, no kernel)
    angles = np.array([1e-3, -1e-3, 1e-3], dtype=np.float64)
    q_np = np.stack([np.cos(angles), np.sin(angles)], axis=-1)[:, :, None]
    init_sup = Tensor(
        data=torch.tensor(q_np), dims=(k_space, orbs, IndexSpace.linear(1))
    )
    d_soft = Tensor(
        data=torch.tensor([[1.0, 1e-12]] * n_k, dtype=torch.float64),
        dims=(k_space, outer.dims[2]),
    )
    r_null = disentangle_subspace(
        outer,
        initial_frame=init_sup,
        transport="periodic",
        preconditioner=d_soft,
        grad_tol=1e-6,
        max_iter=10,
    )
    assert r_null["stop_reason"] == "preconditioner_null"
    assert r_null["converged"] is False
    assert r_null["preconditioner_null"] is True
    assert r_null["encountered_preconditioner_null"] is True

    # Forced post-cast rollback after hitting null mid-run splits returned vs encountered flags
    orig_apply = _apply_psd_preconditioner
    call_count = {"n": 0}

    def _fake_apply(
        y: torch.Tensor,
        grad: torch.Tensor,
        d_free: torch.Tensor | None,
        d_is_diag: bool,
        chunk_k: int | None,
    ) -> tuple[torch.Tensor, float, float]:
        call_count["n"] += 1
        xi, p_gn, dd = orig_apply(y, grad, d_free, d_is_diag, chunk_k)
        # On post-step check (call 2), emulate hitting null; initial/rollback calls remain active
        if call_count["n"] == 2:
            return torch.zeros_like(xi), 0.0, 0.0
        return xi, p_gn, dd

    angles_big = np.array([0.4, -0.5, 0.6], dtype=np.float64)
    init_big = Tensor(
        data=torch.tensor(
            np.stack([np.cos(angles_big), np.sin(angles_big)], axis=-1)[:, :, None]
        ),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    d_unit = Tensor(
        data=torch.ones((n_k, 2), dtype=torch.float64), dims=(k_space, outer.dims[2])
    )
    monkeypatch.setattr(
        "qten.wannier.disentangle._apply_psd_preconditioner", _fake_apply
    )
    monkeypatch.setattr(
        "qten.wannier.disentangle._post_cast_gate_ok", lambda **_kw: False
    )
    r_rb = disentangle_subspace(
        outer,
        initial_frame=init_big,
        transport="periodic",
        preconditioner=d_unit,
        grad_tol=1e-6,
        max_iter=5,
    )
    assert r_rb["rolled_back"] is True
    assert r_rb["preconditioner_null"] is False
    assert r_rb["encountered_preconditioner_null"] is True


def test_complement_vs_primal_exact_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice(
        (3, 2), distinct_offsets=True, n_orb_per_site=3
    )
    n_k, n_orb = k_space.dim, orbs.dim

    # Build non-centrosymmetric stencil with unequal weights, self-loop, and duplicate target
    coords = np.rint(
        np.asarray(k_space.fractional_coords(), dtype=np.float64) * np.array([3.0, 2.0])
    ).astype(int)
    coords[:, 0] %= 3
    coords[:, 1] %= 2
    idx_map = {(int(r[0]), int(r[1])): i for i, r in enumerate(coords)}
    nb_px = np.array(
        [idx_map[((int(r[0]) + 1) % 3, int(r[1]))] for r in coords], dtype=np.int64
    )
    nb_mx = np.array(
        [idx_map[((int(r[0]) - 1) % 3, int(r[1]))] for r in coords], dtype=np.int64
    )
    nb_py = np.array(
        [idx_map[(int(r[0]), (int(r[1]) + 1) % 2)] for r in coords], dtype=np.int64
    )
    nb_self = np.arange(n_k, dtype=np.int64)
    nb_asym = np.stack([nb_px, nb_mx, nb_py, nb_py, nb_self], axis=0)
    b_asym = np.array(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, math.pi], [0.0, -math.pi], [0.0, 0.0]],
        dtype=np.float64,
    )
    w_asym = np.array([0.31, 0.17, 0.22, 0.14, 0.16], dtype=np.float64)
    ph_asym = OrbitalEmbedding.from_space(orbs).phases_numpy(b_asym)
    st_asym = _custom_stencil(
        k_space,
        orbs,
        neighbors=nb_asym,
        b_vectors=b_asym,
        weights=w_asym,
        orbital_phases=ph_asym,
        shape=(3, 2),
    )
    st_orb = build_neighbor_stencil(k_space, orbs, transport="orbital")
    child_sp = IndexSpace.linear(5)
    w_pt = Tensor(
        data=_rand_iso(n_k, n_orb, 5, seed=431), dims=(k_space, orbs, child_sp)
    )
    pt = ProjectedTransport(w_pt, parent=OrbitalEmbedding.from_space(orbs))

    # Helper to compare primal vs complement on arbitrary setup
    def _compare_pair(
        outer: Tensor,
        init: Tensor,
        frz: Tensor | None,
        *,
        stencil: NeighborStencil | None = None,
        transport: object = None,
        method: str = "grassmann",
        precond: Tensor | None = None,
        kernel_mode: str = "exact",
        check_ker: bool = True,
        max_iter: int = 8,
        chunk_k: int | None = None,
    ) -> tuple[dict[str, object], dict[str, object]]:
        rp = disentangle_subspace(
            outer,
            initial_frame=init,
            frozen_frame=frz,
            stencil=stencil,
            transport=transport,  # type: ignore[arg-type]
            method=method,  # type: ignore[arg-type]
            representation="primal",
            preconditioner=precond,
            kernel_mode=kernel_mode,  # type: ignore[arg-type]
            check_kernel_compatibility=check_ker,
            max_iter=max_iter,
            chunk_k=chunk_k,
        )
        rc = disentangle_subspace(
            outer,
            initial_frame=init,
            frozen_frame=frz,
            stencil=stencil,
            transport=transport,  # type: ignore[arg-type]
            method=method,  # type: ignore[arg-type]
            representation="complement",
            preconditioner=precond,
            kernel_mode=kernel_mode,  # type: ignore[arg-type]
            check_kernel_compatibility=check_ker,
            max_iter=max_iter,
            chunk_k=chunk_k,
        )
        assert rp["representation"] == "primal"
        assert rc["representation"] == "complement"
        assert rc["omega_i_after"] == pytest.approx(rp["omega_i_after"], abs=1e-12)
        assert rc["final_grad_norm"] == pytest.approx(rp["final_grad_norm"], abs=1e-11)
        assert _proj_diff(rc["subspace"], rp["subspace"]) < 1e-11
        return rp, rc

    # 1. Direct objective & gradient norm parity + single-step + multi-step (grassmann & fixed_point)
    outer, init, frz = _nested_frames(k_space, orbs, 5, 4, 1, seed=432)
    assert frz is not None
    f_free = orthogonal_complement(frz, ambient=outer, method="eigh").data.to(
        torch.complex128
    )
    x0 = orthogonal_complement(frz, ambient=init, method="eigh").data.to(
        torch.complex128
    )
    y0 = _grassmann_retract_polar(torch.matmul(f_free.mH, x0), None, 0.0, None)
    assert y0 is not None
    z0 = orthogonal_complement(
        Tensor(data=y0, dims=(k_space, IndexSpace.linear(4), IndexSpace.linear(3))),
        rank=1,
        method="eigh",
    ).data
    frz_w = frz.data.to(torch.complex128)
    b_t, eb_t = _bind_transport_and_phases(
        outer,
        st_asym,
        st_asym.transport,
        True,
        device=outer.data.device,
        work_dtype=torch.complex128,
    )
    nb_t = torch.from_numpy(np.array(st_asym.neighbors, dtype=np.int64, copy=True))
    w_sum = float(np.sum(st_asym.weights))
    e_ff = _precompute_frozen_frozen_overlap(
        frz_w, st_asym.b_vectors, st_asym.weights, nb_t, b_t, eb_t, None
    )
    edges = _pair_adjoint_edges(st_asym.weights, st_asym.neighbors, b_t, eb_t)
    m_bias, e_const = _precompute_complement_bias(
        f_free, frz_w, e_ff, edges, st_asym.b_vectors, nb_t, b_t, eb_t, None
    )
    om_p, _gp, gn_p = _eval_omega_and_grad(
        y0,
        f_free,
        frz_w,
        e_ff,
        st_asym.b_vectors,
        st_asym.weights,
        nb_t,
        b_t,
        eb_t,
        weight_sum=w_sum,
        total_rank=4,
        chunk_k=None,
    )
    om_c, _gc, gn_c = _eval_omega_and_grad_comp(
        z0,
        f_free,
        m_bias,
        e_const,
        edges,
        st_asym.b_vectors,
        nb_t,
        b_t,
        eb_t,
        weight_sum=w_sum,
        total_rank=4,
        chunk_k=None,
    )
    assert om_c == pytest.approx(om_p, abs=1e-13)
    assert gn_c == pytest.approx(gn_p, abs=1e-12)
    b_frz = _precompute_frozen_operator(
        f_free, frz_w, st_asym.b_vectors, st_asym.weights, nb_t, b_t, eb_t, None
    )
    mt_p, om_mp, gn_mp = _eval_m_tot_and_omega(
        y0,
        f_free,
        b_frz,
        e_ff,
        st_asym.b_vectors,
        st_asym.weights,
        nb_t,
        b_t,
        eb_t,
        weight_sum=w_sum,
        total_rank=4,
        chunk_k=None,
    )
    mt_c, om_mc, gn_mc = _eval_m_tot_and_omega_comp(
        z0,
        f_free,
        m_bias,
        e_const,
        edges,
        st_asym.b_vectors,
        nb_t,
        b_t,
        eb_t,
        weight_sum=w_sum,
        total_rank=4,
        chunk_k=None,
    )
    assert om_mc == pytest.approx(om_mp, abs=1e-13)
    assert gn_mc == pytest.approx(gn_mp, abs=1e-12)
    assert float((mt_c - mt_p).abs().amax().item()) < 1e-12

    # 2. Single-step & multi-step across orbital, non-centrosymmetric, and frozen setups
    for st_case in (st_orb, st_asym):
        for frz_case in (None, frz):
            for meth in ("grassmann", "fixed_point"):
                _compare_pair(
                    outer, init, frz_case, stencil=st_case, method=meth, max_iter=1
                )
                _compare_pair(
                    outer, init, frz_case, stencil=st_case, method=meth, max_iter=8
                )

    # 3. Non-unitary ProjectedTransport (grassmann & fixed_point, with & without frozen)
    c_out = Tensor(
        data=_rand_iso(n_k, 5, 5, seed=441),
        dims=(k_space, child_sp, IndexSpace.linear(5)),
    )
    c_frz = Tensor(
        data=c_out.data[:, :, :1].clone(),
        dims=(k_space, child_sp, IndexSpace.linear(1)),
    )
    c_init = Tensor(
        data=torch.cat(
            [
                c_frz.data,
                torch.matmul(c_out.data[:, :, 1:], _rand_iso(n_k, 4, 3, seed=442)),
            ],
            dim=-1,
        ),
        dims=(k_space, child_sp, IndexSpace.linear(4)),
    )
    for frz_case in (None, c_frz):
        for meth in ("grassmann", "fixed_point"):
            _compare_pair(
                c_out, c_init, frz_case, transport=pt, method=meth, max_iter=8
            )

    # 4. Rank-deficient PSD preconditioner with k-dependent frozen-in & frozen-out kernels
    _lat_s, k_s, orbs_s = _setup_lattice((4,), distinct_offsets=True, n_orb_per_site=5)
    o_s = Tensor(
        data=_rand_iso(k_s.dim, orbs_s.dim, 5, seed=452),
        dims=(k_s, orbs_s, IndexSpace.linear(5)),
    )
    i_s = Tensor(
        data=o_s.data[:, :, :4].clone(), dims=(k_s, orbs_s, IndexSpace.linear(4))
    )
    w_k = torch.ones((k_s.dim, 5), dtype=torch.float64)
    # k=0 locks col 0 (frozen-in), k=1 locks col 4 (frozen-out), k=2 has soft 1e-12 weight
    w_k[0, 0] = 0.0
    w_k[1, 4] = 0.0
    w_k[2, 3] = 1e-12
    d_diag_s = Tensor(data=w_k, dims=(k_s, o_s.dims[2]))
    d_dense_s = Tensor(
        data=torch.diag_embed(w_k.to(dtype=torch.complex128)),
        dims=(k_s, o_s.dims[2], o_s.dims[2]),
    )
    for p_s in (d_diag_s, d_dense_s):
        for km in ("exact", "threshold"):
            _rp, rc = _compare_pair(
                o_s,
                i_s,
                None,
                transport="orbital",
                precond=p_s,
                kernel_mode=km,
                max_iter=10,
            )
            q0 = rc["subspace"].data[0]
            assert (
                float(
                    torch.linalg.norm(
                        o_s.data[0, :, :1] - q0 @ (q0.mH @ o_s.data[0, :, :1])
                    ).item()
                )
                < 1e-12
            )
            q1 = rc["subspace"].data[1]
            assert float(torch.linalg.norm(q1.mH @ o_s.data[1, :, 4:5]).item()) < 1e-12

    # 5. Chunked vs unchunked parity in complement mode
    _r_un, r_un_c = _compare_pair(
        outer, init, frz, stencil=st_asym, max_iter=8, chunk_k=None
    )
    _r_ch, r_ch_c = _compare_pair(
        outer, init, frz, stencil=st_asym, max_iter=8, chunk_k=2
    )
    assert _proj_diff(r_un_c["subspace"], r_ch_c["subspace"]) < 1e-12
    assert r_un_c["omega_i_after"] == pytest.approx(r_ch_c["omega_i_after"], abs=1e-12)

    # 6. U(r) column-gauge covariance in complement mode (via polar alignment)
    u_g = _rand_unitary(n_k, 4, seed=461)
    init_rot = Tensor(data=torch.matmul(init.data, u_g), dims=init.dims)
    rc_1 = disentangle_subspace(
        outer,
        initial_frame=init,
        stencil=st_orb,
        representation="complement",
        max_iter=8,
    )
    rc_2 = disentangle_subspace(
        outer,
        initial_frame=init_rot,
        stencil=st_orb,
        representation="complement",
        max_iter=8,
    )
    assert (
        float(
            (rc_2["subspace"].data - torch.matmul(rc_1["subspace"].data, u_g))
            .abs()
            .amax()
            .item()
        )
        < 1e-11
    )

    # 7. Auto selection policy
    r_auto_c = disentangle_subspace(
        outer,
        initial_frame=init,
        frozen_frame=frz,
        stencil=st_orb,
        representation="auto",
        max_iter=5,
    )
    assert r_auto_c["representation"] == "complement"
    r_auto_1 = disentangle_subspace(
        outer,
        initial_frame=init,
        frozen_frame=frz,
        stencil=st_orb,
        representation="auto",
        max_iter=1,
    )
    assert r_auto_1["representation"] == "primal"
    o_sm, i_sm, _ = _nested_frames(k_space, orbs, 5, 2, seed=462)
    r_auto_p = disentangle_subspace(
        o_sm, initial_frame=i_sm, stencil=st_orb, representation="auto", max_iter=5
    )
    assert r_auto_p["representation"] == "primal"


def test_complement_near_singular_and_singular_gauge_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, orbs = _setup_lattice((3,), distinct_offsets=False, n_orb_per_site=3)
    n_k = k_space.dim
    outer = Tensor(
        data=torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(n_k, 3, 3).clone(),
        dims=(k_space, orbs, IndexSpace.linear(3)),
    )
    d_w = torch.zeros((n_k, 3), dtype=torch.float64)
    d_w[0, :] = 1.0
    d_t = Tensor(data=d_w, dims=(k_space, outer.dims[2]))

    def _make_init(theta_vals: tuple[float, float, float]) -> Tensor:
        arr = np.zeros((n_k, 3, 2), dtype=np.float64)
        for k_i, th in enumerate(theta_vals):
            arr[k_i, 0, 0] = math.cos(th)
            arr[k_i, 1, 0] = math.sin(th)
            arr[k_i, 2, 1] = 1.0
        return Tensor(
            data=torch.tensor(arr, dtype=torch.float64),
            dims=(k_space, orbs, IndexSpace.linear(2)),
        )

    # Ill-conditioned overlap (sigma_min ~ 1.5e-6) under U(2) rotation
    init_a = _make_init((0.0, 1.4014314174806066, 1.4014314174806066))
    ang = 0.6
    rot_2 = torch.tensor(
        [[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]],
        dtype=torch.float64,
    )
    init_a_rot = Tensor(data=torch.matmul(init_a.data, rot_2), dims=init_a.dims)
    r_a = disentangle_subspace(
        outer,
        initial_frame=init_a,
        transport="periodic",
        scheme="shortest_shell",
        representation="auto",
        preconditioner=d_t,
        step_size=None,
        max_iter=4,
    )
    r_a_rot = disentangle_subspace(
        outer,
        initial_frame=init_a_rot,
        transport="periodic",
        scheme="shortest_shell",
        representation="auto",
        preconditioner=d_t,
        step_size=None,
        max_iter=4,
    )
    assert r_a["representation"] == "complement"
    assert r_a_rot["representation"] == "complement"
    assert r_a["rolled_back"] is False
    assert r_a_rot["rolled_back"] is False
    assert r_a["max_orth_error"] < 1e-12
    assert r_a_rot["max_orth_error"] < 1e-12
    assert r_a["omega_i_after"] == pytest.approx(r_a_rot["omega_i_after"], abs=1e-12)
    assert _proj_diff(r_a["subspace"], r_a_rot["subspace"]) < 1e-12
    expected_rot = torch.matmul(r_a["subspace"].data, rot_2)
    assert float((r_a_rot["subspace"].data - expected_rot).abs().amax().item()) < 1e-11

    # Direct _polar_align_frame stability at sigma_min ~ 1.5e-6
    y_ref = init_a_rot.data.clone()
    y_til = r_a_rot["subspace"].data.clone()
    aligned = _polar_align_frame(y_til, y_ref, None)
    eye2 = torch.eye(2, dtype=torch.float64)
    orth_e = float(
        torch.linalg.matrix_norm(torch.matmul(aligned.mH, aligned) - eye2, ord="fro")
        .amax()
        .item()
    )
    assert orth_e < 1e-14

    # Singular overlap sign-flip covariance Y_0 vs -Y_0 across all representations
    init_b = _make_init((0.0, 1.401431, 1.401431))
    init_b_neg = Tensor(data=-init_b.data, dims=init_b.dims)
    for rep in ("primal", "auto", "complement"):
        rp = disentangle_subspace(
            outer,
            initial_frame=init_b,
            transport="periodic",
            scheme="shortest_shell",
            representation=rep,
            preconditioner=d_t,
            step_size=None,
            max_iter=4,
        )
        rn = disentangle_subspace(
            outer,
            initial_frame=init_b_neg,
            transport="periodic",
            scheme="shortest_shell",
            representation=rep,
            preconditioner=d_t,
            step_size=None,
            max_iter=4,
        )
        assert (
            float((rn["subspace"].data + rp["subspace"].data).abs().amax().item())
            < 1e-11
        )


def test_preconditioner_extreme_overflow_and_underflow_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, _orbs = _setup_lattice(
        (3,), distinct_offsets=False, n_orb_per_site=3
    )
    n_k = k_space.dim
    orb_sp = IndexSpace.linear(3)
    col_sp = IndexSpace.linear(3)
    eye3 = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(n_k, 3, 3).clone()
    outer = Tensor(data=eye3, dims=(k_space, orb_sp, col_sp))
    arr = np.zeros((n_k, 3, 2), dtype=np.float64)
    for k_i, th in enumerate((0.0, 0.7, -0.5)):
        arr[k_i, 0, 0] = math.cos(th)
        arr[k_i, 1, 0] = math.sin(th)
        arr[k_i, 2, 1] = 1.0
    init = Tensor(
        data=torch.tensor(arr, dtype=torch.float64),
        dims=(k_space, orb_sp, IndexSpace.linear(2)),
    )

    ref = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        scheme="shortest_shell",
        preconditioner=Tensor(
            data=torch.ones((n_k, 3), dtype=torch.float64), dims=(k_space, col_sp)
        ),
        max_iter=4,
    )
    assert ref["stop_reason"] == "max_iters"
    assert ref["preconditioner_null"] is False

    for scale in (1e-170, 8e153):
        p_diag = Tensor(
            data=torch.full((n_k, 3), scale, dtype=torch.float64),
            dims=(k_space, col_sp),
        )
        p_outer = Tensor(data=eye3 * scale, dims=(k_space, col_sp, col_sp))
        p_orb = Tensor(data=eye3 * scale, dims=(k_space, orb_sp, orb_sp))
        for p_t, basis in ((p_diag, "auto"), (p_outer, "outer"), (p_orb, "orbital")):
            got = disentangle_subspace(
                outer,
                initial_frame=init,
                transport="periodic",
                scheme="shortest_shell",
                preconditioner=p_t,
                preconditioner_basis=basis,
                max_iter=4,
            )
            assert got["stop_reason"] == "max_iters"
            assert got["preconditioner_null"] is False
            assert got["omega_i_after"] == pytest.approx(
                ref["omega_i_after"], abs=1e-12
            )
            assert _proj_diff(got["subspace"], ref["subspace"]) < 1e-12

    # Tiny non-Hermitian matrix 1e-170 * (I + E_01) must still be rejected
    nh = eye3.clone()
    nh[:, 0, 1] = 1.0
    with pytest.raises(ValueError, match="Hermitian"):
        disentangle_subspace(
            outer,
            initial_frame=init,
            transport="periodic",
            scheme="shortest_shell",
            preconditioner=Tensor(data=nh * 1e-170, dims=(k_space, col_sp, col_sp)),
            preconditioner_basis="outer",
        )


def test_preconditioner_subnormal_complex_and_json_finite_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    _lat, k_space, _orbs = _setup_lattice(
        (3,), distinct_offsets=False, n_orb_per_site=3
    )
    n_k = k_space.dim
    orb_sp = IndexSpace.linear(3)
    col_sp = IndexSpace.linear(3)
    eye3_c = torch.eye(3, dtype=torch.complex128).unsqueeze(0).expand(n_k, 3, 3).clone()
    outer = Tensor(data=eye3_c, dims=(k_space, orb_sp, col_sp))
    arr = np.zeros((n_k, 3, 2), dtype=np.complex128)
    for k_i, th in enumerate((0.0, 0.7, -0.5)):
        arr[k_i, 0, 0] = math.cos(th)
        arr[k_i, 1, 0] = math.sin(th)
        arr[k_i, 2, 1] = 1.0
    init = Tensor(
        data=torch.tensor(arr, dtype=torch.complex128),
        dims=(k_space, orb_sp, IndexSpace.linear(2)),
    )

    ref = disentangle_subspace(
        outer,
        initial_frame=init,
        transport="periodic",
        scheme="shortest_shell",
        preconditioner=Tensor(
            data=torch.ones((n_k, 3), dtype=torch.float64), dims=(k_space, col_sp)
        ),
        max_iter=4,
    )
    json.dumps({k: v for k, v in ref.items() if k != "subspace"}, allow_nan=False)
    assert ref["normalized_last_accepted_step"] is not None

    for scale in (1.0, 1e-170, 1e-310, 8e153, 1e160):
        p_diag = Tensor(
            data=torch.full((n_k, 3), scale, dtype=torch.float64),
            dims=(k_space, col_sp),
        )
        p_outer = Tensor(data=eye3_c * scale, dims=(k_space, col_sp, col_sp))
        p_orb = Tensor(data=eye3_c * scale, dims=(k_space, orb_sp, orb_sp))
        for p_t, basis in ((p_diag, "auto"), (p_outer, "outer"), (p_orb, "orbital")):
            got = disentangle_subspace(
                outer,
                initial_frame=init,
                transport="periodic",
                scheme="shortest_shell",
                preconditioner=p_t,
                preconditioner_basis=basis,
                max_iter=4,
            )
            json.dumps(
                {k: v for k, v in got.items() if k != "subspace"}, allow_nan=False
            )
            assert got["stop_reason"] == "max_iters"
            assert got["preconditioner_null"] is False
            assert got["omega_i_after"] == pytest.approx(
                ref["omega_i_after"], abs=1e-12
            )
            assert _proj_diff(got["subspace"], ref["subspace"]) < 1e-12
            assert got["normalized_last_accepted_step"] == pytest.approx(
                ref["normalized_last_accepted_step"], rel=1e-11
            )
            assert got["normalized_preconditioned_grad_norm"] == pytest.approx(
                ref["normalized_preconditioned_grad_norm"], rel=1e-11
            )
            assert got["normalized_directional_derivative"] == pytest.approx(
                ref["normalized_directional_derivative"], rel=1e-11
            )
            if scale in (1e-170, 1e-310):
                assert got["last_accepted_step"] is None
            if scale == 1e160:
                assert got["preconditioned_grad_norm"] is None
                assert got["directional_derivative"] is None

    # Zero-free-dimensions fast path must also emit strictly JSON-finite telemetry.
    res_nf = disentangle_subspace(
        outer,
        initial_frame=outer,
        transport="periodic",
        scheme="shortest_shell",
        preconditioner=Tensor(data=eye3_c * 1e-310, dims=(k_space, col_sp, col_sp)),
        preconditioner_basis="outer",
    )
    json.dumps({k: v for k, v in res_nf.items() if k != "subspace"}, allow_nan=False)
    assert res_nf["stop_reason"] == "no_free_dimensions"
    assert res_nf["preconditioner_scale"] == 0.0
    assert res_nf["normalized_last_accepted_step"] is None


def test_disentangle_on_step_and_snapshot_frame_contracts() -> None:
    """Verify public DisentangleStep telemetry, detached clones, and zero-snapshot mode."""
    import pickle

    from qten.pointgroups.residuals import mesh_fractional_rows as pg_mesh_rows
    from qten.symbolics.state_space import mesh_fractional_rows as sym_mesh_rows

    assert pg_mesh_rows is sym_mesh_rows

    _lat, k_space, orbs = _setup_lattice((4, 4), n_orb_per_site=2)
    stencil = build_neighbor_stencil(
        k_space, orbs, scheme="shortest_shell", transport="periodic"
    )
    # Legacy pickle compatibility for NeighborStencil exposed via qten.wannier
    rt_stencil = pickle.loads(pickle.dumps(stencil))
    assert np.array_equal(rt_stencil.neighbors, stencil.neighbors)
    assert np.allclose(rt_stencil.weights, stencil.weights)

    n_k = len(k_space)
    n_orb = len(orbs)
    rng = np.random.default_rng(202605)
    raw = rng.normal(size=(n_k, n_orb, n_orb)) + 1j * rng.normal(
        size=(n_k, n_orb, n_orb)
    )
    q_full, _ = np.linalg.qr(raw)
    outer = Tensor(
        data=torch.tensor(q_full[:, :, :3], dtype=torch.complex128),
        dims=(k_space, orbs, IndexSpace.linear(3)),
    )
    init_primal = Tensor(
        data=torch.tensor(q_full[:, :, :1], dtype=torch.complex128),
        dims=(k_space, orbs, IndexSpace.linear(1)),
    )
    init_comp = Tensor(
        data=torch.tensor(q_full[:, :, :2], dtype=torch.complex128),
        dims=(k_space, orbs, IndexSpace.linear(2)),
    )

    for method in ("grassmann", "fixed_point"):
        for rep, init_f in (("primal", init_primal), ("complement", init_comp)):
            ref = disentangle_subspace(
                outer,
                initial_frame=init_f,
                stencil=stencil,
                transport="periodic",
                method=method,
                representation=rep,
                max_iter=4,
            )
            assert ref["accepted_steps"] > 0

            # 1. Default snapshot_frame=False emits scalar-only DisentangleStep with zero clones
            events_scalar: list[DisentangleStep] = []
            res_scalar = disentangle_subspace(
                outer,
                initial_frame=init_f,
                stencil=stencil,
                transport="periodic",
                method=method,
                representation=rep,
                max_iter=4,
                on_step=events_scalar.append,
            )
            assert len(events_scalar) == res_scalar["accepted_steps"]
            assert [ev.iteration for ev in events_scalar] == list(
                range(1, res_scalar["accepted_steps"] + 1)
            )
            assert all(ev.method == method for ev in events_scalar)
            assert all(ev.representation == rep for ev in events_scalar)
            assert all(
                ev.subspace is None and ev.reduced_state is None for ev in events_scalar
            )
            if method == "grassmann":
                assert all(
                    ev.step_size is not None
                    and ev.step_size > 0.0
                    and ev.normalized_step_size is not None
                    and ev.normalized_step_size > 0.0
                    and ev.mixing is None
                    for ev in events_scalar
                )
            else:
                assert all(
                    ev.step_size is None
                    and ev.normalized_step_size is None
                    and ev.mixing == pytest.approx(0.5)
                    and ev.backtracks == 0
                    for ev in events_scalar
                )
            assert [ev.omega_i for ev in events_scalar] == list(
                res_scalar["omega_i_history"][1:]
            )
            assert torch.equal(res_scalar["subspace"].data, ref["subspace"].data)

            # 2. snapshot_frame="reduced" gives detached clone; caller mutation cannot corrupt solver
            events_red: list[DisentangleStep] = []

            def _obs_red(
                ev: DisentangleStep, _buf: list[DisentangleStep] = events_red
            ) -> None:
                assert ev.subspace is None
                assert isinstance(ev.reduced_state, Tensor)
                ev.reduced_state.data.zero_()
                _buf.append(ev)

            res_red = disentangle_subspace(
                outer,
                initial_frame=init_f,
                stencil=stencil,
                transport="periodic",
                method=method,
                representation=rep,
                max_iter=4,
                on_step=_obs_red,
                snapshot_frame="reduced",
            )
            assert len(events_red) == res_red["accepted_steps"]
            assert torch.equal(res_red["subspace"].data, ref["subspace"].data)

            # 3. snapshot_frame=True ("full") gives orthonormal full subspace + reduced detached clones
            events_full: list[DisentangleStep] = []

            def _obs_full(
                ev: DisentangleStep, _buf: list[DisentangleStep] = events_full
            ) -> None:
                assert isinstance(ev.reduced_state, Tensor)
                assert isinstance(ev.subspace, Tensor)
                assert ev.subspace.shape == init_f.shape
                gram = torch.matmul(ev.subspace.data.mH, ev.subspace.data)
                eye = torch.eye(init_f.shape[-1], dtype=gram.dtype)
                assert float((gram - eye).abs().amax().item()) < 1e-10
                ev.reduced_state.data.fill_(999.0)
                ev.subspace.data.fill_(-999.0)
                _buf.append(ev)

            res_full = disentangle_subspace(
                outer,
                initial_frame=init_f,
                stencil=stencil,
                transport="periodic",
                method=method,
                representation=rep,
                max_iter=4,
                on_step=_obs_full,
                snapshot_frame=True,
            )
            assert len(events_full) == res_full["accepted_steps"]
            assert torch.equal(res_full["subspace"].data, ref["subspace"].data)

    # 4. Invalid on_step / snapshot_frame arguments are rejected explicitly
    with pytest.raises(TypeError, match="on_step"):
        disentangle_subspace(
            outer,
            initial_frame=init_primal,
            stencil=stencil,
            transport="periodic",
            on_step="not_callable",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="snapshot_frame"):
        disentangle_subspace(
            outer,
            initial_frame=init_primal,
            stencil=stencil,
            transport="periodic",
            snapshot_frame="invalid",  # type: ignore[arg-type]
        )

    # 5. Extreme PSD preconditioner scaling (D = 1e-170 * I): physical step overflows float64
    #    so observer must report step_size=None (never 0.0) with finite normalized_step_size > 0.
    d_tiny = Tensor(
        data=torch.full((n_k, 3), 1e-170, dtype=torch.float64),
        dims=(k_space, outer.dims[2]),
    )
    events_extreme: list[DisentangleStep] = []
    res_extreme = disentangle_subspace(
        outer,
        initial_frame=init_primal,
        stencil=stencil,
        transport="periodic",
        method="grassmann",
        preconditioner=d_tiny,
        max_iter=4,
        on_step=events_extreme.append,
    )
    assert res_extreme["accepted_steps"] == 4
    assert res_extreme["last_accepted_step"] is None
    assert res_extreme["normalized_last_accepted_step"] is not None
    assert len(events_extreme) == 4
    for ev in events_extreme:
        assert ev.method == "grassmann"
        assert ev.step_size is None
        assert ev.normalized_step_size is not None
        assert math.isfinite(ev.normalized_step_size) and ev.normalized_step_size > 0.0
        assert ev.mixing is None
    assert events_extreme[-1].omega_i < events_extreme[0].omega_i
    assert events_extreme[-1].normalized_step_size == pytest.approx(
        res_extreme["normalized_last_accepted_step"]
    )


def test_disentangle_symmetric_on_step_and_shared_core() -> None:
    """Verify disentangle_subspace_symmetric emits DisentangleStep events with detached clones."""
    from qten.pointgroups import bind_symmetry, pointgroup
    from qten.symbolics.state_space import mesh_fractional_rows
    from qten.wannier import disentangle_subspace_symmetric

    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        shape=(4, 4),
        unit_cell={"A": ImmutableDenseMatrix([0, 0])},
    )
    k_space = brillouin_zone(lat.dual)
    o0 = Offset(ImmutableDenseMatrix([0, 0]), lat)
    orbs = HilbertSpace.new([U1Basis.new(o0, i) for i in range(4)])
    grp = pointgroup("C2", plane="xy", spin="trivial")
    action = bind_symmetry(grp, k_space, orbs, fixpoint=o0)

    # Build a smooth k-dependent C2-equivariant 2-band initial frame inside the 4-band orbital space
    n_k = len(k_space)
    k_frac = mesh_fractional_rows(k_space)
    theta = 0.6 * np.cos(2.0 * np.pi * k_frac[:, 0]) + 0.4 * np.cos(
        2.0 * np.pi * k_frac[:, 1]
    )
    phi = 0.5 * np.cos(2.0 * np.pi * (k_frac[:, 0] + k_frac[:, 1]))
    init_arr = np.zeros((n_k, 4, 2), dtype=np.complex128)
    init_arr[:, 0, 0] = np.cos(theta)
    init_arr[:, 2, 0] = np.sin(theta)
    init_arr[:, 1, 1] = np.cos(phi)
    init_arr[:, 3, 1] = np.sin(phi)

    outer = Tensor(
        data=torch.eye(4, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, 4, 4)
        .clone(),
        dims=(k_space, orbs, IndexSpace.linear(4)),
    )
    init = Tensor(
        data=torch.tensor(init_arr, dtype=torch.complex128),
        dims=(k_space, orbs, IndexSpace.linear(2)),
    )

    events: list[DisentangleStep] = []

    def _obs(ev: DisentangleStep) -> None:
        assert ev.method == "symmetric_grassmann"
        assert ev.representation == "primal"
        assert ev.step_size is not None and ev.step_size > 0.0
        assert ev.normalized_step_size == pytest.approx(ev.step_size)
        assert ev.mixing is None
        assert isinstance(ev.reduced_state, Tensor)
        assert isinstance(ev.subspace, Tensor)
        ev.reduced_state.data.zero_()
        ev.subspace.data.zero_()
        events.append(ev)

    ref = disentangle_subspace_symmetric(
        outer, init, action, transport="periodic", max_iter=5, grad_tol=1e-12
    )
    got = disentangle_subspace_symmetric(
        outer,
        init,
        action,
        transport="periodic",
        max_iter=5,
        grad_tol=1e-12,
        on_step=_obs,
        snapshot_frame=True,
    )
    assert ref["accepted_steps"] > 0
    assert len(events) == got["accepted_steps"]
    assert got["omega_i_after"] < got["omega_i_before"]
    assert got["max_symmetry_residual"] < 1e-12
    assert torch.equal(got["subspace"].data, ref["subspace"].data)
