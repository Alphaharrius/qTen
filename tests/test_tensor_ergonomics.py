"""Public tests for Tensor ergonomics, runtime config, and subspace linalg APIs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

import qten
from qten.geometries import Lattice, PeriodicBoundary
from qten.linalg import (
    SLogDet,
    matrix_norm,
    projector_distance,
    slogdet,
    subspace_overlap_svdvals,
)
from qten.linalg._mb_tensor import MomentumBlockTensor
from qten.linalg._numerics import stable_polar_orthonormalize
from qten.linalg.tensors import Tensor
from qten.symbolics import (
    BroadcastSpace,
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    U1Basis,
    brillouin_zone,
)


def _make_mesh(shape: tuple[int, ...], n_orb: int) -> tuple[object, HilbertSpace]:
    dim = len(shape)
    basis = ImmutableDenseMatrix.eye(dim)
    boundary = PeriodicBoundary(ImmutableDenseMatrix(sy.diag(*shape)))
    lat = Lattice(
        basis=basis,
        unit_cell={"A": ImmutableDenseMatrix.zeros(dim, 1)},
        boundaries=boundary,
    )
    k_space = brillouin_zone(lat.dual)
    site = lat.at("A")
    orb_space = HilbertSpace.new(
        U1Basis.new(site, ("orb", idx)) for idx in range(n_orb)
    )
    return k_space, orb_space


def _rand_iso(n_batch: int, n_row: int, n_col: int, *, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_batch, n_row, n_col)) + 1j * rng.normal(
        size=(n_batch, n_row, n_col)
    )
    q_mat, _r = np.linalg.qr(raw, mode="reduced")
    return torch.tensor(q_mat, dtype=torch.complex128)


def test_tensor_introspection_mh_and_to_numpy() -> None:
    raw = torch.tensor([[1.0 + 2.0j, 3.0], [4.0, 5.0 - 1.0j]], dtype=torch.complex128)
    s0 = IndexSpace.linear(2)
    s1 = IndexSpace.linear(2)
    t_c = Tensor(data=raw, dims=(s0, s1))
    assert t_c.shape == (2, 2)
    assert t_c.dtype == torch.complex128
    assert t_c.numel() == 4
    assert t_c.is_complex() is True
    assert t_c.mH.equal(t_c.h(-2, -1))
    assert t_c.mH.dims == (s1, s0)

    t_r = Tensor(
        data=torch.zeros((0, 3), dtype=torch.float32),
        dims=(IndexSpace.linear(0), IndexSpace.linear(3)),
    )
    assert t_r.shape == (0, 3)
    assert t_r.dtype == torch.float32
    assert t_r.numel() == 0
    assert t_r.is_complex() is False

    t_1d = Tensor(data=torch.ones(2), dims=(s0,))
    with pytest.raises(ValueError, match="rank >= 2"):
        _ = t_1d.mH

    # Copy ownership, autograd detachment, conjugate view, and bfloat16 error
    arr_copy = t_c.to_numpy(copy=True)
    arr_copy[0, 0] = -999.0
    assert complex(t_c.data[0, 0].item()) == pytest.approx(1.0 + 2.0j)
    arr_view = t_c.to_numpy(copy=False)
    assert np.allclose(arr_view, raw.numpy())

    t_grad = Tensor(
        data=raw.clone().requires_grad_(True),
        dims=(s0, s1),
    )
    arr_conj = t_grad.conj().to_numpy()
    assert np.allclose(arr_conj, raw.conj().resolve_conj().numpy())

    t_bf16 = Tensor(data=torch.ones((2, 2), dtype=torch.bfloat16), dims=(s0, s1))
    with pytest.raises(TypeError, match="bfloat16"):
        t_bf16.to_numpy()

    # MomentumBlockTensor.mH swaps (k1, k2) -> (k2, k1) and Hilbert axes (materialization-free)
    k_space, orb = _make_mesh((2, 2), 2)
    mb_space = MomentumBlockSpace.from_indexed_pairs(
        k_space,  # type: ignore[arg-type]
        k_space,  # type: ignore[arg-type]
        np.array([0, 2], dtype=np.int64),
        np.array([1, 3], dtype=np.int64),
    )
    mb_t = MomentumBlockTensor(
        data=_rand_iso(2, 2, 2, seed=7), dims=(mb_space, orb, orb)
    )
    mb_mh = mb_t.mH
    assert isinstance(mb_mh, MomentumBlockTensor)
    assert mb_mh.equal(mb_t.h(-2, -1))
    assert mb_mh.dims[0] == mb_space.transposed()
    assert mb_mh.dims[1:] == (orb, orb)


def test_runtime_threads_api() -> None:
    orig = qten.runtime.get_num_threads()
    assert isinstance(orig, int) and orig >= 1
    try:
        qten.runtime.set_num_threads(1)
        assert qten.runtime.get_num_threads() == 1
    finally:
        qten.runtime.set_num_threads(orig)
    assert qten.runtime.get_num_threads() == orig

    for bad in (0, -2):
        with pytest.raises(ValueError, match=">= 1"):
            qten.runtime.set_num_threads(bad)
    for bad_t in (True, 1.5, "2"):
        with pytest.raises(TypeError, match="must be an int"):
            qten.runtime.set_num_threads(bad_t)  # type: ignore[arg-type]


def test_matrix_norm_and_slogdet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    k_space, orb = _make_mesh((2, 2), 3)
    n_k = k_space.dim  # type: ignore[attr-defined]
    data = _rand_iso(n_k, 3, 3, seed=11)
    t_op = Tensor(data=data, dims=(k_space, orb, orb))  # type: ignore[arg-type]

    for ord_val in ("fro", 2, 1, float("inf"), "nuc"):
        nrm = matrix_norm(t_op, ord=ord_val)
        assert nrm.dims == (k_space,)
        assert np.allclose(
            nrm.to_numpy(),
            torch.linalg.matrix_norm(data, ord=ord_val).numpy(),
        )
    nrm_kd = matrix_norm(t_op, ord="fro", keepdim=True)
    assert nrm_kd.dims == (k_space, BroadcastSpace(), BroadcastSpace())
    assert np.allclose(
        nrm_kd.to_numpy(),
        torch.linalg.matrix_norm(data, ord="fro", keepdim=True).numpy(),
    )
    nrm_02 = matrix_norm(t_op, ord="fro", dim=(0, 2))
    assert nrm_02.dims == (orb,)
    with pytest.raises(ValueError, match="distinct"):
        matrix_norm(t_op, dim=(-1, 2))

    # slogdet: exact match, singular matrix, 0x0, and basis-permutation invariance
    res = slogdet(t_op)
    assert isinstance(res, SLogDet)
    assert res.sign.dims == (k_space,)
    assert res.logabsdet.dims == (k_space,)
    ref_s, ref_l = torch.linalg.slogdet(data)
    assert np.allclose(res.sign.to_numpy(), ref_s.numpy())
    assert np.allclose(res.logabsdet.to_numpy(), ref_l.numpy())

    # Permuting column labels describes the same operator and must preserve sign!
    orb_perm = HilbertSpace.new(reversed(list(orb.elements())))
    t_perm = t_op.align(-1, orb_perm)
    res_perm = slogdet(t_perm)
    assert np.allclose(res_perm.sign.to_numpy(), res.sign.to_numpy())
    assert np.allclose(res_perm.logabsdet.to_numpy(), res.logabsdet.to_numpy())

    # Singular + integer + 0x0
    sing_t = Tensor(
        data=torch.zeros((2, 2), dtype=torch.float64),
        dims=(IndexSpace.linear(2), IndexSpace.linear(2)),
    )
    assert math.isinf(float(slogdet(sing_t).logabsdet.item()))
    int_t = Tensor(
        data=torch.tensor([[2, 0], [0, 3]], dtype=torch.int64),
        dims=(IndexSpace.linear(2), IndexSpace.linear(2)),
    )
    int_res = slogdet(int_t)
    assert float(int_res.sign.item()) == pytest.approx(1.0)
    assert float(int_res.logabsdet.item()) == pytest.approx(math.log(6.0))
    empty_t = Tensor(
        data=torch.empty((0, 0), dtype=torch.float64),
        dims=(IndexSpace.linear(0), IndexSpace.linear(0)),
    )
    assert float(slogdet(empty_t).sign.item()) == 1.0
    assert float(slogdet(empty_t).logabsdet.item()) == 0.0


def test_projector_distance_and_overlap_svdvals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    k_space, orb = _make_mesh((2, 3), 5)
    n_k = k_space.dim  # type: ignore[attr-defined]
    a_raw = _rand_iso(n_k, 5, 2, seed=21)
    b_raw = _rand_iso(n_k, 5, 2, seed=22)
    a_t = Tensor(data=a_raw, dims=(k_space, orb, IndexSpace.linear(2)))  # type: ignore[arg-type]
    b_t = Tensor(data=b_raw, dims=(k_space, orb, IndexSpace.linear(2)))  # type: ignore[arg-type]

    # Exact parity against explicit P_A - P_B and gauge invariance
    p_diff_ref = torch.linalg.matrix_norm(
        a_raw @ a_raw.mH - b_raw @ b_raw.mH, ord="fro"
    )
    d_none = projector_distance(a_t, b_t, reduction="none")
    assert isinstance(d_none, Tensor)
    assert d_none.dims == (k_space,)
    assert np.allclose(d_none.to_numpy(), p_diff_ref.numpy(), atol=1e-13)
    assert projector_distance(a_t, b_t, reduction="max", chunk_k=2) == pytest.approx(
        float(p_diff_ref.amax().item()), abs=1e-13
    )
    assert projector_distance(a_t, b_t, reduction="mean", chunk_k=2) == pytest.approx(
        float(p_diff_ref.mean().item()), abs=1e-13
    )
    assert projector_distance(a_t, b_t, reduction="rms", chunk_k=2) == pytest.approx(
        math.sqrt(float(p_diff_ref.square().mean().item())), abs=1e-13
    )

    # Tiny perturbation: no catastrophic cancellation at 1e-12 and 1e-15!
    base_full = _rand_iso(n_k, 5, 5, seed=23)
    a_tiny = base_full[:, :, :2]
    for eps in (1e-12, 1e-15):
        u_mix = (a_tiny + eps * base_full[:, :, 2:4]) / math.sqrt(1.0 + eps * eps)
        t_a = Tensor(data=a_tiny, dims=(k_space, orb, IndexSpace.linear(2)))  # type: ignore[arg-type]
        t_u = Tensor(data=u_mix, dims=(k_space, orb, IndexSpace.linear(2)))  # type: ignore[arg-type]
        got = projector_distance(t_a, t_u, reduction="max")
        expected = 2.0 * eps / math.sqrt(1.0 + eps * eps)
        assert got == pytest.approx(expected, rel=1e-3)

    # Gauge invariance + reordered row orbital space
    u_g1 = _rand_iso(n_k, 2, 2, seed=24)
    u_g2 = _rand_iso(n_k, 2, 2, seed=25)
    orb_perm = HilbertSpace.new(reversed(list(orb.elements())))
    a_g = Tensor(data=a_raw @ u_g1, dims=a_t.dims)
    b_g = Tensor(data=b_raw @ u_g2, dims=b_t.dims).align(-2, orb_perm)
    assert projector_distance(a_g, b_g, reduction="max") == pytest.approx(
        float(p_diff_ref.amax().item()), abs=1e-13
    )

    # Unequal rank (2 vs 3) and zero-rank (0 vs 2)
    c_raw = _rand_iso(n_k, 5, 3, seed=26)
    c_t = Tensor(data=c_raw, dims=(k_space, orb, IndexSpace.linear(3)))  # type: ignore[arg-type]
    ref_23 = torch.linalg.matrix_norm(a_raw @ a_raw.mH - c_raw @ c_raw.mH, ord="fro")
    assert np.allclose(
        projector_distance(a_t, c_t, reduction="none").to_numpy(),  # type: ignore[union-attr]
        ref_23.numpy(),
        atol=1e-13,
    )
    z_t = Tensor(
        data=torch.empty((n_k, 5, 0), dtype=torch.complex128),
        dims=(k_space, orb, IndexSpace.linear(0)),  # type: ignore[arg-type]
    )
    assert projector_distance(z_t, a_t, reduction="max") == pytest.approx(
        math.sqrt(2.0), abs=1e-13
    )

    # Non-orthonormal frame rejected when check_orthonormal=True
    bad_t = Tensor(data=a_raw * 2.0, dims=a_t.dims)
    with pytest.raises(ValueError, match="orthonormality"):
        projector_distance(bad_t, b_t)

    # subspace_overlap_svdvals + chunk parity + reordered row space + zero cols
    sv_ref = torch.linalg.svdvals(a_raw.mH @ c_raw)
    sv_got = subspace_overlap_svdvals(a_t, c_t.align(-2, orb_perm), chunk_k=2)
    assert sv_got.dims == (k_space, IndexSpace.linear(2))
    assert np.allclose(sv_got.to_numpy(), sv_ref.numpy(), atol=1e-13)
    sv_zero = subspace_overlap_svdvals(z_t, a_t)
    assert sv_zero.shape == (n_k, 0)

    # matmul identity fast path parity with general Tensor matmul
    prod = a_t.mH @ c_t
    assert prod.dims == (k_space, IndexSpace.linear(2), IndexSpace.linear(3))
    assert np.allclose(prod.to_numpy(), (a_raw.mH @ c_raw).numpy(), atol=1e-13)


def test_projector_distance_metric_axioms_and_polar_correction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    s_row = IndexSpace.linear(2)
    s_col = IndexSpace.linear(1)

    # Exact near-orthonormal counterexample within default orthonormality_tol=1e-6:
    # A = [1, 0]^T, B = [1 - 2e-7, 0]^T span the exact same 1D subspace.
    t_a = Tensor(
        data=torch.tensor([[1.0], [0.0]], dtype=torch.float64), dims=(s_row, s_col)
    )
    t_b = Tensor(
        data=torch.tensor([[1.0 - 2e-7], [0.0]], dtype=torch.float64),
        dims=(s_row, s_col),
    )
    assert projector_distance(t_a, t_b, reduction="max") < 1e-14
    assert projector_distance(t_b, t_a, reduction="max") < 1e-14
    assert projector_distance(t_b, t_b, reduction="max") < 1e-14

    # Multi-column complex near-orthonormal frames (equal and unequal rank) + float32 cast
    k_space, orb = _make_mesh((2, 2), 5)
    n_k = k_space.dim  # type: ignore[attr-defined]
    rng = np.random.default_rng(101)
    q_a = _rand_iso(n_k, 5, 2, seed=102)
    q_b = _rand_iso(n_k, 5, 2, seed=103)
    q_c = _rand_iso(n_k, 5, 3, seed=140)
    mix_a = torch.eye(2, dtype=torch.complex128).unsqueeze(0) + 1e-8 * torch.tensor(
        rng.normal(size=(n_k, 2, 2)) + 1j * rng.normal(size=(n_k, 2, 2)),
        dtype=torch.complex128,
    )
    mix_b = torch.eye(2, dtype=torch.complex128).unsqueeze(0) + 1e-8 * torch.tensor(
        rng.normal(size=(n_k, 2, 2)) + 1j * rng.normal(size=(n_k, 2, 2)),
        dtype=torch.complex128,
    )
    mix_c = torch.eye(3, dtype=torch.complex128).unsqueeze(0) + 1e-8 * torch.tensor(
        rng.normal(size=(n_k, 3, 3)) + 1j * rng.normal(size=(n_k, 3, 3)),
        dtype=torch.complex128,
    )
    fa = Tensor(data=q_a @ mix_a, dims=(k_space, orb, IndexSpace.linear(2)))  # type: ignore[arg-type]
    fb = Tensor(data=q_b @ mix_b, dims=(k_space, orb, IndexSpace.linear(2)))  # type: ignore[arg-type]
    fc = Tensor(data=q_c @ mix_c, dims=(k_space, orb, IndexSpace.linear(3)))  # type: ignore[arg-type]

    p_ref_ab = torch.linalg.matrix_norm(q_a @ q_a.mH - q_b @ q_b.mH, ord="fro")
    p_ref_ac = torch.linalg.matrix_norm(q_a @ q_a.mH - q_c @ q_c.mH, ord="fro")

    d_ab = projector_distance(fa, fb, reduction="none", chunk_k=2)
    d_ba = projector_distance(fb, fa, reduction="none", chunk_k=2)
    assert isinstance(d_ab, Tensor) and isinstance(d_ba, Tensor)
    assert np.allclose(d_ab.to_numpy(), p_ref_ab.numpy(), atol=1e-14)
    assert np.allclose(d_ba.to_numpy(), d_ab.to_numpy(), atol=1e-14)
    assert projector_distance(fb, fb, reduction="max", chunk_k=2) < 1e-14

    d_ac = projector_distance(fa, fc, reduction="none", chunk_k=2)
    d_ca = projector_distance(fc, fa, reduction="none", chunk_k=2)
    assert isinstance(d_ac, Tensor) and isinstance(d_ca, Tensor)
    assert np.allclose(d_ac.to_numpy(), p_ref_ac.numpy(), atol=1e-14)
    assert np.allclose(d_ca.to_numpy(), d_ac.to_numpy(), atol=1e-14)
    assert projector_distance(fc, fc, reduction="max", chunk_k=2) < 1e-14

    # Float32-cast orthonormal frames still satisfy metric symmetry in float64 precision
    fa32 = Tensor(data=q_a.to(torch.complex64), dims=fa.dims)
    fb32 = Tensor(data=q_b.to(torch.complex64), dims=fb.dims)
    assert projector_distance(fa32, fa32, reduction="max") < 1e-14
    assert (
        abs(
            projector_distance(fa32, fb32, reduction="max")
            - projector_distance(fb32, fa32, reduction="max")
        )
        < 1e-14
    )

    # Large orthonormality_tol triggers eigh fallback; rank-deficient frames are rejected
    scaled_a = Tensor(data=1.8 * q_a, dims=fa.dims)
    base_a = Tensor(data=q_a, dims=fa.dims)
    assert (
        projector_distance(base_a, scaled_a, reduction="max", orthonormality_tol=4.0)
        < 1e-14
    )
    rank_def_raw = q_a.clone()
    rank_def_raw[:, :, 1] = 0.0
    rank_def = Tensor(data=rank_def_raw, dims=fa.dims)
    with pytest.raises(ValueError, match="rank-deficient"):
        projector_distance(rank_def, base_a, orthonormality_tol=4.0)

    # Differentiable Newton-Schulz polar branch: finite gradients matching finite differences
    a_grad = (q_a[0] @ mix_a[0]).clone().detach().requires_grad_(True)
    b_grad = (q_b[0] @ mix_b[0]).clone().detach().requires_grad_(True)
    ta_g = Tensor(data=a_grad, dims=(orb, IndexSpace.linear(2)))
    tb_g = Tensor(data=b_grad, dims=(orb, IndexSpace.linear(2)))
    loss_t = projector_distance(ta_g, tb_g, reduction="none")
    assert isinstance(loss_t, Tensor)
    loss_t.data.backward()
    assert a_grad.grad is not None and bool(torch.isfinite(a_grad.grad).all().item())
    assert b_grad.grad is not None and bool(torch.isfinite(b_grad.grad).all().item())

    eps_fd = 1e-6
    probe_dir = torch.tensor(
        rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2)),
        dtype=torch.complex128,
    )
    ta_p = Tensor(data=a_grad.detach() + eps_fd * probe_dir, dims=ta_g.dims)
    ta_m = Tensor(data=a_grad.detach() - eps_fd * probe_dir, dims=ta_g.dims)
    tb_d = Tensor(data=b_grad.detach(), dims=tb_g.dims)
    fd = (
        float(projector_distance(ta_p, tb_d, reduction="max", orthonormality_tol=1e-4))
        - float(
            projector_distance(ta_m, tb_d, reduction="max", orthonormality_tol=1e-4)
        )
    ) / (2.0 * eps_fd)
    # Wirtinger derivative for real scalar loss: dL = Re(<grad, dA>) (PyTorch grad = 2 dL/dA*)
    ad = float((a_grad.grad.conj() * probe_dir).real.sum().item())
    assert ad == pytest.approx(fd, rel=1e-5, abs=1e-7)

    # Exact-orthonormal scale-invariance gradient check: A=[1,0]^T, B(s)=s*[0.6,0.8]^T at s=1.
    s_param = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    a_unit = Tensor(
        data=torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        dims=(s_row, s_col),
    )
    b_scaled = Tensor(
        data=s_param * torch.tensor([[0.6], [0.8]], dtype=torch.float64),
        dims=(s_row, s_col),
    )
    d_scale = projector_distance(a_unit, b_scaled, reduction="none")
    assert isinstance(d_scale, Tensor)
    d_scale.data.backward()
    assert s_param.grad is not None and abs(float(s_param.grad.item())) < 1e-14

    # Grassmann tangent derivative: B(theta)=[cos(theta), sin(theta)]^T => d/dtheta = sqrt(2)*cos(theta).
    theta_val = 0.7
    theta = torch.tensor(theta_val, dtype=torch.float64, requires_grad=True)
    b_rot = Tensor(
        data=torch.stack([torch.cos(theta), torch.sin(theta)]).unsqueeze(-1),
        dims=(s_row, s_col),
    )
    d_rot = projector_distance(a_unit, b_rot, reduction="none")
    assert isinstance(d_rot, Tensor)
    d_rot.data.backward()
    assert theta.grad is not None
    assert float(theta.grad.item()) == pytest.approx(
        math.sqrt(2.0) * math.cos(theta_val), rel=1e-12, abs=1e-12
    )

    # Degenerate-singular-value fallback (s=1.0 and s=1.25 with orthonormality_tol=1.0):
    # A = [I_2; 0], B(s) = s * [0.6 I_2; 0.8 I_2].
    r4 = IndexSpace.linear(4)
    c2 = IndexSpace.linear(2)
    eye2_f = torch.eye(2, dtype=torch.float64)
    a_blk = Tensor(
        data=torch.cat([eye2_f, torch.zeros_like(eye2_f)], dim=0), dims=(r4, c2)
    )
    b_blk_base = torch.cat([0.6 * eye2_f, 0.8 * eye2_f], dim=0)
    for s_val in (1.0, 1.25):
        s_p = torch.tensor(s_val, dtype=torch.float64, requires_grad=True)
        d_blk = projector_distance(
            a_blk,
            Tensor(data=s_p * b_blk_base, dims=(r4, c2)),
            reduction="none",
            orthonormality_tol=1.0,
        )
        assert isinstance(d_blk, Tensor)
        assert float(d_blk.data.item()) == pytest.approx(1.6, rel=1e-14, abs=1e-14)
        d_blk.data.backward()
        assert s_p.grad is not None and bool(torch.isfinite(s_p.grad).all().item())
        assert abs(float(s_p.grad.item())) < 1e-14

    # Non-radial finite-difference gradient check at degenerate s=1.25 fallback.
    b_deg = (1.25 * b_blk_base).clone().detach().requires_grad_(True)
    d_deg = projector_distance(
        a_blk,
        Tensor(data=b_deg, dims=(r4, c2)),
        reduction="none",
        orthonormality_tol=1.0,
    )
    assert isinstance(d_deg, Tensor)
    d_deg.data.backward()
    assert b_deg.grad is not None and bool(torch.isfinite(b_deg.grad).all().item())
    dir_b = torch.tensor(rng.normal(size=(4, 2)), dtype=torch.float64)
    fd_deg = (
        float(
            projector_distance(
                a_blk,
                Tensor(data=b_deg.detach() + eps_fd * dir_b, dims=(r4, c2)),
                reduction="max",
                orthonormality_tol=1.0,
            )
        )
        - float(
            projector_distance(
                a_blk,
                Tensor(data=b_deg.detach() - eps_fd * dir_b, dims=(r4, c2)),
                reduction="max",
                orthonormality_tol=1.0,
            )
        )
    ) / (2.0 * eps_fd)
    assert float((b_deg.grad * dir_b).sum().item()) == pytest.approx(
        fd_deg, rel=1e-6, abs=1e-8
    )

    # Double backward through SVD polar fallback raises NotImplementedError.
    b_dbl = (1.25 * b_blk_base).clone().detach().requires_grad_(True)
    d_dbl = projector_distance(
        a_blk,
        Tensor(data=b_dbl, dims=(r4, c2)),
        reduction="none",
        orthonormality_tol=1.0,
    )
    assert isinstance(d_dbl, Tensor)
    with pytest.raises(NotImplementedError, match="double backward"):
        torch.autograd.grad(d_dbl.data, b_dbl, create_graph=True)

    # Wide matrices (r > n_orb) are rejected when check_orthonormal=True.
    wide_raw = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    wide_t = Tensor(data=wide_raw, dims=(IndexSpace.linear(2), IndexSpace.linear(3)))
    with pytest.raises(ValueError, match="more columns"):
        projector_distance(wide_t, wide_t, orthonormality_tol=4.0)


def test_stable_polar_orthonormalize_contracts() -> None:
    torch.manual_seed(123)
    # Generic complex and real rectangular gradcheck.
    x_c = (
        torch.randn(2, 5, 3, dtype=torch.float64)
        + 1j * torch.randn(2, 5, 3, dtype=torch.float64)
    ).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: stable_polar_orthonormalize(t), (x_c,), eps=1e-6, atol=1e-6, rtol=1e-5
    )
    x_r = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: stable_polar_orthonormalize(t), (x_r,), eps=1e-6, atol=1e-6, rtol=1e-5
    )

    # Mixed degenerate singular values [2.0, 2.0, 0.5] (complex rectangular).
    u0, _ = torch.linalg.qr(torch.randn(6, 3, dtype=torch.complex128))
    v0, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.complex128))
    s_mix = torch.diag(torch.tensor([2.0, 2.0, 0.5], dtype=torch.complex128))
    x_mix = (u0 @ s_mix @ v0.mH).unsqueeze(0).detach().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: stable_polar_orthonormalize(t),
        (x_mix,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # Wide matrix rejected even on an empty batch.
    with pytest.raises(ValueError, match="more columns"):
        stable_polar_orthonormalize(torch.zeros((0, 2, 3), dtype=torch.complex128))

    # Extreme scaling: 1e+200 succeeds with accurate finite backward; 1e-200 respects min_sv floor.
    q_ref = u0.unsqueeze(0)
    x_huge = (1e200 * q_ref).clone().detach().requires_grad_(True)
    q_huge = stable_polar_orthonormalize(x_huge)
    assert float(torch.linalg.matrix_norm(q_huge - q_ref).amax().item()) < 1e-14
    q_huge.real.sum().backward()
    assert x_huge.grad is not None and bool(torch.isfinite(x_huge.grad).all().item())
    with pytest.raises(ValueError, match="rank-deficient"):
        stable_polar_orthonormalize(1e-200 * q_ref)
