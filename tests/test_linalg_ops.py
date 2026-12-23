from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
import torch

import qten
from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice
from qten.linalg import (
    diagonal_shift,
    hermitize,
    isfinite,
    project,
    solve,
    trace,
    traceless,
)
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import (
    MomentumBlockSpace,
    MomentumSpace,
    brillouin_zone,
)


def _space(name: str, n: int) -> HilbertSpace:
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=((name, i),)) for i in range(n)
    )


def _reordered(space: HilbertSpace) -> HilbertSpace:
    elems = list(space.elements())
    return HilbertSpace.new(reversed(elems))


def _lat_k(period: int = 3) -> MomentumSpace:
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix.diag(period, period)),
    )
    return brillouin_zone(lat.dual)


def test_project_mixed_dtypes_momentum_guards_permuted_and_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    k_sp = _lat_k(period=3)
    n_k = int(k_sp.dim)
    orb_m = _space("m", 5)
    orb_n = _space("n", 4)
    left_p = _space("p", 2)
    right_q = _space("q", 3)

    gen = torch.Generator().manual_seed(23)
    h_real = Tensor(
        data=torch.randn((n_k, 5, 4), dtype=torch.float64, generator=gen),
        dims=(k_sp, orb_m, orb_n),
    )
    left_c = Tensor(
        data=torch.complex(
            torch.randn((n_k, 5, 2), dtype=torch.float64, generator=gen),
            torch.randn((n_k, 5, 2), dtype=torch.float64, generator=gen),
        ),
        dims=(k_sp, orb_m, left_p),
    )
    right_c = Tensor(
        data=torch.complex(
            torch.randn((n_k, 4, 3), dtype=torch.float64, generator=gen),
            torch.randn((n_k, 4, 3), dtype=torch.float64, generator=gen),
        ),
        dims=(k_sp, orb_n, right_q),
    )

    # Rectangular mixed real/complex projection hitting left_first vs right_first orders
    proj_rect = project(h_real, left_c, right_c)
    ref_rect = left_c.data.mH @ h_real.data.to(torch.complex128) @ right_c.data
    assert proj_rect.dims == (k_sp, left_p, right_q)
    assert proj_rect.data.dtype == torch.complex128
    assert float((proj_rect.data - ref_rect).abs().max().item()) < 1e-13

    # Trigger right_first branch (p=5, q=1, m=4, n=5)
    orb_sq = _space("m", 4)
    wide_l = Tensor(
        data=torch.randn((n_k, 4, 5), dtype=torch.float64, generator=gen),
        dims=(k_sp, orb_sq, _space("w5", 5)),
    )
    narrow_r = Tensor(
        data=torch.complex(
            torch.randn((n_k, 4, 1), dtype=torch.float64, generator=gen),
            torch.randn((n_k, 4, 1), dtype=torch.float64, generator=gen),
        ),
        dims=(k_sp, orb_sq, _space("n1", 1)),
    )
    h_sq_real = Tensor(
        data=torch.randn((n_k, 4, 4), dtype=torch.float64, generator=gen),
        dims=(k_sp, orb_sq, orb_sq),
    )
    proj_rf = project(h_sq_real, wide_l, narrow_r)
    ref_rf = (
        wide_l.data.mH.to(torch.complex128)
        @ h_sq_real.data.to(torch.complex128)
        @ narrow_r.data
    )
    assert float((proj_rf.data - ref_rf).abs().max().item()) < 1e-13

    # Diagonal MomentumBlockSpace without MomentumSpace materialization
    idx = np.arange(n_k, dtype=np.int32)
    mb_lazy = MomentumBlockSpace.from_indexed_pairs(k_sp, k_sp, idx, idx)
    l_mb = Tensor(data=left_c.data[:, :4, :], dims=(mb_lazy, orb_sq, left_p))
    r_mb = Tensor(data=right_c.data[:, :4, :2], dims=(mb_lazy, orb_sq, _space("q2", 2)))
    proj_mb = project(h_sq_real, l_mb, r_mb)
    ref_mb = l_mb.data.mH @ h_sq_real.data.to(torch.complex128) @ r_mb.data
    assert proj_mb.dims[0] is k_sp
    assert float((proj_mb.data - ref_mb).abs().max().item()) < 1e-13
    assert (
        float(
            (
                project(h_sq_real, l_mb).data
                - (l_mb.data.mH @ h_sq_real.data.to(torch.complex128) @ l_mb.data)
            )
            .abs()
            .max()
            .item()
        )
        < 1e-13
    )

    # Permuted orbital fallback aligns basis order correctly
    orb_perm = _reordered(orb_sq)
    l_perm = Tensor(
        data=torch.flip(l_mb.data, dims=(-2,)).clone(),
        dims=(k_sp, orb_perm, left_p),
    )
    proj_perm = project(h_sq_real, l_perm, l_mb)
    ref_perm = l_mb.data.mH @ h_sq_real.data.to(torch.complex128) @ l_mb.data
    assert float((proj_perm.data - ref_perm).abs().max().item()) < 1e-13

    # Zero-copy raw torch.Tensor with autograd support
    raw_u = torch.complex(
        torch.randn((4, 2), dtype=torch.float64, generator=gen),
        torch.randn((4, 2), dtype=torch.float64, generator=gen),
    ).requires_grad_(True)
    u_wrapped = Tensor(data=raw_u, dims=(orb_sq, left_p))
    assert u_wrapped.data is raw_u
    assert u_wrapped.data.data_ptr() == raw_u.data_ptr()
    h2 = Tensor(data=h_sq_real.data[0], dims=(orb_sq, orb_sq))
    proj_ag = project(h2, u_wrapped)
    proj_ag.real().sum().backward()
    raw_u_ref = raw_u.detach().clone().requires_grad_(True)
    loss_ref = (raw_u_ref.mH @ h2.data.to(torch.complex128) @ raw_u_ref).real.sum()
    (grad_ref,) = torch.autograd.grad(loss_ref, raw_u_ref)
    assert raw_u.grad is not None
    assert float((raw_u.grad - grad_ref).abs().max().item()) < 1e-13


def test_solve_matrix_vector_int_promotion_overflow_and_chunked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    k_sp = _lat_k(period=2)
    n_k = int(k_sp.dim)
    row_s = _space("row", 3)
    col_s = _space("col", 3)
    rhs_s = _space("rhs", 2)

    gen = torch.Generator().manual_seed(31)
    a_raw = torch.complex(
        torch.randn((n_k, 3, 3), dtype=torch.float64, generator=gen),
        torch.randn((n_k, 3, 3), dtype=torch.float64, generator=gen),
    ) + 5.0 * torch.eye(3, dtype=torch.complex128).unsqueeze(0)
    b_raw = torch.randn((n_k, 3, 2), dtype=torch.float64, generator=gen)
    v_raw = torch.randn((n_k, 3), dtype=torch.float64, generator=gen)

    a_t = Tensor(data=a_raw, dims=(k_sp, row_s, col_s))
    b_t = Tensor(data=b_raw, dims=(k_sp, row_s, rhs_s))
    v_t = Tensor(data=v_raw, dims=(k_sp, row_s))

    x_full = solve(a_t, b_t)
    x_chunk = solve(a_t, b_t, chunk_size=2)
    x_ref = torch.linalg.solve(a_raw, b_raw.to(torch.complex128))
    assert x_full.dims == (k_sp, col_s, rhs_s)
    assert float((x_full.data - x_ref).abs().max().item()) < 1e-13
    assert float((x_chunk.data - x_full.data).abs().max().item()) == 0.0

    xv_direct = solve(a_t, v_t)
    xv_ref = torch.linalg.solve(a_raw, v_raw.to(torch.complex128))
    assert xv_direct.dims == (k_sp, col_s)
    assert float((xv_direct.data - xv_ref).abs().max().item()) < 1e-13

    # Vector RHS with permuted row axis
    v_perm = Tensor(
        data=torch.flip(v_raw, dims=(-1,)).clone(),
        dims=(k_sp, _reordered(row_s)),
    )
    xv = solve(a_t, v_perm)
    assert xv.dims == (k_sp, col_s)
    assert float((xv.data - xv_ref).abs().max().item()) < 1e-13

    # Integer inputs promote to float64 with exact fractional output
    s1 = _space("s1", 1)
    a_int = Tensor(data=torch.tensor([[2]], dtype=torch.int64), dims=(s1, s1))
    b_int = Tensor(data=torch.tensor([[1]], dtype=torch.int64), dims=(s1, s1))
    x_int = solve(a_int, b_int)
    assert x_int.data.dtype == torch.float64
    assert math.isclose(float(x_int.data.item()), 0.5, rel_tol=0.0, abs_tol=1e-15)

    # float32 overflow must raise RuntimeError rather than returning inf
    a_small = Tensor(data=torch.tensor([[1e-20]], dtype=torch.float32), dims=(s1, s1))
    b_big = Tensor(data=torch.tensor([[1e25]], dtype=torch.float32), dims=(s1, s1))
    with pytest.raises(RuntimeError, match="overflowed"):
        solve(a_small, b_big)

    # Singular matrix raises RuntimeError
    a_sing = Tensor(data=torch.zeros((1, 1), dtype=torch.float64), dims=(s1, s1))
    b_one = Tensor(data=torch.ones((1, 1), dtype=torch.float64), dims=(s1, s1))
    with pytest.raises(RuntimeError):
        solve(a_sing, b_one)


def test_hermitize_diagonal_shift_trace_traceless_and_isfinite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    k_sp = _lat_k(period=2)
    orb = _space("o", 2)
    orb_perm = _reordered(orb)

    # hermitize: int64 promotion & permuted column alignment
    int_op = Tensor(
        data=torch.tensor([[0, 1], [0, 0]], dtype=torch.int64), dims=(orb, orb)
    )
    h_int = hermitize(int_op)
    assert h_int.data.dtype == torch.float64
    assert (
        float(
            (h_int.data - torch.tensor([[0.0, 0.5], [0.5, 0.0]], dtype=torch.float64))
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    cplx_perm = Tensor(
        data=torch.tensor([[1.0, 2.0 + 1.0j], [0.0, 3.0]], dtype=torch.complex128),
        dims=(orb, orb_perm),
    )
    h_perm = hermitize(cplx_perm)
    expected_aligned = torch.tensor(
        [[2.0 + 1.0j, 1.0], [3.0, 0.0]], dtype=torch.complex128
    )
    expected_h = 0.5 * (expected_aligned + expected_aligned.mH)
    assert h_perm.dims == (orb, orb)
    assert float((h_perm.data - expected_h).abs().max().item()) < 1e-14

    # diagonal_shift: dtype promotions, zero-shift identity, float32 overflow, invalid shifts
    n_k = int(k_sp.dim)
    f64_k = Tensor(
        data=torch.eye(2, dtype=torch.float64).unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k_sp, orb, orb),
    )
    assert diagonal_shift(f64_k, 0.0) is f64_k
    sh_c = diagonal_shift(f64_k, 1.0 - 2.0j)
    assert sh_c.data.dtype == torch.complex128
    assert sh_c.dims[0] is k_sp

    f32_t = Tensor(data=torch.eye(2, dtype=torch.float32), dims=(orb, orb))
    assert diagonal_shift(f32_t, 1.0j).data.dtype == torch.complex64
    with pytest.raises(RuntimeError, match="overflowed"):
        diagonal_shift(f32_t, 1e40)

    assert diagonal_shift(int_op, 0) is int_op
    assert diagonal_shift(int_op, 2).data.dtype == torch.int64
    assert diagonal_shift(int_op, 0.0).data.dtype == torch.float64
    assert diagonal_shift(int_op, -0.5).data.dtype == torch.float64
    assert float(diagonal_shift(int_op, -0.5).data[0, 0].item()) == -0.5

    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            diagonal_shift(f64_k, bad)

    # trace & traceless
    tr_perm = trace(cplx_perm)
    assert tr_perm.dims == ()
    assert complex(tr_perm.data.item()) == pytest.approx(2.0 + 1.0j, abs=1e-14)

    m_k = Tensor(
        data=torch.tensor(
            [[[4.0, 1.0 + 2.0j], [0.0, 2.0]]] * n_k, dtype=torch.complex128
        ),
        dims=(k_sp, orb, orb),
    )
    tl_nh = traceless(m_k)
    assert tl_nh.dims == (k_sp, orb, orb)
    assert float(trace(tl_nh).data.abs().max().item()) < 1e-14
    assert float((tl_nh.data - tl_nh.data.mH).abs().max().item()) > 1.0

    tl_h = traceless(m_k, hermitize=True)
    assert float((tl_h.data - tl_h.data.mH).abs().max().item()) < 1e-14

    tl_int = traceless(int_op)
    assert tl_int.data.dtype == torch.float64

    o0 = _space("o0", 0)
    with pytest.raises(ValueError, match="non-empty"):
        traceless(Tensor(data=torch.zeros((0, 0), dtype=torch.float64), dims=(o0, o0)))

    # qten.isfinite preserves dims & catches non-finite entries without materializing k_sp
    f_ok = qten.isfinite(m_k)
    assert isfinite(m_k).dims == m_k.dims
    assert bool(f_ok.all().item()) is True
    m_bad = Tensor(data=m_k.data.clone(), dims=m_k.dims)
    m_bad.data[0, 1, 0] = complex(float("nan"), 0.0)
    assert bool(qten.isfinite(m_bad).all().item()) is False

    # hermitize & traceless avoid intermediate overflow at dtype ceiling
    for dtype, huge in ((torch.float32, 2e38), (torch.float64, 1e308)):
        a_huge = Tensor(
            data=huge * torch.eye(2, dtype=dtype),
            dims=(orb, orb),
        )
        h_huge = hermitize(a_huge)
        assert h_huge.data.dtype == dtype
        assert bool(qten.isfinite(h_huge).all().item())
        assert float((h_huge.data - a_huge.data).abs().max().item()) == 0.0

        tl_huge = traceless(a_huge)
        assert tl_huge.data.dtype == dtype
        assert bool(qten.isfinite(tl_huge).all().item())
        assert float(tl_huge.data.abs().max().item()) == 0.0

        tl_huge_h = traceless(a_huge, hermitize=True)
        assert tl_huge_h.data.dtype == dtype
        assert float(tl_huge_h.data.abs().max().item()) == 0.0

    # exact integer diagonal_shift raises OverflowError rather than wraparound
    s1 = _space("i8_1", 1)
    i8_max = Tensor(data=torch.tensor([[127]], dtype=torch.int8), dims=(s1, s1))
    with pytest.raises(OverflowError, match="overflowed integer dtype"):
        diagonal_shift(i8_max, 1)
    i8_min = Tensor(data=torch.tensor([[-128]], dtype=torch.int8), dims=(s1, s1))
    with pytest.raises(OverflowError, match="overflowed integer dtype"):
        diagonal_shift(i8_min, -1)
    i8_prom = diagonal_shift(i8_max, 1.0)
    assert i8_prom.data.dtype == torch.float64
    assert float(i8_prom.data.item()) == 128.0


def test_solve_extreme_scales_autograd_and_symbolic_covariance():
    orb = _space("solve_orb", 3)
    orb_perm = orb[[2, 0, 1]]
    rhs_sp = _space("solve_rhs", 2)
    b_sp = _space("solve_b", 4)
    b_perm = b_sp[[3, 1, 0, 2]]

    # 1. Subnormal and huge scales on float64 and complex128
    for dtype in (torch.float64, torch.complex128):
        eye3 = torch.eye(3, dtype=dtype)
        for scale in (1e-310, 1e-200, 1.0, 1e200):
            a_t = Tensor(data=scale * eye3, dims=(orb, orb))
            b_t = Tensor(data=scale * eye3, dims=(orb, orb))
            x_t = solve(a_t, b_t)
            assert x_t.data.dtype == dtype
            assert bool(torch.isfinite(x_t.data).all().item())
            assert torch.allclose(x_t.data, eye3, atol=1e-14, rtol=1e-14)

    # 2. Mixed-scale batch + chunked vs unchunked equivalence
    scales = torch.tensor([1e-310, 1e-200, 1.0, 1e200], dtype=torch.float64)
    rng = torch.Generator().manual_seed(17)
    base_a = torch.randn(4, 3, 3, dtype=torch.float64, generator=rng) + 3.0 * torch.eye(
        3, dtype=torch.float64
    )
    base_x = torch.randn(4, 3, 2, dtype=torch.float64, generator=rng)
    base_b = torch.matmul(base_a, base_x)
    a_mix = Tensor(data=base_a * scales[:, None, None], dims=(b_sp, orb, orb))
    b_mix = Tensor(data=base_b * scales[:, None, None], dims=(b_sp, orb, rhs_sp))
    x_full = solve(a_mix, b_mix)
    x_chunk = solve(a_mix, b_mix, chunk_size=1)
    assert torch.allclose(x_full.data, base_x, atol=1e-12, rtol=1e-12)
    assert torch.allclose(x_chunk.data, x_full.data, atol=1e-15, rtol=0.0)

    # 3. Autograd gradients match analytical derivatives (-A^{-1} X, A^{-1})
    a_g_raw = torch.tensor(
        [[2.0, 0.5, 0.0], [0.5, 3.0, -0.2], [0.0, -0.2, 1.5]], dtype=torch.float64
    ).requires_grad_(True)
    b_g_raw = torch.tensor(
        [[1.0, -2.0], [0.5, 1.5], [-1.0, 0.2]], dtype=torch.float64
    ).requires_grad_(True)
    x_g = solve(
        Tensor(data=a_g_raw, dims=(orb, orb)), Tensor(data=b_g_raw, dims=(orb, rhs_sp))
    )
    loss = (x_g.data * x_g.data).sum()
    loss.backward()
    x_ref = torch.linalg.solve(a_g_raw.detach(), b_g_raw.detach())
    dl_dx = 2.0 * x_ref
    expected_grad_b = torch.linalg.solve(a_g_raw.detach().T, dl_dx)
    expected_grad_a = -expected_grad_b @ x_ref.T
    assert a_g_raw.grad is not None and b_g_raw.grad is not None
    assert torch.allclose(b_g_raw.grad, expected_grad_b, atol=1e-13, rtol=1e-13)
    assert torch.allclose(a_g_raw.grad, expected_grad_a, atol=1e-13, rtol=1e-13)

    # 4. Symbolic row/batch permutation covariance against reference
    a_ref_t = Tensor(data=base_a, dims=(b_sp, orb, orb))
    b_ref_t = Tensor(data=base_b, dims=(b_sp, orb, rhs_sp))
    a_perm_t = a_ref_t.align(0, b_perm).align(-2, orb_perm)
    b_perm_t = b_ref_t.align(0, b_perm)
    x_perm = solve(a_perm_t, b_perm_t).align(0, b_sp)
    assert torch.allclose(x_perm.data, base_x, atol=1e-13, rtol=1e-13)


def test_solve_zero_rhs_autograd_and_mixed_scale_rhs():
    o2 = _space("solve_z_o2", 2)
    b2 = _space("solve_z_b2", 2)

    # 1. Exact gradient d(sum X)/dB == A^{-T} @ 1 when B == 0 (real and complex)
    a_id = torch.eye(2, dtype=torch.float64, requires_grad=True)
    b_zero = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
    x_zero = solve(Tensor(data=a_id, dims=(o2, o2)), Tensor(data=b_zero, dims=(o2, o2)))
    x_zero.data.sum().backward()
    assert b_zero.grad is not None
    assert torch.allclose(
        b_zero.grad, torch.ones((2, 2), dtype=torch.float64), atol=1e-14
    )
    assert a_id.grad is not None
    assert torch.allclose(
        a_id.grad, torch.zeros((2, 2), dtype=torch.float64), atol=1e-14
    )

    # 2. torch.autograd.gradcheck on zero RHS, partial-batch zero RHS, and complex RHS
    a_mat = torch.tensor(
        [[2.0, 0.3], [-0.4, 1.7]], dtype=torch.float64, requires_grad=True
    )
    b_z = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda aa, bb: solve(
            Tensor(data=aa, dims=(o2, o2)), Tensor(data=bb, dims=(o2, o2))
        ).data,
        (a_mat, b_z),
    )

    a_batch = torch.stack(
        [
            torch.tensor([[2.0, 0.3], [-0.4, 1.7]], dtype=torch.float64),
            torch.tensor([[1.5, -0.2], [0.1, 2.2]], dtype=torch.float64),
        ]
    ).requires_grad_(True)
    b_part_zero = torch.stack(
        [
            torch.zeros((2, 2), dtype=torch.float64),
            torch.tensor([[1.0, -0.5], [0.2, 0.8]], dtype=torch.float64),
        ]
    ).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda aa, bb: solve(
            Tensor(data=aa, dims=(b2, o2, o2)), Tensor(data=bb, dims=(b2, o2, o2))
        ).data,
        (a_batch, b_part_zero),
    )

    a_c = torch.tensor(
        [[2.0 + 0.1j, 0.3 - 0.2j], [-0.4 + 0.1j, 1.7 - 0.3j]],
        dtype=torch.complex128,
        requires_grad=True,
    )
    b_c = torch.zeros((2, 2), dtype=torch.complex128, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda aa, bb: solve(
            Tensor(data=aa, dims=(o2, o2)), Tensor(data=bb, dims=(o2, o2))
        ).data,
        (a_c, b_c),
    )

    # 3. Mixed-scale RHS in a single matrix AND in a single column
    eye2 = torch.eye(2, dtype=torch.float64)
    b_diag_mix = torch.diag(torch.tensor([1e200, 1e-200], dtype=torch.float64))
    x_diag_mix = solve(
        Tensor(data=eye2, dims=(o2, o2)), Tensor(data=b_diag_mix, dims=(o2, o2))
    )
    assert float(x_diag_mix.data[0, 0].item()) == pytest.approx(1e200, rel=1e-14)
    assert float(x_diag_mix.data[1, 1].item()) == pytest.approx(1e-200, rel=1e-14)

    b_col_mix = torch.tensor([[1e200], [1e-200]], dtype=torch.float64)
    x_col_mix = solve(
        Tensor(data=eye2, dims=(o2, o2)),
        Tensor(data=b_col_mix, dims=(o2, _space("c1", 1))),
    )
    assert float(x_col_mix.data[0, 0].item()) == pytest.approx(1e200, rel=1e-14)
    assert float(x_col_mix.data[1, 0].item()) == pytest.approx(1e-200, rel=1e-14)

    # 4. Extreme-scale A with mixed subnormal columns
    b_sub_mix = torch.diag(torch.tensor([1e-310, 1e-300], dtype=torch.float64))
    x_sub_mix = solve(
        Tensor(data=1e-310 * eye2, dims=(o2, o2)), Tensor(data=b_sub_mix, dims=(o2, o2))
    )
    assert float(x_sub_mix.data[0, 0].item()) == pytest.approx(1.0, rel=1e-12)
    assert float(x_sub_mix.data[1, 1].item()) == pytest.approx(1e10, rel=1e-12)
