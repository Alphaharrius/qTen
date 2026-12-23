import math
from typing import Any

import pytest
import sympy as sy
import torch

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice
from qten.linalg.orthogonalize import lowdin_join, lowdin_orthonormalize
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, brillouin_zone


def _space(name: str, n: int):
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=((name, i),)) for i in range(n)
    )


def test_lowdin_orthonormalize_preserves_dims_and_orthonormalizes_columns():
    torch.manual_seed(0)

    row_space = _space("row", 4)
    col_space = _space("col", 2)
    tensor = Tensor(
        data=torch.randn(4, 2, dtype=torch.float64),
        dims=(row_space, col_space),
    )

    result = lowdin_orthonormalize(tensor)

    assert result.dims == tensor.dims
    assert torch.allclose(
        result.data.mH @ result.data,
        torch.eye(2, dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )


def test_lowdin_orthonormalize_handles_complex_batches():
    torch.manual_seed(0)

    batch_space = IndexSpace.linear(3)
    row_space = _space("row", 4)
    col_space = _space("col", 2)
    tensor = Tensor(
        data=torch.randn(3, 4, 2, dtype=torch.complex128),
        dims=(batch_space, row_space, col_space),
    )

    result = lowdin_orthonormalize(tensor)
    identity = torch.eye(2, dtype=torch.complex128).expand(3, -1, -1)

    assert torch.allclose(result.data.mH @ result.data, identity, atol=1e-12)


def test_lowdin_orthonormalize_rejects_linearly_dependent_columns():
    space = _space("row", 3)
    columns = _space("col", 2)
    data = torch.tensor([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], dtype=torch.float64)

    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_orthonormalize(Tensor(data=data, dims=(space, columns)))


def test_lowdin_orthonormalize_rejects_more_columns_than_rows():
    rows = _space("row", 2)
    columns = _space("col", 3)
    data = torch.randn(2, 3, dtype=torch.float64)

    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_orthonormalize(Tensor(data=data, dims=(rows, columns)))


def test_lowdin_rank_tolerance_retains_gram_eigenvalue_semantics():
    space = _space("row", 2)
    columns = _space("col", 2)
    data = torch.diag(torch.tensor([1.0, 1e-4], dtype=torch.float64))
    tensor = Tensor(data=data, dims=(space, columns))

    lowdin_orthonormalize(tensor, rank_tolerance=0.9e-8)
    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_orthonormalize(tensor, rank_tolerance=1.1e-8)


def test_lowdin_orthonormalize_eigh_matches_svd_across_ranks_and_chunks():
    gen = torch.Generator().manual_seed(7)

    # Rank-2 real float64
    r_row = _space("row", 6)
    r_col = _space("col", 3)
    t_real = Tensor(
        data=torch.randn((6, 3), dtype=torch.float64, generator=gen),
        dims=(r_row, r_col),
    )
    w_svd_r = lowdin_orthonormalize(t_real, method="svd")
    w_eigh_r = lowdin_orthonormalize(t_real, method="eigh", chunk_size=2)
    assert w_eigh_r.dims == t_real.dims
    assert w_eigh_r.data.dtype == torch.float64
    assert float((w_eigh_r.data - w_svd_r.data).abs().max().item()) < 1e-13

    # Rank-3 complex128 chunked
    k_sp = IndexSpace.linear(5)
    t_cplx = Tensor(
        data=torch.complex(
            torch.randn((5, 8, 4), dtype=torch.float64, generator=gen),
            torch.randn((5, 8, 4), dtype=torch.float64, generator=gen),
        ),
        dims=(k_sp, _space("r", 8), _space("c", 4)),
    )
    w_svd_c = lowdin_orthonormalize(t_cplx, method="svd")
    w_eigh_c = lowdin_orthonormalize(t_cplx, method="eigh", chunk_size=2)
    assert float((w_eigh_c.data - w_svd_c.data).abs().max().item()) < 1e-13

    # Rank-deficient rejection + invalid option errors
    dep = Tensor(
        data=torch.tensor([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], dtype=torch.float64),
        dims=(_space("r3", 3), _space("c2", 2)),
    )
    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_orthonormalize(dep, method="eigh")
    with pytest.raises(ValueError, match="Unknown Lowdin method"):
        lowdin_orthonormalize(t_real, method="qr")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        lowdin_orthonormalize(t_real, method="eigh", chunk_size=0)


def test_lowdin_join_fast_paths_mixed_chunks_and_momentum_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    gen = torch.Generator().manual_seed(42)
    n_k, n_orb, n_side = 12, 24, 10
    real = torch.randn((n_k, n_orb, 2 * n_side), dtype=torch.float64, generator=gen)
    imag = torch.randn((n_k, n_orb, 2 * n_side), dtype=torch.float64, generator=gen)
    q, _ = torch.linalg.qr(torch.complex(real, imag))
    occ = q[:, :, :n_side]
    perp = q[:, :, n_side:]

    dims = (IndexSpace.linear(n_k), IndexSpace.linear(n_orb), IndexSpace.linear(n_side))
    dims_joint = (dims[0], dims[1], IndexSpace.linear(2 * n_side))
    occ_t = Tensor(data=occ, dims=dims)
    eye20 = torch.eye(2 * n_side, dtype=torch.complex128)

    # 1. Exact orthogonal columns -> Order 0 fast path
    canon = (
        torch.eye(n_orb, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .contiguous()
    )
    st0: dict[str, Any] = {}
    w0 = lowdin_join(
        Tensor(data=canon[:, :, :n_side], dims=dims),
        Tensor(data=canon[:, :, n_side : 2 * n_side], dims=dims),
        stats=st0,
    )
    assert st0["fast"] == n_k and st0["fallback"] == 0
    assert st0["max_series_order"] == 0
    assert float((w0.data - canon[:, :, : 2 * n_side]).abs().max().item()) == 0.0

    # 2. Small overlap (||C||_F ~ 5e-5 < 2e-4) -> Order 2 fast path
    theta_2 = 1.5e-5
    emp_2 = math.cos(theta_2) * perp + math.sin(theta_2) * occ
    st2: dict[str, Any] = {}
    w2 = lowdin_join(occ_t, Tensor(data=emp_2, dims=dims), stats=st2)
    w2_ref = lowdin_orthonormalize(
        Tensor(data=torch.cat((occ, emp_2), dim=-1), dims=dims_joint), method="eigh"
    )
    assert st2["fast"] == n_k and st2["fallback"] == 0
    assert st2["max_series_order"] == 2
    assert float((w2.data - w2_ref.data).abs().max().item()) < 1e-14
    assert float((w2.data.mH @ w2.data - eye20).abs().max().item()) < 1e-14

    # 3. Moderate mixing (||C||_F ~ 1e-2 in [2e-4, 0.03)) -> Order 4 fast path
    theta_4 = 3.0e-3
    emp_4 = math.cos(theta_4) * perp + math.sin(theta_4) * occ
    st4: dict[str, Any] = {}
    w4 = lowdin_join(occ_t, Tensor(data=emp_4, dims=dims), stats=st4)
    w4_ref = lowdin_orthonormalize(
        Tensor(data=torch.cat((occ, emp_4), dim=-1), dims=dims_joint), method="eigh"
    )
    assert st4["fast"] == n_k and st4["fallback"] == 0
    assert st4["max_series_order"] == 4
    assert float((w4.data - w4_ref.data).abs().max().item()) < 1e-14
    assert float((w4.data.mH @ w4.data - eye20).abs().max().item()) < 1e-14

    # 4. Large overlap -> full fallback
    emp_big = perp.clone()
    emp_big[:, :, 0] = 0.6 * perp[:, :, 0] + 0.8 * occ[:, :, 0]
    st_fb: dict[str, Any] = {}
    w_fb = lowdin_join(occ_t, Tensor(data=emp_big, dims=dims), stats=st_fb)
    w_fb_ref = lowdin_orthonormalize(
        Tensor(data=torch.cat((occ, emp_big), dim=-1), dims=dims_joint), method="eigh"
    )
    assert st_fb["fast"] == 0 and st_fb["fallback"] == n_k
    assert st_fb["max_series_order"] is None
    assert float((w_fb.data - w_fb_ref.data).abs().max().item()) < 1e-13

    # 5. Mixed single chunk -> per-item fast/fallback splitting
    emp_mix = torch.cat((emp_2[: n_k // 2], emp_big[n_k // 2 :]), dim=0)
    st_mix: dict[str, Any] = {}
    w_mix = lowdin_join(
        occ_t, Tensor(data=emp_mix, dims=dims), chunk_size=n_k, stats=st_mix
    )
    w_mix_ref = lowdin_orthonormalize(
        Tensor(data=torch.cat((occ, emp_mix), dim=-1), dims=dims_joint), method="eigh"
    )
    assert st_mix["total"] == n_k
    assert st_mix["fast"] == n_k // 2 and st_mix["fallback"] == n_k // 2
    assert st_mix["max_series_order"] == 2
    assert float((w_mix.data - w_mix_ref.data).abs().max().item()) < 1e-13

    # 6. Non-orthonormal diagonal block triggers fallback cleanly
    st_diag: dict[str, Any] = {}
    w_diag = lowdin_join(occ_t, Tensor(data=1.01 * perp, dims=dims), stats=st_diag)
    assert st_diag["fast"] == 0 and st_diag["fallback"] == n_k
    assert float((w_diag.data.mH @ w_diag.data - eye20).abs().max().item()) < 1e-13

    # 7. Real float64 rank-2 support & disjoint HilbertSpace labels preserved under MomentumSpace
    q_real, _ = torch.linalg.qr(torch.randn((8, 6), dtype=torch.float64, generator=gen))
    left_r = Tensor(data=q_real[:, :2], dims=(_space("rows", 8), _space("left_c", 2)))
    right_r = Tensor(
        data=q_real[:, 2:4], dims=(_space("rows", 8), _space("right_c", 2))
    )
    st_real: dict[str, Any] = {}
    w_real = lowdin_join(left_r, right_r, stats=st_real)
    assert w_real.data.dtype == torch.float64
    assert st_real["fast"] == 1
    assert isinstance(w_real.dims[1], HilbertSpace) and w_real.dims[1].dim == 4

    # 8. Unmaterialized MomentumSpace leading dim does not trigger materialization
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix([[1, 0], [0, 1]]),
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix.diag(3, 4)),
    )
    k_sp = brillouin_zone(lat.dual)
    qk, _ = torch.linalg.qr(
        torch.complex(
            torch.randn((k_sp.dim, 6, 4), dtype=torch.float64, generator=gen),
            torch.randn((k_sp.dim, 6, 4), dtype=torch.float64, generator=gen),
        )
    )
    k_dims = (k_sp, _space("b6", 6), IndexSpace.linear(2))
    w_k = lowdin_join(
        Tensor(data=qk[:, :, :2], dims=k_dims),
        Tensor(data=qk[:, :, 2:], dims=k_dims),
    )
    assert w_k.dims[0] is k_sp and w_k.data.shape == (12, 6, 4)

    # 9. Rank-deficient input raises RuntimeError
    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_join(occ_t, occ_t)


def test_lowdin_join_enforces_rank_tolerance_and_validated_fast_path_limits():
    row_sp = _space("row2", 2)
    a_t = Tensor(
        data=torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        dims=(row_sp, _space("col_a", 1)),
    )

    def _b_vec(c: float, scale: float = 1.0) -> Tensor:
        s = math.sqrt(max(0.0, 1.0 - c * c))
        return Tensor(
            data=scale * torch.tensor([[c], [s]], dtype=torch.float64),
            dims=(row_sp, _space("col_b", 1)),
        )

    eye2 = torch.eye(2, dtype=torch.float64)

    # 1. Near-orthogonal vectors whose min Gram eigenvalue (0.98) < rank_tolerance (0.99)
    # must be routed to fallback and rejected rather than bypassed on the fast path.
    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_join(a_t, _b_vec(0.02), rank_tolerance=0.99)

    st_ok: dict[str, Any] = {}
    w_ok = lowdin_join(a_t, _b_vec(0.02), rank_tolerance=0.97, stats=st_ok)
    assert st_ok["fast"] == 1 and st_ok["fallback"] == 0
    assert (
        float(torch.linalg.matrix_norm(w_ok.data.mH @ w_ok.data - eye2).item()) < 1e-14
    )

    # 2. Permissive block_tol=0.6 does not allow c=0.5 onto inaccurate binomial path.
    st_mid: dict[str, Any] = {}
    w_mid = lowdin_join(a_t, _b_vec(0.5), block_tol=0.6, stats=st_mid)
    assert st_mid["fast"] == 0 and st_mid["fallback"] == 1
    assert (
        float(torch.linalg.matrix_norm(w_mid.data.mH @ w_mid.data - eye2).item())
        < 1e-14
    )

    # 3. Identical unit vectors with block_tol=1.1 must still reject as rank-deficient.
    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_join(a_t, _b_vec(1.0), block_tol=1.1)

    # 4. Permissive diag_tol=0.5 routes non-orthonormal diagonal block to eigh fallback.
    st_diag: dict[str, Any] = {}
    w_diag = lowdin_join(a_t, _b_vec(0.02, scale=1.1), diag_tol=0.5, stats=st_diag)
    assert st_diag["fast"] == 0 and st_diag["fallback"] == 1
    assert (
        float(torch.linalg.matrix_norm(w_diag.data.mH @ w_diag.data - eye2).item())
        < 1e-14
    )


def test_lowdin_validation_zero_matrix_and_extreme_scales():
    row_sp = _space("row_ext", 2)
    col_sp = _space("col_ext", 2)
    c1 = _space("col_ext_a", 1)
    c2 = _space("col_ext_b", 1)
    eye2 = torch.eye(2, dtype=torch.float64)

    # 1. Zero matrix rejected on svd, eigh, and lowdin_join (even with rank_tolerance=0)
    zero_t = Tensor(
        data=torch.zeros((2, 2), dtype=torch.float64), dims=(row_sp, col_sp)
    )
    for method in ("svd", "eigh"):
        with pytest.raises(RuntimeError, match="linearly dependent columns"):
            lowdin_orthonormalize(zero_t, rank_tolerance=0.0, method=method)
        for bad_tol in (float("nan"), float("inf"), -1e-6, True):
            with pytest.raises(ValueError):
                lowdin_orthonormalize(zero_t, rank_tolerance=bad_tol, method=method)

    z1 = Tensor(data=torch.zeros((2, 1), dtype=torch.float64), dims=(row_sp, c1))
    z2 = Tensor(data=torch.zeros((2, 1), dtype=torch.float64), dims=(row_sp, c2))
    with pytest.raises(RuntimeError, match="linearly dependent columns"):
        lowdin_join(z1, z2, rank_tolerance=0.0)
    for bad_tol in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(ValueError):
            lowdin_join(z1, z2, rank_tolerance=bad_tol)
        with pytest.raises(ValueError):
            lowdin_join(z1, z2, diag_tol=bad_tol)
    for bad_btol in (float("nan"), float("inf"), 0.0, -0.1, True):
        with pytest.raises(ValueError):
            lowdin_join(z1, z2, block_tol=bad_btol)

    # 2. Non-finite inputs and boolean dtype rejected
    nan_t = Tensor(
        data=torch.tensor([[1.0, float("nan")], [0.0, 1.0]], dtype=torch.float64),
        dims=(row_sp, col_sp),
    )
    for method in ("svd", "eigh"):
        with pytest.raises(ValueError, match="non-finite"):
            lowdin_orthonormalize(nan_t, method=method)
    with pytest.raises(ValueError, match="non-finite"):
        lowdin_join(
            Tensor(data=nan_t.data[:, 1:], dims=(row_sp, c1)),
            Tensor(data=eye2[:, :1], dims=(row_sp, c2)),
        )
    with pytest.raises(ValueError, match="non-finite"):
        lowdin_join(
            Tensor(data=eye2[:, :1], dims=(row_sp, c1)),
            Tensor(data=nan_t.data[:, 1:], dims=(row_sp, c2)),
        )

    bool_t = Tensor(data=torch.eye(2, dtype=torch.bool), dims=(row_sp, col_sp))
    for method in ("svd", "eigh"):
        with pytest.raises(TypeError, match="boolean"):
            lowdin_orthonormalize(bool_t, method=method)
    with pytest.raises(TypeError, match="boolean"):
        lowdin_join(
            Tensor(data=bool_t.data[:, :1], dims=(row_sp, c1)),
            Tensor(data=bool_t.data[:, 1:], dims=(row_sp, c2)),
        )

    # 3. Integer inputs promote cleanly to float64
    int_t = Tensor(data=torch.eye(2, dtype=torch.int64) * 3, dims=(row_sp, col_sp))
    for method in ("svd", "eigh"):
        res_int = lowdin_orthonormalize(int_t, method=method)
        assert res_int.data.dtype == torch.float64
        assert torch.allclose(res_int.data, eye2, atol=1e-14)

    # 4. Extreme scales 1e-200 and 1e+200 (real and complex)
    for dtype in (torch.float64, torch.complex128):
        eye_d = torch.eye(2, dtype=dtype)
        for scale in (1e-200, 1e200):
            scaled_t = Tensor(data=scale * eye_d, dims=(row_sp, col_sp))
            for method in ("svd", "eigh"):
                got = lowdin_orthonormalize(scaled_t, rank_tolerance=0.0, method=method)
                assert got.data.dtype == dtype
                assert torch.allclose(got.data, eye_d, atol=1e-14)
            got_j = lowdin_join(
                Tensor(data=scale * eye_d[:, :1], dims=(row_sp, c1)),
                Tensor(data=scale * eye_d[:, 1:], dims=(row_sp, c2)),
                rank_tolerance=0.0,
            )
            assert got_j.data.dtype == dtype
            assert torch.allclose(got_j.data, eye_d, atol=1e-14)

        # Preserve absolute Gram eigenvalue threshold semantics when rank_tolerance > 0
        tiny_t = Tensor(data=1e-200 * eye_d, dims=(row_sp, col_sp))
        huge_t = Tensor(data=1e200 * eye_d, dims=(row_sp, col_sp))
        for method in ("svd", "eigh"):
            with pytest.raises(RuntimeError, match="linearly dependent columns"):
                lowdin_orthonormalize(tiny_t, rank_tolerance=1e-12, method=method)
            got_huge = lowdin_orthonormalize(
                huge_t, rank_tolerance=1e-12, method=method
            )
            assert torch.allclose(got_huge.data, eye_d, atol=1e-14)
        with pytest.raises(RuntimeError, match="linearly dependent columns"):
            lowdin_join(
                Tensor(data=1e-200 * eye_d[:, :1], dims=(row_sp, c1)),
                Tensor(data=1e-200 * eye_d[:, 1:], dims=(row_sp, c2)),
                rank_tolerance=1e-12,
            )

    # 5. Mixed batch in lowdin_join: normal items use fast path, extreme items use fallback
    b_sp = _space("b_mix", 3)
    left_mix = torch.stack(
        [
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
            1e200 * torch.tensor([[1.0], [0.0]], dtype=torch.float64),
            1e-200 * torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        ],
        dim=0,
    )
    right_mix = torch.stack(
        [
            torch.tensor([[0.01], [math.sqrt(1.0 - 0.01**2)]], dtype=torch.float64),
            1e200 * torch.tensor([[0.0], [1.0]], dtype=torch.float64),
            1e-200 * torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        ],
        dim=0,
    )
    st_mix: dict[str, Any] = {}
    joined_all = lowdin_join(
        Tensor(data=left_mix, dims=(b_sp, row_sp, c1)),
        Tensor(data=right_mix, dims=(b_sp, row_sp, c2)),
        rank_tolerance=0.0,
        chunk_size=3,
        stats=st_mix,
    )
    joined_chunked = lowdin_join(
        Tensor(data=left_mix, dims=(b_sp, row_sp, c1)),
        Tensor(data=right_mix, dims=(b_sp, row_sp, c2)),
        rank_tolerance=0.0,
        chunk_size=1,
    )
    assert st_mix["fast"] == 1 and st_mix["fallback"] == 2
    assert torch.allclose(joined_all.data, joined_chunked.data, atol=1e-14)
    gram_mix = joined_all.data.mH @ joined_all.data
    assert torch.allclose(gram_mix, eye2.expand(3, 2, 2), atol=1e-13)
