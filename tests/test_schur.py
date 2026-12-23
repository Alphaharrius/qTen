from __future__ import annotations

import math
from typing import Any

import pytest
import sympy as sy
import torch

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice
from qten.linalg import schur_complement
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, brillouin_zone


def _space(name: str, n: int) -> HilbertSpace:
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=((name, i),)) for i in range(n)
    )


def test_schur_complement_exact_real_complex_and_chunked():
    gen = torch.Generator().manual_seed(11)

    # Rank-2 real float64 non-square Schur block (m=3, n=2, p=4)
    a_r = Tensor(
        data=torch.randn((3, 2), dtype=torch.float64, generator=gen),
        dims=(_space("c_row", 3), _space("c_col", 2)),
    )
    b_r = Tensor(
        data=torch.randn((3, 4), dtype=torch.float64, generator=gen),
        dims=(_space("c_row", 3), _space("f_col", 4)),
    )
    c_r = Tensor(
        data=torch.randn((4, 2), dtype=torch.float64, generator=gen),
        dims=(_space("f_row", 4), _space("c_col", 2)),
    )
    d_raw_r = torch.randn((4, 4), dtype=torch.float64, generator=gen)
    d_r = Tensor(
        data=d_raw_r + 3.0 * torch.eye(4, dtype=torch.float64),
        dims=(_space("f_row", 4), _space("f_col", 4)),
    )
    st_r: dict[str, Any] = {}
    s_r = schur_complement(a_r, b_r, c_r, d_r, stats=st_r)
    ref_r = a_r.data - b_r.data @ torch.linalg.solve(d_r.data, c_r.data)
    assert s_r.dims == a_r.dims
    assert s_r.data.dtype == torch.float64
    assert float((s_r.data - ref_r).abs().max().item()) < 1e-13
    assert st_r["rel_solve_residual"] < 1e-14

    # Rank-3 complex128 chunked vs unchunked + asymmetric B != C^H
    k_sp = IndexSpace.linear(7)
    a_c = Tensor(
        data=torch.complex(
            torch.randn((7, 3, 2), dtype=torch.float64, generator=gen),
            torch.randn((7, 3, 2), dtype=torch.float64, generator=gen),
        ),
        dims=(k_sp, _space("mc", 3), _space("nc", 2)),
    )
    b_c = Tensor(
        data=torch.complex(
            torch.randn((7, 3, 5), dtype=torch.float64, generator=gen),
            torch.randn((7, 3, 5), dtype=torch.float64, generator=gen),
        ),
        dims=(k_sp, _space("mc", 3), _space("pf", 5)),
    )
    c_c = Tensor(
        data=torch.complex(
            torch.randn((7, 5, 2), dtype=torch.float64, generator=gen),
            torch.randn((7, 5, 2), dtype=torch.float64, generator=gen),
        ),
        dims=(k_sp, _space("pf", 5), _space("nc", 2)),
    )
    d_raw_c = torch.complex(
        torch.randn((7, 5, 5), dtype=torch.float64, generator=gen),
        torch.randn((7, 5, 5), dtype=torch.float64, generator=gen),
    )
    d_c = Tensor(
        data=d_raw_c + 4.0 * torch.eye(5, dtype=torch.complex128).unsqueeze(0),
        dims=(k_sp, _space("pf", 5), _space("pf", 5)),
    )
    st_full: dict[str, Any] = {}
    st_chunk: dict[str, Any] = {}
    s_full = schur_complement(a_c, b_c, c_c, d_c, stats=st_full)
    s_chunk = schur_complement(a_c, b_c, c_c, d_c, chunk_size=2, stats=st_chunk)
    ref_c = a_c.data - b_c.data @ torch.linalg.solve(d_c.data, c_c.data)
    assert float((s_full.data - ref_c).abs().max().item()) < 1e-13
    assert float((s_chunk.data - s_full.data).abs().max().item()) == 0.0
    assert st_chunk == pytest.approx(st_full)


def test_schur_complement_preserves_non_hermitian_greens_function_part():
    # S = H_cc + H_cf (E I - H_ff)^{-1} H_fc = H_cc - H_cf (H_ff - E I)^{-1} H_fc
    # with complex E = omega + i eta (eta > 0). The anti-Hermitian part must survive.
    h_cc = Tensor(
        data=torch.tensor([[[1.0, 0.2j], [-0.2j, -1.0]]], dtype=torch.complex128),
        dims=(IndexSpace.linear(1), _space("c", 2), _space("c", 2)),
    )
    h_cf = Tensor(
        data=torch.tensor([[[0.5 + 0.1j, 0.0], [0.0, 0.4]]], dtype=torch.complex128),
        dims=(IndexSpace.linear(1), _space("c", 2), _space("f", 2)),
    )
    h_fc = h_cf.h(-2, -1)
    h_ff_data = torch.tensor([[[2.5, 0.3], [0.3, -2.0]]], dtype=torch.complex128)
    e_complex = 0.4 + 0.25j
    d_shifted = Tensor(
        data=h_ff_data - e_complex * torch.eye(2, dtype=torch.complex128).unsqueeze(0),
        dims=(IndexSpace.linear(1), _space("f", 2), _space("f", 2)),
    )

    st: dict[str, Any] = {}
    g_eff = schur_complement(h_cc, h_cf, h_fc, d_shifted, stats=st)
    anti_herm_norm = float(torch.linalg.matrix_norm(g_eff.data - g_eff.data.mH).item())
    assert anti_herm_norm > 0.01

    with pytest.raises(ValueError, match="hermitian_d=True"):
        schur_complement(h_cc, h_cf, h_fc, d_shifted, hermitian_d=True)


def test_schur_complement_conditioning_rel_invariance_empty_and_momentum_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix([[1, 0], [0, 1]]),
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix.diag(3, 3)),
    )
    k_sp = brillouin_zone(lat.dual)
    n_k = int(k_sp.dim)

    a_t = Tensor(
        data=torch.zeros((n_k, 2, 2), dtype=torch.complex128),
        dims=(k_sp, _space("c2", 2), _space("c2", 2)),
    )
    b_t = Tensor(
        data=torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_sp, _space("c2", 2), _space("f2", 2)),
    )
    c_t = b_t.h(-2, -1)

    # Exact singular D raises RuntimeError (LinAlgError)
    d_sing = Tensor(
        data=torch.diag(torch.tensor([2.0, 0.0], dtype=torch.complex128))
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_sp, _space("f2", 2), _space("f2", 2)),
    )
    with pytest.raises(RuntimeError):
        schur_complement(a_t, b_t, c_t, d_sing)

    # Near-singular D triggers min_singular_value_tol & scale-invariant rel_singular_value_tol
    d_ill = Tensor(
        data=torch.diag(torch.tensor([1.0, 1e-6], dtype=torch.complex128))
        .unsqueeze(0)
        .expand(n_k, -1, -1)
        .clone(),
        dims=(k_sp, _space("f2", 2), _space("f2", 2)),
    )
    with pytest.raises(RuntimeError, match="min_singular_value_tol"):
        schur_complement(
            a_t, b_t, c_t, d_ill, min_singular_value_tol=1e-5, hermitian_d=True
        )

    st_h: dict[str, Any] = {}
    st_svd: dict[str, Any] = {}
    s1 = schur_complement(
        a_t, b_t, c_t, d_ill, hermitian_d=True, rel_singular_value_tol=1e-8, stats=st_h
    )
    # Rescale all blocks uniformly by 1e-4 -> absolute sv shrinks, rel_min_sv invariant
    s2 = schur_complement(
        1e-4 * a_t,
        1e-4 * b_t,
        1e-4 * c_t,
        1e-4 * d_ill,
        hermitian_d=False,
        rel_singular_value_tol=1e-8,
        stats=st_svd,
    )
    assert math.isclose(st_h["rel_min_singular_value"], 1e-6, rel_tol=1e-12)
    assert math.isclose(
        st_svd["rel_min_singular_value"], st_h["rel_min_singular_value"], rel_tol=1e-12
    )
    assert float((1e4 * s2.data - s1.data).abs().max().item()) < 1e-12
    assert s1.dims[0] is k_sp

    with pytest.raises(RuntimeError, match="rel_singular_value_tol"):
        schur_complement(a_t, b_t, c_t, d_ill, rel_singular_value_tol=1e-5)

    # Empty eliminated block (p == 0) returns exact A without MomentumSpace materialization
    f0 = _space("f0", 0)
    b0 = Tensor(
        data=torch.zeros((n_k, 2, 0), dtype=torch.complex128),
        dims=(k_sp, a_t.dims[1], f0),
    )
    c0 = Tensor(
        data=torch.zeros((n_k, 0, 2), dtype=torch.complex128),
        dims=(k_sp, f0, a_t.dims[2]),
    )
    d0 = Tensor(
        data=torch.zeros((n_k, 0, 0), dtype=torch.complex128), dims=(k_sp, f0, f0)
    )
    st0: dict[str, Any] = {}
    s0 = schur_complement(a_t, b0, c0, d0, stats=st0)
    assert float((s0.data - a_t.data).abs().max().item()) == 0.0
    assert st0["correction_norm"] == 0.0 and st0["solve_residual"] == 0.0

    # Adversarial scale-invariance, tolerance validation, and non-finite guards
    d_tiny_anti = Tensor(
        data=1e-11j
        * torch.eye(2, dtype=torch.complex128).unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k_sp, _space("f2", 2), _space("f2", 2)),
    )
    with pytest.raises(ValueError, match="hermitian_d=True"):
        schur_complement(a_t, b_t, c_t, d_tiny_anti, hermitian_d=True)

    for bad_tol in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            schur_complement(a_t, b_t, c_t, d_ill, min_singular_value_tol=bad_tol)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            schur_complement(a_t, b_t, c_t, d_ill, rel_singular_value_tol=bad_tol)  # type: ignore[arg-type]

    d_nan = Tensor(data=d_ill.data.clone(), dims=d_ill.dims)
    d_nan.data[0, 0, 0] = complex(float("nan"), 0.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        schur_complement(
            a_t,
            b_t,
            c_t,
            d_nan,
            hermitian_d=True,
            min_singular_value_tol=1e-8,
            rel_singular_value_tol=1e-8,
        )

    # Integer inputs promote to float64 rather than truncating fractions
    i1 = _space("i1", 1)
    s_int = schur_complement(
        Tensor(data=torch.tensor([[0]], dtype=torch.int64), dims=(i1, i1)),
        Tensor(data=torch.tensor([[1]], dtype=torch.int64), dims=(i1, i1)),
        Tensor(data=torch.tensor([[1]], dtype=torch.int64), dims=(i1, i1)),
        Tensor(data=torch.tensor([[2]], dtype=torch.int64), dims=(i1, i1)),
    )
    assert s_int.data.dtype == torch.float64
    assert math.isclose(float(s_int.data.item()), -0.5, rel_tol=0.0, abs_tol=1e-15)

    # Float32 overflow on final dtype cast raises RuntimeError instead of -inf
    with pytest.raises(RuntimeError, match="overflowed"):
        schur_complement(
            Tensor(data=torch.tensor([[0.0]], dtype=torch.float32), dims=(i1, i1)),
            Tensor(data=torch.tensor([[1e25]], dtype=torch.float32), dims=(i1, i1)),
            Tensor(data=torch.tensor([[1e25]], dtype=torch.float32), dims=(i1, i1)),
            Tensor(data=torch.tensor([[1.0]], dtype=torch.float32), dims=(i1, i1)),
        )

    # Extreme scale 1e-180: relative residual & Hermitian checks must not underflow
    scale_ext = 1e-180
    st_ext: dict[str, Any] = {}
    s_ext = schur_complement(
        scale_ext * a_t,
        scale_ext * b_t,
        scale_ext * c_t,
        scale_ext * d_ill,
        hermitian_d=True,
        rel_singular_value_tol=1e-8,
        stats=st_ext,
    )
    assert s_ext.dims[0] is k_sp
    assert st_ext["rel_solve_residual"] < 1e-14
    assert math.isclose(st_ext["rel_min_singular_value"], 1e-6, rel_tol=1e-12)

    d_ext_anti = Tensor(
        data=scale_ext
        * 1j
        * torch.eye(2, dtype=torch.complex128).unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k_sp, _space("f2", 2), _space("f2", 2)),
    )
    with pytest.raises(ValueError, match="hermitian_d=True"):
        schur_complement(
            scale_ext * a_t,
            scale_ext * b_t,
            scale_ext * c_t,
            d_ext_anti,
            hermitian_d=True,
        )

    # Near-singular non-Hermitian drift must use exact svdvals(D),
    # not eigvalsh(hermitian_part(D)).
    s3 = _space("f3", 3)
    d_p0_data = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1e-11, 1e-11],
            [0.0, -1e-11, -1.00001e-11],
        ],
        dtype=torch.float64,
    )
    a_p0 = Tensor(data=torch.tensor([[2.0]], dtype=torch.float64), dims=(i1, i1))
    b_p0 = Tensor(
        data=torch.tensor([[1.0, 0.2, 0.3]], dtype=torch.float64), dims=(i1, s3)
    )
    c_p0 = Tensor(
        data=torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64), dims=(s3, i1)
    )
    d_p0 = Tensor(data=d_p0_data, dims=(s3, s3))
    true_min_sv = float(torch.linalg.svdvals(d_p0_data).amin().item())
    assert true_min_sv < 1e-15

    with pytest.raises(RuntimeError, match="rel_singular_value_tol"):
        schur_complement(
            a_p0, b_p0, c_p0, d_p0, hermitian_d=True, rel_singular_value_tol=1e-12
        )
    st_p0: dict[str, Any] = {}
    schur_complement(a_p0, b_p0, c_p0, d_p0, hermitian_d=True, stats=st_p0)
    assert math.isclose(st_p0["min_singular_value"], true_min_sv, rel_tol=1e-6)

    # Symbolic Hermitian basis alignment aligns D columns & B/C axes
    f_ord = _space("f_ord", 2)
    f_rev = HilbertSpace.new(reversed(list(f_ord.elements())))
    a_sym = Tensor(data=torch.tensor([[10.0]], dtype=torch.float64), dims=(i1, i1))
    b_ord = Tensor(
        data=torch.tensor([[1.0, 3.0]], dtype=torch.float64), dims=(i1, f_ord)
    )
    c_rev = Tensor(
        data=torch.tensor([[2.0], [1.0]], dtype=torch.float64), dims=(f_rev, i1)
    )
    d_rev = Tensor(
        data=torch.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=torch.float64),
        dims=(f_ord, f_rev),
    )
    s_nh = schur_complement(a_sym, b_ord, c_rev, d_rev, hermitian_d=False)
    s_h = schur_complement(a_sym, b_ord, c_rev, d_rev, hermitian_d=True)
    # diag(1, 2) with B=[1, 3], C=[1, 2]^T -> 10 - (1*1/1 + 3*2/2) = 6.0
    assert math.isclose(float(s_h.data.item()), 6.0, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(float(s_nh.data.item()), 6.0, rel_tol=0.0, abs_tol=1e-14)

    with pytest.raises(ValueError, match="same Hilbert space"):
        schur_complement(
            a_sym,
            b_ord,
            Tensor(data=c_rev.data, dims=(f_ord, i1)),
            Tensor(data=d_rev.data, dims=(f_ord, _space("other", 2))),
            hermitian_d=True,
        )

    # 1e-305 scale preserves exact rel_min_singular_value == 1.0
    s2 = _space("f2_u", 2)
    f_u = Tensor(
        data=1e-305 * torch.eye(2, dtype=torch.float64),
        dims=(s2, s2),
    )
    a_u = Tensor(data=torch.tensor([[0.0]], dtype=torch.float64), dims=(i1, i1))
    b_u = Tensor(data=1e-305 * torch.ones((1, 2), dtype=torch.float64), dims=(i1, s2))
    c_u = Tensor(data=1e-305 * torch.ones((2, 1), dtype=torch.float64), dims=(s2, i1))
    st_u: dict[str, Any] = {}
    s_u = schur_complement(
        a_u, b_u, c_u, f_u, hermitian_d=True, rel_singular_value_tol=1e-12, stats=st_u
    )
    assert math.isclose(st_u["rel_min_singular_value"], 1.0, rel_tol=1e-12)
    assert math.isclose(float(s_u.data.item()), -2e-305, rel_tol=1e-12)

    # compute_residual=False and assume_hermitian_d contract
    st_fast: dict[str, Any] = {}
    s_fast = schur_complement(
        a_t,
        b_t,
        c_t,
        d_ill,
        hermitian_d=True,
        assume_hermitian_d=True,
        stats=st_fast,
        compute_residual=False,
    )
    assert float((s_fast.data - s1.data).abs().max().item()) == 0.0
    assert st_fast["solve_residual"] is None and st_fast["rel_solve_residual"] is None
    with pytest.raises(ValueError, match="assume_hermitian_d=True"):
        schur_complement(
            a_t, b_t, c_t, d_ill, hermitian_d=False, assume_hermitian_d=True
        )
