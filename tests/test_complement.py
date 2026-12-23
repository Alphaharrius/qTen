"""Pure-math unit tests for ``qten.linalg.orthogonal_complement``."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import sympy as sy
import torch

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice
from qten.linalg import orthogonal_complement
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import (
    BroadcastSpace,
    IndexSpace,
    MomentumBlockSpace,
    brillouin_zone,
)


def _space(name: str, n: int) -> HilbertSpace:
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=((name, i),)) for i in range(n)
    )


def _random_unitary_columns(
    batch_shape: tuple[int, ...],
    n_row: int,
    n_col: int,
    *,
    seed: int = 0,
    is_complex: bool = True,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    shape = (*batch_shape, n_row, n_col)
    if is_complex:
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    else:
        raw = rng.normal(size=shape)
    q, _r = np.linalg.qr(raw)
    return torch.tensor(np.ascontiguousarray(q), dtype=dtype)


def _assert_complement_contract(
    q: torch.Tensor,
    x: torch.Tensor,
    u: torch.Tensor | None = None,
    *,
    atol: float = 1e-12,
) -> None:
    r = int(q.shape[-1])
    eye_r = torch.eye(r, dtype=q.dtype, device=q.device)
    orth_err = float((q.mH @ q - eye_r).abs().amax().item()) if r > 0 else 0.0
    assert orth_err < atol

    p = int(x.shape[-1])
    if r > 0 and p > 0:
        cross_err = float((x.mH @ q).abs().amax().item())
        assert cross_err < atol

    p_q = q @ q.mH
    if u is None:
        eye_n = torch.eye(int(x.shape[-2]), dtype=q.dtype, device=q.device)
        p_ref = eye_n - x @ x.mH
    else:
        p_ref = u @ u.mH - x @ x.mH
        eye_n = torch.eye(int(x.shape[-2]), dtype=q.dtype, device=q.device)
        leak_q = float(((eye_n - u @ u.mH) @ q).abs().amax().item()) if r > 0 else 0.0
        assert leak_q < atol
    assert float((p_q - p_ref).abs().amax().item()) < atol


def test_full_and_ambient_complement_identities() -> None:
    row_7 = _space("row7", 7)
    b5 = IndexSpace.linear(5)
    x_data = _random_unitary_columns((5,), 7, 4, seed=11, is_complex=True)
    frame = Tensor(data=x_data, dims=(b5, row_7, _space("f4", 4)))

    st: dict[str, Any] = {}
    q = orthogonal_complement(frame, stats=st)
    assert q.dims == (b5, row_7, IndexSpace.linear(3))
    assert q.data.shape == (5, 7, 3)
    assert q.data.dtype == torch.complex128
    _assert_complement_contract(q.data, frame.data)
    assert st["n_items"] == 5
    assert st["n_probe_success"] == 0
    assert st["n_probe_fallback"] == 0
    assert st["max_containment_error"] is None
    assert st["max_projector_spectral_error"] < 1e-13
    assert st["max_output_orthonormality_error"] < 1e-13
    assert st["max_output_cross_error"] < 1e-13
    assert (
        st["max_cast_output_orthonormality_error"]
        == st["max_output_orthonormality_error"]
    )
    assert st["min_probe_gram_eig"] is None

    # Ambient complement: 9x6 ambient containing 9x3 frame -> 9x3 complement.
    row_9 = _space("row9", 9)
    b4 = IndexSpace.linear(4)
    u_full = _random_unitary_columns((4,), 9, 6, seed=17, is_complex=True)
    # Construct x strictly inside col(u_full) using a 6x3 unitary coefficient block.
    coeff = _random_unitary_columns((4,), 6, 3, seed=23, is_complex=True)
    x_in_u = u_full @ coeff

    amb = Tensor(data=u_full, dims=(b4, row_9, _space("u6", 6)))
    frm = Tensor(data=x_in_u, dims=(b4, row_9, _space("f3", 3)))
    st_amb: dict[str, Any] = {}
    q_amb = orthogonal_complement(frm, ambient=amb, stats=st_amb)
    assert q_amb.dims == (b4, row_9, IndexSpace.linear(3))
    _assert_complement_contract(q_amb.data, frm.data, amb.data)
    assert st_amb["max_containment_error"] < 1e-13
    assert st_amb["max_projector_spectral_error"] < 1e-13
    assert st_amb["max_output_orthonormality_error"] < 1e-13
    assert st_amb["max_output_cross_error"] < 1e-13


def test_probe_success_full_fallback_mixed_batch_and_ambient_projection() -> None:
    row_8 = _space("row8", 8)
    b6 = IndexSpace.linear(6)
    u_full = _random_unitary_columns((6,), 8, 8, seed=31, is_complex=True)
    x_data = u_full[:, :, :5].contiguous()
    # Complementary columns in index 5:8 -> probe with 4 columns overlapping indices 4:8.
    b_good = u_full[:, :, 4:8].contiguous()

    frm = Tensor(data=x_data, dims=(b6, row_8, _space("f5", 5)))
    prb_good = Tensor(data=b_good, dims=(b6, row_8, _space("p4", 4)))

    st_ok: dict[str, Any] = {}
    q_probe = orthogonal_complement(frm, probe=prb_good, stats=st_ok)
    q_eigh = orthogonal_complement(frm, method="eigh")
    _assert_complement_contract(q_probe.data, frm.data)
    assert (
        float(
            (q_probe.data @ q_probe.data.mH - q_eigh.data @ q_eigh.data.mH)
            .abs()
            .amax()
            .item()
        )
        < 1e-12
    )
    assert st_ok["n_items"] == 6
    assert st_ok["n_probe_success"] == 6
    assert st_ok["n_probe_fallback"] == 0
    assert st_ok["min_probe_gram_eig"] > 0.99

    # Full fallback: probe lies completely inside col(frame).
    b_inside = u_full[:, :, :4].contiguous()
    st_fb_in: dict[str, Any] = {}
    q_fb_in = orthogonal_complement(
        frm,
        probe=Tensor(data=b_inside, dims=(b6, row_8, _space("pin", 4))),
        stats=st_fb_in,
    )
    _assert_complement_contract(q_fb_in.data, frm.data)
    assert st_fb_in["n_probe_success"] == 0
    assert st_fb_in["n_probe_fallback"] == 6
    assert st_fb_in["min_probe_gram_eig"] < 1e-20

    # Full fallback: probe has fewer columns than complement rank (q=2 < r=3).
    b_short = u_full[:, :, 5:7].contiguous()
    st_fb_short: dict[str, Any] = {}
    q_fb_short = orthogonal_complement(
        frm,
        probe=Tensor(data=b_short, dims=(b6, row_8, _space("pshort", 2))),
        stats=st_fb_short,
    )
    _assert_complement_contract(q_fb_short.data, frm.data)
    assert st_fb_short["n_probe_success"] == 0
    assert st_fb_short["n_probe_fallback"] == 6
    assert st_fb_short["min_probe_gram_eig"] == 0.0

    # Mixed batch: items 0, 2, 4 succeed via probe; items 1, 3, 5 fail and fall back to eigh.
    b_mixed = b_good.clone()
    b_mixed[1::2] = b_inside[1::2]
    st_mix: dict[str, Any] = {}
    q_mix = orthogonal_complement(
        frm,
        probe=Tensor(data=b_mixed, dims=(b6, row_8, _space("pmix", 4))),
        chunk_size=2,
        stats=st_mix,
    )
    _assert_complement_contract(q_mix.data, frm.data)
    assert st_mix["n_probe_success"] == 3
    assert st_mix["n_probe_fallback"] == 3

    # Ambient + probe projection: frame=cols[:2], ambient=cols[:5], complement=cols[2:5] (r=3).
    # Probe has 1 column outside ambient (col 7) + 3 complement columns (cols[2:5]):
    # outside component must be annihilated so Q stays strictly in col(ambient).
    u_amb = Tensor(
        data=u_full[:, :, :5].contiguous(), dims=(b6, row_8, _space("u5", 5))
    )
    frm_2 = Tensor(
        data=u_full[:, :, :2].contiguous(), dims=(b6, row_8, _space("f2", 2))
    )
    prb_leak = Tensor(
        data=u_full[:, :, [7, 2, 3, 4]].contiguous(),
        dims=(b6, row_8, _space("pleak", 4)),
    )
    st_amb_prb: dict[str, Any] = {}
    q_amb_prb = orthogonal_complement(
        frm_2, ambient=u_amb, probe=prb_leak, stats=st_amb_prb
    )
    _assert_complement_contract(q_amb_prb.data, frm_2.data, u_amb.data)
    assert st_amb_prb["n_probe_success"] == 6
    assert st_amb_prb["n_probe_fallback"] == 0

    # Probe purely outside ambient (cols[5:8]) -> projects to 0 inside ambient -> full fallback!
    prb_out = Tensor(
        data=u_full[:, :, 5:8].contiguous(), dims=(b6, row_8, _space("pout", 3))
    )
    st_amb_out: dict[str, Any] = {}
    q_amb_out = orthogonal_complement(
        frm_2, ambient=u_amb, probe=prb_out, stats=st_amb_out
    )
    _assert_complement_contract(q_amb_out.data, frm_2.data, u_amb.data)
    assert st_amb_out["n_probe_success"] == 0
    assert st_amb_out["n_probe_fallback"] == 6


def test_gauge_invariance_and_method_chunk_parity() -> None:
    row_9 = _space("r9", 9)
    b7 = IndexSpace.linear(7)
    u_data = _random_unitary_columns((7,), 9, 6, seed=41, is_complex=True)
    c_data = _random_unitary_columns((7,), 6, 3, seed=42, is_complex=True)
    w_rot = _random_unitary_columns((7,), 3, 3, seed=43, is_complex=True)

    amb = Tensor(data=u_data, dims=(b7, row_9, _space("u6", 6)))
    frm1 = Tensor(data=u_data @ c_data, dims=(b7, row_9, _space("f3", 3)))
    frm2 = Tensor(data=frm1.data @ w_rot, dims=frm1.dims)

    for method in ("eigh", "qr"):
        q1 = orthogonal_complement(frm1, ambient=amb, method=method)
        q2 = orthogonal_complement(frm2, ambient=amb, method=method)
        _assert_complement_contract(q1.data, frm1.data, amb.data)
        assert (
            float((q1.data @ q1.data.mH - q2.data @ q2.data.mH).abs().amax().item())
            < 1e-12
        )

    # Cross-method and chunk_size parity on full complement (real & complex).
    for is_cplx in (False, True):
        dt = torch.complex128 if is_cplx else torch.float64
        x_full = _random_unitary_columns(
            (7,), 9, 4, seed=44, is_complex=is_cplx, dtype=dt
        )
        t_full = Tensor(data=x_full, dims=(b7, row_9, _space("f4", 4)))
        st_qr: dict[str, Any] = {}
        q_eigh = orthogonal_complement(t_full, method="eigh")
        q_eigh_c = orthogonal_complement(t_full, method="eigh", chunk_size=2)
        q_qr = orthogonal_complement(t_full, method="qr", chunk_size=3, stats=st_qr)
        assert float((q_eigh.data - q_eigh_c.data).abs().amax().item()) == 0.0
        _assert_complement_contract(q_qr.data, t_full.data)
        assert (
            float(
                (q_eigh.data @ q_eigh.data.mH - q_qr.data @ q_qr.data.mH)
                .abs()
                .amax()
                .item()
            )
            < 1e-12
        )
        assert st_qr["max_projector_spectral_error"] < 1e-13
        assert st_qr["max_output_orthonormality_error"] < 1e-13
        assert st_qr["max_output_cross_error"] < 1e-13


def test_failure_guards_and_argument_validation() -> None:
    row_4 = _space("r4", 4)
    b2 = IndexSpace.linear(2)
    f_col = _space("f2", 2)

    # Duplicate columns -> rank-deficient RuntimeError for both check_orthonormal settings & methods.
    dup = torch.zeros((2, 4, 2), dtype=torch.complex128)
    dup[:, 0, 0] = 1.0
    dup[:, 0, 1] = 1.0
    t_dup = Tensor(data=dup, dims=(b2, row_4, f_col))
    for check_orth in (True, False):
        for method in ("eigh", "qr"):
            with pytest.raises(RuntimeError):
                orthogonal_complement(
                    t_dup, check_orthonormal=check_orth, method=method
                )

    # Overscaled frame sqrt(1 + 1e-2) * e_1 -> negative projector eigenvalue -> RuntimeError.
    overscaled = torch.zeros((2, 4, 2), dtype=torch.float64)
    overscaled[:, 0, 0] = math.sqrt(1.01)
    overscaled[:, 1, 1] = 1.0
    t_over = Tensor(data=overscaled, dims=(b2, row_4, f_col))
    for check_orth in (True, False):
        for method in ("eigh", "qr"):
            with pytest.raises(RuntimeError):
                orthogonal_complement(
                    t_over, check_orthonormal=check_orth, method=method
                )

    # Containment violation: ambient spans axes {0, 1}, frame tilts into axis 2.
    u_01 = torch.zeros((2, 4, 2), dtype=torch.float64)
    u_01[:, 0, 0] = 1.0
    u_01[:, 1, 1] = 1.0
    x_leak = torch.zeros((2, 4, 1), dtype=torch.float64)
    x_leak[:, 0, 0] = math.sqrt(1.0 - 1e-4)
    x_leak[:, 2, 0] = 1e-2
    with pytest.raises(RuntimeError, match="contained within ambient"):
        orthogonal_complement(
            Tensor(data=x_leak, dims=(b2, row_4, _space("f1", 1))),
            ambient=Tensor(data=u_01, dims=(b2, row_4, _space("u2", 2))),
        )

    # Non-orthonormal probe raises when check_orthonormal=True.
    t_valid = Tensor(
        data=torch.eye(4, 2, dtype=torch.float64)
        .unsqueeze(0)
        .expand(2, -1, -1)
        .clone(),
        dims=(b2, row_4, f_col),
    )
    bad_probe = torch.zeros((2, 4, 2), dtype=torch.float64)
    bad_probe[:, 2, 0] = 2.0
    bad_probe[:, 3, 1] = 1.0
    with pytest.raises(RuntimeError, match="probe failed orthonormality"):
        orthogonal_complement(
            t_valid,
            probe=Tensor(data=bad_probe, dims=(b2, row_4, _space("pb", 2))),
            check_orthonormal=True,
        )

    # Invalid hyperparameters and types.
    with pytest.raises(TypeError):
        orthogonal_complement("not a tensor")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        orthogonal_complement(t_valid, ambient="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        orthogonal_complement(t_valid, stats=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Boolean"):
        orthogonal_complement(
            Tensor(
                data=torch.ones((2, 4, 1), dtype=torch.bool),
                dims=(b2, row_4, _space("b1", 1)),
            )
        )

    with pytest.raises(ValueError, match="rank"):
        orthogonal_complement(t_valid, rank=1)
    with pytest.raises(ValueError, match="exceeds ambient"):
        orthogonal_complement(
            t_valid,
            ambient=Tensor(
                data=torch.eye(4, 1, dtype=torch.float64)
                .unsqueeze(0)
                .expand(2, -1, -1)
                .clone(),
                dims=(b2, row_4, _space("u1", 1)),
            ),
        )
    with pytest.raises(ValueError, match="method"):
        orthogonal_complement(t_valid, method="svd")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method='auto'"):
        orthogonal_complement(t_valid, probe=t_valid, method="eigh")
    with pytest.raises(ValueError, match="projector_tol"):
        orthogonal_complement(t_valid, projector_tol=0.5)
    with pytest.raises(ValueError, match="probe_gram_tol"):
        orthogonal_complement(t_valid, probe_gram_tol=0.0)
    with pytest.raises(ValueError, match="non-finite"):
        bad_nan = t_valid.data.clone()
        bad_nan[0, 0, 0] = float("nan")
        orthogonal_complement(Tensor(data=bad_nan, dims=t_valid.dims))
    for bad_c in (complex(0.0, float("nan")), complex(1.0, float("-inf"))):
        bad_cplx = t_dup.data.clone()
        bad_cplx[0, 0, 0] = bad_c
        with pytest.raises(ValueError, match="non-finite"):
            orthogonal_complement(Tensor(data=bad_cplx, dims=t_dup.dims))
    # Finite huge columns whose L2 norm is large or overflows float64 must raise RuntimeError, not ValueError.
    for huge_val in (1e200, 1e308):
        huge_x = torch.zeros((1, 4, 1), dtype=torch.float64)
        huge_x[0, 0, 0] = huge_val
        huge_x[0, 1, 0] = huge_val
        with pytest.raises(RuntimeError):
            orthogonal_complement(
                Tensor(
                    data=huge_x, dims=(IndexSpace.linear(1), row_4, _space("fh1", 1))
                ),
                check_orthonormal=False,
            )
    with pytest.raises(ValueError, match="rank >= 2"):
        orthogonal_complement(
            Tensor(data=torch.ones(4, dtype=torch.float64), dims=(row_4,))
        )

    with pytest.raises(RuntimeError, match="exceed row dimension"):
        orthogonal_complement(
            Tensor(
                data=torch.zeros((2, 2, 1), dtype=torch.float64),
                dims=(b2, _space("r2", 2), _space("f1", 1)),
            ),
            ambient=Tensor(
                data=torch.zeros((2, 2, 3), dtype=torch.float64),
                dims=(b2, _space("r2", 2), _space("u3", 3)),
            ),
        )


def test_symbolic_alignment_and_zero_momentum_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix.diag(2, 2, 2)),
    )
    k_sp = brillouin_zone(lat.dual)
    n_k = int(k_sp.dim)

    row_ord = _space("orb", 6)
    row_rev = HilbertSpace.new(reversed(list(row_ord.elements())))
    perm = list(reversed(range(6)))

    u_raw = _random_unitary_columns((n_k,), 6, 4, seed=61, is_complex=True)
    coeff = _random_unitary_columns((n_k,), 4, 2, seed=62, is_complex=True)
    x_raw = u_raw @ coeff
    prb_raw = _random_unitary_columns((n_k,), 6, 3, seed=63, is_complex=True)

    frm = Tensor(data=x_raw, dims=(k_sp, row_ord, _space("f2", 2)))
    amb_aligned = Tensor(data=u_raw, dims=(k_sp, row_ord, _space("u4", 4)))
    amb_rev = Tensor(
        data=u_raw[:, perm, :].contiguous(), dims=(k_sp, row_rev, _space("u4", 4))
    )
    prb_rev = Tensor(
        data=prb_raw[:, perm, :].contiguous(), dims=(k_sp, row_rev, _space("p3", 3))
    )

    q_ref = orthogonal_complement(frm, ambient=amb_aligned)
    q_perm = orthogonal_complement(frm, ambient=amb_rev, probe=prb_rev)
    assert q_perm.dims[0] is k_sp
    assert q_perm.dims[1] == row_ord
    _assert_complement_contract(q_perm.data, frm.data, amb_aligned.data)
    assert (
        float(
            (q_perm.data @ q_perm.data.mH - q_ref.data @ q_ref.data.mH)
            .abs()
            .amax()
            .item()
        )
        < 1e-12
    )

    # BroadcastSpace on leading batch axis and MomentumBlockSpace without materializing MomentumSpace.
    idx = np.arange(n_k, dtype=np.int32)
    mb_sp = MomentumBlockSpace.from_indexed_pairs(k_sp, k_sp, idx, idx)
    x_bc = (u_raw[:1] @ coeff).contiguous()
    frm_mb = Tensor(data=x_bc, dims=(mb_sp, row_ord, _space("f2", 2)))
    u_bc = Tensor(
        data=u_raw[:1].clone(),
        dims=(BroadcastSpace(), row_ord, _space("u4", 4)),
    )
    q_mb = orthogonal_complement(frm_mb, ambient=u_bc)
    assert q_mb.dims[0] == mb_sp
    assert q_mb.data.shape == (n_k, 6, 2)
    _assert_complement_contract(q_mb.data, frm_mb.data, u_raw[:1].expand(n_k, -1, -1))


def test_autograd_forward_only_contract() -> None:
    row_5 = _space("r5", 5)
    b2 = IndexSpace.linear(2)
    x_req = _random_unitary_columns(
        (2,), 5, 2, seed=71, is_complex=True
    ).requires_grad_(True)
    t_req = Tensor(data=x_req, dims=(b2, row_5, _space("f2", 2)))

    x_plain = Tensor(
        data=x_req.detach().clone(),
        dims=t_req.dims,
    )
    u_req = Tensor(
        data=_random_unitary_columns(
            (2,), 5, 4, seed=72, is_complex=True
        ).requires_grad_(True),
        dims=(b2, row_5, _space("u4", 4)),
    )

    with pytest.raises(RuntimeError, match="forward-only"):
        orthogonal_complement(t_req)
    with pytest.raises(RuntimeError, match="forward-only"):
        orthogonal_complement(x_plain, ambient=u_req)
    with pytest.raises(RuntimeError, match="forward-only"):
        orthogonal_complement(x_plain, probe=u_req)

    with torch.no_grad():
        q_ng = orthogonal_complement(t_req)
        assert not q_ng.data.requires_grad
        _assert_complement_contract(q_ng.data, t_req.data.detach())

    with torch.inference_mode():
        q_inf = orthogonal_complement(t_req)
        assert not q_inf.data.requires_grad


def test_edge_cases_ranks_and_dtypes() -> None:
    row_4 = _space("r4", 4)
    b3 = IndexSpace.linear(3)

    # 1. rank == 0 (p == m): valid returns 0-col IndexSpace.linear(0); bad input still fails.
    x_full4 = _random_unitary_columns(
        (3,), 4, 4, seed=81, is_complex=False, dtype=torch.float64
    )
    t_full4 = Tensor(data=x_full4, dims=(b3, row_4, _space("f4", 4)))
    q_r0 = orthogonal_complement(t_full4, rank=0)
    assert q_r0.data.shape == (3, 4, 0)
    assert q_r0.dims == (b3, row_4, IndexSpace.linear(0))

    bad_r0 = x_full4.clone()
    bad_r0[:, :, -1] = bad_r0[:, :, 0]
    with pytest.raises(RuntimeError):
        orthogonal_complement(
            Tensor(data=bad_r0, dims=t_full4.dims), check_orthonormal=False
        )

    # 2. p == 0 (empty frame): with and without ambient.
    x_p0 = Tensor(
        data=torch.zeros((3, 4, 0), dtype=torch.float64),
        dims=(b3, row_4, _space("f0", 0)),
    )
    q_p0 = orthogonal_complement(x_p0)
    assert q_p0.data.shape == (3, 4, 4)
    assert torch.allclose(
        q_p0.data, torch.eye(4, dtype=torch.float64).expand(3, -1, -1)
    )

    u_3 = Tensor(
        data=_random_unitary_columns(
            (3,), 4, 3, seed=82, is_complex=False, dtype=torch.float64
        ),
        dims=(b3, row_4, _space("u3", 3)),
    )
    q_p0_amb = orthogonal_complement(x_p0, ambient=u_3)
    assert q_p0_amb.dims == (b3, row_4, IndexSpace.linear(3))
    assert torch.allclose(q_p0_amb.data, u_3.data)

    # 3. Empty batch (n_batch == 0).
    b0 = IndexSpace.linear(0)
    t_b0 = Tensor(
        data=torch.empty((0, 4, 2), dtype=torch.complex128),
        dims=(b0, row_4, _space("f2", 2)),
    )
    st_b0: dict[str, Any] = {}
    q_b0 = orthogonal_complement(t_b0, stats=st_b0)
    assert q_b0.data.shape == (0, 4, 2)
    assert q_b0.dims == (b0, row_4, IndexSpace.linear(2))
    assert st_b0["n_items"] == 0

    # 4. Unbatched 2D and 4D multi-batch.
    x_2d = Tensor(
        data=_random_unitary_columns(
            (), 5, 2, seed=83, is_complex=False, dtype=torch.float64
        ),
        dims=(_space("r5", 5), _space("f2", 2)),
    )
    q_2d = orthogonal_complement(x_2d)
    assert q_2d.data.shape == (5, 3)
    _assert_complement_contract(q_2d.data, x_2d.data)

    x_4d = Tensor(
        data=_random_unitary_columns((2, 3), 5, 2, seed=84, is_complex=True),
        dims=(IndexSpace.linear(2), b3, _space("r5", 5), _space("f2", 2)),
    )
    q_4d = orthogonal_complement(x_4d)
    assert q_4d.data.shape == (2, 3, 5, 3)
    _assert_complement_contract(q_4d.data, x_4d.data)

    # 5. Mixed real/complex, integer, float16, and bfloat16 inputs.
    u_f32 = Tensor(
        data=_random_unitary_columns(
            (2,), 5, 4, seed=85, is_complex=False, dtype=torch.float32
        ),
        dims=(IndexSpace.linear(2), _space("r5", 5), _space("u4", 4)),
    )
    x_c64 = Tensor(
        data=u_f32.data.to(torch.complex64)
        @ _random_unitary_columns(
            (2,), 4, 2, seed=86, is_complex=True, dtype=torch.complex64
        ),
        dims=(IndexSpace.linear(2), _space("r5", 5), _space("f2", 2)),
    )
    q_mix_dt = orthogonal_complement(x_c64, ambient=u_f32)
    assert q_mix_dt.data.dtype == torch.complex64
    _assert_complement_contract(q_mix_dt.data, x_c64.data, u_f32.data, atol=1e-5)

    x_int = Tensor(
        data=torch.tensor([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=torch.int64),
        dims=(row_4, _space("f2", 2)),
    )
    q_int = orthogonal_complement(x_int)
    assert q_int.data.dtype == torch.float64
    _assert_complement_contract(q_int.data, x_int.data.to(torch.float64))

    hadamard = 0.5 * torch.tensor(
        [[1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, -1.0]],
        dtype=torch.float64,
    )
    for low_dt, low_atol in ((torch.float16, 5e-3), (torch.bfloat16, 2e-2)):
        t_low = Tensor(
            data=hadamard.to(low_dt).unsqueeze(0),
            dims=(IndexSpace.linear(1), row_4, _space("f2", 2)),
        )
        q_low = orthogonal_complement(t_low)
        assert q_low.data.dtype == low_dt
        _assert_complement_contract(
            q_low.data.to(torch.float64), hadamard.unsqueeze(0), atol=low_atol
        )

        # Generic rotated low-precision frame uses auto orthonormality tolerance with explicit projector_tol.
        t_rot_bf = Tensor(
            data=_random_unitary_columns(
                (2,), 4, 2, seed=87, is_complex=False, dtype=torch.float64
            ).to(low_dt),
            dims=(IndexSpace.linear(2), row_4, _space("f2", 2)),
        )
        q_rot_low = orthogonal_complement(t_rot_bf, projector_tol=5e-2)
        assert q_rot_low.data.dtype == low_dt


def test_probe_spectral_dtype_isolation_ambient_lift_and_telemetry() -> None:
    row_3 = _space("r3", 3)
    b1 = IndexSpace.linear(1)

    # 1A. Float64 overscaled frame X = (1 + 2e-11) * e1, orthonormal B = [e2, e3], projector_tol = 1e-12.
    # All three backends (eigh, qr, auto+probe) must reject under both check_orthonormal=True/False.
    x_slightly_over = Tensor(
        data=torch.tensor([[[1.0 + 2e-11], [0.0], [0.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("f1", 1)),
    )
    b_e23 = Tensor(
        data=torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("p2", 2)),
    )
    for check_orth in (True, False):
        for method in ("eigh", "qr"):
            with pytest.raises(RuntimeError):
                orthogonal_complement(
                    x_slightly_over,
                    method=method,
                    projector_tol=1e-12,
                    check_orthonormal=check_orth,
                )
        with pytest.raises(RuntimeError):
            orthogonal_complement(
                x_slightly_over,
                probe=b_e23,
                projector_tol=1e-12,
                check_orthonormal=check_orth,
            )

    # 1B. Rank-deficient frame X = [e1, 0], B = e3, check_orthonormal=False.
    x_rank_def = Tensor(
        data=torch.tensor([[[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("f2", 2)),
    )
    b_e3 = Tensor(
        data=torch.tensor([[[0.0], [0.0], [1.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("p1", 1)),
    )
    for method in ("eigh", "qr"):
        with pytest.raises(RuntimeError):
            orthogonal_complement(x_rank_def, method=method, check_orthonormal=False)
    with pytest.raises(RuntimeError):
        orthogonal_complement(x_rank_def, probe=b_e3, check_orthonormal=False)

    # 2. Mixed-dtype tolerance isolation: bfloat16 probe must NOT relax float64 frame or containment.
    x_102 = Tensor(
        data=torch.tensor([[[1.02], [0.0], [0.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("f1", 1)),
    )
    b_e23_bf16 = Tensor(
        data=torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=torch.bfloat16),
        dims=(b1, row_3, _space("p2", 2)),
    )
    with pytest.raises(RuntimeError, match="frame failed orthonormality"):
        orthogonal_complement(x_102, probe=b_e23_bf16)

    x_e1 = Tensor(
        data=torch.tensor([[[1.0], [0.0], [0.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("f1", 1)),
    )
    q_mixed_ok = orthogonal_complement(x_e1, probe=b_e23_bf16)
    assert q_mixed_ok.data.dtype == torch.float64
    _assert_complement_contract(q_mixed_ok.data, x_e1.data)

    # Containment between float64 U=[e1, e2] and slightly leaked float64 X is NOT relaxed by bfloat16 probe.
    u_e12 = Tensor(
        data=torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("u2", 2)),
    )
    x_leak_small = Tensor(
        data=torch.tensor(
            [[[math.sqrt(1.0 - 1e-8)], [0.0], [1e-4]]], dtype=torch.float64
        ),
        dims=(b1, row_3, _space("f1", 1)),
    )
    b_e2_bf16 = Tensor(
        data=torch.tensor([[[0.0], [1.0], [0.0]]], dtype=torch.bfloat16),
        dims=(b1, row_3, _space("p1", 1)),
    )
    with pytest.raises(RuntimeError, match="contained within ambient"):
        orthogonal_complement(x_leak_small, ambient=u_e12, probe=b_e2_bf16)

    # 3. Ambient lifted output validation: U=[e1, 0.98*e2], X=e1, bfloat16 B=e2.
    # Must fail across all backends, even with loose orthonormality_tol or check_orthonormal=False.
    u_scaled = Tensor(
        data=torch.tensor([[[1.0, 0.0], [0.0, 0.98], [0.0, 0.0]]], dtype=torch.float64),
        dims=(b1, row_3, _space("u2", 2)),
    )
    for check_orth, orth_tol in ((True, None), (True, 0.1), (False, None)):
        for method in ("eigh", "qr"):
            with pytest.raises(RuntimeError):
                orthogonal_complement(
                    x_e1,
                    ambient=u_scaled,
                    method=method,
                    orthonormality_tol=orth_tol,
                    check_orthonormal=check_orth,
                )
        with pytest.raises(RuntimeError):
            orthogonal_complement(
                x_e1,
                ambient=u_scaled,
                probe=b_e2_bf16,
                orthonormality_tol=orth_tol,
                check_orthonormal=check_orth,
            )

    # Unit-norm non-orthogonal ambient columns [e1, e2, (e2+e3)/sqrt(2)] fail lifted Q^H Q even when check_orthonormal=False.
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    u_nonorth = Tensor(
        data=torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, inv_sqrt2], [0.0, 0.0, inv_sqrt2]]],
            dtype=torch.float64,
        ),
        dims=(b1, row_3, _space("u3", 3)),
    )
    for method in ("eigh", "qr"):
        with pytest.raises(RuntimeError):
            orthogonal_complement(
                x_e1, ambient=u_nonorth, method=method, check_orthonormal=False
            )
    with pytest.raises(RuntimeError):
        orthogonal_complement(
            x_e1, ambient=u_nonorth, probe=b_e23, check_orthonormal=False
        )

    # 4. Unified telemetry across backends and cast quantization separation.
    st_eigh: dict[str, Any] = {}
    st_qr: dict[str, Any] = {}
    st_probe: dict[str, Any] = {}
    st_probe_unchecked: dict[str, Any] = {}

    orthogonal_complement(x_e1, method="eigh", stats=st_eigh)
    orthogonal_complement(x_e1, method="qr", stats=st_qr)
    orthogonal_complement(x_e1, probe=b_e23, stats=st_probe)
    orthogonal_complement(
        x_e1, probe=b_e23, check_orthonormal=False, stats=st_probe_unchecked
    )

    for st_item in (st_eigh, st_qr, st_probe):
        assert st_item["max_input_orthonormality_error"] is not None
        assert st_item["max_projector_spectral_error"] is not None
        assert st_item["max_projector_spectral_error"] < 1e-13
        assert st_item["max_output_orthonormality_error"] < 1e-13
        assert st_item["max_output_cross_error"] < 1e-13
        assert st_item["max_cast_output_orthonormality_error"] < 1e-13

    assert st_probe_unchecked["n_probe_success"] == 1
    assert st_probe_unchecked["max_input_orthonormality_error"] is None
    assert st_probe_unchecked["max_projector_spectral_error"] is None
    assert st_probe_unchecked["max_output_orthonormality_error"] < 1e-13
    assert st_probe_unchecked["max_output_cross_error"] < 1e-13

    # Cast precision telemetry separates float64 work precision (<1e-13) from float16 cast drift (>1e-4).
    hadamard_f16 = Tensor(
        data=(
            0.5
            * torch.tensor(
                [[[1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, -1.0]]],
                dtype=torch.float64,
            )
        ).to(torch.float16),
        dims=(b1, _space("r4_h", 4), _space("f2_h", 2)),
    )
    st_f16: dict[str, Any] = {}
    orthogonal_complement(hadamard_f16, stats=st_f16)
    assert st_f16["max_output_orthonormality_error"] < 1e-13
    assert st_f16["max_cast_output_orthonormality_error"] > 1e-4

    # 5. Ambient error cancellation consistency across all three backends (eigh, qr, auto+probe).
    # In reduced space V = U^H X, opposite scaling errors on U and X partially cancel,
    # so all checked ambient backends must validate original X against projector_tol.
    row_4 = _space("r4_cancel", 4)
    for dt_c, eps_u, eps_x, ptol in (
        (torch.float32, -3e-5, 6e-5, 1e-4),
        (torch.float64, -3e-13, 6e-13, 1e-12),
    ):
        u_cancel = Tensor(
            data=torch.tensor(
                [
                    [
                        [1.0 + eps_u, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, 0.0],
                    ]
                ],
                dtype=dt_c,
            ),
            dims=(b1, row_4, _space("uc3", 3)),
        )
        x_cancel = Tensor(
            data=torch.tensor(
                [[[1.0 + eps_x, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]],
                dtype=dt_c,
            ),
            dims=(b1, row_4, _space("xc2", 2)),
        )
        b_cancel = Tensor(
            data=torch.tensor([[[0.0], [0.0], [1.0], [0.0]]], dtype=dt_c),
            dims=(b1, row_4, _space("bc1", 1)),
        )
        for method in ("eigh", "qr"):
            with pytest.raises(RuntimeError, match="projector eigenvalue"):
                orthogonal_complement(
                    x_cancel,
                    ambient=u_cancel,
                    method=method,
                    projector_tol=ptol,
                )
        with pytest.raises(RuntimeError, match="projector eigenvalue"):
            orthogonal_complement(
                x_cancel,
                ambient=u_cancel,
                probe=b_cancel,
                projector_tol=ptol,
            )
