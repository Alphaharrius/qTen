from __future__ import annotations

import dataclasses
import math

import pytest
import sympy as sy
import torch

import qten
from qten.bands import (
    ErfcShiftFilter,
    FilterSpec,
    Gevrey2Filter,
    OneSidedPowerFilter,
    erfc_shift,
    filter_spec,
    gevrey2,
    one_sided_gaussian,
    one_sided_p4,
    spectral_filter,
    spectral_weights,
)
from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, MomentumSpace, brillouin_zone


def _band_space(name: str = "orb", n: int = 4) -> HilbertSpace:
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=((name, i),)) for i in range(n)
    )


def _k_space(n: int = 3) -> MomentumSpace:
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix.diag(n, n)),
        unit_cell={"r": sy.ImmutableDenseMatrix.zeros(2, 1)},
    )
    return brillouin_zone(lat.dual)


def test_filter_spec_contracts_immutability_and_factory() -> None:
    specs: list[tuple[FilterSpec, str, str, str, int | float, bool]] = [
        (one_sided_gaussian(0.5), "one_sided_gaussian", "one_sided", "C^1", 2, True),
        (one_sided_p4(0.5), "one_sided_p4", "one_sided", "C^3", 4, True),
        (gevrey2(0.5), "gevrey2", "one_sided", "C^inf", math.inf, True),
        (
            erfc_shift(0.40, shift=0.10, sigma=0.20),
            "erfc_shift",
            "cross_gap",
            "entire",
            2,
            False,
        ),
    ]
    for spec, name, support, reg, order, is_one_sided in specs:
        assert isinstance(spec, FilterSpec)
        assert spec.name == name
        assert spec.support == support
        assert spec.regularity == reg
        assert spec.zero_order == order
        assert spec.is_one_sided is is_one_sided
        assert (
            filter_spec(
                name,
                delta=spec.delta,
                **(
                    {"shift": spec.shift, "sigma": spec.sigma}
                    if isinstance(spec, ErfcShiftFilter)
                    else {}
                ),
            )
            == spec
        )
        assert hash(spec) == hash(spec.rescaled(1.0))
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.delta = 1.0  # type: ignore[misc]

    assert isinstance(one_sided_gaussian(0.5), OneSidedPowerFilter)
    assert isinstance(gevrey2(0.5), Gevrey2Filter)

    # Power=3 variant via OneSidedPowerFilter
    p3 = OneSidedPowerFilter(delta=0.5, power=3)
    assert p3.name == "one_sided_p3"
    assert p3.regularity == "C^2"
    assert p3.zero_order == 3
    assert p3.is_one_sided is True

    # erfc_shift defaults sigma = delta and shift = 0.0
    es_default = erfc_shift(0.4)
    assert es_default == ErfcShiftFilter(delta=0.4, sigma=0.4, shift=0.0)
    assert es_default.rescaled(0.25) == ErfcShiftFilter(delta=0.1, sigma=0.1, shift=0.0)


def test_filter_validation_errors() -> None:
    for bad_pos in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            one_sided_gaussian(bad_pos)
        with pytest.raises(ValueError):
            gevrey2(bad_pos)
        with pytest.raises(ValueError):
            erfc_shift(0.5, sigma=bad_pos)
    for bad_type in (True, False, 1 + 2j, "0.5"):
        with pytest.raises(TypeError):
            one_sided_gaussian(bad_type)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        OneSidedPowerFilter(delta=0.5, power=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OneSidedPowerFilter(delta=0.5, power=0)
    for bad_shift in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            erfc_shift(0.5, shift=bad_shift, sigma=0.2)
    with pytest.raises(TypeError):
        erfc_shift(0.5, shift=1j)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        filter_spec("unknown", delta=0.5)
    with pytest.raises(ValueError):
        filter_spec("one_sided_gaussian", delta=0.5, shift=0.1)
    with pytest.raises(ValueError):
        filter_spec("gevrey2", delta=0.5, sigma=0.1)
    with pytest.raises(TypeError):
        filter_spec(123, delta=0.5)  # type: ignore[arg-type]

    idx_k = IndexSpace.linear(2)
    idx_b = IndexSpace.linear(3)
    e_t = Tensor(data=torch.randn(2, 3, dtype=torch.float64), dims=(idx_k, idx_b))
    spec = one_sided_gaussian(0.5)
    with pytest.raises(ValueError):
        spectral_weights(e_t, spec, side="bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        spectral_weights(
            Tensor(data=torch.ones(2, 3, dtype=torch.complex128), dims=(idx_k, idx_b)),
            spec,
        )
    with pytest.raises(TypeError):
        spectral_weights(
            Tensor(data=torch.ones(2, 3, dtype=torch.bool), dims=(idx_k, idx_b)),
            spec,
        )
    with pytest.raises(ValueError):
        spectral_weights(
            e_t,
            spec,
            mu=Tensor(data=torch.zeros(3, dtype=torch.float64), dims=(idx_b,)),
        )
    with pytest.raises(ValueError):
        spectral_weights(
            e_t,
            spec,
            mu=Tensor(
                data=torch.zeros(2, 3, 1, dtype=torch.float64),
                dims=(idx_k, idx_b, IndexSpace.linear(1)),
            ),
        )

    orb = _band_space("v", 2)
    op = Tensor(
        data=torch.eye(2, dtype=torch.complex128)
        .unsqueeze(0)
        .expand(2, -1, -1)
        .clone(),
        dims=(idx_k, orb, orb),
    )
    with pytest.raises(ValueError):
        spectral_filter(op, spec, eigensystem=(e_t,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        spectral_filter(op, spec, side="invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        spectral_filter("not_a_tensor", spec)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        spectral_filter(
            Tensor(
                data=torch.ones((2, 2, 2), dtype=torch.bool),
                dims=(idx_k, orb, orb),
            ),
            spec,
        )


@pytest.mark.parametrize(
    ("delta", "shift", "sigma"),
    [
        (0.40, 0.10, 0.20),
        (0.75, 0.25, 0.15),
        (1.00, 0.00, 0.30),
    ],
)
def test_filter_mathematical_properties_and_gevrey_continuity(
    delta: float,
    shift: float,
    sigma: float,
) -> None:
    s_small = 0.05 * delta
    s = torch.tensor(
        [-2.0, -0.5, -1e-6, 0.0, 1e-9, s_small, 0.25 * delta, delta, 1.5 * delta, 2.5],
        dtype=torch.float64,
    )

    g_gauss = one_sided_gaussian(delta).evaluate_signed(s)
    g_p4 = one_sided_p4(delta).evaluate_signed(s)
    g_gev = gevrey2(delta).evaluate_signed(s)
    g_erfc = erfc_shift(delta, shift=shift, sigma=sigma).evaluate_signed(s)

    for g in (g_gauss, g_p4, g_gev):
        assert torch.all(g[s <= 0.0] == 0.0)
        assert float(g[s == delta].item()) > 0.0

    assert float(g_gauss[s == delta].item()) == pytest.approx(
        1.0 - math.exp(-1.0), rel=1e-13, abs=1e-13
    )
    assert float(g_p4[s == delta].item()) == pytest.approx(
        1.0 - math.exp(-1.0), rel=1e-13, abs=1e-13
    )
    assert float(g_gev[s == delta].item()) == pytest.approx(0.5, rel=1e-15, abs=1e-15)

    # Canonical Gevrey-2 has no discontinuous sigma(-60) floor near s -> 0+.
    assert float(g_gev[s == 1e-9].item()) == 0.0
    x_small = s_small / delta  # x = 0.05 -> x^2 - 1/x^2 = -399.9975
    expected_small = float(
        torch.sigmoid(
            torch.tensor(
                x_small * x_small - 1.0 / (x_small * x_small), dtype=torch.float64
            )
        )
    )
    assert expected_small < 1e-100
    assert float(g_gev[s == s_small].item()) == pytest.approx(
        expected_small, rel=1e-12, abs=0.0
    )

    # erfc_shift has exact zero at s=0 and strict positivity away from 0 on both sides.
    assert float(g_erfc[s == 0.0].item()) == 0.0
    assert torch.all(g_erfc[s != 0.0] > 0.0)


@pytest.mark.parametrize(
    ("delta", "shift", "sigma"),
    [
        (0.40, 0.10, 0.20),
        (0.75, 0.25, 0.15),
        (1.00, 0.00, 0.30),
    ],
)
def test_filter_regularity_orders_via_autograd(
    delta: float,
    shift: float,
    sigma: float,
) -> None:
    s_probe = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)
    y_g = one_sided_gaussian(delta).evaluate_signed(s_probe)
    (dy_g,) = torch.autograd.grad(y_g, s_probe, create_graph=True)
    (d2y_g,) = torch.autograd.grad(dy_g, s_probe)
    assert float(y_g.detach().item()) == pytest.approx((1e-3 / delta) ** 2, rel=1e-4)
    assert float(dy_g.detach().item()) == pytest.approx(
        2.0 * 1e-3 / (delta**2), rel=1e-4
    )
    assert float(d2y_g.detach().item()) == pytest.approx(2.0 / (delta**2), rel=1e-4)

    s_p4 = torch.tensor(1e-2, dtype=torch.float64, requires_grad=True)
    y_4 = one_sided_p4(delta).evaluate_signed(s_p4)
    (d1,) = torch.autograd.grad(y_4, s_p4, create_graph=True)
    (d2,) = torch.autograd.grad(d1, s_p4, create_graph=True)
    (d3,) = torch.autograd.grad(d2, s_p4, create_graph=True)
    (d4,) = torch.autograd.grad(d3, s_p4)
    assert float(y_4.detach().item()) == pytest.approx((1e-2 / delta) ** 4, rel=1e-4)
    assert float(d2.detach().item()) == pytest.approx(
        12.0 * (1e-2**2) / (delta**4), rel=1e-3
    )
    assert float(d4.detach().item()) == pytest.approx(24.0 / (delta**4), rel=1e-2)

    s_gev = torch.tensor(0.1 * delta, dtype=torch.float64, requires_grad=True)
    y_gev = gevrey2(delta).evaluate_signed(s_gev)
    (dy_gev,) = torch.autograd.grad(y_gev, s_gev, create_graph=True)
    (d2y_gev,) = torch.autograd.grad(dy_gev, s_gev)
    assert abs(float(dy_gev.detach().item())) < 1e-35
    assert abs(float(d2y_gev.detach().item())) < 1e-30

    s_zero = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    y_e = erfc_shift(delta, shift=shift, sigma=sigma).evaluate_signed(s_zero)
    (dy_e,) = torch.autograd.grad(y_e, s_zero, create_graph=True)
    (d2y_e,) = torch.autograd.grad(dy_e, s_zero)
    expected_d2 = (2.0 / (delta**2)) * 0.5 * math.erfc(shift / (math.sqrt(2.0) * sigma))
    assert float(y_e.detach().item()) == 0.0
    assert float(dy_e.detach().item()) == pytest.approx(0.0, abs=1e-15)
    assert float(d2y_e.detach().item()) == pytest.approx(
        expected_d2, rel=1e-12, abs=1e-12
    )


def test_filter_scale_invariance_extremes_and_dtypes() -> None:
    base_s = torch.tensor(
        [-2.0, -0.5, -1e-2, 0.0, 1e-2, 0.10, 0.5, 2.0], dtype=torch.float64
    )
    specs = [
        one_sided_gaussian(0.5),
        one_sided_p4(0.5),
        gevrey2(0.5),
        erfc_shift(0.40, shift=0.10, sigma=0.20),
    ]
    for spec in specs:
        y_base = spec.evaluate_signed(base_s)
        for alpha in (0.25, 1e-300, 1e300):
            y_scaled = spec.rescaled(alpha).evaluate_signed(alpha * base_s)
            assert torch.allclose(y_scaled, y_base, atol=1e-13, rtol=1e-13)

        # Extremes, sub-scale 1e-300, inf, NaN, empty
        ext = torch.tensor(
            [float("-inf"), -1e300, 0.0, 1e-300, 1e300, float("inf"), float("nan")],
            dtype=torch.float64,
            requires_grad=True,
        )
        y_ext = spec.evaluate_signed(ext)
        assert torch.isfinite(y_ext[:-1]).all()
        assert torch.isnan(y_ext[-1])
        y_det = y_ext.detach()
        assert float(y_det[0].item()) == 0.0
        assert float(y_det[1].item()) == 0.0
        assert float(y_det[2].item()) == 0.0
        assert float(y_det[3].item()) == 0.0
        assert float(y_det[4].item()) == 1.0
        assert float(y_det[5].item()) == 1.0

        # Backward through extremes gives finite derivatives (exact 0 at 0/±inf/±1e300, tiny <=1e-298 at 1e-300).
        y_ext[:-1].sum().backward()
        assert ext.grad is not None
        assert torch.isfinite(ext.grad[:-1]).all()
        assert torch.all(ext.grad[[0, 1, 2, 4, 5]] == 0.0)
        assert abs(float(ext.grad[3].item())) < 1e-298

        empty = torch.empty((0, 3), dtype=torch.float64)
        y_empty = spec.evaluate_signed(empty)
        assert y_empty.shape == (0, 3) and y_empty.dtype == torch.float64

        int_t = torch.tensor([-2, 0, 2], dtype=torch.int64)
        y_int = spec.evaluate_signed(int_t)
        assert y_int.dtype == torch.float64

        f32 = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float32)
        assert spec.evaluate_signed(f32).dtype == torch.float32
        f16 = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float16)
        y_f16 = spec.evaluate_signed(f16)
        assert y_f16.dtype == torch.float16 and torch.isfinite(y_f16).all()
        bf16 = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.bfloat16)
        y_bf16 = spec.evaluate_signed(bf16)
        assert y_bf16.dtype == torch.bfloat16 and torch.isfinite(y_bf16).all()

    # Large scalar mu overflowing float32 still returns finite float32 filter weights.
    e_f32 = Tensor(
        data=torch.tensor([[-1.0, 0.0, 1.0]], dtype=torch.float32),
        dims=(IndexSpace.linear(1), IndexSpace.linear(3)),
    )
    w_large_mu = spectral_weights(
        e_f32, one_sided_gaussian(0.5), side="occupied", mu=1e40
    )
    assert w_large_mu.data.dtype == torch.float32
    assert torch.isfinite(w_large_mu.data).all()
    assert torch.all(w_large_mu.data == 1.0)

    # Tiny delta below float32.tiny triggers float64 internal math without NaN.
    tiny_spec = one_sided_gaussian(1e-40)
    f32_zero = torch.tensor([0.0, 1e-35], dtype=torch.float32)
    y_tiny = tiny_spec.evaluate_signed(f32_zero)
    assert y_tiny.dtype == torch.float32
    assert torch.isfinite(y_tiny).all()


def test_filter_gradcheck_and_spectral_tensor_autograd() -> None:
    specs = [
        one_sided_gaussian(0.5),
        one_sided_p4(0.5),
        gevrey2(0.5),
        erfc_shift(0.40, shift=0.10, sigma=0.20),
    ]
    pts = torch.tensor(
        [-0.7, -0.2, 0.0, 0.2, 0.7], dtype=torch.float64, requires_grad=True
    )
    for spec in specs:
        assert torch.autograd.gradcheck(spec.evaluate_signed, (pts,))

    # Second-order gradcheck on smooth points
    pts_smooth = torch.tensor([-0.7, 0.2, 0.7], dtype=torch.float64, requires_grad=True)
    for spec in specs:
        assert torch.autograd.gradgradcheck(spec.evaluate_signed, (pts_smooth,))
    pts_with_zero = torch.tensor(
        [-0.4, 0.0, 0.4], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradgradcheck(
        one_sided_p4(0.5).evaluate_signed, (pts_with_zero,)
    )
    assert torch.autograd.gradgradcheck(
        erfc_shift(0.40, shift=0.10, sigma=0.20).evaluate_signed, (pts_with_zero,)
    )

    # spectral_weights autograd wrt both energies and Tensor mu
    k_idx = IndexSpace.linear(3)
    b_idx = IndexSpace.linear(4)
    e_raw = (
        torch.linspace(-1.0, 1.0, 12, dtype=torch.float64)
        .reshape(3, 4)
        .requires_grad_(True)
    )
    mu_raw = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64, requires_grad=True)
    e_t = Tensor(data=e_raw, dims=(k_idx, b_idx))
    mu_t = Tensor(data=mu_raw, dims=(k_idx,))
    w_t = spectral_weights(
        e_t, erfc_shift(0.40, shift=0.10, sigma=0.20), side="occupied", mu=mu_t
    )
    loss = w_t.data.square().sum()
    loss.backward()
    assert e_raw.grad is not None and torch.isfinite(e_raw.grad).all()
    assert mu_raw.grad is not None and torch.isfinite(mu_raw.grad).all()
    assert float(mu_raw.grad.abs().sum().item()) > 0.0

    # spectral_filter autograd on non-degenerate Hermitian operator
    a = torch.tensor(
        [[[1.2, 0.3 + 0.1j], [0.3 - 0.1j, -0.8]]],
        dtype=torch.complex128,
        requires_grad=True,
    )
    orb = _band_space("a", 2)
    h_op = Tensor(data=a, dims=(IndexSpace.linear(1), orb, orb))
    f_op = spectral_filter(
        h_op, erfc_shift(0.40, shift=0.10, sigma=0.20), side="occupied"
    )
    f_op.data.real.square().sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert float(a.grad.abs().sum().item()) > 0.0


def test_spectral_filter_symbolic_dims_and_no_k_materialize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    kspace = _k_space(3)
    orb = _band_space("b", 4)
    k_n = kspace.dim

    rng = torch.Generator().manual_seed(7)
    raw = torch.randn(k_n, 4, 4, dtype=torch.complex128, generator=rng)
    h_mat = 0.5 * (raw + raw.mH)
    h_op = Tensor(data=h_mat, dims=(kspace, orb, orb))

    # Permuted column basis tests align without losing symbolic contract
    perm_orb = HilbertSpace.new(reversed(list(orb.elements())))
    perm_idx = [3, 2, 1, 0]
    h_perm = Tensor(data=h_mat[:, :, perm_idx], dims=(kspace, orb, perm_orb))

    evals, evecs = qten.linalg.eigh(h_op)
    spec_gauss = one_sided_gaussian(0.5)
    f_occ = spectral_filter(h_op, spec_gauss, side="occupied")
    f_occ_pre = spectral_filter(
        h_perm, spec_gauss, side="occupied", eigensystem=(evals, evecs)
    )
    assert f_occ.dims == (kspace, orb, orb)
    assert f_occ_pre.dims == (kspace, orb, orb)
    assert torch.allclose(f_occ.data, f_occ_pre.data, atol=1e-13, rtol=1e-13)

    # All one-sided specs enforce strict F_- @ F_+ == 0 across occupied/empty sectors
    for one_spec in (
        one_sided_gaussian(0.5),
        one_sided_p4(0.5),
        gevrey2(0.5),
    ):
        fm = spectral_filter(
            h_op, one_spec, side="occupied", eigensystem=(evals, evecs)
        )
        fp = spectral_filter(h_op, one_spec, side="empty", eigensystem=(evals, evecs))
        cross = torch.matmul(fm.data, fp.data)
        assert float(cross.abs().amax().item()) < 1e-14

    # mu as (MomentumSpace,), (MomentumSpace, IndexSpace(1)), and aligned non-K band dim
    mu_1d = Tensor(
        data=torch.linspace(-0.2, 0.2, k_n, dtype=torch.float64), dims=(kspace,)
    )
    mu_2d = Tensor(data=mu_1d.data.unsqueeze(-1), dims=(kspace, IndexSpace.linear(1)))
    w1 = spectral_weights(
        evals, erfc_shift(0.40, shift=0.10, sigma=0.20), side="occupied", mu=mu_1d
    )
    w2 = spectral_weights(
        evals, erfc_shift(0.40, shift=0.10, sigma=0.20), side="occupied", mu=mu_2d
    )
    assert w1.dims == evals.dims
    assert torch.allclose(w1.data, w2.data, atol=1e-15, rtol=1e-15)

    # Reversed band dim in mu gets aligned to evals.dims[-1]
    rev_spec = HilbertSpace.new(
        reversed(list(evals.dims[-1].elements()))
        if isinstance(evals.dims[-1], HilbertSpace)
        else [U1Basis(coef=sy.Integer(1), base=(("s", i),)) for i in range(4)]
    )
    evals_h = Tensor(data=evals.data, dims=(kspace, rev_spec))
    target_rev = HilbertSpace.new(reversed(list(rev_spec.elements())))
    mu_perm_data = (
        torch.linspace(-0.1, 0.1, 4, dtype=torch.float64)
        .unsqueeze(0)
        .expand(k_n, -1)
        .clone()
    )
    mu_perm = Tensor(data=mu_perm_data, dims=(kspace, target_rev))
    w_rev = spectral_weights(evals_h, one_sided_gaussian(0.5), side="empty", mu=mu_perm)
    expected_w = one_sided_gaussian(0.5).evaluate_signed(
        evals_h.data - mu_perm_data[:, [3, 2, 1, 0]]
    )
    assert torch.allclose(w_rev.data, expected_w, atol=1e-14, rtol=1e-14)

    # 0-D scalar Tensor mu and int64 symmetric operator in spectral_filter
    mu_0d = Tensor(data=torch.tensor(0.20, dtype=torch.float64), dims=())
    w_0d = spectral_weights(evals, spec_gauss, side="occupied", mu=mu_0d)
    w_scalar = spectral_weights(evals, spec_gauss, side="occupied", mu=0.20)
    assert torch.allclose(w_0d.data, w_scalar.data, atol=1e-15, rtol=1e-15)

    int_h_mat = (
        torch.diag(torch.tensor([-2, 0, 1, 3], dtype=torch.int64))
        .unsqueeze(0)
        .expand(k_n, -1, -1)
        .clone()
    )
    h_int = Tensor(data=int_h_mat, dims=(kspace, orb, orb))
    f_int = spectral_filter(h_int, one_sided_gaussian(1.0), side="occupied")
    assert f_int.dims == (kspace, orb, orb)
    assert f_int.data.dtype == torch.float64
    assert torch.allclose(
        torch.diagonal(f_int.data[0]),
        torch.tensor([1.0 - math.exp(-4.0), 0.0, 0.0, 0.0], dtype=torch.float64),
        atol=1e-14,
    )


def test_spectral_weights_early_promotion_and_integer_subtraction() -> None:
    k1 = IndexSpace.linear(1)
    b1 = IndexSpace.linear(1)
    expected = 1.0 - math.exp(-1.0)

    # 1. Float16 overflow edge case: 60000 - (-60000) overflows float16 to +inf
    # if promoted only inside evaluate_signed.
    e_f16 = Tensor(data=torch.tensor([[60000.0]], dtype=torch.float16), dims=(k1, b1))
    mu_f16 = Tensor(data=torch.tensor([-60000.0], dtype=torch.float16), dims=(k1,))
    spec_big = one_sided_gaussian(120000.0)
    w_t = spectral_weights(e_f16, spec_big, side="empty", mu=mu_f16)
    w_s = spectral_weights(e_f16, spec_big, side="empty", mu=-60000.0)
    assert w_t.data.dtype == torch.float16
    assert w_s.data.dtype == torch.float16
    assert abs(float(w_t.data.item()) - expected) < 1e-3
    assert abs(float(w_s.data.item()) - expected) < 1e-3

    # bfloat16 & float32 out-of-range early promotion
    e_bf16 = Tensor(data=torch.tensor([[1.0e20]], dtype=torch.bfloat16), dims=(k1, b1))
    mu_bf16 = Tensor(data=torch.tensor([-1.0e20], dtype=torch.bfloat16), dims=(k1,))
    w_bf16 = spectral_weights(
        e_bf16, one_sided_gaussian(2.0e20), side="empty", mu=mu_bf16
    )
    assert w_bf16.data.dtype == torch.bfloat16
    assert abs(float(w_bf16.data.to(torch.float64).item()) - expected) < 1e-2

    e_f32 = Tensor(data=torch.tensor([[2.0e38]], dtype=torch.float32), dims=(k1, b1))
    mu_f32 = Tensor(data=torch.tensor([-2.0e38], dtype=torch.float32), dims=(k1,))
    w_f32 = spectral_weights(e_f32, one_sided_gaussian(4.0e38), side="empty", mu=mu_f32)
    assert w_f32.data.dtype == torch.float32
    assert abs(float(w_f32.data.item()) - expected) < 1e-6

    # 2. Int64 same-sign cancellation edge case: (2**53 + 1) - 2**53 == 1.
    e_int = Tensor(data=torch.tensor([[2**53 + 1]], dtype=torch.int64), dims=(k1, b1))
    mu_int = Tensor(data=torch.tensor([2**53], dtype=torch.int64), dims=(k1,))
    w_int_t = spectral_weights(e_int, one_sided_gaussian(1.0), side="empty", mu=mu_int)
    w_int_s = spectral_weights(e_int, one_sided_gaussian(1.0), side="empty", mu=2**53)
    w_int_occ = spectral_weights(
        Tensor(data=torch.tensor([[2**53]], dtype=torch.int64), dims=(k1, b1)),
        one_sided_gaussian(1.0),
        side="occupied",
        mu=2**53 + 1,
    )
    assert w_int_t.data.dtype == torch.float64
    assert float(w_int_t.data.item()) == pytest.approx(expected, rel=1e-14, abs=1e-14)
    assert float(w_int_s.data.item()) == pytest.approx(expected, rel=1e-14, abs=1e-14)
    assert float(w_int_occ.data.item()) == pytest.approx(expected, rel=1e-14, abs=1e-14)

    # 3. Opposite-sign large int64 avoids int64 signed overflow/wraparound.
    e_opp = Tensor(data=torch.tensor([[2**62]], dtype=torch.int64), dims=(k1, b1))
    mu_opp = Tensor(data=torch.tensor([-(2**62)], dtype=torch.int64), dims=(k1,))
    w_opp = spectral_weights(
        e_opp, one_sided_gaussian(float(2**63)), side="empty", mu=mu_opp
    )
    assert float(w_opp.data.item()) == pytest.approx(expected, rel=1e-14, abs=1e-14)


def test_erfc_shift_extreme_scale_counterexamples() -> None:
    # Extreme-scale case 1: s = shift = 1e308, delta = 1e308, sigma = 0.1
    spec1 = erfc_shift(1e308, shift=1e308, sigma=0.1)
    s1 = torch.tensor([1e308], dtype=torch.float64, requires_grad=True)
    y1 = spec1.evaluate_signed(s1)
    expected1 = 0.5 * (1.0 - math.exp(-1.0))
    assert float(y1.detach().item()) == pytest.approx(expected1, rel=1e-14, abs=1e-14)
    (dy1,) = torch.autograd.grad(y1.sum(), s1)
    expected_grad1 = (1.0 - math.exp(-1.0)) / (math.sqrt(2.0 * math.pi) * 0.1)
    assert torch.isfinite(dy1).all()
    assert float(dy1.detach().item()) == pytest.approx(expected_grad1, rel=1e-12)

    # Extreme-scale case 2: s = 1.7e308, shift = -4e307, sigma = 6e307, delta = 1e308
    spec2 = erfc_shift(1e308, shift=-4e307, sigma=6e307)
    s2 = torch.tensor([1.7e308], dtype=torch.float64, requires_grad=True)
    y2 = spec2.evaluate_signed(s2)
    expected2 = (
        (1.0 - math.exp(-(1.7**2))) * 0.5 * math.erfc(-2.1 / (math.sqrt(2.0) * 0.6))
    )
    assert float(y2.detach().item()) == pytest.approx(expected2, rel=1e-13, abs=1e-13)
    (dy2,) = torch.autograd.grad(y2.sum(), s2)
    assert torch.isfinite(dy2).all()

    # Subnormal opposite-sign check: s = u, shift = -u, sigma = u -> erfc(-sqrt(2)) / 2 * ...
    u = math.nextafter(0.0, 1.0)
    spec_sub = erfc_shift(1.0, shift=-u, sigma=u)
    s_sub = torch.tensor([u, float("nan")], dtype=torch.float64)
    y_sub = spec_sub.evaluate_signed(s_sub)
    assert torch.isfinite(y_sub[:1]).all()
    assert float(y_sub[0].item()) >= 0.0
    assert torch.isnan(y_sub[1])


def test_filter_spec_roundtrip_and_config_serialization() -> None:
    specs: list[FilterSpec] = [
        OneSidedPowerFilter(delta=0.5, power=1),
        one_sided_gaussian(0.5),
        OneSidedPowerFilter(delta=0.5, power=3),
        one_sided_p4(0.5),
        OneSidedPowerFilter(delta=0.5, power=6),
        gevrey2(0.5),
        erfc_shift(0.40, shift=0.10, sigma=0.20),
    ]
    for spec in specs:
        cfg = spec.to_config()
        assert FilterSpec.from_config(cfg) == spec
        assert type(spec).from_config(cfg) == spec
        rt = filter_spec(
            spec.name,
            delta=cfg["delta"],
            shift=cfg.get("shift", 0.0),
            sigma=cfg.get("sigma", None),
        )
        assert rt == spec

    for bad_kind in ("one_sided_p0", "one_sided_p03", "one_sided_p-2"):
        with pytest.raises(ValueError):
            filter_spec(bad_kind, delta=0.5)

    with pytest.raises(TypeError):
        FilterSpec.from_config(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FilterSpec.from_config({"kind": "gevrey2"})
    with pytest.raises(ValueError):
        FilterSpec.from_config({"kind": "gevrey2", "delta": 0.5, "extra": 1})
    with pytest.raises(ValueError):
        Gevrey2Filter.from_config(one_sided_gaussian(0.5).to_config())


def test_spectral_filter_gauge_contract_partial_eigensystem_and_covariances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    kspace = _k_space(2)
    orb = _band_space("g", 4)
    k_n = kspace.dim

    # Degenerate Hermitian operator: two degenerate levels (1, 1, -0.5, -0.5) rotated by U(4).
    rng = torch.Generator().manual_seed(11)
    q_raw = torch.randn(k_n, 4, 4, dtype=torch.complex128, generator=rng)
    u_rot, _ = torch.linalg.qr(q_raw)
    diag_evals = torch.tensor([1.0, 1.0, -0.5, -0.5], dtype=torch.complex128)
    h_mat = (u_rot * diag_evals) @ u_rot.mH
    h_mat = 0.5 * (h_mat + h_mat.mH)
    h_op = Tensor(data=h_mat, dims=(kspace, orb, orb))

    spec = one_sided_gaussian(0.5)

    # 1. spectral_filter rejects band-dependent mu; spectral_weights allows it.
    mu_band = Tensor(
        data=torch.linspace(0.0, 0.3, k_n * 4, dtype=torch.float64).reshape(k_n, 4),
        dims=(kspace, IndexSpace.linear(4)),
    )
    evals, evecs = qten.linalg.eigh(h_op)
    w_band = spectral_weights(evals, spec, side="empty", mu=mu_band)
    assert w_band.dims == evals.dims
    with pytest.raises(ValueError, match="band-uniform"):
        spectral_filter(h_op, spec, side="empty", mu=mu_band)

    # Band-uniform mu shapes (scalar, 0-D, per-k, singleton (K, 1)) all agree.
    f_s = spectral_filter(h_op, spec, side="occupied", mu=0.1)
    f_0d = spectral_filter(
        h_op,
        spec,
        side="occupied",
        mu=Tensor(data=torch.tensor(0.1, dtype=torch.float64), dims=()),
    )
    f_1d = spectral_filter(
        h_op,
        spec,
        side="occupied",
        mu=Tensor(data=torch.full((k_n,), 0.1, dtype=torch.float64), dims=(kspace,)),
    )
    f_2d1 = spectral_filter(
        h_op,
        spec,
        side="occupied",
        mu=Tensor(
            data=torch.full((k_n, 1), 0.1, dtype=torch.float64),
            dims=(kspace, IndexSpace.linear(1)),
        ),
    )
    for f_cmp in (f_0d, f_1d, f_2d1):
        assert torch.allclose(f_s.data, f_cmp.data, atol=1e-14, rtol=1e-14)

    # 2. allow_partial=False rejects truncated eigensystem; allow_partial=True matches subspace formula.
    sub_sp = IndexSpace.linear(2)
    evals_sub = Tensor(data=evals.data[:, :2], dims=(kspace, sub_sp))
    evecs_sub = Tensor(data=evecs.data[:, :, :2], dims=(kspace, orb, sub_sp))
    with pytest.raises(ValueError, match="allow_partial=True"):
        spectral_filter(h_op, spec, eigensystem=(evals_sub, evecs_sub))
    with pytest.raises(TypeError):
        spectral_filter(
            h_op,
            spec,
            eigensystem=(evals_sub, evecs_sub),
            allow_partial=1,  # type: ignore[arg-type]
        )

    f_part = spectral_filter(
        h_op,
        spec,
        side="occupied",
        eigensystem=(evals_sub, evecs_sub),
        allow_partial=True,
    )
    w_sub = spec.evaluate_signed(-evals_sub.data).to(dtype=torch.complex128)
    expected_sub = (evecs_sub.data * w_sub.unsqueeze(-2)) @ evecs_sub.data.mH
    expected_sub = 0.5 * (expected_sub + expected_sub.mH)
    assert torch.allclose(f_part.data, expected_sub, atol=1e-14, rtol=1e-14)

    sp5 = IndexSpace.linear(5)
    with pytest.raises(ValueError, match="cannot exceed"):
        spectral_filter(
            h_op,
            spec,
            eigensystem=(
                Tensor(
                    data=torch.zeros(k_n, 5, dtype=torch.float64), dims=(kspace, sp5)
                ),
                Tensor(
                    data=torch.zeros(k_n, 4, 5, dtype=torch.complex128),
                    dims=(kspace, orb, sp5),
                ),
            ),
            allow_partial=True,
        )

    # 3. Unitary covariance on degenerate Hermitian spectrum & translation covariance.
    v_raw = torch.randn(k_n, 4, 4, dtype=torch.complex128, generator=rng)
    v_unitary, _ = torch.linalg.qr(v_raw)
    h_rot_mat = 0.5 * (
        v_unitary @ h_mat @ v_unitary.mH + (v_unitary @ h_mat @ v_unitary.mH).mH
    )
    h_rot = Tensor(data=h_rot_mat, dims=(kspace, orb, orb))
    c_shift = Tensor(
        data=torch.linspace(-0.25, 0.35, k_n, dtype=torch.float64), dims=(kspace,)
    )
    mu_shifted = Tensor(data=0.1 + c_shift.data, dims=c_shift.dims)
    eye4 = torch.eye(4, dtype=torch.complex128).unsqueeze(0)
    h_shifted = Tensor(
        data=h_mat + c_shift.data[:, None, None].to(dtype=torch.complex128) * eye4,
        dims=(kspace, orb, orb),
    )

    for test_spec in (
        one_sided_gaussian(0.5),
        one_sided_p4(0.5),
        gevrey2(0.5),
        erfc_shift(0.40, shift=0.10, sigma=0.20),
    ):
        for side in ("occupied", "empty"):
            f_base = spectral_filter(h_op, test_spec, side=side, mu=0.1)
            f_rot = spectral_filter(h_rot, test_spec, side=side, mu=0.1)
            assert torch.allclose(
                f_rot.data,
                v_unitary @ f_base.data @ v_unitary.mH,
                atol=1e-13,
                rtol=1e-13,
            )

            f_tr = spectral_filter(h_shifted, test_spec, side=side, mu=mu_shifted)
            assert torch.allclose(f_tr.data, f_base.data, atol=1e-13, rtol=1e-13)

            w_base = spectral_weights(evals, test_spec, side=side, mu=0.1)
            evals_sh = Tensor(data=evals.data + c_shift.data[:, None], dims=evals.dims)
            w_tr = spectral_weights(evals_sh, test_spec, side=side, mu=mu_shifted)
            assert torch.allclose(w_tr.data, w_base.data, atol=1e-14, rtol=1e-14)


def test_float64_overflow_uint64_rejection_and_float32_scalar_mu_cancellation() -> None:
    # 1. Float64 overflow edge case: E = 1e308, mu = -1e308, delta = 1e308
    expected_f64_ovf = 1.0 - math.exp(-4.0)
    idx1 = (IndexSpace.linear(1),)
    e_ovf = Tensor(data=torch.tensor([1e308], dtype=torch.float64), dims=idx1)
    spec_ovf = one_sided_gaussian(1e308)

    w_scalar_mu = spectral_weights(e_ovf, spec_ovf, side="empty", mu=-1e308)
    assert float(w_scalar_mu.data.item()) == pytest.approx(
        expected_f64_ovf, rel=1e-14, abs=1e-14
    )

    mu_ovf = Tensor(data=torch.tensor([-1e308], dtype=torch.float64), dims=idx1)
    w_tensor_mu = spectral_weights(e_ovf, spec_ovf, side="empty", mu=mu_ovf)
    assert float(w_tensor_mu.data.item()) == pytest.approx(
        expected_f64_ovf, rel=1e-14, abs=1e-14
    )

    # Also through spectral_filter with trainable H & mu at ±1e308 scale
    orb2 = _band_space("ovf", 2)
    h_ovf_raw = torch.diag(
        torch.tensor([-1e308, 1e308], dtype=torch.float64)
    ).requires_grad_(True)
    mu_ovf_raw = torch.tensor(-1e308, dtype=torch.float64, requires_grad=True)
    f_ovf = spectral_filter(
        Tensor(data=h_ovf_raw, dims=(orb2, orb2)),
        spec_ovf,
        side="empty",
        mu=Tensor(data=mu_ovf_raw, dims=()),
    )
    assert float(f_ovf.data[0, 0].detach().item()) == 0.0
    assert float(f_ovf.data[1, 1].detach().item()) == pytest.approx(
        expected_f64_ovf, rel=1e-14, abs=1e-14
    )
    (grad_h_ovf, grad_mu_ovf) = torch.autograd.grad(
        f_ovf.data[1, 1], (h_ovf_raw, mu_ovf_raw)
    )
    expected_deriv = 4.0 * math.exp(-4.0) / 1e308
    assert float(grad_h_ovf[1, 1].item()) == pytest.approx(expected_deriv, rel=1e-12)
    assert float(grad_mu_ovf.item()) == pytest.approx(-expected_deriv, rel=1e-12)

    # Mixed subnormal + overflowing entry in one batch keeps non-overflowing subnormals intact.
    idx2 = (IndexSpace.linear(2),)
    sub_val = math.nextafter(0.0, 1.0)
    w_mix = spectral_weights(
        Tensor(data=torch.tensor([sub_val, 1e308], dtype=torch.float64), dims=idx2),
        one_sided_gaussian(1e-307),
        side="empty",
        mu=Tensor(data=torch.tensor([0.0, -1e308], dtype=torch.float64), dims=idx2),
    )
    expected_sub_w = -math.expm1(-((sub_val / 1e-307) ** 2))
    assert float(w_mix.data[0].item()) == pytest.approx(expected_sub_w, rel=1e-12)
    assert float(w_mix.data[1].item()) == 1.0

    # 2. UInt64 overflow rejection (values >= 2**63) vs representable values (< 2**63)
    u_bad = torch.tensor([2**63], dtype=torch.uint64)
    u_good = torch.tensor([2**63 - 1], dtype=torch.uint64)
    with pytest.raises(OverflowError):
        spectral_weights(
            Tensor(data=u_bad, dims=idx1),
            one_sided_gaussian(1.0),
            side="empty",
            mu=Tensor(data=torch.tensor([2**63 - 1], dtype=torch.uint64), dims=idx1),
        )
    with pytest.raises(OverflowError):
        spectral_weights(
            Tensor(data=u_bad, dims=idx1),
            one_sided_gaussian(1.0),
            side="empty",
            mu=0.0,
        )
    with pytest.raises(OverflowError):
        spectral_weights(
            Tensor(data=torch.tensor([1.0], dtype=torch.float64), dims=idx1),
            one_sided_gaussian(1.0),
            side="empty",
            mu=Tensor(data=u_bad, dims=idx1),
        )
    with pytest.raises(OverflowError):
        one_sided_gaussian(1.0).evaluate_signed(u_bad)
    with pytest.raises(OverflowError):
        one_sided_gaussian(1.0).divided_difference_signed(u_bad, u_good)

    w_u_good = spectral_weights(
        Tensor(data=u_good, dims=idx1),
        one_sided_gaussian(1.0),
        side="empty",
        mu=Tensor(data=torch.tensor([2**63 - 2], dtype=torch.uint64), dims=idx1),
    )
    assert float(w_u_good.data.item()) == pytest.approx(1.0 - math.exp(-1.0), rel=1e-14)

    # 3. Float32 + nonzero Python scalar mu cancellation edge case
    e_f32 = Tensor(data=torch.tensor([1.0], dtype=torch.float32), dims=idx1)
    spec_tiny_d = one_sided_gaussian(2.0**-30)
    mu_exact = 1.0 - 2.0**-30
    w_f32_cancel = spectral_weights(e_f32, spec_tiny_d, side="empty", mu=mu_exact)
    assert w_f32_cancel.data.dtype == torch.float32
    assert float(w_f32_cancel.data.item()) == pytest.approx(
        1.0 - math.exp(-1.0), rel=1e-6, abs=1e-6
    )
    orb1 = _band_space("s32", 1)
    f_f32_cancel = spectral_filter(
        Tensor(data=torch.tensor([[1.0]], dtype=torch.float32), dims=(orb1, orb1)),
        spec_tiny_d,
        side="empty",
        mu=mu_exact,
    )
    assert f_f32_cancel.data.dtype == torch.float32
    assert float(f_f32_cancel.data.item()) == pytest.approx(
        1.0 - math.exp(-1.0), rel=1e-6, abs=1e-6
    )


def test_filter_spec_derivative_and_divided_difference() -> None:
    specs: list[FilterSpec] = [
        OneSidedPowerFilter(0.5, power=1),
        one_sided_gaussian(0.5),
        OneSidedPowerFilter(0.5, power=3),
        one_sided_p4(0.5),
        gevrey2(0.5),
        erfc_shift(0.40, shift=0.10, sigma=0.20),
    ]
    pts = torch.tensor(
        [-2.0, -0.5, -1e-3, 1e-3, 0.10, 0.5, 2.0, 20.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    for spec in specs:
        y = spec.evaluate_signed(pts)
        (dy_auto,) = torch.autograd.grad(y.sum(), pts)
        dy_exact = spec.derivative_signed(pts.detach())
        assert torch.allclose(dy_exact, dy_auto, atol=1e-13, rtol=1e-13)

        # Divided difference consistency: diagonal == derivative, symmetric, secant, ±inf safe
        grid = torch.tensor(
            [-5.5, -6.0, -0.5, -1e-6, 1e-6, 0.10, 0.11, 0.5, 2.5, 30.0],
            dtype=torch.float64,
        )
        dd = spec.divided_difference_signed(grid[:, None], grid[None, :])
        assert torch.allclose(dd, dd.T, atol=1e-14, rtol=1e-14)
        assert torch.allclose(
            torch.diagonal(dd), spec.derivative_signed(grid), atol=1e-13, rtol=1e-13
        )
        vals = spec.evaluate_signed(grid)
        diff = grid[:, None] - grid[None, :]
        sep = diff.abs() > 1e-3
        secant = torch.where(
            sep, (vals[:, None] - vals[None, :]) / torch.where(sep, diff, 1.0), 0.0
        )
        # On negative erfc tails (e.g. -5.5, -6.0) secant of 0.5*erfc suffers catastrophic
        # subtraction near 1.0, whereas divided_difference_signed flips erfc(-v).
        compare_mask = sep & ~((grid[:, None] < -4.0) & (grid[None, :] < -4.0))
        assert torch.allclose(
            torch.where(compare_mask, dd, 0.0),
            torch.where(compare_mask, secant, 0.0),
            atol=1e-12,
            rtol=1e-12,
        )

        # NaN and identical-infinity safety
        ext = torch.tensor(
            [float("-inf"), float("inf"), float("nan")], dtype=torch.float64
        )
        dd_ext = spec.divided_difference_signed(ext[:, None], ext[None, :])
        assert float(dd_ext[0, 0].item()) == 0.0
        assert float(dd_ext[1, 1].item()) == 0.0
        assert float(dd_ext[0, 1].item()) == 0.0
        assert torch.isnan(dd_ext[2, :]).all() and torch.isnan(dd_ext[:, 2]).all()

    # Near-degenerate edge case: (lambda1, lambda2) = (0, delta=1e-12) must not use 0.5*(g'(0)+g'(delta))
    delta_tiny = 1e-12
    dd_counter = one_sided_gaussian(delta_tiny).divided_difference_signed(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([delta_tiny], dtype=torch.float64),
    )
    assert float(dd_counter.item()) == pytest.approx(
        (1.0 - math.exp(-1.0)) / delta_tiny, rel=1e-14
    )

    # Erfc negative tail cancellation accuracy check (-20.0 vs -20.5)
    e_tail = erfc_shift(1e-6, shift=0.0, sigma=1.0)
    dd_tail = e_tail.divided_difference_signed(
        torch.tensor([-20.0], dtype=torch.float64),
        torch.tensor([-20.5], dtype=torch.float64),
    )
    # Wait: s = -20 -> v = +20/sqrt(2) ≈ +14.14 (not negative v); test positive s = +10.0 vs +10.5 (v ≈ -7.07, -7.42)
    dd_pos_tail = e_tail.divided_difference_signed(
        torch.tensor([10.0], dtype=torch.float64),
        torch.tensor([10.5], dtype=torch.float64),
    )
    exact_tail = (
        0.5 * math.erfc(10.5 / math.sqrt(2.0)) - 0.5 * math.erfc(10.0 / math.sqrt(2.0))
    ) / (-0.5)
    assert float(dd_pos_tail.item()) == pytest.approx(exact_tail, rel=1e-13)
    assert float(dd_tail.item()) == pytest.approx(
        e_tail.evaluate_signed(torch.tensor([-20.0], dtype=torch.float64)).item() / 0.5,
        rel=1e-12,
    )

    # Erfc GL-5 continuity across the scaled |dv| * (1 + v_min_abs) = 0.25 stitch boundary
    e_stitch = erfc_shift(0.5, shift=0.0, sigma=1.0)
    s_base = torch.tensor([0.3], dtype=torch.float64)
    # Here v_min_abs = |v(s_base)| = 0.3 / sqrt(2), so |dv| = 0.25 / (1 + v_min_abs).
    ds_stitch = 0.25 * math.sqrt(2.0) / (1.0 + 0.3 / math.sqrt(2.0))
    s_gl = s_base + ds_stitch - 1e-12
    s_far = s_base + ds_stitch + 1e-12
    dd_gl = float(e_stitch.divided_difference_signed(s_base, s_gl).item())
    dd_far = float(e_stitch.divided_difference_signed(s_base, s_far).item())
    sec_gl = float(
        (e_stitch.evaluate_signed(s_gl) - e_stitch.evaluate_signed(s_base)).item()
        / (ds_stitch - 1e-12)
    )
    sec_far = float(
        (e_stitch.evaluate_signed(s_far) - e_stitch.evaluate_signed(s_base)).item()
        / (ds_stitch + 1e-12)
    )
    assert dd_gl == pytest.approx(sec_gl, rel=1e-13)
    assert dd_far == pytest.approx(sec_far, rel=1e-13)
    assert abs(dd_gl - dd_far) / abs(dd_far) < 1e-10


def test_spectral_filter_degeneracy_safe_backward_acceptance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    orb2 = _band_space("deg2", 2)
    orb4 = _band_space("deg4", 4)
    kspace = _k_space(2)
    k_n = kspace.dim

    # 1. Exact degeneracy at H = I_2 -> g'(1) * I_2 (2 / e for empty one_sided_gaussian(1.0))
    h_eye = torch.eye(2, dtype=torch.complex128, requires_grad=True)
    f_eye = spectral_filter(
        Tensor(data=h_eye, dims=(orb2, orb2)), one_sided_gaussian(1.0), side="empty"
    )
    loss_eye = torch.diagonal(f_eye.data).real.sum()
    loss_eye.backward()
    assert h_eye.grad is not None and torch.isfinite(h_eye.grad).all()
    assert torch.allclose(
        h_eye.grad,
        torch.eye(2, dtype=torch.complex128) * (2.0 / math.e),
        atol=1e-14,
        rtol=1e-14,
    )

    # 2. Exact degeneracy at H = 0_2 for all smooth filters -> finite zero gradient
    for smooth_spec in (
        one_sided_gaussian(1.0),
        one_sided_p4(1.0),
        gevrey2(1.0),
        erfc_shift(1.0, shift=0.0, sigma=1.0),
    ):
        h_zero = torch.zeros((2, 2), dtype=torch.complex128, requires_grad=True)
        f_zero = spectral_filter(
            Tensor(data=h_zero, dims=(orb2, orb2)), smooth_spec, side="occupied"
        )
        f_zero.data.real.sum().backward()
        assert h_zero.grad is not None and torch.isfinite(h_zero.grad).all()
        assert torch.allclose(h_zero.grad, torch.zeros_like(h_zero), atol=1e-14)

    # 3. Partial degeneracy (0, 0, 1, 2) rotated by arbitrary U(4): complex Wirtinger gradcheck
    rng = torch.Generator().manual_seed(31)
    q4, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.complex128, generator=rng))
    diag4 = torch.diag(torch.tensor([0.0, 0.0, 1.0, 2.0], dtype=torch.complex128))
    h_part_mat = (0.5 * (q4 @ diag4 @ q4.mH + (q4 @ diag4 @ q4.mH).mH)).requires_grad_(
        True
    )
    for spec in (
        one_sided_gaussian(0.5),
        one_sided_p4(0.5),
        gevrey2(0.5),
        erfc_shift(0.40, shift=0.10, sigma=0.20),
    ):
        assert torch.autograd.gradcheck(
            lambda h: spectral_filter(
                Tensor(data=h, dims=(orb4, orb4)), spec, side="occupied"
            ).data,
            (h_part_mat,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 4. Near-degeneracy diag(1, 1 + 1e-12) rotated by complex U(2): finite & exact
    q2, _ = torch.linalg.qr(torch.randn(2, 2, dtype=torch.complex128, generator=rng))
    d_near = torch.diag(torch.tensor([1.0, 1.0 + 1e-12], dtype=torch.complex128))
    h_near = (0.5 * (q2 @ d_near @ q2.mH + (q2 @ d_near @ q2.mH).mH)).requires_grad_(
        True
    )
    c_probe = torch.tensor(
        [[1.0, 0.3 - 0.4j], [0.3 + 0.4j, -0.5]], dtype=torch.complex128
    )
    f_near = spectral_filter(
        Tensor(data=h_near, dims=(orb2, orb2)), one_sided_gaussian(1.0), side="empty"
    )
    (grad_near,) = torch.autograd.grad(
        (c_probe.conj() * f_near.data).real.sum(), h_near
    )
    assert torch.isfinite(grad_near).all()
    assert torch.allclose(
        grad_near,
        (2.0 / math.e) * c_probe,
        atol=1e-10,
        rtol=1e-10,
    )

    # 5. Scale-aware gap (0, delta=1e-12): off-diagonal Loewner uses exact divided difference
    delta_tiny = 1e-12
    h_gap = torch.diag(
        torch.tensor([0.0, delta_tiny], dtype=torch.float64)
    ).requires_grad_(True)
    f_gap = spectral_filter(
        Tensor(data=h_gap, dims=(orb2, orb2)),
        one_sided_gaussian(delta_tiny),
        side="empty",
    )
    # Differentiate F[0, 1] wrt H[0, 1] -> exact divided difference (1 - exp(-1)) / delta
    # Because H_sym = 0.5*(H + H.T), df/dH_01 + df/dH_10 equals exact Loewner divided difference.
    (g_gap,) = torch.autograd.grad(f_gap.data[0, 1], h_gap)
    assert float(g_gap[0, 1].item() + g_gap[1, 0].item()) == pytest.approx(
        (1.0 - math.exp(-1.0)) / delta_tiny, rel=1e-13
    )

    # 6. Batched complex MomentumSpace + permuted column ordering + gradcheck
    orb4_perm = HilbertSpace.new(reversed(list(orb4.elements())))
    perm_idx = [3, 2, 1, 0]
    raw_k = torch.randn(k_n, 4, 4, dtype=torch.complex128, generator=rng)
    h_k = (0.5 * (raw_k + raw_k.mH)).requires_grad_(True)
    h_k_perm = (h_k.detach()[:, :, perm_idx]).requires_grad_(True)
    mu_k = torch.linspace(-0.2, 0.3, k_n, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda hp, m: spectral_filter(
            Tensor(data=hp, dims=(kspace, orb4, orb4_perm)),
            erfc_shift(0.40, shift=0.10, sigma=0.20),
            side="occupied",
            mu=Tensor(data=m, dims=(kspace,)),
        ).data,
        (h_k_perm, mu_k),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 7. Trainable mu shapes (0-D, per-batch (K,), trailing-singleton (K, 1)) & H const with trainable mu
    h_k_const = h_k.detach()
    for side in ("occupied", "empty"):
        for mu_data, mu_dims in (
            (torch.tensor(0.20, dtype=torch.float64, requires_grad=True), ()),
            (
                torch.linspace(-0.1, 0.2, k_n, dtype=torch.float64).requires_grad_(
                    True
                ),
                (kspace,),
            ),
            (
                torch.linspace(-0.1, 0.2, k_n, dtype=torch.float64)
                .unsqueeze(-1)
                .requires_grad_(True),
                (kspace, IndexSpace.linear(1)),
            ),
        ):
            assert torch.autograd.gradcheck(
                lambda m, md=mu_dims, sd=side: spectral_filter(
                    Tensor(data=h_k_const, dims=(kspace, orb4, orb4)),
                    one_sided_gaussian(0.5),
                    side=sd,
                    mu=Tensor(data=m, dims=md),
                ).data,
                (mu_data,),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

    # 8. OneSidedPowerFilter(..., power=1) at cutoff raises on differentiation, passes away from cutoff & no-grad
    p1_spec = OneSidedPowerFilter(1.0, power=1)
    h_zero_nograd = torch.zeros((2, 2), dtype=torch.float64)
    assert torch.all(
        spectral_filter(
            Tensor(data=h_zero_nograd, dims=(orb2, orb2)), p1_spec, side="empty"
        ).data
        == 0.0
    )
    h_zero_grad = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
    f_p1_zero = spectral_filter(
        Tensor(data=h_zero_grad, dims=(orb2, orb2)), p1_spec, side="empty"
    )
    with pytest.raises(ValueError, match="power=1"):
        f_p1_zero.data.sum().backward()

    h_gapped = (
        q2 @ torch.diag(torch.tensor([-1.0, 1.0], dtype=torch.complex128)) @ q2.mH
    ).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda h: spectral_filter(
            Tensor(data=h, dims=(orb2, orb2)), p1_spec, side="empty"
        ).data,
        (h_gapped,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 9. Double backward raises NotImplementedError explicitly (for H and for mu)
    h_dbl = torch.diag(torch.tensor([-0.5, 0.7], dtype=torch.float64)).requires_grad_(
        True
    )
    mu_dbl = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    f_dbl = spectral_filter(
        Tensor(data=h_dbl, dims=(orb2, orb2)),
        one_sided_gaussian(0.5),
        side="empty",
        mu=Tensor(data=mu_dbl, dims=()),
    )
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(f_dbl.data.sum(), h_dbl, create_graph=True)
    f_dbl_mu = spectral_filter(
        Tensor(data=h_dbl.detach(), dims=(orb2, orb2)),
        one_sided_gaussian(0.5),
        side="empty",
        mu=Tensor(data=mu_dbl, dims=()),
    )
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(f_dbl_mu.data.sum(), mu_dbl, create_graph=True)

    # 10. Precomputed eigensystem preserves caller ownership via PyTorch native autograd
    spec_idx = IndexSpace.linear(2)
    evals_raw = torch.tensor([-0.5, 0.8], dtype=torch.float64, requires_grad=True)
    evecs_raw = q2.detach().clone().requires_grad_(True)
    mu_pre = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    h_unused = torch.zeros((2, 2), dtype=torch.complex128, requires_grad=True)
    f_pre = spectral_filter(
        Tensor(data=h_unused, dims=(orb2, orb2)),
        erfc_shift(0.40, shift=0.10, sigma=0.20),
        side="occupied",
        mu=Tensor(data=mu_pre, dims=()),
        eigensystem=(
            Tensor(data=evals_raw, dims=(spec_idx,)),
            Tensor(data=evecs_raw, dims=(orb2, spec_idx)),
        ),
    )
    loss_pre = (c_probe * f_pre.data).real.sum()
    loss_pre.backward()
    assert h_unused.grad is None
    assert evals_raw.grad is not None and torch.isfinite(evals_raw.grad).all()
    assert evecs_raw.grad is not None and torch.isfinite(evecs_raw.grad).all()
    assert mu_pre.grad is not None and torch.isfinite(mu_pre.grad).all()


def test_erfc_product_cancellation_power1_overflow_and_half_precision_operators() -> (
    None
):
    orb2 = _band_space("a1c3", 2)

    # 1. ErfcShiftFilter product-rule cancellation edge cases (float64 and float32)
    spec_erfc = erfc_shift(0.5, shift=-0.5, sigma=0.05)
    x64 = torch.tensor([-1.0], dtype=torch.float64)
    y64 = torch.tensor([1e-10], dtype=torch.float64)
    dd64 = spec_erfc.divided_difference_signed(x64, y64)
    dd64_rev = spec_erfc.divided_difference_signed(y64, x64)
    # Use high-precision exact evaluation on endpoints (distinct orders of magnitude)
    expected64 = float(
        (spec_erfc.evaluate_signed(y64) - spec_erfc.evaluate_signed(x64)).item()
        / (1e-10 - (-1.0))
    )
    assert torch.allclose(dd64, dd64_rev, atol=0.0, rtol=0.0)
    assert float(dd64.item()) == pytest.approx(expected64, rel=1e-12)

    x32 = torch.tensor([-1.0], dtype=torch.float32)
    y32 = torch.tensor([1e-5], dtype=torch.float32)
    dd32 = spec_erfc.divided_difference_signed(x32, y32)
    assert dd32.dtype == torch.float32
    expected32 = float(
        (
            spec_erfc.evaluate_signed(torch.tensor([1e-5], dtype=torch.float64))
            - spec_erfc.evaluate_signed(torch.tensor([-1.0], dtype=torch.float64))
        ).item()
        / (1e-5 - (-1.0))
    )
    assert float(dd32.item()) == pytest.approx(expected32, rel=1e-5)

    # Operator-level rescaled backward (alpha = 1e-20 in float64, 1e-10 in float32)
    alpha64 = 1e-20
    spec_erfc_64 = spec_erfc.rescaled(alpha64)
    h_erfc_64 = torch.diag(
        torch.tensor([-1.0 * alpha64, 1e-10 * alpha64], dtype=torch.float64)
    ).requires_grad_(True)
    f_erfc_64 = spectral_filter(
        Tensor(data=h_erfc_64, dims=(orb2, orb2)), spec_erfc_64, side="empty"
    )
    (g_erfc_64,) = torch.autograd.grad(f_erfc_64.data[0, 1], h_erfc_64)
    assert float((g_erfc_64[0, 1] + g_erfc_64[1, 0]).item()) == pytest.approx(
        expected64 / alpha64, rel=1e-12
    )

    alpha32 = 1e-10
    spec_erfc_32 = spec_erfc.rescaled(alpha32)
    h_erfc_32 = torch.diag(
        torch.tensor([-1.0 * alpha32, 1e-5 * alpha32], dtype=torch.float32)
    ).requires_grad_(True)
    f_erfc_32 = spectral_filter(
        Tensor(data=h_erfc_32, dims=(orb2, orb2)), spec_erfc_32, side="empty"
    )
    (g_erfc_32,) = torch.autograd.grad(f_erfc_32.data[0, 1], h_erfc_32)
    assert float((g_erfc_32[0, 1] + g_erfc_32[1, 0]).item()) == pytest.approx(
        expected32 / alpha32, rel=1e-4
    )

    # High-|v| accuracy check: v_r = 20.0, v_c = 20.2 (outside tight GL-5 window -> direct erfc)
    # and v_r = 20.0, v_c = 20.005 (inside tight GL-5 window)
    spec_hi_v = erfc_shift(1e-6, shift=0.0, sigma=1.0)
    for v_hi in (20.2, 20.005):
        s_a = -20.0 * math.sqrt(2.0)
        s_b = -v_hi * math.sqrt(2.0)
        dd_hi_v = float(
            spec_hi_v.divided_difference_signed(
                torch.tensor([s_a], dtype=torch.float64),
                torch.tensor([s_b], dtype=torch.float64),
            ).item()
        )
        exact_hi_v = (0.5 * math.erfc(20.0) - 0.5 * math.erfc(v_hi)) / (s_a - s_b)
        assert dd_hi_v == pytest.approx(exact_hi_v, rel=1e-11)

    # 2. Power=1 overflow backward edge cases
    p1_huge = OneSidedPowerFilter(1e308, power=1)
    h_p1_ovf = (1e308 * torch.eye(2, dtype=torch.float64)).requires_grad_(True)
    f_p1_ovf = spectral_filter(
        Tensor(data=h_p1_ovf, dims=(orb2, orb2)), p1_huge, side="empty", mu=-1e308
    )
    assert torch.allclose(
        f_p1_ovf.data,
        torch.eye(2, dtype=torch.float64) * (1.0 - math.exp(-2.0)),
        atol=1e-14,
        rtol=1e-14,
    )
    (g_p1_ovf,) = torch.autograd.grad(torch.diagonal(f_p1_ovf.data).sum(), h_p1_ovf)
    assert torch.allclose(
        g_p1_ovf,
        torch.eye(2, dtype=torch.float64) * (math.exp(-2.0) / 1e308),
        atol=0.0,
        rtol=1e-12,
    )

    # Mixed non-cutoff + overflowing entry succeeds cleanly
    h_p1_mix = torch.diag(
        torch.tensor([-0.5e308, 1e308], dtype=torch.float64)
    ).requires_grad_(True)
    f_p1_mix = spectral_filter(
        Tensor(data=h_p1_mix, dims=(orb2, orb2)), p1_huge, side="empty", mu=-1e308
    )
    (g_p1_mix,) = torch.autograd.grad(torch.diagonal(f_p1_mix.data).sum(), h_p1_mix)
    assert float(g_p1_mix[0, 0].item()) == pytest.approx(
        math.exp(-0.5) / 1e308, rel=1e-12
    )
    assert float(g_p1_mix[1, 1].item()) == pytest.approx(
        math.exp(-2.0) / 1e308, rel=1e-12
    )

    # Genuine cutoff mixed with overflowing entry still raises ValueError on backward
    h_p1_cut = torch.diag(
        torch.tensor([-1e308, 1e308], dtype=torch.float64)
    ).requires_grad_(True)
    f_p1_cut = spectral_filter(
        Tensor(data=h_p1_cut, dims=(orb2, orb2)), p1_huge, side="empty", mu=-1e308
    )
    with pytest.raises(ValueError, match="power=1"):
        torch.diagonal(f_p1_cut.data).sum().backward()

    # 3. CPU float16 and bfloat16 operator support for spectral_filter (forward + backward)
    base_h = torch.tensor([[0.8, 0.25], [0.25, -0.4]], dtype=torch.float64)
    spec_half = one_sided_gaussian(0.5)
    ref_out = spectral_filter(
        Tensor(data=base_h, dims=(orb2, orb2)), spec_half, side="occupied", mu=0.1
    ).data
    for half_dtype in (torch.float16, torch.bfloat16):
        h_half = base_h.to(dtype=half_dtype).requires_grad_(True)
        out_half = spectral_filter(
            Tensor(data=h_half, dims=(orb2, orb2)), spec_half, side="occupied", mu=0.1
        )
        assert out_half.data.dtype == half_dtype
        assert torch.allclose(
            out_half.data.to(torch.float64), ref_out, atol=1e-2, rtol=1e-2
        )
        (g_half,) = torch.autograd.grad(out_half.data.sum(), h_half)
        assert g_half.dtype == half_dtype
        assert torch.isfinite(g_half).all()

        # Tensor mu promotes dtype consistently (half + float64 Tensor -> float64)
        mu_f64 = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        out_prom = spectral_filter(
            Tensor(data=h_half.detach(), dims=(orb2, orb2)),
            spec_half,
            side="occupied",
            mu=Tensor(data=mu_f64, dims=()),
        )
        assert out_prom.data.dtype == torch.float64
        (g_mu_prom,) = torch.autograd.grad(out_prom.data.sum(), mu_f64)
        assert torch.isfinite(g_mu_prom).all()
