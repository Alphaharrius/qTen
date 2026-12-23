"""Generic pure-math tests separating diagonal_periods, invariant_factors, shape, and size."""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

from qten.bands import upsample
from qten.geometries import (
    Lattice,
    Momentum,
    Offset,
    PeriodicBoundary,
    nearest_sites,
)
from qten.geometries.fourier import _k_grid_slots, real_space_operator
from qten.linalg.tensors import Tensor
from qten.phys import Spin
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, brillouin_zone
from qten.topology import slice_chern_numbers, z2_indices
from qten.wannier import build_neighbor_stencil, gauge_invariant_spread, optimize_gauge


def _random_complex(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return torch.tensor(np.ascontiguousarray(arr), dtype=torch.complex128)


def _random_isometry(n_k: int, n_orb: int, n_band: int, seed: int) -> torch.Tensor:
    raw = _random_complex((n_k, n_orb, n_band), seed).numpy()
    q, _r = np.linalg.qr(raw)
    return torch.tensor(np.ascontiguousarray(q), dtype=torch.complex128)


def _make_lattice(boundary: ImmutableDenseMatrix) -> Lattice:
    dim = int(boundary.rows)
    return Lattice(
        basis=ImmutableDenseMatrix.eye(dim),
        boundaries=PeriodicBoundary(boundary),
        unit_cell={"A": ImmutableDenseMatrix([0] * dim)},
    )


@pytest.mark.parametrize(
    ("boundary", "expected_diag", "expected_snf", "expected_size"),
    [
        (ImmutableDenseMatrix.diag(4, 2), (4, 2), (2, 4), 8),
        (ImmutableDenseMatrix.diag(3, 2), (3, 2), (1, 6), 6),
        (ImmutableDenseMatrix.diag(3, 4, 5), (3, 4, 5), (1, 1, 60), 60),
        (ImmutableDenseMatrix.diag(6, 6, 4), (6, 6, 4), (2, 6, 12), 144),
        (ImmutableDenseMatrix([[6, 2], [0, 6]]), None, (2, 18), 36),
        (ImmutableDenseMatrix([[1, 0], [1, 4]]), None, (1, 4), 4),
    ],
)
def test_lattice_and_reciprocal_period_properties_and_membership(
    boundary: ImmutableDenseMatrix,
    expected_diag: tuple[int, ...] | None,
    expected_snf: tuple[int, ...],
    expected_size: int,
) -> None:
    lat = _make_lattice(boundary)
    recip = lat.dual

    assert lat.diagonal_periods == expected_diag
    assert lat.invariant_factors == expected_snf
    assert lat.shape == expected_snf
    assert lat.size == expected_size

    assert recip.diagonal_periods == expected_diag
    assert recip.invariant_factors == expected_snf
    assert recip.shape == expected_snf
    assert recip.size == expected_size

    momenta = recip.cartes()
    assert len(momenta) == recip.size == lat.size
    assert all(point in recip for point in momenta)


def test_lattice_init_shape_validation_and_off_grid_membership() -> None:
    b_42 = PeriodicBoundary(ImmutableDenseMatrix.diag(4, 2))
    lat_ok = Lattice(basis=ImmutableDenseMatrix.eye(2), boundaries=b_42, shape=(4, 2))
    assert lat_ok.diagonal_periods == (4, 2)
    assert lat_ok.invariant_factors == (2, 4)
    assert lat_ok.shape == (2, 4)

    with pytest.raises(ValueError, match="inconsistent"):
        Lattice(basis=ImmutableDenseMatrix.eye(2), boundaries=b_42, shape=(2, 4))

    recip_42 = lat_ok.dual
    assert (
        Momentum(ImmutableDenseMatrix([sy.Rational(1, 2), sy.Rational(3, 4)]), recip_42)
        not in recip_42
    )
    assert (
        Momentum(ImmutableDenseMatrix([sy.Rational(3, 4), sy.Rational(1, 2)]), recip_42)
        in recip_42
    )

    recip_664 = _make_lattice(ImmutableDenseMatrix.diag(6, 6, 4)).dual
    assert (
        Momentum(ImmutableDenseMatrix([sy.Rational(1, 12), 0, 0]), recip_664)
        not in recip_664
    )

    recip_sh = _make_lattice(ImmutableDenseMatrix([[6, 2], [0, 6]])).dual
    assert (
        Momentum(ImmutableDenseMatrix([sy.Rational(1, 18), 0]), recip_sh)
        not in recip_sh
    )


@pytest.mark.parametrize(
    "periods",
    [(4, 2), (3, 2), (3, 4, 5), (6, 6, 4)],
)
def test_grid_bijection_and_fft_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    periods: tuple[int, ...],
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = _make_lattice(ImmutableDenseMatrix.diag(*periods))
    k_sp = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [
            U1Basis.new(
                Offset(ImmutableDenseMatrix([0] * len(periods)), lat), ("o", 0)
            ),
            U1Basis.new(
                Offset(ImmutableDenseMatrix([0] * len(periods)), lat), ("o", 1)
            ),
        ]
    )
    slots = _k_grid_slots(k_sp, periods)
    assert slots is not None
    assert slots.shape == (math.prod(periods),)
    assert int(np.unique(slots).size) == math.prod(periods)
    assert int(slots.min()) == 0 and int(slots.max()) == math.prod(periods) - 1

    data = _random_complex((k_sp.dim, 2, 2), seed=sum(periods) + 17)
    op = Tensor(data=data, dims=(k_sp, orb, orb))
    transformed = real_space_operator(op)
    assert transformed is not None
    r_grid, out_shape = transformed
    assert out_shape == periods
    assert tuple(int(s) for s in r_grid.shape[: len(periods)]) == periods

    recovered = torch.fft.fftn(r_grid, dim=tuple(range(len(periods)))).reshape(-1, 2, 2)
    assert torch.allclose(
        recovered[torch.as_tensor(slots, dtype=torch.long)], data, atol=1e-13
    )


def test_real_space_operator_returns_none_for_sheared_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat_sh = _make_lattice(ImmutableDenseMatrix([[6, 2], [0, 6]]))
    k_sh = brillouin_zone(lat_sh.dual)
    orb = HilbertSpace.new(
        [
            U1Basis.new(Offset(ImmutableDenseMatrix([0, 0]), lat_sh), ("o", 0)),
            U1Basis.new(Offset(ImmutableDenseMatrix([0, 0]), lat_sh), ("o", 1)),
        ]
    )
    op_sh = Tensor(
        data=_random_complex((k_sh.dim, 2, 2), seed=55), dims=(k_sh, orb, orb)
    )
    assert real_space_operator(op_sh) is None


def test_downstream_consumers_on_nondivisible_and_sheared_grids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1. build_neighbor_stencil, gauge_invariant_spread, optimize_gauge on (4, 2) and (6, 6, 4)
    for periods in ((4, 2), (6, 6, 4)):
        lat = _make_lattice(ImmutableDenseMatrix.diag(*periods))
        k_sp = brillouin_zone(lat.dual)
        orb = HilbertSpace.new(
            [
                U1Basis.new(
                    Offset(ImmutableDenseMatrix([0] * len(periods)), lat), ("o", i)
                )
                for i in range(2)
            ]
        )
        stencil = build_neighbor_stencil(
            k_sp, orbital_space=orb, include_orbital_phase=False
        )
        assert stencil.neighbors.shape[1] == k_sp.dim
        frame = Tensor(
            data=_random_isometry(k_sp.dim, 2, 1, seed=len(periods) * 10),
            dims=(k_sp, orb, IndexSpace.linear(1)),
        )
        spread = gauge_invariant_spread(frame, stencil=stencil)
        assert math.isfinite(float(spread.data.item()))
        opt, stats = optimize_gauge(frame, max_iter=2)
        assert opt.data.shape == frame.data.shape
        assert math.isfinite(float(stats["omega_after"]))

    # Sheared cell rejected by build_neighbor_stencil and optimize_gauge
    lat_sh = _make_lattice(ImmutableDenseMatrix([[6, 2], [0, 6]]))
    k_sh = brillouin_zone(lat_sh.dual)
    orb_sh = HilbertSpace.new(
        [
            U1Basis.new(Offset(ImmutableDenseMatrix([0, 0]), lat_sh), ("o", i))
            for i in range(2)
        ]
    )
    frame_sh = Tensor(
        data=_random_isometry(k_sh.dim, 2, 1, seed=71),
        dims=(k_sh, orb_sh, IndexSpace.linear(1)),
    )
    with pytest.raises(ValueError, match="sheared"):
        build_neighbor_stencil(k_sh, orbital_space=orb_sh, include_orbital_phase=False)
    with pytest.raises(ValueError, match="sheared"):
        optimize_gauge(frame_sh, max_iter=1)

    # 2. slice_chern_numbers matches diagonal_periods on (6, 6, 4) and (3, 4, 5)
    for periods in ((6, 6, 4), (3, 4, 5)):
        lat3 = _make_lattice(ImmutableDenseMatrix.diag(*periods))
        k3 = brillouin_zone(lat3.dual)
        s2, s1 = IndexSpace.linear(2), IndexSpace.linear(1)
        f3 = Tensor(
            data=_random_isometry(k3.dim, 2, 1, seed=sum(periods)), dims=(k3, s2, s1)
        )
        res = slice_chern_numbers(f3, axis=2, on_singular="nan")
        assert res["grid_shape"] == periods

    lat3_sh = _make_lattice(ImmutableDenseMatrix([[4, 1, 0], [0, 4, 0], [0, 0, 4]]))
    k3_sh = brillouin_zone(lat3_sh.dual)
    f3_sh = Tensor(
        data=_random_isometry(k3_sh.dim, 2, 1, seed=89),
        dims=(k3_sh, IndexSpace.linear(2), IndexSpace.linear(1)),
    )
    with pytest.raises(ValueError, match="diagonal_periods"):
        slice_chern_numbers(f3_sh, axis=2, on_singular="nan")

    # 3. z2_indices on a 2D 4-band TR-invariant trivial insulator over (4, 2)
    lat_42 = _make_lattice(ImmutableDenseMatrix.diag(4, 2))
    k_42 = brillouin_zone(lat_42.dual)
    zero_42 = Offset(ImmutableDenseMatrix([0, 0]), lat_42)
    orb_4 = HilbertSpace.new(
        (
            U1Basis.new(zero_42, ("orb", 0), Spin.up),
            U1Basis.new(zero_42, ("orb", 0), Spin.down),
            U1Basis.new(zero_42, ("orb", 1), Spin.up),
            U1Basis.new(zero_42, ("orb", 1), Spin.down),
        )
    )
    coords_42 = torch.tensor(np.asarray(k_42.fractional_coords(), dtype=np.float64))
    disp = 0.2 * (
        torch.cos(2.0 * math.pi * coords_42[:, 0])
        + torch.cos(2.0 * math.pi * coords_42[:, 1])
    )
    h_triv = torch.zeros((k_42.dim, 4, 4), dtype=torch.complex128)
    h_triv[:, 0, 0] = -2.0 + disp
    h_triv[:, 1, 1] = -2.0 + disp
    h_triv[:, 2, 2] = 2.0 - disp
    h_triv[:, 3, 3] = 2.0 - disp
    res_z2 = z2_indices(
        Tensor(data=h_triv, dims=(k_42, orb_4, orb_4)), n_occupied=2, method="wilson"
    )
    assert res_z2["indices"] == (0,)

    # 4. upsample on (3, 2) with scale=(2, 2) produces diagonal_periods=(6, 4)
    lat_32 = _make_lattice(ImmutableDenseMatrix.diag(3, 2))
    k_32 = brillouin_zone(lat_32.dual)
    orb_32 = HilbertSpace.new(
        [
            U1Basis.new(Offset(ImmutableDenseMatrix([0, 0]), lat_32), ("o", i))
            for i in range(2)
        ]
    )
    c_32 = torch.tensor(np.asarray(k_32.fractional_coords(), dtype=np.float64))
    kx = 2.0 * math.pi * c_32[:, 0]
    ky = 2.0 * math.pi * c_32[:, 1]
    h_32 = torch.zeros((k_32.dim, 2, 2), dtype=torch.complex128)
    h_32[:, 0, 0] = torch.cos(kx)
    h_32[:, 1, 1] = -torch.cos(kx)
    h_32[:, 0, 1] = torch.cos(ky)
    h_32[:, 1, 0] = torch.cos(ky)
    op_up = upsample(Tensor(data=h_32, dims=(k_32, orb_32, orb_32)), scale=(2, 2))
    lat_up = op_up.dims[0].extract(type(lat_32.dual)).lattice
    assert lat_up.diagonal_periods == (6, 4)
    assert lat_up.shape == (2, 12)
    c_up = np.asarray(op_up.dims[0].fractional_coords(), dtype=np.float64)
    lookup_up = {
        (int(round(row[0] * 6)) % 6, int(round(row[1] * 4)) % 4): idx
        for idx, row in enumerate(c_up)
    }
    for idx, row in enumerate(c_32.numpy()):
        key = (int(round(row[0] * 3)) % 3 * 2, int(round(row[1] * 2)) % 2 * 2)
        assert torch.allclose(
            op_up.data[lookup_up[key]], h_32[idx], atol=1e-13, rtol=0.0
        )

    # 5. nearest_sites works on (6, 6, 4) and sheared [[6, 2], [0, 6]]
    lat_664 = _make_lattice(ImmutableDenseMatrix.diag(6, 6, 4))
    sites_664 = nearest_sites(
        lat_664, Offset(ImmutableDenseMatrix([0, 0, 0]), lat_664), 7
    )
    assert len(sites_664) >= 7
    sites_sh = nearest_sites(lat_sh, Offset(ImmutableDenseMatrix([0, 0]), lat_sh), 5)
    assert len(sites_sh) >= 5


def test_reciprocal_membership_exactness_and_exhaustive_non_diagonal() -> None:
    recip_42 = _make_lattice(ImmutableDenseMatrix.diag(4, 2)).dual
    for exp in (5, 6, 7, 8, 9, 12):
        off = sy.Rational(1, 4) + sy.Rational(1, 10**exp)
        assert Momentum(ImmutableDenseMatrix([off, 0]), recip_42) not in recip_42
    exact_cancel = (sy.sqrt(2) + sy.Rational(1, 4)) - sy.sqrt(2)
    assert Momentum(ImmutableDenseMatrix([exact_cancel, 0]), recip_42) in recip_42
    assert Momentum(ImmutableDenseMatrix([sy.sqrt(2), 0]), recip_42) not in recip_42

    cases = [
        (ImmutableDenseMatrix([[2, 1], [1, 3]]), (1, 5), 5),
        (ImmutableDenseMatrix([[0, 2], [3, 1]]), (1, 6), 6),
        (ImmutableDenseMatrix([[2, -3], [0, 4]]), (1, 8), 8),
        (ImmutableDenseMatrix([[2, -2], [0, 4]]), (2, 4), 8),
        (ImmutableDenseMatrix.diag(4, 2), (2, 4), 8),
    ]
    for boundary, expected_snf, size in cases:
        lat = _make_lattice(boundary)
        recip = lat.dual
        assert lat.invariant_factors == expected_snf
        assert lat.size == size
        cartes_pts = {tuple(m.rep) for m in recip.cartes()}
        assert len(cartes_pts) == size
        matched = {
            (sy.Rational(p, size), sy.Rational(q, size))
            for p in range(size)
            for q in range(size)
            if Momentum(
                ImmutableDenseMatrix([sy.Rational(p, size), sy.Rational(q, size)]),
                recip,
            )
            in recip
        }
        assert len(matched) == size
        assert matched == cartes_pts


def test_lattice_shape_strict_integer_validation() -> None:
    eye2 = ImmutableDenseMatrix.eye(2)
    b_42 = PeriodicBoundary(ImmutableDenseMatrix.diag(4, 2))
    bad_types = [
        (4.9, 2),
        (4.0, 2),
        (True, 2),
        (np.bool_(True), 2),
        ("4", 2),
        "42",
        b"42",
        42,
    ]
    for bad in bad_types:
        with pytest.raises(TypeError):
            Lattice(basis=eye2, boundaries=None, shape=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Lattice(basis=eye2, boundaries=b_42, shape=bad)  # type: ignore[arg-type]

    for bad_val in ((0, 2), (-4, 2)):
        with pytest.raises(ValueError, match="positive"):
            Lattice(basis=eye2, boundaries=None, shape=bad_val)
        with pytest.raises(ValueError, match="positive"):
            Lattice(basis=eye2, boundaries=b_42, shape=bad_val)

    lat_ok = Lattice(basis=eye2, boundaries=None, shape=(np.int64(4), sy.Integer(2)))  # type: ignore[arg-type]
    assert lat_ok.diagonal_periods == (4, 2)
    lat_ok2 = Lattice(basis=eye2, boundaries=b_42, shape=(np.int64(4), sy.Integer(2)))  # type: ignore[arg-type]
    assert lat_ok2.diagonal_periods == (4, 2)
