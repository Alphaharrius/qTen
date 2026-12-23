"""Metamorphic invariants for lattice geometry, site ordering, nearest_sites, and periodic centers."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from sympy import ImmutableDenseMatrix, Rational
import torch

from qten.geometries import Lattice, Momentum, Offset, PeriodicBoundary
from qten.geometries.ops import center_of_region, nearest_sites


def test_lattice_cartes_order_matches_across_offset_numpy_and_torch() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={
            "C": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[0], [Rational(1, 2)]]),
        },
    )
    offsets = lat.cartes(Offset)
    arr = lat.cartes(np.ndarray)
    ten = lat.cartes(torch.Tensor)

    offset_coords = np.stack(
        [off.to_vec(np.ndarray).reshape(-1) for off in offsets], axis=0
    )
    assert offset_coords.shape == arr.shape == tuple(ten.shape)
    assert np.allclose(offset_coords, arr, atol=1e-14)
    assert np.allclose(offset_coords, ten.detach().cpu().numpy(), atol=1e-14)


def test_nearest_sites_exact_on_heavily_sheared_lattice() -> None:
    # a1 = (1, 0), a2 = (3, 1/5) => (-3, 1) has Euclidean norm 0.2 < 1.0
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1, 3], [0, Rational(1, 5)]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(12, 12)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    origin = lat.at("A", (0, 0))
    sites = nearest_sites(lat, origin, n_nearest=2)
    dists = sorted(origin.distance(s) for s in sites)
    assert len(sites) == 3  # origin (0.0) + (-3, 1) and (3, -1) at 0.2
    assert dists[0] == pytest.approx(0.0, abs=1e-12)
    assert dists[1] == pytest.approx(0.2, abs=1e-12)
    assert dists[2] == pytest.approx(0.2, abs=1e-12)


def test_nearest_sites_unimodular_basis_equivalence() -> None:
    lat_std = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(8, 8)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    u = ImmutableDenseMatrix([[1, 3], [0, 1]])
    lat_sheared = Lattice(
        basis=lat_std.basis @ u,
        boundaries=PeriodicBoundary(u.inv() @ lat_std.boundaries.basis @ u),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    o_std = lat_std.at("A", (0, 0))
    o_sh = lat_sheared.at("A", (0, 0))
    d_std = sorted(
        round(o_std.distance(s), 10) for s in nearest_sites(lat_std, o_std, n_nearest=3)
    )
    d_sh = sorted(
        round(o_sh.distance(s), 10)
        for s in nearest_sites(lat_sheared, o_sh, n_nearest=3)
    )
    assert d_sh == d_std


def test_center_of_region_periodic_frechet_permutation_invariance_and_arithmetic_mean() -> (
    None
):
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[4]])),
        unit_cell={"r": ImmutableDenseMatrix([[0]])},
    )
    pts = (lat.at("r", (0,)), lat.at("r", (1,)), lat.at("r", (3,)))
    for perm in itertools.permutations(pts):
        assert center_of_region(perm).rep == ImmutableDenseMatrix([[0]])

    # Non-symmetric localized cluster {0, 0, 1/4} must yield exact unwrapped arithmetic mean 1/12
    # (distinct from the circular mean atan2(1, 2)/(2*pi) ~= 0.0738).
    k_space = lat.dual
    k_pts = (
        Momentum(rep=ImmutableDenseMatrix([[0]]), space=k_space),
        Momentum(rep=ImmutableDenseMatrix([[0]]), space=k_space),
        Momentum(rep=ImmutableDenseMatrix([[Rational(1, 4)]]), space=k_space),
    )
    for perm in itertools.permutations(k_pts):
        assert center_of_region(perm).rep == ImmutableDenseMatrix([[Rational(1, 12)]])

    # Antipodal pair {0, 1/2} must be permutation-invariant (canonical deterministic tie-break)
    anti = (
        Momentum(rep=ImmutableDenseMatrix([[0]]), space=k_space),
        Momentum(rep=ImmutableDenseMatrix([[Rational(1, 2)]]), space=k_space),
    )
    assert center_of_region(anti) == center_of_region(anti[::-1])
    assert center_of_region(anti).rep == ImmutableDenseMatrix([[Rational(1, 4)]])

    # 2D periodic lattice permutation invariance across wrapping boundary
    lat2 = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(5, 5)),
        unit_cell={"r": ImmutableDenseMatrix([[0], [0]])},
    )
    cluster2 = (
        lat2.at("r", (0, 0)),
        lat2.at("r", (4, 0)),
        lat2.at("r", (0, 4)),
    )
    ref2 = center_of_region(cluster2)
    for perm in itertools.permutations(cluster2):
        assert center_of_region(perm) == ref2
    assert ref2.rep == ImmutableDenseMatrix([[Rational(14, 3)], [Rational(14, 3)]])


def test_center_of_region_near_boundary_and_sheared_frechet_global_min() -> None:
    lat1 = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[4]])),
        unit_cell={"r": ImmutableDenseMatrix([[0]])},
    )
    k1 = lat1.dual
    q_edge = Momentum(rep=ImmutableDenseMatrix([[Rational(999999, 1000000)]]), space=k1)
    q_edge2 = Momentum(
        rep=ImmutableDenseMatrix([[Rational(999997, 1000000)]]), space=k1
    )
    assert center_of_region((q_edge,)).rep == ImmutableDenseMatrix(
        [[Rational(999999, 1000000)]]
    )
    assert center_of_region((q_edge, q_edge)).rep == ImmutableDenseMatrix(
        [[Rational(999999, 1000000)]]
    )
    # Distinct points near 1.0 verify _snap_unit_torus uses rtol=0.0
    assert center_of_region((q_edge, q_edge2)).rep == ImmutableDenseMatrix(
        [[Rational(999998, 1000000)]]
    )

    # Sheared 2D lattice with 17 sampled sites (17**2 = 289 <= 512 hits exact solver)
    lat_sh = Lattice(
        basis=ImmutableDenseMatrix([[1, 3], [0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(20, 20)),
        unit_cell={"r": ImmutableDenseMatrix([[0], [0]])},
    )
    idx = np.random.default_rng(0).choice(400, 17, replace=False)
    pts = tuple(lat_sh.at("r", (int(v // 20), int(v % 20))) for v in idx)
    center = center_of_region(pts)
    obj = sum(center.distance(p) ** 2 for p in pts)
    assert obj == pytest.approx(967.882353, rel=1e-5)
    assert center.rep == ImmutableDenseMatrix([[Rational(62, 17)], [3]])


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_lattice_reduce_extreme_scale_invariance_and_param_validation(
    scale: float,
) -> None:
    from qten.geometries._lattice_reduce import (
        closest_lattice_shifts,
        enumerate_lattice_points_within_radius,
        lll_reduce,
        shortest_nonzero_lattice_length,
        wigner_seitz_candidate_shifts,
    )

    basis = scale * np.array([[1.0, 3.0], [0.0, 1.0]], dtype=np.float64)
    b_red, u_mat = lll_reduce(basis)
    assert np.allclose(b_red, basis @ u_mat, rtol=1e-13, atol=0.0)
    assert shortest_nonzero_lattice_length(basis) == pytest.approx(scale, rel=1e-13)

    shifts = closest_lattice_shifts(basis, np.array([[0.25 * scale], [0.25 * scale]]))
    assert shifts.shape == (2, 1)

    hits = enumerate_lattice_points_within_radius(
        scale * np.eye(2), np.zeros(2), 1.1 * scale
    )
    assert hits.shape == (5, 2)

    ws = wigner_seitz_candidate_shifts(
        scale * np.eye(2), np.array([[0.0], [0.0]]), extra_radius=0.1 * scale
    )
    assert ws.shape[1] == 2 and ws.shape[0] >= 9

    with pytest.raises(TypeError, match="radius"):
        enumerate_lattice_points_within_radius(np.eye(2), np.zeros(2), True)  # type: ignore[arg-type]

    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    o0 = lat.at("A", (0, 0))
    with pytest.raises(TypeError, match="integer"):
        nearest_sites(lat, o0, 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        nearest_sites(lat, o0, True)  # type: ignore[arg-type]
