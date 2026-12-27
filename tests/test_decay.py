"""Dimension-free real-space decay measures."""

from __future__ import annotations

import numpy as np
import pytest

from qten.geometries.decay import (
    NOISE_FLOOR,
    cell_edge,
    directional_period,
    exponential_fit,
    exponential_window,
    minimum_image_vectors,
    radial_second_moment,
    tail_partition,
    ws_inradius,
)


def test_one_dimensional_wigner_seitz_span_is_the_supercell() -> None:
    basis = np.array([[1.0]])
    shape = (5,)

    assert ws_inradius(basis, shape) == 2.5
    assert cell_edge(basis, shape) == 5.0
    assert directional_period(basis, shape, np.array([1.0])) == 5.0


def test_two_dimensional_minimum_image_prefers_the_shorter_shift() -> None:
    basis = np.eye(2)
    delta = np.array([[3.2], [0.1]])

    image = minimum_image_vectors(basis, delta, (4, 4))

    assert image[:, 0] == pytest.approx([-0.8, 0.1])


def test_noise_floor_drops_a_padded_shell_before_the_slope() -> None:
    edge = 10.0
    radii = np.array([0.5, 1.0, 1.5, 2.5, 3.0, 3.5])
    values = np.exp(-radii)
    values[-1] = 1e-18

    clean = tail_partition(radii, values, edge, noise_floor=NOISE_FLOOR)
    raw = tail_partition(radii, values, edge)

    assert NOISE_FLOOR == 1e-10
    assert clean["kappa_second"] == pytest.approx(1.0, abs=1e-6)
    assert raw["kappa_second"] != pytest.approx(clean["kappa_second"], rel=1e-3)


def test_hybrid_fit_recovers_a_power_times_an_exponential() -> None:
    radii = np.linspace(1.0, 4.0, 12)
    values = radii ** (-1.5) * np.exp(-0.3 * radii)

    fitted = exponential_fit(radii, values, half_cell=10.0)

    assert fitted is not None
    assert fitted["hybrid_beta"] == pytest.approx(1.5, abs=1e-4)
    assert fitted["hybrid_kappa"] == pytest.approx(0.3, abs=1e-6)
    assert fitted["hybrid_r2"] == pytest.approx(1.0, abs=1e-6)


def test_oscillating_3d_exponential_tail_keeps_positive_hybrid_kappa() -> None:
    grid = np.arange(1, 55, dtype=float)
    xs, ys, zs = np.meshgrid(
        grid, np.array([0.0, 1.0]), np.array([0.0, 1.0]), indexing="ij"
    )
    radii = np.unique(np.round(np.sqrt(xs**2 + ys**2 + zs**2), 6))
    values = (
        radii ** (-1.5)
        * np.exp(-0.2 * radii)
        * (0.1 + 0.9 * np.abs(np.cos(2.0 * radii)))
    )

    fitted = exponential_fit(radii, values, half_cell=60.0, min_radius=2.0)

    assert fitted is not None
    assert fitted["hybrid_kappa"] > 0.0
    assert fitted["hybrid_kappa"] == pytest.approx(0.2, abs=0.05)
    assert fitted["distance"][-1] > 45.0
    assert min(fitted["amplitude"]) < max(fitted["amplitude"]) * 1e-6
    mask = exponential_window(radii, values, half_cell=60.0, min_radius=2.0)
    assert np.all(radii[mask] >= 2.0)
    assert np.all(radii[mask] <= 0.8 * 60.0)


def test_radial_second_moment_large_coordinate_cancellation_resistance() -> None:
    disp = np.array([[1e9, 1e9 + 1.0]])
    weights = np.array([1.0, 1.0])
    assert radial_second_moment(disp, weights) == pytest.approx(0.25, abs=1e-14)
    # 3D translation invariance
    disp3 = np.array(
        [[1e8, 1e8 + 1.0, 1e8 + 2.0], [-2e8, -2e8, -2e8], [5e7, 5e7 + 1.0, 5e7 - 1.0]]
    )
    w3 = np.array([0.2, 0.5, 0.3])
    shift = np.array([[1e8], [-2e8], [5e7]])
    assert radial_second_moment(disp3, w3) == pytest.approx(
        radial_second_moment(disp3 - shift, w3), rel=1e-14, abs=1e-14
    )


def test_ws_inradius_and_minimum_image_on_sheared_bases() -> None:
    # Sheared 2D basis: equivalent to diag(1.0, 0.5), so shortest lattice vector is 0.5 -> inradius 0.25
    sheared = np.array([[1.0, 6.0], [0.0, 0.5]])
    assert ws_inradius(sheared, (1, 1)) == pytest.approx(0.25, abs=1e-14)
    assert cell_edge(sheared, (1, 1)) == pytest.approx(0.5, abs=1e-14)

    # Unimodular basis invariance on 2D and 3D lattices
    base3 = np.diag([1.2, 0.8, 1.5])
    u3 = np.array([[1, 3, -2], [0, 1, 4], [0, 0, 1]], dtype=float)
    assert ws_inradius(base3 @ u3, (1, 1, 1)) == pytest.approx(
        ws_inradius(base3, (1, 1, 1)), abs=1e-13
    )

    # Minimum-image exactness on sheared basis (requires |m| > 1 in original basis)
    delta = np.array([[0.1, -5.8], [0.9, 1.1]])
    img = minimum_image_vectors(sheared, delta, (1, 1))
    # Brute-force reference over wide integer box [-15, 15]^2
    grid_m = np.stack(
        np.meshgrid(np.arange(-15, 16), np.arange(-15, 16), indexing="ij"), axis=-1
    ).reshape(-1, 2)
    for col in range(delta.shape[1]):
        cand_cart = sheared @ (delta[:, col : col + 1] + grid_m.T)
        ref_min = float(np.min(np.sum(cand_cart**2, axis=0)))
        got_cart = sheared @ img[:, col]
        got_sq = float(np.dot(got_cart, got_cart))
        assert got_sq == pytest.approx(ref_min, abs=1e-14)

    # Equal-distance tie preserves centered image
    tie_delta = np.array([[0.5], [0.0]])
    tie_img = minimum_image_vectors(np.eye(2), tie_delta, (1, 1))
    assert tie_img[:, 0] == pytest.approx([0.5, 0.0])


def test_exponential_fit_rank_deficient_windows_emit_no_warnings(
    recwarn: pytest.WarningsRecorder,
) -> None:
    # Single unique radius in fit window -> no linear/hybrid fit, zero warnings
    radii_one = np.array([1.0, 2.0, 2.0, 2.0, 2.0])
    vals_one = np.array([1.0, 0.4, 0.35, 0.3, 0.25])
    fit_one = exponential_fit(radii_one, vals_one, half_cell=5.0)
    assert fit_one is not None
    assert "xi" not in fit_one
    assert "fit_slope" not in fit_one
    assert len(recwarn) == 0

    # Two unique radii in fit window -> linear/power identifiable, 3-parameter hybrid is None, zero warnings
    radii_two = np.array([1.0, 2.0, 2.0, 3.0, 3.0])
    vals_two = np.exp(-0.5 * radii_two)
    fit_two = exponential_fit(radii_two, vals_two, half_cell=5.0)
    assert fit_two is not None
    assert fit_two["xi"] == pytest.approx(2.0, abs=1e-4)
    assert fit_two["hybrid_beta"] is None
    assert fit_two["hybrid_kappa"] is None
    assert len(recwarn) == 0


def test_directional_period_sheared_and_extreme_scales() -> None:
    # Sheared 2D basis equivalent to diag(1.0, 0.5)
    sheared_2d = np.array([[1.0, 6.0], [0.0, 0.5]])
    assert directional_period(sheared_2d, (1, 1), np.array([1.0, 0.0])) == pytest.approx(
        1.0, rel=1e-12, abs=1e-12
    )
    assert directional_period(sheared_2d, (1, 1), np.array([0.0, 1.0])) == pytest.approx(
        0.5, rel=1e-12, abs=1e-12
    )

    # Anisotropic 3D cell with unimodular shear and extreme scales
    base_3d = np.diag([1.2, 0.8, 1.5])
    u3 = np.array([[1, 2, -1], [0, 1, 3], [0, 0, 1]], dtype=float)
    sheared_3d = base_3d @ u3
    assert directional_period(
        sheared_3d, (1, 1, 1), np.array([0.0, 1.0, 0.0])
    ) == pytest.approx(
        directional_period(base_3d, (1, 1, 1), np.array([0.0, 1.0, 0.0])),
        rel=1e-12,
    )
    for scale in (1e-150, 1e150):
        got = directional_period(
            scale * base_3d, (2, 3, 4), np.array([1.0, 0.0, 0.0])
        )
        assert got == pytest.approx(2.4 * scale, rel=1e-12)

    # Extreme aspect ratio must complete cleanly in O(1) memory without enumerating a huge box.
    aniso = np.diag([1.0, 1.0, 10000.0])
    assert directional_period(aniso, (1, 1, 1), np.array([0.0, 0.0, 1.0])) == pytest.approx(
        10000.0, rel=1e-12
    )


def test_minimum_image_large_batch_matches_single_point_cvp() -> None:
    from qten.geometries._lattice_reduce import closest_lattice_shifts

    rng = np.random.default_rng(7)
    half = 0.5
    fcc = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    u3 = np.array([[1, 1, -1], [0, 1, 2], [0, 0, 1]], dtype=float)
    basis = fcc @ u3
    shape = (4, 4, 4)
    delta = rng.uniform(-5.0, 5.0, size=(3, 250))
    # Include exact ties with the origin shift.
    delta[:, 0] = np.array([2.0, 0.0, 0.0])
    delta[:, 1] = np.array([-2.0, 2.0, 0.0])

    got = minimum_image_vectors(basis, delta, shape)
    supercell = basis @ np.diag(np.asarray(shape, dtype=float))
    targets = basis @ delta
    for col in range(delta.shape[1]):
        ref_shift = closest_lattice_shifts(
            supercell, targets[:, col : col + 1], prefer_zero_tie=True
        )
        ref = delta[:, col] + np.asarray(shape, dtype=float) * ref_shift[:, 0]
        assert got[:, col] == pytest.approx(ref, abs=1e-12)

