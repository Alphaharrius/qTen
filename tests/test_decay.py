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
