"""Cubic BZ interpolation must stay periodic across the zone corner."""

from collections import OrderedDict

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice, Momentum
from qten.symbolics.state_space import BzPath, MomentumSpace, brillouin_zone
from qten_plots._utils import fourier_path_hamiltonian, interpolate_path_on_grid


def test_cubic_interpolation_matches_across_the_zone_boundary():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1.0]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(8)),
    )
    grid = brillouin_zone(lattice.dual)
    samples = list(grid)
    data = np.array(
        [
            [np.cos(2.0 * np.pi * (float(momentum.rep[0, 0]) % 1.0))]
            for momentum in samples
        ]
    )
    recip = samples[0].space
    fractions = np.linspace(0.0, 1.0, 81, endpoint=False)
    momenta = [
        Momentum(
            rep=ImmutableDenseMatrix(
                [sy.Rational(float(frac)).limit_denominator(10**6)]
            ),
            space=recip,
        )
        for frac in fractions
    ]
    path = BzPath(
        k_space=MomentumSpace(
            structure=OrderedDict(
                (momentum, index) for index, momentum in enumerate(momenta)
            )
        ),
        labels=("0", "1"),
        waypoint_indices=(0, len(fractions) - 1),
        path_order=tuple(range(len(fractions))),
        path_positions=tuple(float(frac) for frac in fractions),
    )

    interpolated = interpolate_path_on_grid(path, grid, data)[:, 0]
    expected = np.cos(2.0 * np.pi * fractions)
    assert np.max(np.abs(interpolated)) < 1.05
    assert np.max(np.abs(interpolated - expected)) < 0.05
    # The samples just inside either side of Γ must agree with each other.
    assert interpolated[1] == pytest.approx(interpolated[-1], abs=0.02)


def test_fourier_path_reproduces_a_band_limited_hamiltonian():
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4, 4)),
    )
    grid = brillouin_zone(lattice.dual)
    samples = list(grid)
    data = []
    for momentum in samples:
        frac = np.array(momentum.rep, dtype=float).flatten() % 1.0
        cosine = np.cos(2.0 * np.pi * frac[0])
        sine = np.sin(2.0 * np.pi * frac[1])
        data.append([[cosine, sine], [sine, -cosine]])
    recip = samples[0].space
    fractions = (
        (0.0, 0.0, 0.0),
        (0.25, 0.5, 0.75),
        (0.125, 0.3, 0.5),
    )
    momenta = [
        Momentum(
            rep=ImmutableDenseMatrix(
                [sy.Rational(float(value)).limit_denominator(10**6) for value in point]
            ),
            space=recip,
        )
        for point in fractions
    ]
    path = BzPath(
        k_space=MomentumSpace(
            structure=OrderedDict(
                (momentum, index) for index, momentum in enumerate(momenta)
            )
        ),
        labels=("G", "M", "off"),
        waypoint_indices=(0, 1, 2),
        path_order=tuple(range(len(fractions))),
        path_positions=tuple(float(index) for index in range(len(fractions))),
    )

    synthesized = fourier_path_hamiltonian(
        path, grid, np.array(data, dtype=np.complex128)
    )
    for point, matrix in zip(
        fractions, synthesized.detach().cpu().numpy(), strict=True
    ):
        cosine = np.cos(2.0 * np.pi * point[0])
        sine = np.sin(2.0 * np.pi * point[1])
        expected = np.array([[cosine, sine], [sine, -cosine]], dtype=np.complex128)
        assert np.allclose(matrix, expected, atol=1e-8)
