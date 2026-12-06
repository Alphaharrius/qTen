"""Lazy rational MomentumSpace versus the eager SymPy path."""

from __future__ import annotations

import os
import pickle
import time
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice, Momentum, ReciprocalLattice
from qten.symbolics.state_space import (
    MomentumSpace,
    brillouin_zone,
    embedding_order,
    permutation_order,
)


def _lattice(
    periods: tuple[int, ...], boundary: ImmutableDenseMatrix | None = None
) -> Lattice:
    dimension = len(periods)
    basis = ImmutableDenseMatrix.eye(dimension)
    if boundary is None:
        boundary = ImmutableDenseMatrix.diag(*periods)
    return Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(boundary),
        unit_cell={"a": ImmutableDenseMatrix([0] * dimension)},
    )


def _eager_from_cartes(reciprocal: ReciprocalLattice) -> MomentumSpace:
    elements = reciprocal.cartes()
    return MomentumSpace(
        structure=OrderedDict(
            (momentum, index) for index, momentum in enumerate(elements)
        )
    )


def test_lazy_brillouin_zone_matches_eager_cartes_and_hash() -> None:
    lattice = _lattice((4, 3))
    lazy = brillouin_zone(lattice.dual)
    eager = _eager_from_cartes(lattice.dual)
    assert lazy.__dict__.get("_lazy") is not None
    assert eager.__dict__.get("_lazy") is None
    assert lazy == eager
    assert lazy.same_rays(eager)
    assert hash(lazy) == hash(eager)
    table = {lazy: "mesh"}
    assert table[eager] == "mesh"

    @lru_cache(maxsize=8)
    def _dim(space: MomentumSpace) -> int:
        return space.dim

    assert _dim(lazy) == _dim(eager) == 12
    assert _dim.cache_info().hits == 1
    assert permutation_order(lazy, eager) == tuple(range(12))
    assert embedding_order(eager[::-1], lazy) == permutation_order(lazy, eager[::-1])
    assert np.allclose(lazy.fractional_coords(), eager.fractional_coords())


def test_cross_denominator_reduction_matches_order_and_algebra() -> None:
    lattice = _lattice((4, 4))
    reciprocal = lattice.dual
    half = MomentumSpace.from_rational_grid(
        reciprocal, np.array([[1, 0], [0, 1]], dtype=np.int32), (2, 2)
    )
    quarters = MomentumSpace.from_rational_grid(
        reciprocal, np.array([[2, 0], [0, 2], [1, 1]], dtype=np.int32), (4, 4)
    )
    assert half[0] == quarters[0]
    assert half == MomentumSpace(
        structure=OrderedDict((momentum, index) for index, momentum in enumerate(half))
    )
    assert half == quarters[:2]
    assert half.same_rays(quarters[:2][::-1])
    assert half != quarters[:2][::-1]
    assert hash(half[0:1]) == hash(quarters[0:1])
    assert embedding_order(half[0:1], quarters) == (0,)
    assert permutation_order(quarters, half[1:2]) == (1,)

    union = half | quarters
    assert union.__dict__.get("_lazy") is not None
    assert union.dim == 3
    assert union.same_rays(quarters)
    assert (quarters - half).dim == 1
    assert (half & quarters).same_rays(half)


def test_irrational_and_nondiagonal_meshes_stay_eager() -> None:
    lattice = _lattice((4, 4))
    reciprocal = lattice.dual
    irrational = Momentum(
        rep=ImmutableDenseMatrix([sy.sqrt(2) / 2, sy.Integer(0)]),
        space=reciprocal,
    )
    eager = MomentumSpace(structure=OrderedDict([(irrational, 0)]))
    again = MomentumSpace(structure=OrderedDict([(irrational, 0)]))
    assert eager.__dict__.get("_lazy") is None
    assert eager == again
    assert hash(eager) == hash(again)
    assert eager.same_rays(again)

    skewed = _lattice((4, 4), ImmutableDenseMatrix([[2, 1], [0, 2]]))
    zone = brillouin_zone(skewed.dual)
    assert zone.__dict__.get("_lazy") is None
    assert zone == _eager_from_cartes(skewed.dual)
    assert zone.dim == len(tuple(skewed.dual.cartes()))


def test_forbid_flag_keeps_rational_operations_unmaterialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lattice = _lattice((5, 7))
    space = brillouin_zone(lattice.dual)
    coords = space.fractional_coords()
    assert coords.shape == (35, 2)
    assert space.extract(ReciprocalLattice) is lattice.dual
    assert space.extract(Lattice) is lattice
    assert isinstance(space[3], Momentum)
    window = space[1:4]
    picked = space[[0, 4, 2]]
    assert isinstance(window, MomentumSpace) and isinstance(picked, MomentumSpace)
    assert space == pickle.loads(pickle.dumps(space))
    assert hash(space) == hash(pickle.loads(pickle.dumps(space)))
    assert space.same_rays(space[::-1])
    assert embedding_order(window, space) == (1, 2, 3)
    assert permutation_order(space, picked) == (0, 4, 2)
    blob = pickle.dumps(space)
    assert b"_materialized_structure" not in blob
    restored = pickle.loads(blob)
    assert restored == space
    assert "_materialized_structure" not in space.__dict__
    assert "_materialized_structure" not in restored.__dict__
    with pytest.raises(RuntimeError, match="MomentumSpace materialization forbidden"):
        _ = space.structure
    assert os.environ["QTEN_FORBID_MOMENTUM_MATERIALIZE"] == "1"


def test_lazy_pickle_round_trip_and_legacy_eager_state() -> None:
    lattice = _lattice((4, 2))
    lazy = brillouin_zone(lattice.dual)
    restored = pickle.loads(pickle.dumps(lazy))
    assert restored == lazy
    assert restored.__dict__.get("_lazy") is not None
    assert restored.fractional_coords().shape == (8, 2)

    eager = _eager_from_cartes(lattice.dual)
    legacy = MomentumSpace.__new__(MomentumSpace)
    legacy.__setstate__(eager.__getstate__())
    assert legacy == eager
    assert legacy.__dict__.get("_lazy") is None


def test_rational_grid_96_cubed_stays_compact() -> None:
    brillouin_zone.cache_clear()
    lattice = _lattice((96, 96, 96))
    started = time.perf_counter()
    space = brillouin_zone(lattice.dual)
    build_s = time.perf_counter() - started
    numerators = space.__dict__["_lazy"].numerators
    assert numerators.shape == (96**3, 3)
    assert numerators.dtype == np.int32
    assert int(numerators.nbytes) == 96**3 * 3 * 4
    started = time.perf_counter()
    coords = space.fractional_coords()
    coords_s = time.perf_counter() - started
    assert coords.shape == (96**3, 3)
    assert coords.flags.writeable is False
    started = time.perf_counter()
    digest = hash(space)
    hash_s = time.perf_counter() - started
    assert isinstance(digest, int)
    blob = pickle.dumps(space)
    print(
        f"96^3 build={build_s:.3f}s numerators={numerators.nbytes} "
        f"coords={coords_s:.3f}s hash={hash_s:.3f}s pickle={len(blob)}"
    )
    assert build_s < 5.0
    assert hash_s < 5.0
    assert len(blob) < 20_000_000
    assert "_materialized_structure" not in space.__dict__
