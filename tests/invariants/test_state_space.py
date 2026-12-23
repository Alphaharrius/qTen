"""Metamorphic invariants for StateSpace, MomentumSpace, and symbolic permutations."""

from __future__ import annotations

from collections import OrderedDict
import itertools

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational
import torch

from qten.geometries import Lattice, Momentum, PeriodicBoundary
from qten.linalg.tensors import Tensor
from qten.phys.spin import Spin
from qten.symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumSpace,
    U1Basis,
    brillouin_zone,
    embedding_order,
    permutation_order,
    same_rays,
)


def _recip_1d(period: int = 4):
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[period]])),
        unit_cell={"A": ImmutableDenseMatrix([[0]])},
    )
    return lat.dual


def test_momentum_space_raw_path_coordinates_preserve_bijection() -> None:
    recip = _recip_1d(4)
    k_neg = Momentum(rep=ImmutableDenseMatrix([-Rational(1, 2)]), space=recip)
    k_zero = Momentum(rep=ImmutableDenseMatrix([sy.Integer(0)]), space=recip)
    k_pos = Momentum(rep=ImmutableDenseMatrix([Rational(1, 2)]), space=recip)
    k_one = Momentum(rep=ImmutableDenseMatrix([sy.Integer(1)]), space=recip)

    ms_neg = MomentumSpace(structure=OrderedDict([(k_neg, 0)]))
    ms_pos = MomentumSpace(structure=OrderedDict([(k_pos, 0)]))
    assert ms_neg != ms_pos
    assert not same_rays(ms_neg, ms_pos)

    ms_path = MomentumSpace(
        structure=OrderedDict([(k_neg, 0), (k_zero, 1), (k_pos, 2)])
    )
    ms_reordered = MomentumSpace(
        structure=OrderedDict([(k_zero, 0), (k_pos, 1), (k_neg, 2)])
    )
    assert permutation_order(ms_path, ms_path) == (0, 1, 2)
    assert permutation_order(ms_path, ms_reordered) == (1, 2, 0)
    assert permutation_order(ms_reordered, ms_path) == (2, 0, 1)

    t = Tensor(data=torch.tensor([2.0, 3.0, 7.0], dtype=torch.float64), dims=(ms_path,))
    t_aligned = t.align(0, ms_reordered)
    assert torch.allclose(
        t_aligned.data, torch.tensor([3.0, 7.0, 2.0], dtype=torch.float64), atol=0.0
    )
    assert torch.allclose(t_aligned.align(0, ms_path).data, t.data, atol=0.0)

    ms_01 = MomentumSpace(structure=OrderedDict([(k_zero, 0), (k_one, 1)]))
    ms_0 = MomentumSpace(structure=OrderedDict([(k_zero, 0)]))
    assert not same_rays(ms_01, ms_0)
    assert permutation_order(ms_01, ms_01) == (0, 1)


def test_momentum_space_rational_grid_duplicates_and_large_coprime_combine() -> None:
    recip = _recip_1d(4)
    with pytest.raises(ValueError, match="Duplicate"):
        MomentumSpace.from_rational_grid(
            recip, np.array([[0], [4]], dtype=np.int64), (4,)
        )

    d1, d2 = 46341, 46342
    ms1 = MomentumSpace.from_rational_grid(
        recip, np.array([[0], [d1 - 1]], dtype=np.int64), (d1,)
    )
    ms2 = MomentumSpace.from_rational_grid(
        recip, np.array([[0], [1]], dtype=np.int64), (d2,)
    )
    combined = ms1 | ms2
    coords = combined.fractional_coords()[:, 0]
    assert np.all(coords >= 0.0)
    assert np.all(coords < 1.0)
    assert float(coords[1]) == pytest.approx((d1 - 1) / d1, rel=1e-12, abs=1e-12)
    assert float(coords[2]) == pytest.approx(1.0 / d2, rel=1e-12, abs=1e-12)


def test_state_space_permutation_group_axioms() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [Rational(1, 2)]]),
        },
    )
    k_bz = brillouin_zone(lat.dual)
    orb_elems = [
        U1Basis.new(lat.at("A"), Spin.up),
        U1Basis.new(lat.at("A"), Spin.down),
        U1Basis.new(lat.at("B"), Spin.up),
        U1Basis.new(lat.at("B"), Spin.down),
    ]
    orb = HilbertSpace.new(orb_elems)
    idx = IndexSpace.linear(4)

    spaces: list[tuple[object, object]] = [
        (k_bz, k_bz[[2, 0, 3, 1]]),
        (
            orb,
            HilbertSpace.new([orb_elems[2], orb_elems[0], orb_elems[3], orb_elems[1]]),
        ),
        (idx, IndexSpace(OrderedDict([(2, 0), (0, 1), (3, 2), (1, 3)]))),
    ]
    for s_space, t_space in spaces:
        n = s_space.dim  # type: ignore[attr-defined]
        assert permutation_order(s_space, s_space) == tuple(range(n))  # type: ignore[arg-type]
        p_st = permutation_order(s_space, t_space)  # type: ignore[arg-type]
        p_ts = permutation_order(t_space, s_space)  # type: ignore[arg-type]
        assert sorted(p_st) == list(range(n))
        assert tuple(p_st[i] for i in p_ts) == tuple(range(n))
        assert tuple(p_ts[i] for i in p_st) == tuple(range(n))
        assert embedding_order(t_space, s_space) == p_st  # type: ignore[arg-type]

        vec = Tensor(
            data=torch.arange(n, dtype=torch.float64) + 1.5,
            dims=(s_space,),  # type: ignore[arg-type]
        )
        roundtrip = vec.align(0, t_space).align(0, s_space)  # type: ignore[arg-type]
        assert torch.allclose(roundtrip.data, vec.data, atol=0.0)


def test_momentum_space_all_permutations_of_raw_band_path() -> None:
    recip = _recip_1d(4)
    pts = [
        Momentum(rep=ImmutableDenseMatrix([-Rational(1, 2)]), space=recip),
        Momentum(rep=ImmutableDenseMatrix([sy.Integer(0)]), space=recip),
        Momentum(rep=ImmutableDenseMatrix([Rational(1, 2)]), space=recip),
        Momentum(rep=ImmutableDenseMatrix([sy.Integer(1)]), space=recip),
    ]
    base = MomentumSpace(structure=OrderedDict((p, i) for i, p in enumerate(pts)))
    data = torch.tensor([11.0, 22.0, 33.0, 44.0], dtype=torch.float64)
    t_base = Tensor(data=data, dims=(base,))
    for perm in itertools.permutations(range(4)):
        target = MomentumSpace(
            structure=OrderedDict((pts[idx], pos) for pos, idx in enumerate(perm))
        )
        assert same_rays(base, target)
        t_perm = t_base.align(0, target)
        expected = data[list(perm)]
        assert torch.allclose(t_perm.data, expected, atol=0.0)
        assert torch.allclose(t_perm.align(0, base).data, data, atol=0.0)
