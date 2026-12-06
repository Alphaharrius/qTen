"""Lazy momentum-block spaces stay on integer indices."""

from collections import OrderedDict
import os
import pickle

import numpy as np
import pytest
import torch
from sympy import ImmutableDenseMatrix

from qten.bands import bandfold, get_band_fold
from qten.linalg import _mb_tensor as mb_tensor
from qten.geometries.basis_transform import BasisTransform
from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice, Offset
from qten.linalg._mb_tensor import MomentumBlockTensor
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import (
    MomentumBlockSpace,
    MomentumSpace,
    brillouin_zone,
    lazy_momentum_block,
    same_rays,
)


def _lattice(period: int, dim: int = 1) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(dim),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*([period] * dim))),
        unit_cell={"r": ImmutableDenseMatrix.zeros(dim, 1)},
    )


def _bands(size: int) -> HilbertSpace:
    return HilbertSpace.new(U1Basis(coef=1, base=(("orb", i),)) for i in range(size))


def _eager_pairs(pairs) -> MomentumBlockSpace:
    return MomentumBlockSpace(
        structure=OrderedDict((pair, index) for index, pair in enumerate(pairs))
    )


def _lazy_pairs(left: MomentumSpace, right: MomentumSpace, pairs) -> MomentumBlockSpace:
    left_idx = [left.structure[pair[0]] for pair in pairs]
    right_idx = [right.structure[pair[1]] for pair in pairs]
    return MomentumBlockSpace.from_indexed_pairs(
        left,
        right,
        np.asarray(left_idx, dtype=np.int32),
        np.asarray(right_idx, dtype=np.int32),
    )


def test_lazy_block_matches_eager_algebra_and_pickle():
    coarse = brillouin_zone(_lattice(2).dual)
    fine = brillouin_zone(_lattice(4).dual)
    pairs = ((coarse[0], fine[0]), (coarse[1], fine[2]))
    eager = _eager_pairs(pairs)
    lazy = _lazy_pairs(coarse, fine, pairs)

    assert lazy == eager
    assert hash(lazy) == hash(eager)
    assert same_rays(lazy, eager)
    assert lazy.transposed() == eager.transposed()
    assert lazy.left() == eager.left()
    assert lazy.right() == eager.right()
    assert isinstance(lazy.left(), MomentumSpace)
    assert "_materialized_structure" not in lazy.left().__dict__
    assert lazy[:1] == _eager_pairs((pairs[0],))
    assert same_rays(lazy[::-1], eager)
    assert lazy[::-1] != eager

    restored = pickle.loads(pickle.dumps(lazy))
    assert restored == eager
    assert isinstance(lazy_momentum_block(restored), type(lazy_momentum_block(lazy)))
    assert "_materialized_structure" not in restored.__dict__

    legacy = MomentumBlockSpace.__new__(MomentumBlockSpace)
    legacy.__setstate__(
        {"structure": OrderedDict((pair, index) for index, pair in enumerate(pairs))}
    )
    assert legacy == eager
    assert pickle.loads(pickle.dumps(eager)) == lazy

    with pytest.raises(ValueError, match="duplicate"):
        MomentumBlockSpace.from_indexed_pairs(
            coarse, fine, np.asarray([0, 0]), np.asarray([0, 0])
        )


def test_lazy_block_products_match_eager_products():
    k_space = brillouin_zone(_lattice(2).dual)
    k0, k1 = k_space.elements()
    left_band = _bands(2)
    mid_band = _bands(2)
    right_band = _bands(2)
    dense = Tensor(
        data=torch.tensor(
            [[[1.0, 2.0], [3.0, 0.0]], [[0.0, 1.0], [4.0, 5.0]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, mid_band, right_band),
    )
    fold_pairs = ((k0, k1), (k1, k0))
    eager_fold = _eager_pairs(fold_pairs)
    lazy_fold = _lazy_pairs(k_space, k_space, fold_pairs)
    eager_block = MomentumBlockTensor(
        data=torch.tensor(
            [[[1.0, 0.0], [0.0, 2.0]], [[3.0, 1.0], [0.0, 4.0]]],
            dtype=torch.complex128,
        ),
        dims=(eager_fold, left_band, mid_band),
    )
    lazy_block = MomentumBlockTensor(
        data=eager_block.data.clone(),
        dims=(lazy_fold, left_band, mid_band),
    )

    eager_right = eager_block @ dense
    lazy_right = lazy_block @ dense
    assert torch.allclose(lazy_right.data, eager_right.data)
    assert lazy_right.dims[0] == eager_right.dims[0]

    column = Tensor(
        data=torch.tensor(
            [[[1.0, 0.0], [2.0, 3.0]], [[4.0, 5.0], [0.0, 6.0]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, left_band, mid_band),
    )
    eager_left = column @ eager_block.transpose(1, 2)
    lazy_left = column @ lazy_block.transpose(1, 2)
    assert torch.allclose(lazy_left.data, eager_left.data)
    assert lazy_left.dims[0] == eager_left.dims[0]

    many_left = ((k0, k0), (k0, k1))
    many_right = ((k0, k1), (k1, k1))
    eager_many = _block(many_left, left_band, mid_band) @ _block(
        many_right, mid_band, right_band
    )
    lazy_many = _block(many_left, left_band, mid_band, lazy=True) @ _block(
        many_right, mid_band, right_band, lazy=True
    )
    assert torch.allclose(lazy_many.data, eager_many.data)
    assert lazy_many.dims[0] == eager_many.dims[0]
    assert isinstance(lazy_momentum_block(lazy_many.dims[0]), object)

    diagonal_right = ((k0, k0), (k1, k0))
    eager_diag = _block(many_left, left_band, mid_band) @ _block(
        diagonal_right, mid_band, right_band
    )
    lazy_diag = _block(many_left, left_band, mid_band, lazy=True) @ _block(
        diagonal_right, mid_band, right_band, lazy=True
    )
    assert torch.allclose(lazy_diag.data, eager_diag.data)
    assert lazy_diag.dims[0] == eager_diag.dims[0]
    assert isinstance(lazy_diag.dims[0], MomentumSpace)
    assert "_materialized_structure" not in lazy_diag.dims[0].__dict__

    spread_right = ((k0, k1), (k0, k0))
    eager_spread = _block(((k0, k0),), left_band, mid_band) @ _block(
        spread_right, mid_band, right_band
    )
    lazy_spread = _block(((k0, k0),), left_band, mid_band, lazy=True) @ _block(
        spread_right, mid_band, right_band, lazy=True
    )
    assert torch.allclose(lazy_spread.data, eager_spread.data)
    assert lazy_spread.dims[0] == eager_spread.dims[0]
    assert isinstance(lazy_spread.dims[0], MomentumBlockSpace)


def _block(pairs, left_band, right_band, *, lazy: bool = False) -> MomentumBlockTensor:
    space = pairs[0][0].space
    # Momenta from one reciprocal lattice share that lattice; use their mesh.
    mesh = brillouin_zone(space)
    values = torch.arange(
        len(pairs) * left_band.dim * right_band.dim, dtype=torch.float64
    ).to(torch.complex128)
    data = values.reshape(len(pairs), left_band.dim, right_band.dim)
    pair_space = _lazy_pairs(mesh, mesh, pairs) if lazy else _eager_pairs(pairs)
    return MomentumBlockTensor(data=data, dims=(pair_space, left_band, right_band))


def test_chunked_pair_product_matches_the_single_matmul(monkeypatch):
    k_space = brillouin_zone(_lattice(2).dual)
    k0, k1 = k_space.elements()
    band = _bands(2)
    pairs = ((k0, k0), (k0, k1))
    other = ((k0, k1), (k1, k1))
    eager = _block(pairs, band, band) @ _block(other, band, band)
    monkeypatch.setattr(mb_tensor, "_PAIR_PRODUCT_CHUNK_BYTES", 1)
    chunked = _block(pairs, band, band) @ _block(other, band, band)
    assert torch.allclose(chunked.data, eager.data)
    assert chunked.dims[0] == eager.dims[0]


def test_forbid_flag_keeps_bandfold_and_products_unmaterialized(monkeypatch):
    lattice = _lattice(3, dim=3)
    k_space = brillouin_zone(lattice.dual)
    origin = Offset(rep=ImmutableDenseMatrix.zeros(3, 1), space=lattice)
    bands = HilbertSpace.new([U1Basis(coef=1, base=(origin, "s"))])
    tensor = Tensor(
        data=torch.ones((k_space.dim, 1, 1), dtype=torch.complex128),
        dims=(k_space, bands, bands),
    )
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    fold = get_band_fold(BasisTransform(3 * ImmutableDenseMatrix.eye(3)), tensor)
    folded = bandfold(BasisTransform(3 * ImmutableDenseMatrix.eye(3)), tensor)
    block = lazy_momentum_block(fold.dims[0])
    assert block is not None
    assert folded.dims[0].dim == 1
    assert folded.dims[1].dim == 27
    for space in (
        k_space,
        fold.dims[0],
        block.left_space,
        block.right_space,
        folded.dims[0],
    ):
        assert "_materialized_structure" not in space.__dict__
        with pytest.raises(RuntimeError, match="materialization forbidden"):
            space.structure

    left_idx = np.asarray([0, 1, 0], dtype=np.int32)
    right_idx = np.asarray([1, 0, 0], dtype=np.int32)
    pairs = MomentumBlockSpace.from_indexed_pairs(k_space, k_space, left_idx, right_idx)
    band = _bands(2)
    block_tensor = MomentumBlockTensor(
        data=torch.arange(12, dtype=torch.float64)
        .to(torch.complex128)
        .reshape(3, 2, 2),
        dims=(pairs, band, band),
    )
    dense = Tensor(
        data=torch.arange(k_space.dim * 4, dtype=torch.float64)
        .to(torch.complex128)
        .reshape(k_space.dim, 2, 2),
        dims=(k_space, band, band),
    )
    right = block_tensor @ dense
    left = dense @ block_tensor.transpose(1, 2)
    joined = block_tensor @ block_tensor.transpose(1, 2)
    assert right.dims[0] == pairs
    assert left.data.shape[0] == pairs.dim
    assert joined.data.shape[0] >= 1
    assert "_materialized_structure" not in pairs.__dict__
    assert "_materialized_structure" not in k_space.__dict__
    assert os.environ["QTEN_FORBID_MOMENTUM_MATERIALIZE"] == "1"
