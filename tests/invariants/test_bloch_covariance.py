"""Metamorphic invariants for Bloch covariance, unfolding, and spinless representations."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational
import torch

from qten.bands.sampling import upsample
from qten.bands.transform import (
    MomentumBlockTensor,
    bandfold,
    bandunfold,
    get_band_transform,
)
from qten.geometries import (
    AffineSpace,
    BasisTransform,
    Lattice,
    Momentum,
    Offset,
    PeriodicBoundary,
)
from qten.geometries.fourier import fourier_restrict_columns, fourier_sandwich
from qten.linalg.tensors import Tensor
from qten.phys.spin import Spin
from qten.pointgroups import (
    PointGroupBasis,
    PointGroupElement,
    PointGroupOpr,
    pointgroup,
)
from qten.symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    U1Basis,
    brillouin_zone,
)


def test_spinless_bloch_transform_off_grid_inversion_phase() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[1]])),
        unit_cell={
            "A": ImmutableDenseMatrix([[Rational(1, 4)]]),
            "B": ImmutableDenseMatrix([[Rational(3, 4)]]),
        },
    )
    space = HilbertSpace.new([U1Basis.new(lat.at("A")), U1Basis.new(lat.at("B"))])
    k_off = MomentumSpace(
        structure=OrderedDict(
            [
                (
                    Momentum(
                        rep=ImmutableDenseMatrix([[Rational(1, 4)]]), space=lat.dual
                    ),
                    0,
                )
            ]
        )
    )
    x = sy.Symbol("x")
    inv_elem = PointGroupElement(
        irrep=ImmutableDenseMatrix([[-1]]),
        axes=(x,),
        rotation3=ImmutableDenseMatrix.diag(-1, -1, -1),
    )
    inv_opr = PointGroupOpr.seitz(
        inv_elem, Offset(rep=ImmutableDenseMatrix([[0]]), space=AffineSpace(lat.basis))
    )
    transform = get_band_transform(inv_opr, k_off, space)
    expected = torch.tensor([[0.0, -1.0j], [-1.0j, 0.0]], dtype=torch.complex128)
    assert torch.allclose(transform.data[0], expected, atol=1e-13)


def test_spinless_bloch_transform_supports_2d_multidim_point_group_basis() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1, Rational(1, 2)], [0, sy.sqrt(3) / 2]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(3, 3)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    g3m = pointgroup("3m", plane="xy")
    c3 = next(e for e in g3m.elements() if e.group_order() == 3)
    c3_opr = PointGroupOpr.seitz(
        c3, Offset(rep=ImmutableDenseMatrix([[0], [0]]), space=AffineSpace(lat.basis))
    )
    x, y = g3m.axes
    px = PointGroupBasis(
        expr=x, axes=(x, y), order=1, rep=ImmutableDenseMatrix([[1], [0]])
    )
    py = PointGroupBasis(
        expr=y, axes=(x, y), order=1, rep=ImmutableDenseMatrix([[0], [1]])
    )
    space = HilbertSpace.new(
        [U1Basis.new(lat.at("A"), px), U1Basis.new(lat.at("A"), py)]
    )
    k_space = brillouin_zone(lat.dual)
    transform = get_band_transform(c3_opr, k_space, space)
    # Must be unitary at every k and satisfy D(C3)^3 = I at Gamma
    eye2 = torch.eye(2, dtype=torch.complex128)
    for k_idx in range(k_space.dim):
        blk = transform.data[k_idx]
        assert torch.allclose(blk.mH @ blk, eye2, atol=1e-12)
    gamma_blk = transform.data[0]
    assert torch.allclose(gamma_blk @ gamma_blk @ gamma_blk, eye2, atol=1e-12)


def test_bandunfold_is_invariant_under_square_row_column_permutation() -> None:
    prim = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[4]])),
        unit_cell={"A": ImmutableDenseMatrix([[0]])},
    )
    k_prim = brillouin_zone(prim.dual)
    orb_prim = HilbertSpace.new([U1Basis.new(prim.at("A"))])
    vals = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.complex128).reshape(4, 1, 1)
    h_prim = Tensor(data=vals, dims=(k_prim, orb_prim, orb_prim))

    fold_t = BasisTransform(ImmutableDenseMatrix([[2]]))
    folded = bandfold(fold_t, h_prim)
    unfolded_ref = bandunfold(fold_t.inv(), folded)
    assert torch.allclose(
        unfolded_ref.align_all(h_prim.dims).data, h_prim.data, atol=1e-12
    )

    row_elems = list(folded.dims[1].elements())
    perm_row = HilbertSpace.new(list(reversed(row_elems)))
    folded_row_perm = folded.align(1, perm_row)
    folded_col_perm = folded.align(2, perm_row)

    for variant in (folded_row_perm, folded_col_perm):
        unfolded = bandunfold(fold_t.inv(), variant).align_all(h_prim.dims)
        assert torch.allclose(unfolded.data, h_prim.data, atol=1e-12)


def test_fourier_real_complex_closure_and_basis_permutation_covariance() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={
            "A": ImmutableDenseMatrix([[0], [0]]),
            "B": ImmutableDenseMatrix([[Rational(1, 2)], [0]]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    el_a = U1Basis.new(lat.at("A"))
    el_b = U1Basis.new(lat.at("B"))
    orb = HilbertSpace.new([el_a, el_b])
    orb_swap = HilbertSpace.new([el_b, el_a])

    # Real vs complex phase closure in fourier_restrict_columns
    region = HilbertSpace.new([U1Basis.new(s) for s in lat.cartes()])
    w_real = Tensor(
        data=torch.ones((k_space.dim, 2, 1), dtype=torch.float64),
        dims=(k_space, orb, IndexSpace.linear(1)),
    )
    w_cplx = Tensor(data=w_real.data.to(torch.complex128), dims=w_real.dims)
    out_r = fourier_restrict_columns(w_real, region)
    out_c = fourier_restrict_columns(w_cplx, region)
    assert out_r.data.is_complex()
    assert torch.allclose(out_r.data, out_c.data, atol=1e-14)

    # fourier_sandwich row/col permutation covariance
    h_data = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
    for idx in range(k_space.dim):
        h_data[idx] = torch.tensor(
            [[1.0 + idx, 0.5], [0.5, -1.0]], dtype=torch.complex128
        )
    h = Tensor(data=h_data, dims=(k_space, orb, orb))
    f0 = fourier_sandwich(h, region)
    f1 = fourier_sandwich(h.align(2, orb_swap), region)
    f2 = fourier_sandwich(h.align(1, orb_swap), region)
    assert torch.allclose(f1.data, f0.data, atol=1e-13)
    assert torch.allclose(f2.data, f0.data, atol=1e-13)


def test_upsample_never_swaps_distinct_spins_across_sublattices() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[4]])),
        unit_cell={
            "A": ImmutableDenseMatrix([[0]]),
            "B": ImmutableDenseMatrix([[Rational(3, 4)]]),
        },
    )
    k_space = brillouin_zone(lat.dual)

    # Single-orbital-per-sublattice opposite spins MUST NOT be swapped
    orb_single = HilbertSpace.new(
        [U1Basis.new(lat.at("A"), Spin.up), U1Basis.new(lat.at("B"), Spin.down)]
    )
    zeeman_2 = torch.diag(torch.tensor([1.0, -1.0], dtype=torch.complex128))
    h_single = Tensor(
        data=zeeman_2.unsqueeze(0).expand(k_space.dim, -1, -1).clone(),
        dims=(k_space, orb_single, orb_single),
    )
    up_single = upsample(h_single, (3,))
    expected_2 = zeeman_2.unsqueeze(0).expand(up_single.dims[0].dim, -1, -1)
    assert torch.allclose(up_single.data, expected_2, atol=1e-12)

    # Multi-orbital opposite spins (Spin.up only on A, Spin.down only on B) MUST NOT be swapped
    orb_multi = HilbertSpace.new(
        [
            U1Basis.new(lat.at("A"), Spin.up, ("orb", 1)),
            U1Basis.new(lat.at("A"), Spin.up, ("orb", 2)),
            U1Basis.new(lat.at("B"), Spin.down, ("orb", 1)),
            U1Basis.new(lat.at("B"), Spin.down, ("orb", 2)),
        ]
    )
    zeeman_4 = torch.diag(torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.complex128))
    h_multi = Tensor(
        data=zeeman_4.unsqueeze(0).expand(k_space.dim, -1, -1).clone(),
        dims=(k_space, orb_multi, orb_multi),
    )
    up_multi = upsample(h_multi, (3,))
    expected_4 = zeeman_4.unsqueeze(0).expand(up_multi.dims[0].dim, -1, -1)
    assert torch.allclose(up_multi.data, expected_4, atol=1e-12)


def test_lazy_momentum_block_tensor_sliced_shuffled_and_repeated_contraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    k_full = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [U1Basis.new(lat.at("A"), ("m", 0)), U1Basis.new(lat.at("A"), ("m", 1))]
    )
    idx_all = np.arange(k_full.dim, dtype=np.int32)
    mb_space_full = MomentumBlockSpace.from_indexed_pairs(
        k_full, k_full, idx_all, idx_all
    )
    rng = torch.Generator().manual_seed(7)
    mb_data = torch.randn((k_full.dim, 2, 2), generator=rng, dtype=torch.float64).to(
        torch.complex128
    )
    mb_full = MomentumBlockTensor(data=mb_data, dims=(mb_space_full, orb, orb))

    # Sliced lazy MomentumBlockTensor contracted with subset MomentumSpace (shuffled order)
    mb_slice = mb_full[:2]
    k_sub_shuf = k_full[[1, 0]]
    t_sub_data = torch.randn((2, 2, 2), generator=rng, dtype=torch.float64).to(
        torch.complex128
    )
    t_sub = Tensor(data=t_sub_data, dims=(k_sub_shuf, orb, orb))

    left_prod = mb_slice @ t_sub
    right_prod = t_sub @ mb_slice
    # Reference: k0 sits at index 1 of k_sub_shuf, k1 sits at index 0 of k_sub_shuf
    ref_left = torch.stack(
        [mb_data[0] @ t_sub_data[1], mb_data[1] @ t_sub_data[0]], dim=0
    )
    ref_right = torch.stack(
        [t_sub_data[1] @ mb_data[0], t_sub_data[0] @ mb_data[1]], dim=0
    )
    assert torch.allclose(left_prod.data, ref_left, atol=1e-13)
    assert torch.allclose(right_prod.data, ref_right, atol=1e-13)

    # Repeated momentum references in a lazy block space
    mb_rep_space = MomentumBlockSpace.from_indexed_pairs(
        k_full,
        k_full,
        np.array([1, 0, 1], dtype=np.int32),
        np.array([0, 1, 1], dtype=np.int32),
    )
    mb_rep_data = torch.randn((3, 2, 2), generator=rng, dtype=torch.float64).to(
        torch.complex128
    )
    mb_rep = MomentumBlockTensor(data=mb_rep_data, dims=(mb_rep_space, orb, orb))
    rep_left = mb_rep @ t_sub
    rep_right = t_sub @ mb_rep
    assert torch.allclose(
        rep_left.data,
        torch.stack(
            [
                mb_rep_data[0] @ t_sub_data[1],
                mb_rep_data[1] @ t_sub_data[0],
                mb_rep_data[2] @ t_sub_data[0],
            ],
            dim=0,
        ),
        atol=1e-13,
    )
    assert torch.allclose(
        rep_right.data,
        torch.stack(
            [
                t_sub_data[0] @ mb_rep_data[0],
                t_sub_data[1] @ mb_rep_data[1],
                t_sub_data[0] @ mb_rep_data[2],
            ],
            dim=0,
        ),
        atol=1e-13,
    )

    # Genuinely missing momentum must still be rejected
    k_missing = k_full[[0, 3]]
    t_missing = Tensor(data=t_sub_data, dims=(k_missing, orb, orb))
    with pytest.raises(ValueError, match="missing a momentum"):
        _ = mb_slice @ t_missing
    with pytest.raises(ValueError, match="missing a momentum"):
        _ = t_missing @ mb_slice
