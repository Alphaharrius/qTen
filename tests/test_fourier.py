from collections import OrderedDict

import pytest
import torch
import numpy as np
import sympy as sy
from dataclasses import dataclass
from sympy import ImmutableDenseMatrix
from qten.geometries.spatials import AffineSpace, Lattice, Offset, Momentum
from qten.symbolics.state_space import MomentumSpace, brillouin_zone
from qten.symbolics.hilbert_space import U1Basis, HilbertSpace
from qten.geometries.fourier import (
    fourier_apply,
    fourier_kernel,
    fourier_restrict_columns,
    fourier_sandwich,
    fourier_transform,
    prepare_fourier_apply,
    real_space_operator,
    region_restrict,
    region_transfer,
)
from qten.linalg.tensors import Tensor
from qten.symbolics.state_space import IndexSpace
from qten.geometries.boundary import PeriodicBoundary


@dataclass(frozen=True)
class Orb:
    name: str


def _mode(r: Offset, orb: str = "s") -> U1Basis:
    return U1Basis(coef=sy.Integer(1), base=(r, Orb(orb)))


def test_fourier_kernel_1d():
    # 1D Lattice a=1
    basis = ImmutableDenseMatrix([[1]])
    lat = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    recip = lat.dual

    # Define K points: 0, 0.25, 0.5, 0.75 (fractional in reciprocal basis)
    k_reps = [0, 0.25, 0.5, 0.75]
    K = tuple(Momentum(rep=ImmutableDenseMatrix([k]), space=recip) for k in k_reps)

    # Define R offsets: 0, 1, 2, 3 (fractional/integer in lattice basis)
    r_reps = [0, 1, 2, 3]
    R = tuple(Offset(rep=ImmutableDenseMatrix([r]), space=lat) for r in r_reps)

    # Compute Fourier
    ft = fourier_kernel(K, R)

    # Expected: exp(-2pi * i * k * r)
    expected = torch.zeros((4, 4), dtype=torch.complex128)
    for i, k in enumerate(k_reps):
        for j, r in enumerate(r_reps):
            phase = -2j * np.pi * k * r
            expected[i, j] = np.exp(phase)

    assert torch.allclose(ft, expected)

    # Check unitarity
    # The FT matrix F should satisfy F.H @ F = N * I
    N = len(R)
    identity = torch.eye(N, dtype=torch.complex128)
    assert torch.allclose(ft.conj().T @ ft, N * identity)
    assert torch.allclose(ft @ ft.conj().T, N * identity)


def test_fourier_tensor_construction():
    # 1D Lattice
    basis = ImmutableDenseMatrix([[1]])
    lat = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )  # 2 unit cells
    recip = lat.dual

    # k-space: 2 points (0, 0.5)
    k_space = brillouin_zone(recip)
    assert k_space.dim == 2

    # Region space: 2 sites, one at 0, one at 1.
    r0 = Offset(rep=ImmutableDenseMatrix([0]), space=lat)
    r1 = Offset(rep=ImmutableDenseMatrix([1]), space=lat)

    m0 = _mode(r0, "s")
    m1 = _mode(r1, "s")
    region_space = HilbertSpace.new([m0, m1])

    # Bloch space: 1 site at 0 (unit cell)
    b0 = _mode(r0, "s")
    bloch_space = HilbertSpace.new([b0])

    # Compute FT Tensor
    ft_tensor = fourier_transform(k_space, bloch_space, region_space)

    assert ft_tensor.dims == (k_space, bloch_space, region_space)
    data = ft_tensor.data
    assert data.shape == (2, 1, 2)

    # Check values
    # k=0 (rep 0): exp(0)=1 for both r=0 and r=1
    assert torch.allclose(
        data[0, 0, :], torch.tensor([1.0, 1.0], dtype=torch.complex128)
    )

    # k=0.5 (rep 0.5): r=0 -> 1, r=1 -> -1
    assert torch.allclose(
        data[1, 0, :], torch.tensor([1.0, -1.0], dtype=torch.complex128)
    )


def test_fourier_tensor_unitarity():
    # 1D Lattice
    basis = ImmutableDenseMatrix([[1]])
    n_cells = 4
    lat = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(n_cells)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    recip = lat.dual

    # k-space: 4 points
    k_space = brillouin_zone(recip)
    assert k_space.dim == n_cells

    # Region space: 4 sites, one at 0, 1, 2, 3.
    # This is a system with 4 unit cells, and one site per cell.
    # The region is the whole crystal.
    region_modes = []
    for i in range(n_cells):
        r = Offset(rep=ImmutableDenseMatrix([i]), space=lat.affine)
        m = _mode(r, "s")
        region_modes.append(m)
    region_space = HilbertSpace.new(region_modes)
    assert region_space.dim == n_cells

    # Bloch space: 1 site at 0 (defines the unit cell for Bloch states)
    r0 = Offset(rep=ImmutableDenseMatrix([0]), space=lat.affine)
    b0 = _mode(r0, "s")
    bloch_space = HilbertSpace.new([b0])
    assert bloch_space.dim == 1

    # Compute FT Tensor
    ft_tensor = fourier_transform(k_space, bloch_space, region_space)

    # The FT tensor reshaped into a matrix should be unitary up to a factor.
    K, B, R = ft_tensor.data.shape
    U_matrix = ft_tensor.data.reshape(K * B, R)

    # The transform from real space to k-space is unnormalized, so U.H @ U = N_cells * I.
    identity = torch.eye(R, dtype=torch.complex128)
    assert torch.allclose(U_matrix.conj().T @ U_matrix, n_cells * identity)
    assert torch.allclose(U_matrix @ U_matrix.conj().T, n_cells * identity)


def test_fourier_transform_matches_internal_irreps():
    # 1D lattice with two cells and two internal orbitals per cell.
    basis = ImmutableDenseMatrix([[1]])
    lat = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    recip = lat.dual
    k_space = brillouin_zone(recip)

    r0 = Offset(rep=ImmutableDenseMatrix([0]), space=lat)
    r1 = Offset(rep=ImmutableDenseMatrix([1]), space=lat)

    # Region has both orbitals in both cells.
    region_space = HilbertSpace.new(
        [_mode(r0, "a"), _mode(r0, "b"), _mode(r1, "a"), _mode(r1, "b")]
    )
    # Bloch has one representative per orbital at fractional offset 0.
    bloch_space = HilbertSpace.new([_mode(r0, "a"), _mode(r0, "b")])

    ft_tensor = fourier_transform(k_space, bloch_space, region_space)
    assert ft_tensor.dims == (k_space, bloch_space, region_space)
    assert ft_tensor.data.shape == (2, 2, 4)

    expected = torch.tensor(
        [
            # k = 0
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
            # k = 0.5
            [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]],
        ],
        dtype=torch.complex128,
    )
    assert torch.allclose(ft_tensor.data, expected)


def test_region_restrict_rejects_invalid_side():
    basis = ImmutableDenseMatrix([[1]])
    lat = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    recip = lat.dual
    k_space = brillouin_zone(recip)

    r0 = Offset(rep=ImmutableDenseMatrix([0]), space=lat)
    r1 = Offset(rep=ImmutableDenseMatrix([1]), space=lat)
    bloch_space = HilbertSpace.new([_mode(r0, "s")])
    region_space = HilbertSpace.new([_mode(r0, "s"), _mode(r1, "s")])
    ft_tensor = fourier_transform(k_space, bloch_space, region_space)

    with pytest.raises(ValueError, match="side must be 'left' or 'right'"):
        region_restrict(ft_tensor, region_space, side="rigth")  # type: ignore[arg-type]


def test_fourier_apply_matches_dense_transform():
    basis = ImmutableDenseMatrix([[1, 0], [0, 1]])
    lat = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 3)),
        unit_cell={
            "a": ImmutableDenseMatrix([0, 0]),
            "b": ImmutableDenseMatrix([sy.Rational(1, 2), 0]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    sites = list(lat.cartes())
    region = HilbertSpace.new([_mode(site, "s") for site in sites])
    bloch = HilbertSpace.new([_mode(lat.at("a"), "s"), _mode(lat.at("b"), "s")])
    columns = IndexSpace.linear(2)
    rng = np.random.default_rng(0)
    values = rng.normal(size=(region.dim, 2)) + 1j * rng.normal(size=(region.dim, 2))
    seeds = Tensor(
        data=torch.tensor(values, dtype=torch.complex128), dims=(region, columns)
    )
    dense = fourier_transform(k_space, bloch, region) @ seeds
    applied = fourier_apply(k_space, bloch, seeds)
    assert applied.dims == dense.dims
    assert torch.allclose(applied.data, dense.data, atol=1e-12, rtol=0.0)


def _square_mesh(periods: tuple[int, int]) -> tuple[Lattice, HilbertSpace]:
    basis = ImmutableDenseMatrix([[1, 0], [0, 1]])
    lattice = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*periods)),
        unit_cell={
            "a": ImmutableDenseMatrix([0, 0]),
            "b": ImmutableDenseMatrix([sy.Rational(1, 2), 0]),
        },
    )
    bloch = HilbertSpace.new([_mode(lattice.at("a"), "s"), _mode(lattice.at("b"), "s")])
    return lattice, bloch


def _operator(k_space: MomentumSpace, bloch: HilbertSpace, seed: int) -> Tensor:
    rng = np.random.default_rng(seed)
    count = int(k_space.dim)
    bands = int(bloch.dim)
    values = rng.normal(size=(count, bands, bands)) + 1j * rng.normal(
        size=(count, bands, bands)
    )
    return Tensor(
        data=torch.tensor(values, dtype=torch.complex128),
        dims=(k_space, bloch, bloch),
    )


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left - right).abs().max())


def _affine_mode(space: AffineSpace, coords: tuple[object, object]) -> U1Basis:
    return _mode(Offset(ImmutableDenseMatrix(list(coords)), space), "s")


def test_sparse_fourier_matches_dense_kernel_on_a_wrapped_ball():
    lattice, _wrapped_bloch = _square_mesh((4, 4))
    # Affine offsets are not folded by the lattice boundary, so cells such as
    # 4 and -1 stay outside ``[0, N)`` and have to wrap in the lookup.
    space = AffineSpace(ImmutableDenseMatrix.eye(2))
    bloch = HilbertSpace.new(
        [
            _affine_mode(space, (0, 0)),
            _affine_mode(space, (sy.Rational(1, 2), 0)),
        ]
    )
    k_space = brillouin_zone(lattice.dual)
    region = HilbertSpace.new(
        [
            _affine_mode(space, (0, 0)),
            _affine_mode(space, (1, 0)),
            _affine_mode(space, (4, 0)),
            _affine_mode(space, (-1, 2)),
            _affine_mode(space, (sy.Rational(1, 2), 0)),
            _affine_mode(space, (sy.Rational(9, 2), 3)),
            _affine_mode(space, (sy.Rational(1, 2), -4)),
        ]
    )
    wider = HilbertSpace.new(
        [
            _affine_mode(space, (0, 0)),
            _affine_mode(space, (sy.Rational(1, 2), 0)),
            _affine_mode(space, (8, -4)),
            _affine_mode(space, (sy.Rational(-7, 2), 4)),
        ]
    )
    operator = _operator(k_space, bloch, 3)
    transform = fourier_transform(k_space, bloch, region)
    dense_sandwich = (transform.h(-2, -1) @ operator @ transform).mean(dim=0)
    cached = real_space_operator(operator)
    assert cached is not None
    sparse_sandwich = fourier_sandwich(operator, region, real_cache=cached)
    assert sparse_sandwich.dims == (region, region)
    assert _max_abs(sparse_sandwich.data, dense_sandwich.data) < 1e-13

    columns = IndexSpace.linear(2)
    rng = np.random.default_rng(4)
    coeff = rng.normal(size=(k_space.dim, bloch.dim, 2)) + 1j * rng.normal(
        size=(k_space.dim, bloch.dim, 2)
    )
    cols = Tensor(
        data=torch.tensor(coeff, dtype=torch.complex128),
        dims=(k_space, bloch, columns),
    )
    dense_columns = transform.h(-2, -1) @ cols
    sparse_columns = fourier_restrict_columns(cols, region)
    assert sparse_columns.dims == dense_columns.dims
    assert _max_abs(sparse_columns.data, dense_columns.data) < 1e-13

    src = fourier_transform(k_space, bloch, region)
    dst = fourier_transform(k_space, bloch, wider)
    dense_transfer = (dst.h(-2, -1) @ src).mean(dim=0)
    sparse_transfer = region_transfer(region, wider, k_space, bloch)
    assert sparse_transfer.dims == (wider, region)
    assert _max_abs(sparse_transfer.data, dense_transfer.data) < 1e-13

    order = list(k_space.structure)
    shuffled = MomentumSpace(
        structure=OrderedDict(
            (momentum, index) for index, momentum in enumerate(reversed(order))
        )
    )
    permuted = Tensor(data=operator.data.flip(0), dims=(shuffled, bloch, bloch))
    permuted_dense = (
        fourier_transform(shuffled, bloch, region).h(-2, -1)
        @ permuted
        @ fourier_transform(shuffled, bloch, region)
    ).mean(dim=0)
    assert real_space_operator(permuted) is not None
    assert (
        _max_abs(fourier_sandwich(permuted, region).data, permuted_dense.data) < 1e-13
    )


def _mode_list(lattice: Lattice) -> list[U1Basis]:
    return [_mode(lattice.at("a"), "s"), _mode(lattice.at("b"), "s")]


def test_sparse_fourier_falls_back_on_an_irregular_mesh():
    lattice, bloch = _square_mesh((4, 4))
    full = brillouin_zone(lattice.dual)
    chosen = list(full.structure)[:3]
    k_space = MomentumSpace(
        structure=OrderedDict(
            (momentum, index) for index, momentum in enumerate(chosen)
        )
    )
    region = HilbertSpace.new(_mode_list(lattice))
    other = HilbertSpace.new(
        [
            _mode(Offset(ImmutableDenseMatrix([2, 0]), lattice), "s"),
            _mode(lattice.at("b"), "s"),
        ]
    )
    operator = _operator(k_space, bloch, 9)
    assert real_space_operator(operator) is None
    transform = fourier_transform(k_space, bloch, region)
    dense_sandwich = (transform.h(-2, -1) @ operator @ transform).mean(dim=0)
    assert (
        _max_abs(fourier_sandwich(operator, region).data, dense_sandwich.data) < 1e-13
    )

    columns = IndexSpace.linear(2)
    coeff = torch.randn(k_space.dim, bloch.dim, 2, dtype=torch.complex128)
    cols = Tensor(data=coeff, dims=(k_space, bloch, columns))
    assert (
        _max_abs(
            fourier_restrict_columns(cols, region).data,
            (transform.h(-2, -1) @ cols).data,
        )
        < 1e-13
    )

    src = transform
    dst = fourier_transform(k_space, bloch, other)
    assert (
        _max_abs(
            region_transfer(region, other, k_space, bloch).data,
            (dst.h(-2, -1) @ src).mean(dim=0).data,
        )
        < 1e-13
    )


def test_prepare_fourier_apply_and_fourier_apply_extensions(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    basis = ImmutableDenseMatrix([[1, 0], [0, 1]])
    lat = Lattice(
        basis=basis,
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 3)),
        unit_cell={
            "a": ImmutableDenseMatrix([0, 0]),
            "b": ImmutableDenseMatrix([sy.Rational(1, 2), 0]),
        },
    )
    k_space = brillouin_zone(lat.dual)
    sites = list(lat.cartes())
    region = HilbertSpace.new([_mode(site, "s") for site in sites])
    bloch = HilbertSpace.new([_mode(lat.at("a"), "s"), _mode(lat.at("b"), "s")])
    dense_ft = fourier_transform(k_space, bloch, region)

    plan = prepare_fourier_apply(k_space, bloch, region)
    rng = np.random.default_rng(11)

    # 1. Single-column seeds, multi-column seeds, explicit dtype, and small chunk_k
    for n_col in (1, 3):
        values = rng.normal(size=(region.dim, n_col)) + 1j * rng.normal(
            size=(region.dim, n_col)
        )
        col_space = IndexSpace.linear(n_col)
        seeds = Tensor(
            data=torch.tensor(values, dtype=torch.complex128),
            dims=(region, col_space),
        )
        ref = dense_ft @ seeds

        out_plan = plan.apply(seeds, chunk_k=2, dtype=torch.complex128)
        assert out_plan.dims == ref.dims
        assert _max_abs(out_plan.data, ref.data) < 1e-13

        out_mat = plan.apply_matrix(seeds.data, chunk_k=2, dtype=torch.complex128)
        assert _max_abs(out_mat, ref.data) < 1e-13

        out_wrap = fourier_apply(
            k_space, bloch, seeds, chunk_k=2, dtype=torch.complex128
        )
        assert out_wrap.dims == ref.dims
        assert _max_abs(out_wrap.data, ref.data) < 1e-13

    # 2. Slice and LongTensor k-point selection do not materialize MomentumSpace
    values3 = rng.normal(size=(region.dim, 2)) + 1j * rng.normal(size=(region.dim, 2))
    seeds3 = Tensor(
        data=torch.tensor(values3, dtype=torch.complex128),
        dims=(region, IndexSpace.linear(2)),
    )
    ref3 = (dense_ft @ seeds3).data

    sl = slice(1, 9, 2)
    out_sl = plan.apply(seeds3, indices=sl, chunk_k=2)
    assert isinstance(out_sl.dims[0], IndexSpace)
    assert out_sl.dims[0].dim == 4
    assert _max_abs(out_sl.data, ref3[sl]) < 1e-13

    idx_t = torch.tensor([0, 5, 11], dtype=torch.long)
    out_idx = fourier_apply(k_space, bloch, seeds3, indices=idx_t, chunk_k=2)
    assert isinstance(out_idx.dims[0], IndexSpace)
    assert out_idx.dims[0].dim == 3
    assert _max_abs(out_idx.data, ref3[idx_t]) < 1e-13

    # 3. Permuted/reordered region_space aligns cleanly
    perm_order = list(reversed(list(region.elements())))
    perm_region = HilbertSpace.new(perm_order)
    perm_seeds = seeds3.align(0, perm_region)
    out_perm = plan.apply(perm_seeds, chunk_k=3)
    assert _max_abs(out_perm.data, ref3) < 1e-13

    # 4. Empty region edge case
    empty_region = HilbertSpace.new([])
    empty_plan = prepare_fourier_apply(k_space, bloch, empty_region)
    empty_seeds = Tensor(
        data=torch.zeros((0, 2), dtype=torch.complex128),
        dims=(empty_region, IndexSpace.linear(2)),
    )
    out_empty = empty_plan.apply(empty_seeds)
    assert out_empty.data.shape == (k_space.dim, bloch.dim, 2)
    assert float(out_empty.data.abs().max()) == 0.0


def test_fourier_sandwich_column_alignment_caches_and_irregular_mesh():
    # Regular 1D and 2D lattices with permuted column HilbertSpace
    lat2, bloch = _square_mesh((4, 4))
    bloch_rev = HilbertSpace.new(list(reversed(list(bloch.elements()))))
    k_space = brillouin_zone(lat2.dual)
    region = HilbertSpace.new([_mode(site, "s") for site in list(lat2.cartes())[:4]])

    op = _operator(k_space, bloch, seed=31)
    # Symmetrize so Hermitian reference is well-defined
    op = Tensor(data=0.5 * (op.data + op.data.mH), dims=op.dims)
    op_swapped = op.align(2, bloch_rev)

    ref = fourier_sandwich(op, region)

    # 1. Default FFT cache path under column permutation
    got_fft = fourier_sandwich(op_swapped, region)
    assert _max_abs(got_fft.data, ref.data) < 1e-13

    # 2. Tagged real_cache from real_space_operator (both canonical and swapped op)
    cache_canon = real_space_operator(op)
    cache_swapped = real_space_operator(op_swapped)
    assert cache_canon is not None and cache_swapped is not None
    assert (
        _max_abs(
            fourier_sandwich(op_swapped, region, real_cache=cache_canon).data, ref.data
        )
        < 1e-13
    )
    assert (
        _max_abs(fourier_sandwich(op, region, real_cache=cache_swapped).data, ref.data)
        < 1e-13
    )
    assert (
        _max_abs(
            fourier_sandwich(op_swapped, region, real_cache=cache_swapped).data,
            ref.data,
        )
        < 1e-13
    )

    # 3. Untagged external 2-tuple cache passed with misaligned columns must not silently corrupt result
    stale_untagged = (
        torch.fft.ifftn(
            op_swapped.data.reshape(4, 4, bloch.dim, bloch.dim), dim=(0, 1)
        ),
        (4, 4),
    )
    got_untagged = fourier_sandwich(op_swapped, region, real_cache=stale_untagged)
    assert _max_abs(got_untagged.data, ref.data) < 1e-13

    # 4. Irregular momentum grid fallback under column permutation
    chosen = list(k_space.structure)[:5]
    k_irr = MomentumSpace(
        structure=OrderedDict((m, idx) for idx, m in enumerate(chosen))
    )
    op_irr = _operator(k_irr, bloch, seed=41)
    op_irr_swapped = op_irr.align(2, bloch_rev)
    ref_irr = fourier_sandwich(op_irr, region)
    got_irr = fourier_sandwich(op_irr_swapped, region)
    assert _max_abs(got_irr.data, ref_irr.data) < 1e-13

    # 5. Incompatible row/column HilbertSpace must be rejected
    other_bloch = HilbertSpace.new([_mode(lat2.at("a"), "p"), _mode(lat2.at("b"), "p")])
    bad_op = Tensor(data=op.data, dims=(k_space, bloch, other_bloch))
    with pytest.raises(ValueError, match="same rays"):
        fourier_sandwich(bad_op, region)
    assert real_space_operator(bad_op) is None


def test_fourier_restrict_columns_preserves_complex_phase_for_real_input():
    lat2, bloch = _square_mesh((4, 4))
    k_space = brillouin_zone(lat2.dual)
    region = HilbertSpace.new([_mode(site, "s") for site in list(lat2.cartes())[:4]])
    cols_real = torch.ones((k_space.dim, bloch.dim, 1), dtype=torch.float64)
    t_real = Tensor(data=cols_real, dims=(k_space, bloch, IndexSpace.linear(1)))
    t_cplx = Tensor(
        data=cols_real.to(torch.complex128), dims=(k_space, bloch, IndexSpace.linear(1))
    )

    out_real = fourier_restrict_columns(t_real, region)
    out_cplx = fourier_restrict_columns(t_cplx, region)
    assert out_real.data.dtype == torch.complex128
    assert float(out_real.data.imag.abs().max().item()) > 0.1
    assert _max_abs(out_real.data, out_cplx.data) < 1e-14
