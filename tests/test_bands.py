import traceback
import warnings

import numpy as np
import pytest
import torch
import sympy as sy
from sympy import ImmutableDenseMatrix

from qten.bands import (
    assert_pure,
    bandcounts,
    bandfillings,
    nearest_bands,
    bandselect,
    interpolate_path,
    _infer_wannier_bridge,
    proj_wannierization,
    svd_projection,
    von_neumann,
    upsample,
    bandfold,
)
from qten.geometries.basis_transform import BasisTransform
from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.fourier import fourier_transform
from qten.geometries.spatials import AffineSpace, KPointSet, Lattice, Offset
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import (
    BzPath,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    brillouin_zone,
)


def _space(name: str, n: int) -> HilbertSpace:
    return HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=((name, i),)) for i in range(n)
    )


def _mode(r: Offset, orb: str = "s") -> U1Basis:
    return U1Basis(coef=sy.Integer(1), base=(r, orb))


def _band_tensor() -> tuple[Tensor, HilbertSpace]:
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 4)

    energies = torch.tensor(
        [
            [-3.0, -1.0, 2.0, 4.0],
            [-2.0, 1.0, 3.0, 5.0],
        ],
        dtype=torch.float64,
    )
    data = torch.diag_embed(energies).to(torch.complex128)
    tensor = Tensor(data=data, dims=(k_space, band_space, band_space))
    return tensor, band_space


def test_upsample_1d_tight_binding_is_exact_and_keeps_old_points():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4)),
    )
    k_space = brillouin_zone(lattice.dual)
    bands = _space("orb", 1)
    k = torch.tensor(
        [float(point.rep[0, 0]) for point in k_space.elements()], dtype=torch.float64
    )
    data = (1.0 + 2.0 * torch.cos(2 * torch.pi * k))[:, None, None]

    tensor = Tensor(data=data, dims=(k_space, bands, bands))
    unchanged = upsample(tensor, (1,))
    result = upsample(tensor, (3,))
    new_k = torch.tensor(
        [float(point.rep[0, 0]) for point in result.dims[0].elements()],
        dtype=torch.float64,
    )
    expected = 1.0 + 2.0 * torch.cos(2 * torch.pi * new_k)

    assert result.data.shape == (12, 1, 1)
    assert unchanged.dims == tensor.dims
    assert torch.allclose(unchanged.data, tensor.data, atol=1e-12)
    assert result.data.dtype == torch.float64
    assert torch.allclose(result.data[:, 0, 0], expected, atol=1e-12)
    old_values = {
        str(point): data[i, 0, 0] for i, point in enumerate(k_space.elements())
    }
    for i, point in enumerate(result.dims[0].elements()):
        if str(point) in old_values:
            assert torch.allclose(
                result.data[i, 0, 0], old_values[str(point)], atol=1e-12
            )


def test_upsample_matrix_skew_cell_and_autograd():
    boundary = ImmutableDenseMatrix([[2, 1], [0, 2]])
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(boundary),
    )
    k_space = brillouin_zone(lattice.dual)
    bands = _space("orb", 2)
    base = torch.tensor([[1.0, 1.0j], [-1.0j, -1.0]], dtype=torch.complex128)
    data = base.expand(k_space.dim, -1, -1).clone().requires_grad_(True)

    result = upsample(Tensor(data=data, dims=(k_space, bands, bands)), (2, 3))

    assert result.data.shape == (k_space.dim * 6, 2, 2)
    assert result.data.dtype == torch.complex128
    assert result.data.device == data.device
    assert torch.allclose(result.data, base.expand_as(result.data), atol=1e-12)
    assert torch.allclose(result.data, result.data.mH, atol=1e-12)
    expected_boundary = boundary @ ImmutableDenseMatrix.diag(2, 3)
    assert result.dims[0].extract(Lattice).boundaries.basis == expected_boundary
    result.data.real.sum().backward()
    assert data.grad is not None


def test_repeated_upsample_preserves_hermiticity_and_composes():
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
    )
    k_space = brillouin_zone(lattice.dual)
    offset = Offset(rep=ImmutableDenseMatrix([0, 0]), space=lattice)
    bands = HilbertSpace.new([_mode(offset, "a"), _mode(offset, "b")])
    generator = torch.Generator().manual_seed(7)
    raw = torch.randn((k_space.dim, 2, 2), generator=generator, dtype=torch.float64)
    raw = raw + 1j * torch.randn(
        (k_space.dim, 2, 2), generator=generator, dtype=torch.float64
    )
    hermitian = raw + raw.mH
    tensor = Tensor(data=hermitian, dims=(k_space, bands, bands))

    twice = upsample(upsample(tensor, (2, 2)), (2, 2))
    direct = upsample(tensor, (4, 4))

    assert torch.allclose(twice.data, twice.data.mH, atol=1e-12)
    assert torch.allclose(twice.data, direct.data, atol=1e-12)


def test_rectangular_upsample_does_not_build_dense_fourier_kernels(monkeypatch):
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(8, 8)),
    )
    k_space = brillouin_zone(lattice.dual)
    bands = _space("orb", 2)
    data = torch.randn((k_space.dim, bands.dim, bands.dim), dtype=torch.complex128)

    def reject_dense_kernel(*args, **kwargs):
        raise AssertionError("rectangular upsample constructed a dense kernel")

    original_floor = sy.floor

    def reject_centered_translation(*args, **kwargs):
        # Brillouin-zone construction reduces momenta with ``sy.floor``.
        # Centering of real-space translations is a direct ``bands.py`` call.
        caller = traceback.extract_stack()[-2].filename.replace("\\", "/")
        if caller.endswith("qten/bands.py"):
            raise AssertionError("rectangular upsample centered lattice translations")
        return original_floor(*args, **kwargs)

    # The fallback forms its Fourier kernels with torch.exp; the FFT path does
    # not.  It also uses sympy.floor while centering lattice translations,
    # which the rectangular path handles directly with integer indices.
    monkeypatch.setattr(torch, "exp", reject_dense_kernel)
    monkeypatch.setattr(sy, "floor", reject_centered_translation)
    result = upsample(Tensor(data=data, dims=(k_space, bands, bands)), (2, 2))

    assert result.data.shape == (16 * 16, bands.dim, bands.dim)


def test_upsample_rehomes_bloch_space_for_subsequent_blocking():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4)),
    )
    k_space = brillouin_zone(lattice.dual)
    offset = Offset(rep=ImmutableDenseMatrix([0]), space=lattice)
    bands = HilbertSpace.new([_mode(offset)])
    tensor = Tensor(
        data=torch.arange(4, dtype=torch.float64).reshape(4, 1, 1),
        dims=(k_space, bands, bands),
    )

    result = upsample(tensor, (2,))
    result_lattice = result.dims[0].extract(Lattice)
    result_offset = result.dims[1].elements()[0].irrep_of(Offset)

    assert result_lattice.basis == ImmutableDenseMatrix([[sy.Rational(1, 2)]])
    assert result_lattice.boundaries.basis == ImmutableDenseMatrix.diag(8)
    assert result_offset.space == result_lattice
    folded = bandfold(BasisTransform(ImmutableDenseMatrix([[2]])), result)
    assert folded.dims[0].dim == 4


@pytest.mark.parametrize(
    ("scale", "error"),
    [((0,), ValueError), ((True,), TypeError), ((2, 2), ValueError), ([2], TypeError)],
)
def test_upsample_rejects_invalid_scale(scale, error):
    tensor, _ = _band_tensor()
    with pytest.raises(error):
        upsample(tensor, scale)


def test_upsample_one_cycle_restores_blocked_diamond_lattice():
    """A 3x-blocked diamond courier cell must come back as primitive diamond.

    The blocked cell has FCC vectors of length ``3/2`` and Wannier centers at
    ``0`` and ``3/4``.  One upsample cycle by 3 is the inverse of that
    blocking: primitive vectors ``1/2`` and centers ``0`` and ``1/4``.
    Keeping the blocked basis repeats a coarse sublattice whose structure
    plot is not a diamond.
    """
    half = sy.Rational(1, 2)
    quarter = sy.Rational(1, 4)
    three_quarters = sy.Rational(3, 4)
    fcc = ImmutableDenseMatrix([[0, half, half], [half, 0, half], [half, half, 0]])
    coarse = Lattice(
        basis=fcc * 3,
        unit_cell={
            "A": ImmutableDenseMatrix([0, 0, 0]),
            "A_image": ImmutableDenseMatrix([sy.Rational(1, 3), 0, 0]),
            "B": ImmutableDenseMatrix([three_quarters, three_quarters, three_quarters]),
            "B_image": ImmutableDenseMatrix(
                [sy.Rational(1, 12), sy.Rational(1, 12), sy.Rational(1, 12)]
            ),
        },
        shape=(2, 2, 2),
    )
    k_space = brillouin_zone(coarse.dual)
    orbitals = []
    for site in coarse.unit_cell.values():
        orbitals.append(_mode(site))
    bands = HilbertSpace.new(orbitals)
    data = (
        torch.eye(bands.dim, dtype=torch.complex128).expand(k_space.dim, -1, -1).clone()
    )
    result = upsample(Tensor(data=data, dims=(k_space, bands, bands)), (3, 3, 3))

    refined = result.dims[0].extract(Lattice)
    assert refined.basis == fcc
    assert refined.boundaries.basis == ImmutableDenseMatrix.diag(6, 6, 6)
    assert len(refined.unit_cell) == 2
    assert {tuple(site.rep) for site in refined.unit_cell.values()} == {
        tuple(ImmutableDenseMatrix([0, 0, 0])),
        tuple(ImmutableDenseMatrix([quarter, quarter, quarter])),
    }

    refined_offsets = [state.irrep_of(Offset) for state in result.dims[1].elements()]
    assert len(refined_offsets) == bands.dim
    assert all(offset.space == refined for offset in refined_offsets)
    # A and A_image both reduce to the origin, and B and B_image both reduce
    # to (1/4, 1/4, 1/4).  Those pairs stay in different cells.
    assert {tuple(offset.rep) for offset in refined_offsets} == {
        tuple(ImmutableDenseMatrix([0, 0, 0])),
        tuple(ImmutableDenseMatrix([1, 0, 0])),
        tuple(ImmutableDenseMatrix([quarter, quarter, quarter])),
        tuple(ImmutableDenseMatrix([sy.Rational(9, 4)] * 3)),
    }

    coords = refined.cartes(torch.Tensor)
    distance = torch.cdist(coords, coords)
    distance.fill_diagonal_(float("inf"))
    nearest = distance.min(dim=1).values
    # fcc @ (1/4, 1/4, 1/4) = (1/4, 1/4, 1/4), so the bond length is sqrt(3)/4.
    assert torch.allclose(nearest, torch.full_like(nearest, (3**0.5) / 4))


def test_upsample_reduces_unique_courier_centers_into_the_primitive_cell():
    """A two-center courier must fold onto the primitive diamond basis.

    Blocking by 3 leaves the courier at ``0`` and ``3/4``.  Scaling those
    coordinates by 3 puts the second center at ``9/4``, two primitive cells
    away from ``1/4``.  Inversion about the bond midpoint sends ``0`` to
    ``1/4``, so the unwrapped label is not in the spinful space.
    """
    from qten.phys.spin import Spin
    from qten.pointgroups import PointGroupOpr, hilbert_repr, pointgroup

    half = sy.Rational(1, 2)
    quarter = sy.Rational(1, 4)
    eighth = sy.Rational(1, 8)
    three_quarters = sy.Rational(3, 4)
    fcc = ImmutableDenseMatrix([[0, half, half], [half, 0, half], [half, half, 0]])
    coarse = Lattice(
        basis=fcc * 3,
        unit_cell={
            "r0": ImmutableDenseMatrix([0, 0, 0]),
            "r1": ImmutableDenseMatrix(
                [three_quarters, three_quarters, three_quarters]
            ),
        },
        shape=(2, 2, 2),
    )
    k_space = brillouin_zone(coarse.dual)
    orbitals = [
        U1Basis.new(site, spin)
        for site in coarse.unit_cell.values()
        for spin in (Spin.up, Spin.down)
    ]
    bands = HilbertSpace.new(orbitals)
    data = (
        torch.eye(bands.dim, dtype=torch.complex128).expand(k_space.dim, -1, -1).clone()
    )
    result = upsample(Tensor(data=data, dims=(k_space, bands, bands)), (3, 3, 3))

    refined = result.dims[0].extract(Lattice)
    assert result.dims[1] == result.dims[2]
    coords = {tuple(state.irrep_of(Offset).rep) for state in result.dims[1].elements()}
    assert coords == {
        tuple(ImmutableDenseMatrix([0, 0, 0])),
        tuple(ImmutableDenseMatrix([quarter, quarter, quarter])),
    }
    assert all(
        state.irrep_of(Offset).space == refined for state in result.dims[1].elements()
    )

    center = Offset(ImmutableDenseMatrix([eighth, eighth, eighth]), refined)
    group = pointgroup("-1")
    inversion = next(
        element
        for element in group.elements()
        if sy.simplify(element.irrep + sy.eye(element.irrep.rows))
        == sy.zeros(element.irrep.rows)
    )
    represented = hilbert_repr(
        PointGroupOpr(inversion).fixpoint_at(center, rebase=True),
        result.dims[1],
    )
    assert represented.data.shape == (bands.dim, bands.dim)
    assert int(torch.count_nonzero(represented.data.abs() > 1e-8)) == bands.dim


def test_upsample_odd_scale_restores_inverted_diamond_neighbor():
    """Folding ``3/4`` back to ``1/4`` must keep the short bond at distance ``sqrt(3)/4``.

    The Bloch matrix element ``exp(-2πi k·(1,1,1))`` is the blocked-cell image
    of that neighbor when ``B`` sits at ``3/4``.  After the odd-scale isometry
    the same amplitude sits on a primitive nearest-neighbor vector.
    """
    half = sy.Rational(1, 2)
    three_quarters = sy.Rational(3, 4)
    fcc = ImmutableDenseMatrix([[0, half, half], [half, 0, half], [half, half, 0]])
    coarse = Lattice(
        basis=fcc * 3,
        unit_cell={
            "A": ImmutableDenseMatrix([0, 0, 0]),
            "B": ImmutableDenseMatrix([three_quarters, three_quarters, three_quarters]),
        },
        shape=(4, 4, 4),
    )
    k_space = brillouin_zone(coarse.dual)
    bands = HilbertSpace.new(
        [_mode(coarse.unit_cell["A"], "A"), _mode(coarse.unit_cell["B"], "B")]
    )
    coords = np.zeros((k_space.dim, 3), dtype=float)
    for momentum, index in k_space.structure.items():
        coords[int(index)] = [float(momentum.rep[axis, 0]) for axis in range(3)]
    phase = np.exp(-2j * np.pi * coords @ np.ones(3))
    data = np.zeros((k_space.dim, 2, 2), dtype=complex)
    data[:, 0, 1] = phase
    data[:, 1, 0] = np.conjugate(phase)

    result = upsample(
        Tensor(data=torch.tensor(data), dims=(k_space, bands, bands)),
        (3, 3, 3),
    )

    refined = result.dims[0].extract(Lattice)
    shape = tuple(int(refined.boundaries.basis[axis, axis]) for axis in range(3))
    cube = result.data.detach().cpu().numpy().reshape(*shape, 2, 2)
    hop = np.fft.fftshift(np.fft.ifftn(cube, axes=(0, 1, 2)), axes=(0, 1, 2))
    center = np.array(shape) // 2
    grid = (np.indices(shape) - center.reshape(3, 1, 1, 1)).reshape(3, -1)
    amplitude = np.abs(hop.reshape(-1, 2, 2)[:, 0, 1])
    sample = int(np.argmax(amplitude))
    shift = grid[:, sample]
    # qten's ``F H F†`` stores a translation ``-a`` at Fourier index ``+a``.
    tau_b = np.full(3, 0.25)
    delta = -shift + tau_b
    basis = np.array(refined.basis.evalf(), dtype=float)
    distance = float(np.linalg.norm(basis @ delta))
    assert amplitude[sample] == pytest.approx(1.0, abs=1e-8)
    assert distance == pytest.approx(np.sqrt(3) / 4, abs=1e-8)


def test_upsample_relocates_an_fcc_corner_outside_the_wigner_seitz_cell():
    """A 16³ FCC cell at ``(6,6,6)`` is shorter through a neighboring supercell.

    The rectangular box reports length ``6√3``. The nearest image has length
    ``√44``. Upsampling must put the fine-grid weight on that image, while
    the original coarse momenta keep the input values.
    """
    half = sy.Rational(1, 2)
    fcc = ImmutableDenseMatrix([[0, half, half], [half, 0, half], [half, half, 0]])
    coarse = Lattice(
        basis=fcc,
        unit_cell={"A": ImmutableDenseMatrix([0, 0, 0])},
        shape=(16, 16, 16),
    )
    k_space = brillouin_zone(coarse.dual)
    bands = HilbertSpace.new([_mode(coarse.unit_cell["A"])])
    coords = np.zeros((k_space.dim, 3), dtype=float)
    for momentum, index in k_space.structure.items():
        coords[int(index)] = [float(momentum.rep[axis, 0]) for axis in range(3)]
    cell = np.array([6.0, 6.0, 6.0])
    data = np.exp(-2j * np.pi * coords @ cell).reshape(-1, 1, 1)

    result = upsample(
        Tensor(data=torch.tensor(data), dims=(k_space, bands, bands)),
        (3, 3, 3),
    )

    old_values = {
        str(point): data[i, 0, 0] for i, point in enumerate(k_space.elements())
    }
    for index, point in enumerate(result.dims[0].elements()):
        if str(point) in old_values:
            assert result.data[index, 0, 0].item() == pytest.approx(
                old_values[str(point)], abs=1e-8
            )
    refined = result.dims[0].extract(Lattice)
    shape = tuple(int(refined.boundaries.basis[axis, axis]) for axis in range(3))
    cube = result.data.detach().cpu().numpy().reshape(*shape, 1, 1)
    hop = np.fft.fftshift(np.fft.ifftn(cube[..., 0, 0], axes=(0, 1, 2)))
    center = np.array(shape) // 2
    grid = (np.indices(shape) - center.reshape(3, 1, 1, 1)).reshape(3, -1)
    amplitude = np.abs(hop.reshape(-1))
    basis = np.array(fcc.evalf(), dtype=float)
    distance = np.linalg.norm(basis @ grid, axis=0)
    sample = int(np.argmax(amplitude))
    assert distance[sample] == pytest.approx(np.sqrt(44.0), abs=1e-6)
    assert float(np.max(distance[amplitude > 0.1])) < 7.0


def test_wigner_seitz_plan_reuses_one_geometry():
    from qten.bands import _wigner_seitz_plan, _wigner_seitz_plan_cached

    _wigner_seitz_plan_cached.cache_clear()
    basis = np.eye(3)
    offsets = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    shape = (2, 2, 2)
    scale = (2, 2, 2)
    first_place, first_cells = _wigner_seitz_plan(shape, scale, basis, offsets, -1)
    assert first_place
    assert _wigner_seitz_plan_cached.cache_info().misses == 1
    assert _wigner_seitz_plan_cached.cache_info().hits == 0
    second_place, second_cells = _wigner_seitz_plan(
        shape, scale, np.array(basis), np.array(offsets), -1
    )
    info = _wigner_seitz_plan_cached.cache_info()
    assert info.hits == 1
    assert info.misses == 1
    assert first_place[0][0] is second_place[0][0]
    assert first_cells is second_cells
    for (left_index, left_weight), (right_index, right_weight) in zip(
        first_place, second_place, strict=True
    ):
        assert np.array_equal(left_index, right_index)
        assert np.array_equal(left_weight, right_weight)
        assert left_index.flags.writeable is False
        assert left_weight.flags.writeable is False
    _wigner_seitz_plan(shape, scale, basis, offsets, 1)
    assert _wigner_seitz_plan_cached.cache_info().misses == 2


def test_wigner_seitz_splits_a_centered_tie_and_moves_a_longer_corner():
    from qten.bands import _wigner_seitz_placement

    half = 0.5
    fcc = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    blocked = 3.0 * fcc
    placement = _wigner_seitz_placement((4, 4, 4), (3, 3, 3), blocked)
    corner = _centered_slot((4, 4, 4), (1, 1, 1))
    assert _placement_weight(placement, corner) == pytest.approx(1.0)
    copies = _image_count(placement, corner)
    assert copies > 1
    rectangular_tie = np.ravel_multi_index((1, 1, 1), (12, 12, 12))
    assert _weight_on_fine_index(placement, corner, rectangular_tie) == pytest.approx(
        1.0 / copies
    )

    far = _wigner_seitz_placement((16, 16, 16), (3, 3, 3), fcc)
    slot = _centered_slot((16, 16, 16), (6, 6, 6))
    assert _placement_weight(far, slot) == pytest.approx(1.0)
    assert _image_count(far, slot) == 3
    rectangular = np.ravel_multi_index((6, 6, 6), (48, 48, 48))
    assert _weight_on_fine_index(far, slot, rectangular) == pytest.approx(0.0)
    assert _weight_on_fine_index(
        far, slot, _fine_index((6, -10, 6), (48, 48, 48))
    ) == pytest.approx(1.0 / 3.0)


def test_orbital_offset_moves_a_lattice_tie_onto_the_shorter_bond():
    """``-R + τ`` can be shorter than every image of the bare cell ``R``."""
    from qten.bands import _wigner_seitz_placement

    half = 0.5
    fcc = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    offsets = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    placement = _wigner_seitz_placement((8, 8, 8), (3, 3, 3), fcc, offsets)
    cell = (-4, -4, -2)
    slot = _centered_slot((8, 8, 8), cell)
    assert _pair_weight(placement, slot, 0, 1) == pytest.approx(1.0)
    rectangular = _fine_index(cell, (24, 24, 24))
    assert _pair_weight_on_index(placement, slot, 0, 1, rectangular) == pytest.approx(
        0.0
    )
    short = _fine_index((-4, 4, -2), (24, 24, 24))
    assert _pair_weight_on_index(placement, slot, 0, 1, short) > 0.0


def test_upsample_folds_the_restored_bond_with_the_orbital_offset():
    """Restoration on the coarse mesh, then a minimum image that includes ``τ``.

    The input phase is chosen so the gauged AB block sits on a cell whose
    cube image is strictly longer than ``-R + 1/4``. The fine-grid peak has
    to land on that shorter image.
    """
    half = sy.Rational(1, 2)
    quarter = sy.Rational(1, 4)
    three_quarters = sy.Rational(3, 4)
    fcc = ImmutableDenseMatrix([[0, half, half], [half, 0, half], [half, half, 0]])
    coarse = Lattice(
        basis=fcc * 3,
        unit_cell={
            "A": ImmutableDenseMatrix([0, 0, 0]),
            "B": ImmutableDenseMatrix([three_quarters, three_quarters, three_quarters]),
        },
        shape=(8, 8, 8),
    )
    k_space = brillouin_zone(coarse.dual)
    bands = HilbertSpace.new(
        [_mode(coarse.unit_cell["A"], "A"), _mode(coarse.unit_cell["B"], "B")]
    )
    coords = np.zeros((k_space.dim, 3), dtype=float)
    for momentum, index in k_space.structure.items():
        coords[int(index)] = [float(momentum.rep[axis, 0]) for axis in range(3)]
    phase_cell = np.array([5.0, 5.0, 3.0])
    data = np.zeros((k_space.dim, 2, 2), dtype=complex)
    data[:, 0, 1] = np.exp(-2j * np.pi * coords @ phase_cell)
    data[:, 1, 0] = np.conjugate(data[:, 0, 1])
    tensor = Tensor(data=torch.tensor(data), dims=(k_space, bands, bands))

    from qten.bands import _restore_inverted_sublattice

    fine = Lattice(
        basis=fcc,
        unit_cell={
            "A": ImmutableDenseMatrix([0, 0, 0]),
            "B": ImmutableDenseMatrix([quarter, quarter, quarter]),
        },
        shape=(24, 24, 24),
    )
    restored = (
        _restore_inverted_sublattice(tensor.data, bands, k_space, (3, 3, 3), fine)
        .detach()
        .cpu()
        .numpy()
    )
    coarse_hop = np.fft.ifftn(
        restored.reshape(8, 8, 8, 2, 2)[..., 0, 1], axes=(0, 1, 2)
    )
    peak = np.unravel_index(int(np.argmax(np.abs(coarse_hop))), coarse_hop.shape)
    centered = np.array(
        [index if index < 4 else index - 8 for index in peak], dtype=float
    )

    result = upsample(tensor, (3, 3, 3))
    refined = result.dims[0].extract(Lattice)
    shape = tuple(int(refined.boundaries.basis[axis, axis]) for axis in range(3))
    cube = result.data.detach().cpu().numpy().reshape(*shape, 2, 2)
    fine_hop = np.fft.fftshift(
        np.fft.ifftn(cube[..., 0, 1], axes=(0, 1, 2)), axes=(0, 1, 2)
    )
    center = np.array(shape) // 2
    grid = (np.indices(shape) - center.reshape(3, 1, 1, 1)).reshape(3, -1)
    amplitude = np.abs(fine_hop.reshape(-1))
    basis = np.array(fcc.evalf(), dtype=float)
    tau = np.full(3, 0.25)
    distance = np.linalg.norm(basis @ (-grid + tau.reshape(3, 1)), axis=0)
    sample = int(np.argmax(amplitude))
    images = [
        np.linalg.norm(basis @ (-(centered + 8.0 * np.array(shift)) + tau))
        for shift in np.stack(
            np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
    ]
    assert min(images) < np.linalg.norm(basis @ (-centered + tau)) - 0.2
    assert distance[sample] == pytest.approx(min(images), abs=1e-6)


def test_upsample_keeps_an_interior_111_bond_and_drops_the_exterior_images():
    """An even mesh must not halve ``(A, B, R)`` by minimum-imaging ``-R`` apart.

    The blocked gauge puts the interior bond ``(-7/4, -7/4, -7/4)`` on coarse
    cell ``(2, 2, 2)`` and the exterior bonds on ``(-2, -2, -2)`` and
    ``(3, 3, 3)``. Both Fourier evaluations have to describe the interior bond,
    so its amplitude stays whole while the two exterior shells are folded away.
    """
    half = sy.Rational(1, 2)
    three_quarters = sy.Rational(3, 4)
    fcc = ImmutableDenseMatrix([[0, half, half], [half, 0, half], [half, half, 0]])
    coarse = Lattice(
        basis=fcc * 3,
        unit_cell={
            "A": ImmutableDenseMatrix([0, 0, 0]),
            "B": ImmutableDenseMatrix([three_quarters, three_quarters, three_quarters]),
        },
        shape=(8, 8, 8),
    )
    k_space = brillouin_zone(coarse.dual)
    bands = HilbertSpace.new(
        [_mode(coarse.unit_cell["A"], "A"), _mode(coarse.unit_cell["B"], "B")]
    )
    coords = np.zeros((k_space.dim, 3), dtype=float)
    for momentum, index in k_space.structure.items():
        coords[int(index)] = [float(momentum.rep[axis, 0]) for axis in range(3)]
    # Pre-gauge cells. Restoration shifts AB by ``-(1, 1, 1)``.
    planted = (
        ((-1.0, -1.0, -1.0), 0.02415),
        ((3.0, 3.0, 3.0), 0.013),
        ((-2.0, -2.0, -2.0), 0.011),
        ((-3.0, 1.0, 1.0), 0.007),
    )
    data = np.zeros((k_space.dim, 2, 2), dtype=complex)
    for cell, amplitude in planted:
        phase = np.exp(-2j * np.pi * coords @ np.asarray(cell, dtype=float))
        data[:, 0, 1] += amplitude * phase
        data[:, 1, 0] += np.conjugate(amplitude * phase)
    result = upsample(
        Tensor(data=torch.tensor(data), dims=(k_space, bands, bands)), (3, 3, 3)
    )

    residual = torch.linalg.norm(result.data - result.data.mH) / torch.linalg.norm(
        result.data
    )
    assert float(residual) < 1e-14
    refined = result.dims[0].extract(Lattice)
    shape = tuple(int(refined.boundaries.basis[axis, axis]) for axis in range(3))
    cube = result.data.detach().cpu().numpy().reshape(*shape, 2, 2)
    hop = np.fft.fftshift(np.fft.ifftn(cube[..., 0, 1], axes=(0, 1, 2)), axes=(0, 1, 2))
    center = np.array(shape) // 2
    grid = (np.indices(shape) - center.reshape(3, 1, 1, 1)).reshape(3, -1)
    basis = np.array(fcc.evalf(), dtype=float)
    cart = basis @ (-grid + 0.25)
    distance = np.linalg.norm(cart, axis=0)
    amplitude = np.abs(hop.reshape(-1))
    direction = np.ones(3) / np.sqrt(3.0)
    on_axis = np.abs(direction @ (cart / np.maximum(distance, 1e-12))) > 0.999

    def shell(length: float) -> float:
        mask = on_axis & (np.abs(distance - length) < 5e-4)
        if not np.any(mask):
            return 0.0
        return float(np.max(amplitude[mask]))

    root = float(np.sqrt(3.0))
    assert shell(1.75 * root) == pytest.approx(0.02415, abs=1e-8)
    assert shell(2.25 * root) < 1e-14
    assert shell(2.75 * root) < 1e-14


def _pair_weight(placement, slot, row, column):
    return float(sum(weight[slot, row, column] for _fine, weight in placement))


def _pair_weight_on_index(placement, slot, row, column, fine_index):
    total = 0.0
    for fine, weight in placement:
        if int(fine[slot]) == int(fine_index):
            total += float(weight[slot, row, column])
    return total


def _fine_index(cell, enlarged):
    wrapped = tuple(int(component) % size for component, size in zip(cell, enlarged))
    return int(np.ravel_multi_index(wrapped, enlarged))


def _centered_slot(shape, cell):
    axes = []
    for size in shape:
        index = np.arange(size)
        axes.append(np.where(index < (size + 1) // 2, index, index - size))
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))
    hits = np.flatnonzero(np.all(mesh == np.asarray(cell), axis=1))
    assert hits.size == 1
    return int(hits[0])


def _placement_weight(placement, slot):
    return float(sum(weight[slot] for _fine, weight in placement))


def _image_count(placement, slot):
    return sum(bool(weight[slot] > 0.0) for _fine, weight in placement)


def _weight_on_fine_index(placement, slot, fine_index):
    total = 0.0
    for fine, weight in placement:
        if int(fine[slot]) == int(fine_index):
            total += float(weight[slot])
    return total


def _diamond_ab_mesh(separation, shape):
    """Two-site FCC mesh with ``B`` displaced by ``separation`` along [111]."""
    half = sy.Rational(1, 2)
    fcc = ImmutableDenseMatrix([[0, half, half], [half, 0, half], [half, half, 0]])
    coarse = Lattice(
        basis=fcc,
        unit_cell={
            "A": ImmutableDenseMatrix([0, 0, 0]),
            "B": ImmutableDenseMatrix([separation, separation, separation]),
        },
        shape=shape,
    )
    k_space = brillouin_zone(coarse.dual)
    bands = HilbertSpace.new(
        [_mode(coarse.unit_cell["A"], "A"), _mode(coarse.unit_cell["B"], "B")]
    )
    return k_space, bands


def test_upsample_scale_five_does_not_exchange_unreversed_diamond_bond():
    """``5 * 1/4`` reduces to ``+1/4``, so the sublattices must stay put."""
    k_space, bands = _diamond_ab_mesh(sy.Rational(1, 4), (2, 2, 2))
    data = np.zeros((k_space.dim, 2, 2), dtype=np.float64)
    data[:, 0, 1] = 1.0
    data[:, 1, 0] = 1.0
    result = upsample(
        Tensor(data=torch.tensor(data), dims=(k_space, bands, bands)),
        (5, 5, 5),
    )

    assert result.data.dtype == torch.float64
    expected = torch.ones(result.dims[0].dim, dtype=torch.float64)
    assert torch.allclose(result.data[:, 0, 1], expected, atol=1e-12)
    offsets = [
        state.irrep_of(Offset).fractional() for state in result.dims[1].elements()
    ]
    assert {tuple(offset.rep) for offset in offsets} == {
        tuple(ImmutableDenseMatrix([0, 0, 0])),
        tuple(ImmutableDenseMatrix([sy.Rational(1, 4)] * 3)),
    }


def test_upsample_identity_scale_keeps_long_representative():
    """Scale ``1`` must not exchange a bond that blocking has not reversed."""
    k_space, bands = _diamond_ab_mesh(sy.Rational(3, 4), (2, 2, 2))
    data = np.zeros((k_space.dim, 2, 2), dtype=np.float64)
    data[:, 0, 1] = 1.0
    data[:, 1, 0] = 1.0
    source = Tensor(data=torch.tensor(data), dims=(k_space, bands, bands))
    result = upsample(source, (1, 1, 1))

    assert result.data.dtype == torch.float64
    assert torch.allclose(result.data, source.data, atol=1e-12)


def _honeycomb_nearest(mass: sy.Expr, shape: tuple[int, int] = (6, 6)) -> Tensor:
    """Three equal bonds on the blocked ``2b`` carbons ``(1/3, 1/3)`` and ``(2/3, 2/3)``.

    The basis is twice the primitive honeycomb, so those bonds have length
    ``2/√3``.  ``upsample(..., (2, 2))`` folds them onto the primitive
    nearest-neighbor length ``1/√3``.
    """
    half = sy.Rational(1, 2)
    primitive = ImmutableDenseMatrix([[1, half], [0, sy.sqrt(3) / 2]])
    lattice = Lattice(
        basis=primitive * 2,
        unit_cell={
            "A": ImmutableDenseMatrix([sy.Rational(1, 3), sy.Rational(1, 3)]),
            "B": ImmutableDenseMatrix([sy.Rational(2, 3), sy.Rational(2, 3)]),
        },
        shape=shape,
    )
    k_space = brillouin_zone(lattice.dual)
    sublattice_a = U1Basis.new(lattice.at("A"))
    sublattice_b = U1Basis.new(lattice.at("B"))
    space = HilbertSpace.new([sublattice_a, sublattice_b])
    coords = torch.tensor(
        [
            [float(momentum.rep[axis, 0]) % 1.0 for axis in range(2)]
            for momentum in k_space.elements()
        ],
        dtype=torch.float64,
    )
    # Bond = -R + (tau_B - tau_A), with R in {(0, 0), (1, 0), (0, 1)}.
    hopping = -(
        1.0
        + torch.exp(-2j * torch.pi * coords[:, 0])
        + torch.exp(-2j * torch.pi * coords[:, 1])
    )
    data = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
    data[:, 0, 1] = hopping
    data[:, 1, 0] = hopping.conj()
    data[:, 0, 0] = complex(mass)
    data[:, 1, 1] = -complex(mass)
    return Tensor(data=data, dims=(k_space, space, space))


def _mesh_origin(operator: Tensor) -> Offset:
    lattice = operator.dims[0].elements()[0].space.lattice
    return Offset(sy.ImmutableDenseMatrix.zeros(lattice.dim, 1), lattice)


def _offdiag_peak_distances(operator: Tensor) -> tuple[float, list[float]]:
    """Lengths of the dominant ``H_01`` images, using ``-R + tau_1 - tau_0``."""
    lattice = operator.dims[0].elements()[0].space.lattice
    shape = tuple(int(lattice.shape[axis]) for axis in range(2))
    cube = operator.data.detach().cpu().numpy().reshape(*shape, 2, 2)
    hop = np.fft.fftshift(np.fft.ifftn(cube[..., 0, 1], axes=(0, 1)), axes=(0, 1))
    center = np.array(shape) // 2
    grid = (np.indices(shape) - center.reshape(2, 1, 1)).reshape(2, -1)
    amplitude = np.abs(hop.reshape(-1))
    offsets = [
        state.irrep_of(Offset).fractional() for state in operator.dims[1].elements()
    ]
    taus = [
        np.array([float(offset.rep[axis, 0]) for axis in range(2)], dtype=float)
        for offset in offsets
    ]
    basis = np.array(lattice.basis.evalf(), dtype=float)
    peaks = np.flatnonzero(amplitude > 0.5 * float(amplitude.max()))
    distances = [
        float(np.linalg.norm(basis @ (-grid[:, sample] + (taus[1] - taus[0]))))
        for sample in peaks
    ]
    return float(amplitude.max()), distances


def test_upsample_honeycomb_keeps_nearest_neighbor_and_c6():
    """``scale=2`` on the ``2b`` carbons exchanges the sites and keeps ``C6``."""
    from qten.pointgroups import point_group_symmetry_error, pointgroup

    source = _honeycomb_nearest(sy.Integer(0))
    group = pointgroup("C6", plane="xy", spin="trivial")
    assert (
        point_group_symmetry_error(source, group, fixpoint=_mesh_origin(source)) < 1e-12
    )

    result = upsample(source, (2, 2))
    residual = point_group_symmetry_error(result, group, fixpoint=_mesh_origin(result))
    assert residual < 1e-14
    amplitude, distances = _offdiag_peak_distances(result)
    assert amplitude == pytest.approx(1.0, abs=1e-8)
    assert len(distances) == 3
    assert distances == pytest.approx([1.0 / np.sqrt(3.0)] * 3, abs=1e-8)


def test_upsample_real_honeycomb_exchange_stays_real():
    """Cell ``m = 0`` exchanges the carbons without promoting a real matrix."""
    source = _honeycomb_nearest(sy.Integer(0))
    data = torch.zeros(source.data.shape, dtype=torch.float64)
    data[:, 0, 1] = 1.0
    data[:, 1, 0] = 1.0
    result = upsample(Tensor(data=data, dims=source.dims), (2, 2))
    assert result.data.dtype == torch.float64
    swapped = data[:, [1, 0]][:, :, [1, 0]]
    fine = swapped[0].expand(result.data.shape[0], 2, 2).contiguous()
    assert torch.allclose(result.data, fine, atol=1e-12)


def test_upsample_honeycomb_mass_keeps_c3_and_zero_chern():
    """A staggered mass stays a trivial ``C3`` insulator after the site exchange."""
    from qten.pointgroups import point_group_symmetry_error, pointgroup
    from qten.topology import chern_number

    result = upsample(_honeycomb_nearest(sy.Rational(3, 2)), (2, 2))
    group = pointgroup("C3", plane="xy", spin="trivial")
    residual = point_group_symmetry_error(result, group, fixpoint=_mesh_origin(result))
    assert residual < 1e-14
    assert int(chern_number(result, n_occupied=1)["nearest_integer"]) == 0


def test_upsample_is_available_from_ops():
    from qten.ops import upsample as ops_upsample

    assert ops_upsample is upsample


def test_bandselect_supports_slice_criterion():
    tensor, band_space = _band_tensor()

    selected = bandselect(tensor, lowest_two=slice(0, 2))["lowest_two"]

    assert selected.dims[:2] == (tensor.dims[0], band_space)
    assert isinstance(selected.dims[2], IndexSpace)
    assert selected.dims[2].dim == 2
    expected = torch.eye(4, dtype=torch.complex128)[:, :2].expand(2, -1, -1)
    assert torch.allclose(selected.data, expected)


def test_bandselect_supports_index_tuple_criterion():
    tensor, band_space = _band_tensor()

    selected = bandselect(tensor, picked=(0, 2))["picked"]

    assert selected.dims[:2] == (tensor.dims[0], band_space)
    assert isinstance(selected.dims[2], IndexSpace)
    assert selected.dims[2].dim == 2
    expected = torch.eye(4, dtype=torch.complex128)[:, (0, 2)].expand(2, -1, -1)
    assert torch.allclose(selected.data, expected)


def test_bandselect_supports_energy_window_criterion_with_padding():
    tensor, band_space = _band_tensor()

    selected = bandselect(tensor, window=(-1.5, 2.5))["window"]

    assert selected.dims[:2] == (tensor.dims[0], band_space)
    assert isinstance(selected.dims[2], IndexSpace)
    assert selected.dims[2].dim == 2
    expected = torch.zeros((2, 4, 2), dtype=torch.complex128)
    expected[0, :, 0] = torch.eye(4, dtype=torch.complex128)[:, 1]
    expected[0, :, 1] = torch.eye(4, dtype=torch.complex128)[:, 2]
    expected[1, :, 0] = torch.eye(4, dtype=torch.complex128)[:, 1]
    assert torch.allclose(selected.data, expected)


def test_bandselect_supports_callable_criterion_with_padding():
    tensor, band_space = _band_tensor()

    selected = bandselect(tensor, negative=lambda e: e < 0)["negative"]

    assert selected.dims[:2] == (tensor.dims[0], band_space)
    assert isinstance(selected.dims[2], IndexSpace)
    assert selected.dims[2].dim == 2
    expected = torch.zeros((2, 4, 2), dtype=torch.complex128)
    expected[0, :, 0] = torch.eye(4, dtype=torch.complex128)[:, 0]
    expected[0, :, 1] = torch.eye(4, dtype=torch.complex128)[:, 1]
    expected[1, :, 0] = torch.eye(4, dtype=torch.complex128)[:, 0]
    assert torch.allclose(selected.data, expected)


def test_bandcounts_counts_nonzero_columns_per_momentum_sector():
    tensor, band_space = _band_tensor()
    selected = bandselect(tensor, window=(-1.5, 2.5))["window"]

    counts = bandcounts(selected)

    assert counts.dims == (tensor.dims[0],)
    assert counts.data.dtype == torch.int64
    assert torch.equal(counts.data, torch.tensor([2, 1], dtype=torch.int64))


def test_bandcounts_accepts_hilbertspace_as_trailing_statespace():
    tensor, _ = _band_tensor()

    counts = bandcounts(tensor)

    assert counts.dims == (tensor.dims[0],)
    assert torch.equal(counts.data, torch.tensor([4, 4], dtype=torch.int64))


def test_von_neumann_returns_zero_for_projector():
    tensor, _ = _band_tensor()

    entropy = von_neumann(tensor)
    per_k = von_neumann(tensor, mode="per-k")

    assert entropy == pytest.approx(0.0)
    assert per_k.dims == (tensor.dims[0],)
    assert torch.allclose(per_k.data, torch.zeros(2, dtype=torch.float64))


def test_von_neumann_returns_momentum_resolved_entropy():
    tensor, band_space = _band_tensor()
    mixed = Tensor(
        data=torch.diag_embed(
            torch.tensor(
                [
                    [0.0, 1.0, 1.0, 0.0],
                    [0.0, 0.5, 1.0, 0.0],
                ],
                dtype=torch.float64,
            )
        ).to(torch.complex128),
        dims=(tensor.dims[0], band_space, band_space),
    )

    per_k = von_neumann(mixed, mode="per-k")
    mean = von_neumann(mixed, mode="mean")
    total = von_neumann(mixed, mode="sum")

    expected = torch.tensor([0.0, np.log(2.0)], dtype=torch.float64)
    assert torch.allclose(per_k.data, expected)
    assert mean == pytest.approx(float(expected.mean().item()))
    assert total == pytest.approx(float(expected.sum().item()))


def test_von_neumann_rejects_unknown_mode():
    tensor, _ = _band_tensor()

    with pytest.raises(ValueError, match="mode must be one of"):
        von_neumann(tensor, mode="bad")  # type: ignore[arg-type]


def test_assert_pure_accepts_projector_tensor():
    tensor, _ = _band_tensor()

    assert_pure(tensor)


def test_assert_pure_reports_bad_momenta():
    tensor, band_space = _band_tensor()
    mixed = Tensor(
        data=torch.diag_embed(
            torch.tensor(
                [
                    [0.0, 0.5, 1.0, 0.0],
                    [0.25, 1.0, 1.0, 0.0],
                ],
                dtype=torch.float64,
            )
        ).to(torch.complex128),
        dims=(tensor.dims[0], band_space, band_space),
    )

    with pytest.raises(AssertionError, match="Band tensor is not pure") as excinfo:
        assert_pure(mixed)

    message = str(excinfo.value)
    assert "2 / 2 momentum sectors" in message
    assert "k[0]" in message
    assert "k[1]" in message
    assert "S =" in message


def test_assert_pure_uses_user_threshold():
    tensor, band_space = _band_tensor()
    almost_pure = Tensor(
        data=torch.diag_embed(
            torch.tensor(
                [
                    [0.0, 1e-12, 1.0 - 1e-12, 0.0],
                    [0.0, 1.0, 1.0, 0.0],
                ],
                dtype=torch.float64,
            )
        ).to(torch.complex128),
        dims=(tensor.dims[0], band_space, band_space),
    )

    assert_pure(almost_pure)

    with pytest.raises(AssertionError):
        assert_pure(almost_pure, threshold=1e-12)


def test_assert_pure_rejects_negative_threshold():
    tensor, _ = _band_tensor()

    with pytest.raises(ValueError, match="non-negative threshold"):
        assert_pure(tensor, threshold=-1.0)


def test_assert_pure_uses_user_report_limit():
    tensor, band_space = _band_tensor()
    mixed = Tensor(
        data=torch.full(
            (tensor.dims[0].dim, band_space.dim),
            0.5,
            dtype=torch.complex128,
        ).diag_embed(),
        dims=(tensor.dims[0], band_space, band_space),
    )

    with pytest.raises(AssertionError) as excinfo:
        assert_pure(mixed, report_limit=1)

    message = str(excinfo.value)
    assert "Largest 1 violating momentum sectors:" in message
    assert message.count("S =") == 1


@pytest.mark.parametrize("report_limit", [0, -1])
def test_assert_pure_rejects_non_positive_report_limit(report_limit: int):
    tensor, _ = _band_tensor()

    with pytest.raises(ValueError, match="positive report_limit"):
        assert_pure(tensor, report_limit=report_limit)


@pytest.mark.parametrize("report_limit", [1.5, True])
def test_assert_pure_rejects_non_integer_report_limit(report_limit: object):
    tensor, _ = _band_tensor()

    with pytest.raises(TypeError, match="report_limit to be an integer"):
        assert_pure(tensor, report_limit=report_limit)  # type: ignore[arg-type]


def test_svd_projection_ignores_zero_padded_filled_bands():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 2)
    seed_space = IndexSpace.linear(2)

    energies = torch.tensor(
        [[-2.0, 0.0], [-1.0, -1.0]],
        dtype=torch.float64,
    )
    hamiltonian = Tensor(
        data=torch.diag_embed(energies).to(torch.complex128),
        dims=(k_space, band_space, band_space),
    )
    filled = bandfillings(hamiltonian, 0.5)

    seeds = Tensor(
        data=torch.eye(2, dtype=torch.complex128).expand(k_space.dim, -1, -1),
        dims=(k_space, band_space, seed_space),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        projected = svd_projection(filled, seeds)

    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert torch.allclose(projected.data, filled.data)
    assert torch.allclose(
        projected.data[0, :, 1], torch.zeros(2, dtype=torch.complex128)
    )


def test_svd_projection_ignores_zero_padded_bands_and_sources():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 2)
    packed_space = IndexSpace.linear(2)

    eigenvectors = Tensor(
        data=torch.tensor(
            [
                [[1.0, 0.0], [0.0, 0.0]],
                [[1.0, 0.0], [0.0, 1.0]],
            ],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )
    seeds = Tensor(
        data=torch.tensor(
            [
                [[1.0, 0.0], [0.0, 0.0]],
                [[1.0, 0.0], [0.0, 1.0]],
            ],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        projected = svd_projection(eigenvectors, seeds)

    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert torch.allclose(projected.data, eigenvectors.data)
    assert torch.allclose(
        projected.data[0, :, 1], torch.zeros(2, dtype=torch.complex128)
    )


def test_svd_projection_warns_but_keeps_full_active_source_block():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(1)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 2)
    packed_space = IndexSpace.linear(2)

    target = Tensor(
        data=torch.tensor(
            [[[1.0, 0.0], [0.0, 1.0]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )
    source = Tensor(
        data=torch.tensor(
            [[[1.0, 1.0], [0.0, 0.0]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        projected = svd_projection(target, source)

    assert [w for w in caught if issubclass(w.category, UserWarning)]
    gram = projected.h(-2, -1) @ projected
    assert torch.allclose(
        gram.data[0], torch.eye(2, dtype=torch.complex128), atol=1e-12
    )


def test_svd_projection_ignores_numerically_noisy_padded_columns():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(1)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 2)
    packed_space = IndexSpace.linear(2)

    target = Tensor(
        data=torch.tensor(
            [[[1.0, 1e-10], [0.0, 1e-10]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )
    source = Tensor(
        data=torch.tensor(
            [[[1.0, -1e-10], [0.0, 1e-10]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )

    projected = svd_projection(target, source)
    singular_values = torch.linalg.svdvals(projected.data[0])

    assert singular_values[1].abs() < 1e-12


def test_svd_projection_output_rank_is_bounded_by_target_rank():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(1)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 3)
    packed_space = IndexSpace.linear(3)

    target = Tensor(
        data=torch.tensor(
            [[[1.0, 0.0, 1e-9], [0.0, 1.0, -1e-9], [0.0, 0.0, 1e-9]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )
    source = Tensor(
        data=torch.tensor(
            [[[1.0, 0.5, -0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )

    projected = svd_projection(target, source)
    singular_values = torch.linalg.svdvals(projected.data[0])

    assert singular_values[2].abs() < 1e-12


def test_svd_projection_ignores_zero_padded_columns_in_middle_across_k():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 3)
    packed_space = IndexSpace.linear(3)

    target = Tensor(
        data=torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )
    source = Tensor(
        data=torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )

    projected = svd_projection(target, source)

    assert torch.allclose(projected.data, source.data)
    assert torch.allclose(
        projected.data[0, :, 1], torch.zeros(3, dtype=torch.complex128)
    )


def test_svd_projection_scatter_restores_original_source_column_positions():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(1)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 3)
    packed_space = IndexSpace.linear(3)

    target = Tensor(
        data=torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )
    source = Tensor(
        data=torch.tensor(
            [[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            dtype=torch.complex128,
        ),
        dims=(k_space, band_space, packed_space),
    )

    projected = svd_projection(target, source)
    expected = torch.tensor(
        [[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=torch.complex128,
    )

    assert torch.allclose(projected.data, expected)
    assert torch.allclose(
        projected.data[0, :, 1], torch.zeros(3, dtype=torch.complex128)
    )
    assert torch.allclose(
        projected.data[0, :, 0], torch.tensor([0.0, 1.0, 0.0], dtype=torch.complex128)
    )
    assert torch.allclose(
        projected.data[0, :, 2], torch.tensor([1.0, 0.0, 0.0], dtype=torch.complex128)
    )


def test_proj_wannierization_matches_explicit_fourier_then_svd():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)

    r0 = Offset(rep=ImmutableDenseMatrix([0]), space=lattice.affine)
    r1 = Offset(rep=ImmutableDenseMatrix([1]), space=lattice.affine)
    bloch_space = HilbertSpace.new([_mode(r0, "s")])
    local_seed_space = HilbertSpace.new([_mode(r0, "s"), _mode(r1, "s")])
    seed_columns = IndexSpace.linear(1)

    seeds = Tensor(
        data=torch.tensor([[1.0], [0.0]], dtype=torch.complex128),
        dims=(local_seed_space, seed_columns),
    )
    crystal_seeds = fourier_transform(k_space, bloch_space, local_seed_space) @ seeds
    eigenvectors = Tensor(
        data=crystal_seeds.data.clone(),
        dims=crystal_seeds.dims,
    )

    projected = proj_wannierization(
        eigenvectors, seeds, svd_threshold=1e-6, wannierize_lattice=False
    )
    expected = svd_projection(eigenvectors, crystal_seeds, svd_threshold=1e-6)

    assert projected.dims == expected.dims
    assert torch.allclose(projected.data, expected.data)


def test_proj_wannierization_infers_lattice_when_seed_columns_are_hilbert_labeled():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)

    r0 = Offset(rep=ImmutableDenseMatrix([0]), space=lattice.affine)
    r1 = Offset(rep=ImmutableDenseMatrix([1]), space=lattice.affine)
    bloch_space = HilbertSpace.new([_mode(r0, "s")])
    local_seed_space = HilbertSpace.new([_mode(r0, "s"), _mode(r1, "s")])
    seed_col_space = HilbertSpace.new([_mode(r0, "s")])

    seeds = Tensor(
        data=torch.tensor([[1.0], [0.0]], dtype=torch.complex128),
        dims=(local_seed_space, seed_col_space),
    )
    eigenvectors = fourier_transform(k_space, bloch_space, local_seed_space) @ seeds

    projected = proj_wannierization(
        eigenvectors, seeds, svd_threshold=1e-6, wannierize_lattice=True
    )

    assert isinstance(projected.dims[0], MomentumBlockSpace)
    inferred_offset = projected.dims[2].elements()[0].irrep_of(Offset)
    assert isinstance(inferred_offset.space, Lattice)
    assert inferred_offset.fractional().rep == ImmutableDenseMatrix([0])


def test_infer_wannier_bridge_rebases_seed_offsets_before_unit_cell_extraction():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(1)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 1)
    seed_space = HilbertSpace.new(
        [
            U1Basis(
                coef=sy.Integer(1),
                base=(
                    Offset(
                        rep=ImmutableDenseMatrix([sy.Rational(1, 2)]),
                        space=AffineSpace(ImmutableDenseMatrix([[2]])),
                    ),
                    "seed",
                ),
            )
        ]
    )

    eigenvectors = Tensor(
        data=torch.ones((k_space.dim, band_space.dim, 1), dtype=torch.complex128),
        dims=(k_space, band_space, IndexSpace.linear(1)),
    )

    bridge = _infer_wannier_bridge(eigenvectors, seed_space)

    assert bridge is not None
    inferred_offset = bridge.dims[2].elements()[0].irrep_of(Offset)
    assert inferred_offset.space.unit_cell["r0"].rep == ImmutableDenseMatrix([0])
    assert inferred_offset.fractional().rep == ImmutableDenseMatrix([0])


def test_svd_projection_lattice_output_keeps_lattice_backed_offsets_on_dim_2():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1, 0], [0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(1, 1)),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 1)
    seed_space = HilbertSpace.new(
        [
            U1Basis(
                coef=sy.Integer(1),
                base=(
                    Offset(
                        rep=ImmutableDenseMatrix(
                            [sy.Rational(1, 8), sy.Rational(1, 8)]
                        ),
                        space=lattice.affine,
                    ),
                    "seed",
                ),
            )
        ]
    )

    eigenvectors = Tensor(
        data=torch.ones((k_space.dim, band_space.dim, 1), dtype=torch.complex128),
        dims=(k_space, band_space, IndexSpace.linear(1)),
    )
    seeds = Tensor(
        data=torch.ones(
            (k_space.dim, band_space.dim, seed_space.dim), dtype=torch.complex128
        ),
        dims=(k_space, band_space, seed_space),
    )

    projected = svd_projection(eigenvectors, seeds, infer_lattice=True)

    inferred_offset = projected.dims[2].elements()[0].irrep_of(Offset)
    assert isinstance(inferred_offset.space, Lattice)
    assert str(inferred_offset) == "r[r0; 1/8, 1/8]"


# --- interpolate_path tests ---


def _recip_2d():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1, 0], [0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    return lattice.dual


def _recip_3d():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4, 4)),
        unit_cell={"r": ImmutableDenseMatrix([0, 0, 0])},
    )
    return lattice.dual


def test_interpolate_path_returns_bzpath_with_correct_n_points():
    recip = _recip_2d()
    waypoints = ["G", "X", "M"]
    kpoints = KPointSet.from_points(
        recip, {"G": (0, 0), "X": (0.5, 0), "M": (0.5, 0.5)}
    )
    path = interpolate_path(recip, waypoints, kpoints, n_points=50)

    assert isinstance(path, BzPath)
    assert isinstance(path.k_space, MomentumSpace)
    assert len(path.path_order) == 50
    assert path.k_space.dim == 50


def test_interpolate_path_waypoint_indices_match_waypoints():
    recip = _recip_2d()
    waypoints = ["G", "X", "M", "G"]
    kpoints = KPointSet.from_points(
        recip, {"G": (0, 0), "X": (0.5, 0), "M": (0.5, 0.5)}
    )
    path = interpolate_path(recip, waypoints, kpoints, n_points=100)

    assert len(path.waypoint_indices) == len(waypoints)
    assert len(path.path_order) == 100
    assert path.waypoint_indices[0] == 0
    assert path.waypoint_indices[-1] == 99
    assert path.labels == tuple(waypoints)

    elements = path.k_space.elements()
    for wp_pos, wp in zip(path.waypoint_indices, waypoints):
        k_idx = path.path_order[wp_pos]
        k = elements[k_idx]
        frac = np.array([float(k.rep[j, 0]) for j in range(recip.dim)])
        expected_k = kpoints.points[wp]
        expected = np.array([float(expected_k.rep[j, 0]) for j in range(recip.dim)])
        assert np.allclose(frac, expected, atol=1e-9)


def test_interpolate_path_requires_kpointset():
    recip = _recip_2d()
    with pytest.raises(TypeError, match="KPointSet"):
        interpolate_path(recip, ["G", "X"], None, n_points=10)


def test_interpolate_path_too_few_waypoints_raises():
    recip = _recip_2d()
    kpoints = KPointSet.from_points(recip, {"G": (0, 0)})
    with pytest.raises(ValueError, match="two waypoints"):
        interpolate_path(recip, ["G"], kpoints, n_points=10)


def test_interpolate_path_3d_lattice():
    recip = _recip_3d()
    waypoints = ["G", "X", "M", "G"]
    kpoints = KPointSet.from_points(
        recip, {"G": (0, 0, 0), "X": (0.5, 0, 0), "M": (0.5, 0.5, 0)}
    )
    path = interpolate_path(recip, waypoints, kpoints, n_points=80)

    assert len(path.path_order) == 80
    # Closed loop: first and last waypoint share one k-point, so k_space has
    # one fewer unique element than path length.
    assert path.k_space.dim == 79
    assert len(path.waypoint_indices) == 4
    assert len(path.labels) == 4


def test_interpolate_path_distributes_proportionally():
    recip = _recip_2d()
    waypoints = ["G", "X", "M"]
    kpoints = KPointSet.from_points(
        recip,
        {
            "G": (0, 0),
            "X": (sy.Rational(2, 3), 0),
            "M": (sy.Rational(2, 3), sy.Rational(1, 3)),
        },
    )
    path = interpolate_path(recip, waypoints, kpoints, n_points=100)

    idx0, idx1, idx2 = path.waypoint_indices
    seg1_count = idx1 - idx0
    seg2_count = idx2 - idx1

    # Segment 1 has length 2/3, segment 2 has length 1/3 (in Cartesian space
    # with unit-basis reciprocal lattice), so ~2:1 ratio.
    assert seg1_count > seg2_count
    assert abs(seg1_count / max(seg2_count, 1) - 2.0) < 0.5


def test_interpolate_path_path_positions_are_monotonic():
    recip = _recip_2d()
    waypoints = ["G", "X", "M", "G"]
    kpoints = KPointSet.from_points(
        recip, {"G": (0, 0), "X": (0.5, 0), "M": (0.5, 0.5)}
    )
    path = interpolate_path(recip, waypoints, kpoints, n_points=60)

    positions = np.array(path.path_positions)
    assert positions[0] == 0.0
    assert np.all(np.diff(positions) >= -1e-15)
    assert len(positions) == len(path.path_order)


def test_interpolate_path_closed_loop_deduplicates():
    recip = _recip_2d()
    waypoints = ["G", "X", "G"]
    kpoints = KPointSet.from_points(recip, {"G": (0, 0), "X": (0.5, 0)})
    path = interpolate_path(recip, waypoints, kpoints, n_points=20)

    assert len(path.path_order) == 20
    # First and last path positions map to the same k_space index.
    assert path.path_order[0] == path.path_order[-1]
    assert path.k_space.dim == 19


def test_interpolate_path_named_route_uses_kpointset():
    recip = _recip_2d()
    waypoints = ["Gamma", "X", "M", "Gamma"]
    kpoints = KPointSet.from_points(
        recip, {"Gamma": (0, 0), "X": (0.5, 0), "M": (0.5, 0.5)}
    )
    path = interpolate_path(recip, waypoints, kpoints, n_points=40)

    assert len(path.path_order) == 40
    assert path.labels == tuple(waypoints)

    elements = path.k_space.elements()
    first_k = elements[path.path_order[0]]
    frac = np.array([float(first_k.rep[j, 0]) for j in range(recip.dim)])
    assert np.allclose(frac, [0, 0], atol=1e-9)


def test_interpolate_path_named_route_missing_point_raises():
    recip = _recip_2d()
    waypoints = ["Gamma", "Z"]
    kpoints = KPointSet.from_points(recip, {"Gamma": (0, 0)})
    with pytest.raises(ValueError, match="not found"):
        interpolate_path(recip, waypoints, kpoints, n_points=10)


def test_interpolate_path_rebases_from_kpointset_source_recip():
    recip_target = _recip_2d()
    lattice_other = Lattice(
        basis=ImmutableDenseMatrix([[2, 0], [0, 1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(4, 4)),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    recip_other = lattice_other.dual

    kpoints = KPointSet.from_points(
        recip_other,
        {
            "G": (0, 0),
            "X": (sy.Rational(1, 2), sy.Rational(1, 4)),
        },
    )
    waypoints = ["G", "X"]
    path = interpolate_path(recip_target, waypoints, kpoints, n_points=8)
    elements = path.k_space.elements()
    first_k = elements[path.path_order[path.waypoint_indices[0]]]
    last_k = elements[path.path_order[path.waypoint_indices[1]]]

    expected_start = kpoints.points["G"].rebase(recip_target)
    expected_end = kpoints.points["X"].rebase(recip_target)
    assert first_k == expected_start
    assert last_k == expected_end


def test_interpolate_path_wraps_rebased_waypoints_to_fractional_cell():
    recip = _recip_2d()
    kpoints = KPointSet.from_points(
        recip,
        {
            "G": (0, 0),
            "X": (sy.Rational(3, 2), sy.Rational(-1, 4)),
        },
    )

    waypoints = ["G", "X"]
    path = interpolate_path(recip, waypoints, kpoints, n_points=8)
    elements = path.k_space.elements()
    end_k = elements[path.path_order[path.waypoint_indices[1]]]

    assert end_k == kpoints.points["X"].rebase(recip).fractional()
    assert end_k.rep == ImmutableDenseMatrix([sy.Rational(1, 2), sy.Rational(3, 4)])


def test_interpolate_path_can_preserve_unwrapped_rebased_waypoints():
    recip = _recip_2d()
    kpoints = KPointSet.from_points(
        recip,
        {
            "G": (0, 0),
            "X": (sy.Rational(3, 2), sy.Rational(-1, 4)),
        },
    )

    waypoints = ["G", "X"]
    path = interpolate_path(
        recip,
        waypoints,
        kpoints,
        n_points=8,
        wrap_fractional=False,
    )
    elements = path.k_space.elements()
    end_k = elements[path.path_order[path.waypoint_indices[1]]]

    assert end_k == kpoints.points["X"].rebase(recip)
    assert end_k.rep == ImmutableDenseMatrix([sy.Rational(3, 2), sy.Rational(-1, 4)])


def test_interpolate_path_accessible_via_ops():
    from qten.bands import interpolate_path as ip

    recip = _recip_2d()
    waypoints = ["G", "X"]
    kpoints = KPointSet.from_points(recip, {"G": (0, 0), "X": (0.5, 0)})
    path = ip(recip, waypoints, kpoints, n_points=10)
    assert isinstance(path, BzPath)


# --- bands_near_value_as_tensor_KHH tests ---


def _nondiag_band_tensor() -> Tensor:
    """Build a (2, 2, 2) Hamiltonian with non-diagonal anchor eigenbasis.

    H(k=Gamma) = [[0, 1], [1, 0]] has eigvecs (1,-1)/sqrt(2) (eigval -1)
    and (1, 1)/sqrt(2) (eigval +1).
    H(k=X)     = [[1, 2], [2, 3]] is used to exercise the projection math.
    """
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 2)

    h_gamma = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    h_x = torch.tensor([[1.0, 2.0], [2.0, 3.0]], dtype=torch.complex128)
    data = torch.stack([h_gamma, h_x], dim=0)
    return Tensor(data=data, dims=(k_space, band_space, band_space))


def test_bands_near_value_selects_single_band_at_gamma():
    tensor, _ = _band_tensor()

    result = nearest_bands(tensor, point="Gamma", close_to=-1.0, tol=1e-6)

    assert result.dims[0] == tensor.dims[0]
    assert isinstance(result.dims[1], IndexSpace)
    assert isinstance(result.dims[2], IndexSpace)
    assert result.dims[1].dim == 1
    assert result.dims[2].dim == 1
    # Diagonal H: eigenvector for eigenvalue -1 at Gamma is e_1, so the
    # projection just picks the (1, 1) diagonal entry at every k.
    expected = torch.tensor([[[-1.0]], [[1.0]]], dtype=torch.complex128)
    assert torch.allclose(result.data, expected)


def test_bands_near_value_selects_multiple_bands_in_tolerance_window():
    tensor, _ = _band_tensor()

    result = nearest_bands(tensor, point="Gamma", close_to=0.5, tol=1.6)

    assert result.dims[1].dim == 2
    assert result.dims[2].dim == 2
    expected = torch.zeros((2, 2, 2), dtype=torch.complex128)
    expected[0] = torch.diag(torch.tensor([-1.0, 2.0], dtype=torch.complex128))
    expected[1] = torch.diag(torch.tensor([1.0, 3.0], dtype=torch.complex128))
    assert torch.allclose(result.data, expected)


def test_bands_near_value_with_points_dict_non_gamma():
    tensor, _ = _band_tensor()

    result = nearest_bands(
        tensor,
        point="X",
        close_to=1.0,
        tol=1e-6,
        points={"X": (0.5,)},
    )

    assert result.dims[1].dim == 1
    # At X the eigenvalue 1.0 belongs to band 1; the projection picks (1, 1).
    expected = torch.tensor([[[-1.0]], [[1.0]]], dtype=torch.complex128)
    assert torch.allclose(result.data, expected)


def test_bands_near_value_with_explicit_fractional_tuple():
    tensor, _ = _band_tensor()

    result = nearest_bands(tensor, point=(0.5,), close_to=3.0, tol=1e-6)

    assert result.dims[1].dim == 1
    # Band 2 (eigvalue 3 at X) projects to (2, 2) diagonal entries.
    expected = torch.tensor([[[2.0]], [[3.0]]], dtype=torch.complex128)
    assert torch.allclose(result.data, expected)


def test_bands_near_value_empty_subspace_when_no_match():
    tensor, _ = _band_tensor()

    result = nearest_bands(tensor, close_to=1000.0, tol=1e-6)

    assert result.dims[1].dim == 0
    assert result.dims[2].dim == 0
    assert result.data.shape == (2, 0, 0)


def test_bands_near_value_non_diagonal_projection_math():
    tensor = _nondiag_band_tensor()

    result = nearest_bands(tensor, point="Gamma", close_to=-1.0, tol=1e-6)

    # Selected eigenvector at Gamma is v = (1, -1)/sqrt(2).
    # v^H H(Gamma) v = -1, v^H H(X) v = 0.5*(1 - 2 - 2 + 3) = 0.
    assert result.dims[1].dim == 1
    expected = torch.tensor([[[-1.0]], [[0.0]]], dtype=torch.complex128)
    assert torch.allclose(result.data, expected, atol=1e-10)


def test_bands_near_value_wraps_fractional_coordinates():
    tensor, _ = _band_tensor()

    result = nearest_bands(tensor, point=(1.0,), close_to=-1.0, tol=1e-6)

    # (1.0,) wraps to Gamma = (0,), so this matches the Gamma selection.
    expected = torch.tensor([[[-1.0]], [[1.0]]], dtype=torch.complex128)
    assert torch.allclose(result.data, expected)


def test_bands_near_value_unknown_label_without_points_raises():
    tensor, _ = _band_tensor()

    with pytest.raises(KeyError, match="not found"):
        nearest_bands(tensor, point="Z")


def test_bands_near_value_dimension_mismatch_raises():
    tensor, _ = _band_tensor()

    with pytest.raises(ValueError, match="coordinates"):
        nearest_bands(tensor, point=(0.0, 0.0))


def test_bands_near_value_rejects_wrong_rank():
    lattice = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2)),
        unit_cell={"r": ImmutableDenseMatrix([0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = _space("band", 2)
    data = torch.zeros((2, 2), dtype=torch.complex128)
    rank2 = Tensor(data=data, dims=(k_space, band_space))

    with pytest.raises(ValueError, match="rank 3"):
        nearest_bands(rank2)
