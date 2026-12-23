from collections import OrderedDict
import math

import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice, Offset
from qten.linalg.tensors import Tensor
from qten.phys import Spin
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import (
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    brillouin_zone,
)
from qten.topology import (
    berry_curvature,
    chern_number,
    fubini_study_metric,
    quantum_geometric_tensor,
    z2_indices,
)


def _chern_insulator(boundary_basis: ImmutableDenseMatrix) -> Tensor:
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(boundary_basis),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("band", i),)) for i in range(2)
    )
    blocks = []
    for k in k_space.elements():
        kx = 2.0 * torch.pi * float(k.rep[0])
        ky = 2.0 * torch.pi * float(k.rep[1])
        dx = torch.sin(torch.tensor(kx, dtype=torch.float64))
        dy = torch.sin(torch.tensor(ky, dtype=torch.float64))
        dz = -1.0 + torch.cos(torch.tensor(kx)) + torch.cos(torch.tensor(ky))
        blocks.append(
            torch.stack(
                (
                    torch.stack((dz, dx - 1j * dy)),
                    torch.stack((dx + 1j * dy, -dz)),
                )
            ).to(torch.complex128)
        )
    return Tensor(data=torch.stack(blocks), dims=(k_space, band_space, band_space))


def _dimensional_hamiltonian(sizes: tuple[int, ...]) -> Tensor:
    dimension = len(sizes)
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(dimension),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*sizes)),
        unit_cell={"r": ImmutableDenseMatrix.zeros(dimension, 1)},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("band", i),)) for i in range(2)
    )
    blocks = []
    for momentum in k_space.elements():
        angles = [2.0 * torch.pi * float(value) for value in momentum.rep]
        dx = sum(torch.sin(torch.tensor(angle)) for angle in angles)
        dz = 2.0 + sum(torch.cos(torch.tensor(angle)) for angle in angles)
        blocks.append(torch.stack((torch.stack((dz, dx)), torch.stack((dx, -dz)))))
    return Tensor(
        data=torch.stack(blocks).to(torch.complex128),
        dims=(k_space, band_space, band_space),
    )


def _trivial_insulator(boundary_basis: ImmutableDenseMatrix) -> Tensor:
    hamiltonian = _chern_insulator(boundary_basis)
    block = torch.diag(torch.tensor([-1.0, 1.0], dtype=torch.complex128))
    return Tensor(
        data=block.expand(hamiltonian.data.shape[0], -1, -1).clone(),
        dims=hamiltonian.dims,
    )


def test_quantum_geometry_components_are_consistent():
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(16, 16))

    qgt = quantum_geometric_tensor(hamiltonian, n_occupied=1)
    metric = fubini_study_metric(hamiltonian, n_occupied=1)
    curvature = berry_curvature(hamiltonian, n_occupied=1)

    assert isinstance(qgt, Tensor)
    assert qgt.dims[0] is hamiltonian.dims[0]
    assert qgt.data.shape == (16 * 16, 2, 2)
    assert torch.allclose(metric.data, qgt.data.real)
    assert torch.allclose(curvature.data, 2.0 * qgt.data.imag)
    assert torch.allclose(metric.data[..., 0, 1], metric.data[..., 1, 0])
    assert torch.all(torch.linalg.eigvalsh(metric.data) > -1e-12)


def test_chern_number_exposes_robust_and_geometric_methods():
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(24, 24))

    fhs = chern_number(hamiltonian, n_occupied=1)
    geometric = chern_number(hamiltonian, n_occupied=1, method="qgt")

    assert fhs["chern"] == pytest.approx(-1.0, abs=1e-12)
    assert fhs["nearest_integer"] == -1
    assert geometric["chern"] == pytest.approx(fhs["chern"], abs=0.1)
    assert geometric["fubini_study_metric"].data.shape == (24 * 24, 2, 2)
    assert geometric["berry_curvature"].data.shape == (24 * 24, 2, 2)


def test_trivial_insulator_has_zero_chern_number():
    hamiltonian = _trivial_insulator(ImmutableDenseMatrix.diag(8, 8))

    assert chern_number(hamiltonian, 1)["chern"] == pytest.approx(0.0, abs=1e-12)
    assert chern_number(hamiltonian, 1, method="qgt")["chern"] == pytest.approx(
        0.0, abs=1e-12
    )


@pytest.mark.parametrize("n_occupied", [0, 2])
def test_chern_number_rejects_invalid_occupied_count(n_occupied):
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(4, 4))

    with pytest.raises(ValueError, match="strictly between"):
        chern_number(hamiltonian, n_occupied)


def test_chern_number_rejects_invalid_method():
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(4, 4))

    with pytest.raises(ValueError, match="method must be"):
        chern_number(hamiltonian, 1, method="invalid")  # type: ignore[call-overload]


def test_qgt_chern_diagonalizes_once(monkeypatch):
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(8, 8))
    original_eigh = torch.linalg.eigh
    calls = 0

    def counting_eigh(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_eigh(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", counting_eigh)

    chern_number(hamiltonian, n_occupied=1, method="qgt")

    assert calls == 1


@pytest.mark.parametrize("method", ["fhs", "qgt"])
def test_chern_gap_warning_is_emitted_once_at_public_call(method):
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(4, 4))

    with pytest.warns(RuntimeWarning) as recorded:
        chern_number(
            hamiltonian,
            n_occupied=1,
            gap_tolerance=float("inf"),
            method=method,
        )

    assert len(recorded) == 1
    assert recorded[0].filename == __file__


def test_sheared_cell_quantum_geometry_stays_flat():
    hamiltonian = _chern_insulator(ImmutableDenseMatrix([[8, 2], [0, 8]]))

    qgt = quantum_geometric_tensor(hamiltonian, 1)
    assert qgt.data.shape == (64, 2, 2)
    assert qgt.dims[0] is hamiltonian.dims[0]
    assert berry_curvature(hamiltonian, 1).data.shape == (64, 2, 2)
    fhs = chern_number(hamiltonian, 1)
    assert fhs["berry_flux"].data.shape == (64,)
    assert fhs["berry_flux"].dims == (hamiltonian.dims[0],)
    assert fhs["chern"] == pytest.approx(-1.0, abs=1e-12)


def test_quantum_geometry_follows_momentum_space_order():
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(6, 4))
    reference = quantum_geometric_tensor(hamiltonian, 1)

    reversed_momenta = tuple(reversed(hamiltonian.dims[0].elements()))
    reordered_space = MomentumSpace(
        OrderedDict((momentum, i) for i, momentum in enumerate(reversed_momenta))
    )
    source_index = hamiltonian.dims[0].structure
    reordered_hamiltonian = Tensor(
        data=torch.stack(
            [hamiltonian.data[source_index[momentum]] for momentum in reversed_momenta]
        ),
        dims=(reordered_space, hamiltonian.dims[1], hamiltonian.dims[2]),
    )

    reordered = quantum_geometric_tensor(reordered_hamiltonian, 1)

    assert reordered.dims[0] is reordered_space
    for momentum in reversed_momenta:
        assert torch.allclose(
            reordered.data[reordered_space.structure[momentum]],
            reference.data[hamiltonian.dims[0].structure[momentum]],
        )


def test_fhs_flux_follows_momentum_space_order():
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(6, 4))
    reference = chern_number(hamiltonian, 1)["berry_flux"]

    reversed_momenta = tuple(reversed(hamiltonian.dims[0].elements()))
    reordered_space = MomentumSpace(
        OrderedDict((momentum, i) for i, momentum in enumerate(reversed_momenta))
    )
    source_index = hamiltonian.dims[0].structure
    reordered_hamiltonian = Tensor(
        data=torch.stack(
            [hamiltonian.data[source_index[momentum]] for momentum in reversed_momenta]
        ),
        dims=(reordered_space, hamiltonian.dims[1], hamiltonian.dims[2]),
    )

    reordered = chern_number(reordered_hamiltonian, 1)["berry_flux"]

    for momentum in reversed_momenta:
        assert reordered.data[
            reordered_space.structure[momentum]
        ].item() == pytest.approx(
            reference.data[hamiltonian.dims[0].structure[momentum]].item()
        )


def test_quantum_geometry_aligns_reordered_band_axes():
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(6, 4))
    reference = quantum_geometric_tensor(hamiltonian, 1)
    reordered_columns = hamiltonian.dims[2][[1, 0]]
    reordered_hamiltonian = Tensor(
        data=hamiltonian.data[..., [1, 0]],
        dims=(hamiltonian.dims[0], hamiltonian.dims[1], reordered_columns),
    )

    reordered = quantum_geometric_tensor(reordered_hamiltonian, 1)

    assert torch.allclose(reordered.data, reference.data)


@pytest.mark.parametrize("axis", [1, 2])
def test_quantum_geometry_rejects_non_hilbert_band_axes(axis):
    hamiltonian = _chern_insulator(ImmutableDenseMatrix.diag(4, 4))
    dims = list(hamiltonian.dims)
    dims[axis] = IndexSpace.linear(2)
    invalid = Tensor(data=hamiltonian.data, dims=tuple(dims))

    with pytest.raises(TypeError, match=f"The {'second' if axis == 1 else 'third'}"):
        quantum_geometric_tensor(invalid, 1)


@pytest.mark.parametrize("sizes", [(8,), (4, 4, 4)])
def test_quantum_geometry_supports_one_and_three_dimensions(sizes):
    hamiltonian = _dimensional_hamiltonian(sizes)
    dimension = len(sizes)

    qgt = quantum_geometric_tensor(hamiltonian, 1)
    metric = fubini_study_metric(hamiltonian, 1)
    curvature = berry_curvature(hamiltonian, 1)

    expected_shape = (hamiltonian.dims[0].dim, dimension, dimension)
    assert qgt.data.shape == expected_shape
    assert metric.data.shape == expected_shape
    assert curvature.data.shape == expected_shape
    assert qgt.dims[0] is hamiltonian.dims[0]
    assert torch.allclose(curvature.data, -curvature.data.transpose(-2, -1))

    with pytest.raises(ValueError, match="two-dimensional"):
        chern_number(hamiltonian, 1)


def _pauli():
    identity = torch.eye(2, dtype=torch.complex128)
    sigma_x = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    sigma_y = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128)
    sigma_z = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128)
    return identity, sigma_x, sigma_y, sigma_z


def _wilson_dirac_hamiltonian(mass: float, shape: tuple[int, ...] = (4, 4, 4)):
    dimension = len(shape)
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(dimension),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"r": ImmutableDenseMatrix.zeros(dimension, 1)},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("band", orbital, spin),))
        for orbital in range(2)
        for spin in range(2)
    )
    identity, sigma_x, sigma_y, sigma_z = _pauli()
    beta = torch.kron(sigma_z, identity)
    alphas = (
        torch.kron(sigma_x, sigma_x),
        torch.kron(sigma_x, sigma_y),
        torch.kron(sigma_x, sigma_z),
    )
    blocks = []
    for momentum in k_space.elements():
        angles = [2.0 * math.pi * float(momentum.rep[i]) for i in range(dimension)]
        mass_term = mass + sum(math.cos(angle) for angle in angles)
        block = mass_term * beta
        for angle, alpha in zip(angles, alphas):
            block = block + math.sin(angle) * alpha
        blocks.append(block)
    hamiltonian = Tensor(
        data=torch.stack(blocks),
        dims=(k_space, band_space, band_space),
    )
    inversion = Tensor(
        data=beta.expand(hamiltonian.data.shape[0], -1, -1).clone(),
        dims=hamiltonian.dims,
    )
    return hamiltonian, inversion


@pytest.mark.parametrize(
    ("mass", "indices"),
    [
        (-2.0, (1, 0, 0, 0)),
        (-4.0, (0, 0, 0, 0)),
        (0.0, (0, 1, 1, 1)),
    ],
)
def test_z2_parity_indices_of_wilson_dirac_phases(mass, indices):
    hamiltonian, inversion = _wilson_dirac_hamiltonian(mass)

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="parity",
    )

    assert result["method"] == "parity"
    assert result["indices"] == indices
    assert result["direct_gap"] > 0.1


def test_z2_auto_uses_parity_when_inversion_is_supplied():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0)

    result = z2_indices(hamiltonian, n_occupied=2, inversion=inversion)

    assert result["method"] == "parity"
    assert result["indices"] == (1, 0, 0, 0)


def test_z2_wilson_indices_agree_with_parity_for_strong_ti():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0)

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="wilson",
        n_loop=16,
        n_perp=9,
    )

    assert result["method"] == "wilson"
    assert result["indices"] == (1, 0, 0, 0)
    assert result["min_gap"] > 0.1


def test_z2_rejects_odd_occupied_count():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0)

    with pytest.raises(ValueError, match="even occupied count"):
        z2_indices(hamiltonian, n_occupied=1, inversion=inversion, method="parity")


def test_z2_rejects_full_occupation():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))

    with pytest.raises(ValueError, match="strictly between"):
        z2_indices(hamiltonian, n_occupied=4, inversion=inversion, method="parity")


def test_z2_rejects_invalid_method():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))

    with pytest.raises(ValueError, match="method must be"):
        z2_indices(hamiltonian, 2, inversion=inversion, method="invalid")  # type: ignore[call-overload]


def test_z2_rejects_one_dimensional_hamiltonian():
    hamiltonian = _dimensional_hamiltonian((8,))

    with pytest.raises(ValueError, match="two- or three-dimensional"):
        z2_indices(hamiltonian, n_occupied=1, method="wilson")


@pytest.mark.parametrize(
    ("mass", "indices"),
    [
        (-1.0, (1,)),
        (-3.0, (0,)),
    ],
)
def test_z2_parity_indices_of_two_dimensional_wilson_dirac(mass, indices):
    hamiltonian, inversion = _wilson_dirac_hamiltonian(mass, shape=(4, 4))

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="parity",
    )

    assert result["method"] == "parity"
    assert result["indices"] == indices
    assert result["direct_gap"] > 0.1


def test_z2_wilson_indices_agree_with_parity_in_two_dimensions():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-1.0, shape=(4, 4))

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="wilson",
        n_loop=16,
        n_perp=9,
    )

    assert result["method"] == "wilson"
    assert result["indices"] == (1,)
    assert result["min_gap"] > 0.1


def test_z2_two_dimensional_odd_mesh_interpolates_trim():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-1.0, shape=(3, 3))

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="parity",
    )

    assert result["indices"] == (1,)
    assert result["direct_gap"] > 0.1


def test_z2_parity_requires_inversion_or_offset_labels():
    hamiltonian, _inversion = _wilson_dirac_hamiltonian(-2.0)

    with pytest.raises(RuntimeError, match="Cannot build inversion"):
        z2_indices(hamiltonian, n_occupied=2, method="parity")


def test_z2_both_prefers_parity_indices():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0)

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="both",
        n_loop=16,
        n_perp=9,
    )

    assert result["method"] == "both"
    assert result["indices"] == (1, 0, 0, 0)
    assert result["parity"]["indices"] == (1, 0, 0, 0)
    assert result["wilson"]["indices"] == (1, 0, 0, 0)


def test_z2_both_two_dimensional_quantum_spin_hall():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-1.0, shape=(4, 4))

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="both",
        n_loop=16,
        n_perp=9,
    )

    assert result["method"] == "both"
    assert result["indices"] == (1,)
    assert result["parity"]["indices"] == (1,)
    assert result["wilson"]["indices"] == (1,)


def test_z2_auto_falls_back_to_wilson_without_inversion():
    hamiltonian, _inversion = _wilson_dirac_hamiltonian(-2.0)

    with pytest.warns(RuntimeWarning, match="Parity method unavailable"):
        result = z2_indices(
            hamiltonian,
            n_occupied=2,
            method="auto",
            n_loop=16,
            n_perp=9,
        )

    assert result["method"] == "wilson"
    assert result["indices"] == (1, 0, 0, 0)


def _two_site_bonding_insulator(shape: tuple[int, ...] = (4, 4, 4)) -> Tensor:
    dimension = len(shape)
    zeros = ImmutableDenseMatrix.zeros(dimension, 1)
    b_rep = ImmutableDenseMatrix([sy.Rational(1, 2)] + [0] * (dimension - 1))
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(dimension),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"A": zeros, "B": b_rep},
    )
    k_space = brillouin_zone(lattice.dual)
    site_a = Offset(rep=zeros, space=lattice)
    site_b = Offset(rep=b_rep, space=lattice)
    band_space = HilbertSpace.new(
        [
            U1Basis.new(site_a, Spin.up),
            U1Basis.new(site_a, Spin.down),
            U1Basis.new(site_b, Spin.up),
            U1Basis.new(site_b, Spin.down),
        ]
    )
    hopping = torch.zeros((4, 4), dtype=torch.complex128)
    hopping[0, 2] = hopping[2, 0] = 1.0
    hopping[1, 3] = hopping[3, 1] = 1.0
    return Tensor(
        data=hopping.expand(k_space.dim, -1, -1).clone(),
        dims=(k_space, band_space, band_space),
    )


def test_z2_parity_assembles_inversion_from_offset_labels():
    hamiltonian = _two_site_bonding_insulator()

    result = z2_indices(hamiltonian, n_occupied=2, method="parity")

    assert result["method"] == "parity"
    assert result["indices"] == (0, 0, 0, 0)
    assert result["direct_gap"] == pytest.approx(2.0)


def test_z2_parity_assembles_inversion_in_two_dimensions():
    hamiltonian = _two_site_bonding_insulator(shape=(4, 4))

    result = z2_indices(hamiltonian, n_occupied=2, method="parity")

    assert result["method"] == "parity"
    assert result["indices"] == (0,)
    assert result["direct_gap"] == pytest.approx(2.0)


def test_z2_wilson_centers_sit_at_the_bond_midpoint():
    # The bonding orbital of A(0) and B(1/2) is centered at x = 1/4.
    hamiltonian = _two_site_bonding_insulator(shape=(4, 4))

    result = z2_indices(hamiltonian, n_occupied=2, method="wilson")

    along_x = result["planes"][(0, 0.0)]["wcc"].data
    along_y = result["planes"][(1, 0.0)]["wcc"].data
    assert torch.allclose(along_x, torch.full_like(along_x, 0.25), atol=1e-8)
    assert torch.allclose(
        torch.minimum(along_y, 1.0 - along_y), torch.zeros_like(along_y), atol=1e-8
    )


def test_z2_even_mesh_interpolant_is_hermitian_between_grid_points():
    from qten.topology.z2 import _fourier_interpolate, _split_nyquist

    generator = torch.Generator().manual_seed(0)
    shape = (4, 2)
    raw = torch.randn((*shape, 3, 3), dtype=torch.complex128, generator=generator)
    mesh = raw + raw.transpose(-1, -2).conj()
    hoppings, r_axes = _split_nyquist(torch.fft.ifftn(mesh, dim=(0, 1)), shape)

    off_grid = _fourier_interpolate(hoppings, [0.13, 0.37], r_axes)
    assert torch.allclose(off_grid, off_grid.transpose(-1, -2).conj(), atol=1e-12)
    on_grid = _fourier_interpolate(hoppings, [0.25, 0.5], r_axes)
    assert torch.allclose(on_grid, mesh[1, 1], atol=1e-12)


def test_z2_auto_uses_offset_assembled_parity():
    hamiltonian = _two_site_bonding_insulator()

    result = z2_indices(hamiltonian, n_occupied=2)

    assert result["method"] == "parity"
    assert result["indices"] == (0, 0, 0, 0)


def test_z2_parity_on_odd_mesh_interpolates_trim():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0, shape=(3, 3, 3))

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="parity",
    )

    assert result["indices"] == (1, 0, 0, 0)
    assert result["direct_gap"] > 0.1


def test_z2_wilson_indices_of_weak_ti():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(0.0)

    result = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="wilson",
        n_loop=16,
        n_perp=9,
    )

    assert result["method"] == "wilson"
    assert result["indices"] == (0, 1, 1, 1)


def test_z2_rejects_sheared_periodic_cell():
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(
            ImmutableDenseMatrix([[2, 1, 0], [0, 2, 0], [0, 0, 2]])
        ),
        unit_cell={"r": ImmutableDenseMatrix.zeros(3, 1)},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("band", i),)) for i in range(4)
    )
    identity = torch.eye(4, dtype=torch.complex128)
    hamiltonian = Tensor(
        data=identity.expand(k_space.dim, -1, -1).clone(),
        dims=(k_space, band_space, band_space),
    )

    with pytest.raises(ValueError, match="diagonal periodic cell"):
        z2_indices(hamiltonian, n_occupied=2, method="wilson")


def test_z2_rejects_sheared_two_dimensional_cell():
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[2, 1], [0, 2]])),
        unit_cell={"r": ImmutableDenseMatrix.zeros(2, 1)},
    )
    k_space = brillouin_zone(lattice.dual)
    band_space = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("band", i),)) for i in range(4)
    )
    identity = torch.eye(4, dtype=torch.complex128)
    hamiltonian = Tensor(
        data=identity.expand(k_space.dim, -1, -1).clone(),
        dims=(k_space, band_space, band_space),
    )

    with pytest.raises(ValueError, match="diagonal periodic cell"):
        z2_indices(hamiltonian, n_occupied=2, method="wilson")


def test_z2_both_requires_parity():
    hamiltonian, _inversion = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))

    with pytest.raises(RuntimeError, match="Cannot build inversion"):
        z2_indices(
            hamiltonian,
            n_occupied=2,
            method="both",
            n_loop=8,
            n_perp=5,
        )


def test_z2_parity_pairs_inversion_by_momentum_labels():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))
    k_space = hamiltonian.dims[0]
    gauged_h_blocks = []
    gauged_i_blocks = []
    for sector, momentum in enumerate(k_space.elements()):
        kx, ky, kz = (float(momentum.rep[i]) for i in range(3))
        theta = 2.0 * math.pi * (kx + 2.0 * ky + 4.0 * kz)
        phases = torch.exp(1j * theta * torch.arange(1, 5, dtype=torch.float64)).to(
            torch.complex128
        )
        unitary = torch.diag(phases)
        gauged_h_blocks.append(
            unitary @ hamiltonian.data[sector] @ unitary.conj().transpose(-2, -1)
        )
        gauged_i_blocks.append(
            unitary @ inversion.data[sector] @ unitary.conj().transpose(-2, -1)
        )
    gauged_h = Tensor(data=torch.stack(gauged_h_blocks), dims=hamiltonian.dims)
    gauged_i = Tensor(data=torch.stack(gauged_i_blocks), dims=inversion.dims)

    reversed_momenta = tuple(reversed(k_space.elements()))
    reordered_space = MomentumSpace(
        OrderedDict((momentum, i) for i, momentum in enumerate(reversed_momenta))
    )
    source_index = k_space.structure
    reordered_inversion = Tensor(
        data=torch.stack(
            [gauged_i.data[source_index[momentum]] for momentum in reversed_momenta]
        ),
        dims=(reordered_space, inversion.dims[1], inversion.dims[2]),
    )

    result = z2_indices(
        gauged_h,
        n_occupied=2,
        inversion=reordered_inversion,
        method="parity",
    )

    assert result["indices"] == (1, 0, 0, 0)


def test_z2_parity_aligns_reordered_band_axes():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))
    reference = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="parity",
    )["indices"]
    order = [1, 0, 3, 2]
    reordered_columns = hamiltonian.dims[2][order]
    reordered = Tensor(
        data=hamiltonian.data[..., order],
        dims=(hamiltonian.dims[0], hamiltonian.dims[1], reordered_columns),
    )

    result = z2_indices(
        reordered,
        n_occupied=2,
        inversion=inversion,
        method="parity",
    )

    assert result["indices"] == reference


def test_z2_parity_returns_labeled_tensors():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0)

    parity = z2_indices(hamiltonian, n_occupied=2, inversion=inversion, method="parity")
    eigenvalues = next(iter(parity["diagnostics"].values()))["parity_eigenvalues"]
    assert isinstance(eigenvalues, Tensor)
    assert eigenvalues.data.shape == (2,)

    wilson = z2_indices(
        hamiltonian,
        n_occupied=2,
        inversion=inversion,
        method="wilson",
        n_loop=16,
        n_perp=9,
    )
    plane = next(iter(wilson["planes"].values()))
    assert isinstance(plane["wcc"], Tensor)
    assert isinstance(plane["gap_pos"], Tensor)
    assert isinstance(plane["sweep"], Tensor)
    assert plane["wcc"].data.shape[0] == 9
    assert plane["wcc"].data.shape[1] == 2


def test_z2_warns_when_time_reversal_is_broken():
    hamiltonian = _two_site_bonding_insulator()
    zeeman = torch.diag(torch.tensor([0.3, -0.3, 0.3, -0.3], dtype=torch.complex128))
    broken = Tensor(data=hamiltonian.data + zeeman, dims=hamiltonian.dims)

    with pytest.warns(RuntimeWarning, match="Kramers-degenerate|Time-reversal"):
        z2_indices(broken, n_occupied=2, method="parity")


def test_z2_accepts_diagonal_momentum_block_space():
    hamiltonian, inversion = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))
    momenta = tuple(hamiltonian.dims[0].elements())
    pair_space = MomentumBlockSpace(
        structure=OrderedDict(
            ((momentum, momentum), i) for i, momentum in enumerate(momenta)
        )
    )
    blocked = Tensor(
        data=hamiltonian.data,
        dims=(pair_space, hamiltonian.dims[1], hamiltonian.dims[2]),
    )
    inversion_blocked = Tensor(data=inversion.data, dims=blocked.dims)

    result = z2_indices(
        blocked, n_occupied=2, inversion=inversion_blocked, method="parity"
    )

    assert result["indices"] == (1, 0, 0, 0)


def test_z2_rejects_off_diagonal_momentum_blocks():
    hamiltonian, _inversion = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))
    momenta = tuple(hamiltonian.dims[0].elements())
    pairs = tuple(
        (momenta[i], momenta[(i + 1) % len(momenta)]) for i in range(len(momenta))
    )
    pair_space = MomentumBlockSpace(
        structure=OrderedDict((pair, i) for i, pair in enumerate(pairs))
    )
    blocked = Tensor(
        data=hamiltonian.data,
        dims=(pair_space, hamiltonian.dims[1], hamiltonian.dims[2]),
    )

    with pytest.raises(ValueError, match="diagonal momentum-block"):
        z2_indices(blocked, n_occupied=2, method="wilson")


def test_z2_scale_invariance_and_strict_validation():
    # 1. Broken-inversion Kramers model must be rejected at all energy scales
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={"r": ImmutableDenseMatrix.zeros(2, 1)},
    )
    k_space = brillouin_zone(lattice.dual)
    origin = Offset(rep=ImmutableDenseMatrix([0, 0]), space=lattice)
    band_space = HilbertSpace.new(
        [
            U1Basis.new(origin, ("orb", 0), Spin.up),
            U1Basis.new(origin, ("orb", 0), Spin.down),
            U1Basis.new(origin, ("orb", 1), Spin.up),
            U1Basis.new(origin, ("orb", 1), Spin.down),
        ]
    )
    h_base_2x2 = torch.tensor([[-1.0, 0.002], [0.002, 1.0]], dtype=torch.complex128)
    eye2 = torch.eye(2, dtype=torch.complex128)
    h_broken_mat = torch.kron(h_base_2x2, eye2)
    inv_mat = torch.kron(
        torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128), eye2
    )
    n_k = k_space.dim
    inv_t = Tensor(
        data=inv_mat.unsqueeze(0).expand(n_k, -1, -1).clone(),
        dims=(k_space, band_space, band_space),
    )

    for scale in (1.0, 1e-6, 1e-100, 1e100):
        h_scaled = Tensor(
            data=(scale * h_broken_mat).unsqueeze(0).expand(n_k, -1, -1).clone(),
            dims=(k_space, band_space, band_space),
        )
        with pytest.raises(RuntimeError, match="Inversion is not resolved"):
            z2_indices(
                h_scaled,
                n_occupied=2,
                inversion=inv_t,
                method="parity",
                parity_tolerance=1e-5,
            )

    # 2. Valid Z2 model is scale-invariant across positive energy rescalings
    h_valid, inv_valid = _wilson_dirac_hamiltonian(-2.0, shape=(2, 2, 2))
    ref_parity = z2_indices(
        h_valid, n_occupied=2, inversion=inv_valid, method="parity", gap_tolerance=0.0
    )
    for scale in (1e-6, 1e6):
        h_s = Tensor(data=scale * h_valid.data, dims=h_valid.dims)
        got_p = z2_indices(
            h_s, n_occupied=2, inversion=inv_valid, method="parity", gap_tolerance=0.0
        )
        assert got_p["indices"] == ref_parity["indices"]
        assert math.isclose(
            got_p["direct_gap"], scale * ref_parity["direct_gap"], rel_tol=1e-12
        )
        for bits in ref_parity["diagnostics"]:
            assert math.isclose(
                got_p["diagnostics"][bits]["commutator_error"],
                ref_parity["diagnostics"][bits]["commutator_error"],
                rel_tol=1e-10,
                abs_tol=1e-14,
            )

    # 3. Tolerance, zero-Hamiltonian, and non-finite input validation
    for bad_tol in (float("nan"), float("inf"), -1e-6, True):
        with pytest.raises(ValueError):
            z2_indices(
                h_valid,
                n_occupied=2,
                inversion=inv_valid,
                method="parity",
                parity_tolerance=bad_tol,
            )
        with pytest.raises(ValueError):
            z2_indices(
                h_valid,
                n_occupied=2,
                inversion=inv_valid,
                method="parity",
                kramers_tolerance=bad_tol,
            )
        with pytest.raises(ValueError):
            z2_indices(
                h_valid,
                n_occupied=2,
                inversion=inv_valid,
                method="parity",
                gap_tolerance=bad_tol,
            )

    with pytest.raises(ValueError):
        z2_indices(h_valid, n_occupied=True, inversion=inv_valid, method="parity")
    with pytest.raises(ValueError):
        z2_indices(h_valid, n_occupied=2, method="wilson", n_loop=True)

    h_zero = Tensor(data=torch.zeros_like(h_valid.data), dims=h_valid.dims)
    with pytest.raises(RuntimeError, match="Hamiltonian vanishes"):
        z2_indices(h_zero, n_occupied=2, inversion=inv_valid, method="parity")

    h_nan_data = h_valid.data.clone()
    h_nan_data[0, 0, 0] = complex(float("nan"), 0.0)
    h_nan = Tensor(data=h_nan_data, dims=h_valid.dims)
    with pytest.raises(ValueError, match="non-finite"):
        z2_indices(h_nan, n_occupied=2, inversion=inv_valid, method="parity")

    # 4. Time-reversal diagnostic warns consistently under tiny energy rescaling
    h_tr = _two_site_bonding_insulator()
    zeeman = torch.diag(torch.tensor([0.3, -0.3, 0.3, -0.3], dtype=torch.complex128))
    h_tr_broken = h_tr.data + zeeman
    for scale in (1.0, 1e-6):
        broken_s = Tensor(data=scale * h_tr_broken, dims=h_tr.dims)
        with pytest.warns(RuntimeWarning, match="Kramers-degenerate|Time-reversal"):
            z2_indices(broken_s, n_occupied=2, method="parity", gap_tolerance=0.0)


def test_chern_number_entry_validation_and_gapless_warning():
    h_valid = _chern_insulator(ImmutableDenseMatrix.diag(4, 4))

    # Reject bool n_occupied
    with pytest.raises(ValueError, match="n_occupied"):
        chern_number(h_valid, n_occupied=True)

    # Reject NaN, negative, or bool gap_tolerance (+inf is valid as an always-warn threshold)
    for bad_tol in (float("nan"), float("-inf"), -1e-6, True):
        with pytest.raises(ValueError, match="gap_tolerance"):
            chern_number(h_valid, gap_tolerance=bad_tol)

    # Reject non-finite Hamiltonian
    h_nan_data = h_valid.data.clone()
    h_nan_data[0, 0, 0] = complex(float("nan"), 0.0)
    h_nan = Tensor(data=h_nan_data, dims=h_valid.dims)
    with pytest.raises(ValueError, match="non-finite"):
        chern_number(h_nan)

    # Zero Hamiltonian must warn on vanishing direct gap (and reject NaN gap_tolerance)
    h_zero = Tensor(data=torch.zeros_like(h_valid.data), dims=h_valid.dims)
    with pytest.raises(ValueError, match="gap_tolerance"):
        chern_number(h_zero, gap_tolerance=float("nan"))
    with pytest.warns(RuntimeWarning, match="not isolated"):
        chern_number(h_zero)
