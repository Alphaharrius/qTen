"""High-symmetry sampling stays on the mesh index, and off-mesh points use an FFT."""

import numpy as np
import pytest
import torch
from sympy import ImmutableDenseMatrix

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import KPointSet, Lattice
from qten.linalg.tensors import Tensor
from qten.pointgroups import ops
from qten.pointgroups.ops import _interpolate_mesh_to_kpoints, _kernel_interpolate_mesh
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import MomentumSpace, brillouin_zone


def _lattice(period: int) -> Lattice:
    return Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(period, period, period)),
        unit_cell={"r": ImmutableDenseMatrix.zeros(3, 1)},
    )


def _hamiltonian(k_space: MomentumSpace) -> Tensor:
    bands = HilbertSpace.new(U1Basis(coef=1, base=(("orb", i),)) for i in range(2))
    values = torch.arange(k_space.dim * 4, dtype=torch.float64).to(torch.complex128)
    data = values.reshape(k_space.dim, 2, 2)
    data = 0.5 * (data + data.conj().transpose(-1, -2))
    return Tensor(data=data, dims=(k_space, bands, bands))


def _flat(period: int, coords: tuple[float, float, float]) -> int:
    slots = tuple(int(round(component * period)) % period for component in coords)
    return int(np.ravel_multi_index(slots, (period, period, period)))


def test_float_high_symmetry_points_use_the_mesh_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    period = 16
    lattice = _lattice(period)
    k_space = brillouin_zone(lattice.dual)
    tensor = _hamiltonian(k_space)
    points = {
        "Gamma": (0.0, 0.0, 0.0),
        "K": (3 / 8, 3 / 8, 3 / 4),
        "L": (0.5, 0.5, 0.5),
        "U": (5 / 8, 1 / 4, 5 / 8),
    }
    kpts = KPointSet.from_points(lattice.dual, points)

    def _refuse(*_args: object, **_kwargs: object) -> Tensor:
        raise AssertionError("on-mesh high-symmetry points must not be interpolated")

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    monkeypatch.setattr(ops, "_ifft_interpolate_mesh", _refuse)
    monkeypatch.setattr(ops, "_kernel_interpolate_mesh", _refuse)

    sampled = _interpolate_mesh_to_kpoints(tensor, kpts)

    assert "_materialized_structure" not in k_space.__dict__
    with pytest.raises(RuntimeError, match="materialization forbidden"):
        k_space.structure
    for row, coords in enumerate(points.values()):
        assert torch.equal(sampled.data[row], tensor.data[_flat(period, coords)])


def test_off_mesh_fft_matches_the_centered_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    period = 12
    lattice = _lattice(period)
    k_space = brillouin_zone(lattice.dual)
    torch.manual_seed(0)
    bands = HilbertSpace.new(U1Basis(coef=1, base=(("orb", i),)) for i in range(2))
    data = torch.randn(k_space.dim, 2, 2, dtype=torch.complex128)
    tensor = Tensor(data=data, dims=(k_space, bands, bands))
    kpts = KPointSet.from_points(lattice.dual, {"K": (3 / 8, 3 / 8, 3 / 4)})
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    sampled = _interpolate_mesh_to_kpoints(tensor, kpts)
    reference = _kernel_interpolate_mesh(tensor, k_space, sampled.dims[0], lattice.dual)

    assert "_materialized_structure" not in k_space.__dict__
    with pytest.raises(RuntimeError, match="materialization forbidden"):
        k_space.structure
    assert torch.allclose(sampled.data, reference.data, rtol=0.0, atol=1e-13)
