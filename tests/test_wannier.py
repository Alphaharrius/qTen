"""Symmetry-adapted Wannier spread in one, two, and three dimensions."""

import math

import numpy as np
import pytest
import sympy as sy
import torch

from qten.linalg.tensors import Tensor
from qten.symbolics import IndexSpace
from qten.wannier import (
    _LBFGS_MEMORY,
    _apply_gauge as _apply_gauge_raw,
    _armijo as _armijo_raw,
    _convergence_decision,
    _curvature_accepted,
    _descent_direction as _descent_raw,
    _lbfgs_direction as _lbfgs_raw,
    _mesh_laplacian as _mesh_laplacian_raw,
    _neighbor_table,
    _remember_curvature as _remember_raw,
    _trial_rejected,
    algebra_inner as _algebra_inner_raw,
    characteristic_area,
    finite_difference_neighbors,
    hopping_fourth_and_gradient as _fourth_raw,
    hopping_norm as _hopping_norm_raw,
    line_search_step as _line_search_raw,
    minimize_spread as _minimize_raw,
    spread_and_gradient as _spread_raw,
)


def _storage(value):
    if isinstance(value, Tensor):
        return value.data
    if isinstance(value, tuple):
        return tuple(_storage(item) for item in value)
    if isinstance(value, dict):
        return {key: _storage(item) for key, item in value.items()}
    return value


def _ensure(value):
    """Give a storage tensor symbolic axes. Nested tuples follow the history pairs."""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, torch.Tensor):
        dims = tuple(IndexSpace.linear(int(size)) for size in value.shape)
        return Tensor(data=value, dims=dims)
    if isinstance(value, tuple):
        return tuple(_ensure(item) for item in value)
    if isinstance(value, list):
        return [_ensure(item) for item in value]
    return value


def _bridge(function):
    def wrapped(*args, **kwargs):
        args = tuple(_ensure(arg) for arg in args)
        kwargs = {key: _ensure(item) for key, item in kwargs.items()}
        return _storage(function(*args, **kwargs))

    return wrapped


_apply_gauge = _bridge(_apply_gauge_raw)
_armijo = _bridge(_armijo_raw)
_descent_direction = _bridge(_descent_raw)
_lbfgs_direction = _bridge(_lbfgs_raw)
_mesh_laplacian = _bridge(_mesh_laplacian_raw)
_remember_curvature = _bridge(_remember_raw)
algebra_inner = _bridge(_algebra_inner_raw)
hopping_fourth_and_gradient = _bridge(_fourth_raw)
hopping_norm = _bridge(_hopping_norm_raw)
line_search_step = _bridge(_line_search_raw)
minimize_spread = _bridge(_minimize_raw)
spread_and_gradient = _bridge(_spread_raw)


def _identity_residual(vectors: np.ndarray, weights: np.ndarray) -> float:
    dimension = vectors.shape[1]
    gram = np.zeros((dimension, dimension))
    for vector, weight in zip(vectors, weights, strict=True):
        gram += weight * np.outer(vector, vector)
    return float(np.linalg.norm(gram - np.eye(dimension)))


def _closed_under_inversion(vectors: np.ndarray) -> bool:
    scale = float(np.max(np.linalg.norm(vectors, axis=1)))
    tolerance = 1e-6 * max(scale, 1.0)
    for vector in vectors:
        if np.min(np.linalg.norm(vectors + vector, axis=1)) > tolerance:
            return False
    return True


@pytest.mark.parametrize(
    ("dimension", "shape"),
    [(1, (16,)), (2, (8, 8)), (3, (4, 4, 4))],
)
def test_finite_difference_neighbors_complete_the_identity(
    dimension: int, shape: tuple[int, ...]
) -> None:
    basis = np.eye(dimension) * (2.0 * math.pi)
    vectors, weights, shifts = finite_difference_neighbors(basis, shape)
    assert vectors.shape[1] == dimension
    assert shifts.shape == (vectors.shape[0], dimension)
    assert _identity_residual(vectors, weights) < 1e-10
    assert _closed_under_inversion(vectors)
    assert np.all(weights >= -1e-12)


def test_finite_difference_rejects_four_dimensions_and_a_non_bool() -> None:
    with pytest.raises(ValueError, match="dimensions 1, 2, and 3"):
        finite_difference_neighbors(np.eye(4), (2, 2, 2, 2))
    with pytest.raises(TypeError, match="time_reversal"):
        finite_difference_neighbors(np.eye(1), (4,), time_reversal="yes")  # type: ignore[arg-type]


def test_spread_gradient_matches_the_central_difference() -> None:
    torch.manual_seed(7)
    n_k = 8
    n_band = 2
    grid = np.arange(n_k, dtype=int).reshape(-1, 1)
    shifts = np.array([[1], [-1]], dtype=int)
    neighbors = torch.as_tensor(_neighbor_table(grid, shifts, (n_k,)))
    b_vectors = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    frames, _ = torch.linalg.qr(
        torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    )
    overlap = torch.stack(
        [
            frames.conj().transpose(-1, -2) @ frames[neighbors[bond]]
            for bond in range(2)
        ],
        dim=1,
    )
    generator = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    generator = 0.5 * (generator - generator.conj().transpose(-1, -2))
    unitary = torch.linalg.matrix_exp(0.4 * generator)
    _omega, _invariant, _centers, gradient = spread_and_gradient(
        unitary, overlap, neighbors, b_vectors, weights
    )

    def directional(step: float, probe: torch.Tensor) -> torch.Tensor:
        forward, *_rest = spread_and_gradient(
            unitary @ torch.linalg.matrix_exp(step * probe),
            overlap,
            neighbors,
            b_vectors,
            weights,
        )
        backward, *_rest = spread_and_gradient(
            unitary @ torch.linalg.matrix_exp(-step * probe),
            overlap,
            neighbors,
            b_vectors,
            weights,
        )
        return (forward - backward) / (2.0 * step)

    ascent = gradient / torch.sqrt(algebra_inner(gradient, gradient))
    numeric = (4.0 * directional(5e-5, ascent) - directional(1e-4, ascent)) / 3.0
    analytic = algebra_inner(ascent, gradient)
    scale = max(abs(float(analytic)), 1e-12)
    assert abs(float(numeric - analytic)) / scale < 1e-10


def test_fourth_moment_l4_penalizes_one_spike_and_a_constant_is_zero() -> None:
    shape = (32,)
    n_k = 32
    grid = np.arange(n_k, dtype=int).reshape(-1, 1)
    shifts = np.array([[1], [-1]], dtype=int)
    neighbors = torch.as_tensor(_neighbor_table(grid, shifts, shape))
    weights = torch.full((2,), 0.5, dtype=torch.float64)
    spike = torch.zeros(n_k, 2, 2, dtype=torch.complex128)
    spike[0] = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    norm_h = hopping_norm(spike)
    moment, gradient = hopping_fourth_and_gradient(
        spike, neighbors, weights, norm_h, l4_mix=1.0
    )
    energy = torch.sum(
        _mesh_laplacian(spike, neighbors, weights).abs().square(), dim=(-2, -1)
    )
    mean_energy = torch.mean(energy)
    ratio = float(moment) / float(mean_energy / norm_h)
    assert float(moment) > float(mean_energy / norm_h)
    assert ratio > 0.7 * math.sqrt(n_k)
    assert ratio < math.sqrt(n_k) + 1e-8
    assert torch.isfinite(gradient).all()

    constant = torch.tensor([[0.2, 0.1], [0.1, -0.3]], dtype=torch.complex128)
    constant = 0.5 * (constant + constant.conj().transpose(-1, -2))
    flat = constant.expand(n_k, -1, -1).contiguous()
    flat_moment, flat_gradient = hopping_fourth_and_gradient(
        flat, neighbors, weights, hopping_norm(flat), l4_mix=1.0
    )
    assert float(flat_moment) == 0.0
    assert float(torch.sum(flat_gradient.abs())) == 0.0


def test_fourth_moment_gradient_matches_the_central_difference() -> None:
    torch.manual_seed(19)
    n_k = 6
    n_band = 2
    grid = np.arange(n_k, dtype=int).reshape(-1, 1)
    shifts = np.array([[1], [-1]], dtype=int)
    neighbors = torch.as_tensor(_neighbor_table(grid, shifts, (n_k,)))
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    raw = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    hamiltonian = 0.5 * (raw + raw.conj().transpose(-1, -2))
    frames, _ = torch.linalg.qr(
        torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    )
    probe = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    probe = 0.5 * (probe - probe.conj().transpose(-1, -2))
    probe = probe / torch.sqrt(algebra_inner(probe, probe))
    dressed = torch.einsum(
        "kia,kab,kbj->kij", frames.conj().transpose(-1, -2), hamiltonian, frames
    )
    hat, moment_gradient = hopping_fourth_and_gradient(
        dressed, neighbors, weights, hopping_norm(dressed)
    )

    def dressed_moment(step: float) -> torch.Tensor:
        unitary = frames @ torch.linalg.matrix_exp(step * probe)
        moved = torch.einsum(
            "kia,kab,kbj->kij", unitary.conj().transpose(-1, -2), hamiltonian, unitary
        )
        moment, _grad = hopping_fourth_and_gradient(
            moved, neighbors, weights, hopping_norm(hamiltonian)
        )
        return moment

    center = (
        4.0 * (dressed_moment(5e-5) - dressed_moment(-5e-5)) / (2.0 * 5e-5)
        - (dressed_moment(1e-4) - dressed_moment(-1e-4)) / (2.0 * 1e-4)
    ) / 3.0
    analytic = algebra_inner(probe, moment_gradient)
    scale = max(abs(float(analytic)), 1e-12)
    assert abs(float(hat)) > 0.0
    assert abs(float(center - analytic)) / scale < 1e-10


def test_one_dimensional_minimizer_drives_the_spread_down() -> None:
    torch.manual_seed(4)
    n_k = 8
    n_band = 2
    shift = torch.tensor([(index + 1) % n_k for index in range(n_k)])
    back = torch.tensor([(index - 1) % n_k for index in range(n_k)])
    neighbors = torch.stack((shift, back))
    frames, _ = torch.linalg.qr(
        torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    )
    overlap = torch.stack(
        [
            frames.conj().transpose(-1, -2) @ frames[neighbors[bond]]
            for bond in range(2)
        ],
        dim=1,
    )
    generator = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    generator = 0.5 * (generator - generator.conj().transpose(-1, -2))
    unitary = torch.linalg.matrix_exp(0.4 * generator)
    b_vectors = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    weights = torch.ones(2, dtype=torch.float64)
    _optimized, stats = minimize_spread(
        unitary, overlap, neighbors, b_vectors, weights, max_iter=40
    )
    assert stats["h4_weight"] == 0.0
    assert stats["extra_weight"] == 0.0
    assert stats["objective_after"] < stats["objective_before"]
    assert stats["objective_after"] < 1e-6


def test_characteristic_area_uses_the_cell_volume() -> None:
    assert characteristic_area(np.array([[3.0]])) == pytest.approx(9.0)
    assert characteristic_area(2.0 * np.eye(2)) == pytest.approx(4.0)
    coarse = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) @ (
        3.0 * np.eye(3)
    )
    volume = abs(float(np.linalg.det(coarse)))
    assert characteristic_area(coarse) == pytest.approx(volume ** (2.0 / 3.0))


def test_optimize_gauge_runs_a_spinless_c4_plane_without_time_reversal() -> None:
    from qten.geometries import Lattice
    from qten.linalg.tensors import Tensor
    from qten.pointgroups import pointgroup
    from qten.symbolics import HilbertSpace, U1Basis, brillouin_zone
    from qten.wannier import optimize_gauge

    lattice = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        unit_cell={"s": sy.ImmutableDenseMatrix([0, 0])},
        shape=(4, 4),
    )
    momenta = brillouin_zone(lattice.dual)
    orbital = U1Basis.new(lattice.at("s"))
    space = HilbertSpace.new([orbital])
    gauge = Tensor(
        data=torch.ones(momenta.dim, 1, 1, dtype=torch.complex128),
        dims=(momenta, space, space),
    )
    group = pointgroup("C4", plane="xy", spin="trivial")

    optimized, stats = optimize_gauge(
        gauge,
        point_group=group,
        fixpoint=(0, 0),
        time_reversal=False,
        max_iter=4,
    )

    assert optimized.data.shape == gauge.data.shape
    assert stats["symmetry_residual"] < 1e-8
    assert stats["h4_weight"] == 0.0
    assert stats["extra_weight"] == 0.0
    with pytest.raises(RuntimeError, match="no spin"):
        optimize_gauge(gauge, time_reversal=True, max_iter=1)


def _fourth_probe():
    torch.manual_seed(19)
    n_k = 6
    n_band = 2
    grid = np.arange(n_k, dtype=int).reshape(-1, 1)
    shifts = np.array([[1], [-1]], dtype=int)
    neighbors = torch.as_tensor(_neighbor_table(grid, shifts, (n_k,)))
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    raw = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    hamiltonian = 0.5 * (raw + raw.conj().transpose(-1, -2))
    frames, _ = torch.linalg.qr(
        torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    )
    probe = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    probe = 0.5 * (probe - probe.conj().transpose(-1, -2))
    probe = probe / torch.sqrt(algebra_inner(probe, probe))
    dressed = torch.einsum(
        "kia,kab,kbj->kij", frames.conj().transpose(-1, -2), hamiltonian, frames
    )
    return neighbors, weights, hamiltonian, frames, probe, dressed


@pytest.mark.parametrize("mix", [0.0, 0.25, 1.0])
def test_mixed_fourth_gradient_matches_the_central_difference(mix: float) -> None:
    neighbors, weights, hamiltonian, frames, probe, dressed = _fourth_probe()
    _hat, moment_gradient = hopping_fourth_and_gradient(
        dressed, neighbors, weights, hopping_norm(dressed), l4_mix=mix
    )

    def dressed_moment(step: float) -> torch.Tensor:
        unitary = frames @ torch.linalg.matrix_exp(step * probe)
        moved = torch.einsum(
            "kia,kab,kbj->kij", unitary.conj().transpose(-1, -2), hamiltonian, unitary
        )
        moment, _grad = hopping_fourth_and_gradient(
            moved, neighbors, weights, hopping_norm(hamiltonian), l4_mix=mix
        )
        return moment

    center = (
        4.0 * (dressed_moment(5e-5) - dressed_moment(-5e-5)) / (2.0 * 5e-5)
        - (dressed_moment(1e-4) - dressed_moment(-1e-4)) / (2.0 * 1e-4)
    ) / 3.0
    analytic = algebra_inner(probe, moment_gradient)
    scale = max(abs(float(analytic)), 1e-12)
    assert abs(float(center - analytic)) / scale < 1e-7


def test_l4_mix_rejects_values_outside_the_unit_interval() -> None:
    neighbors = torch.tensor([[1, 0], [0, 1]])
    weights = torch.ones(2, dtype=torch.float64)
    hamiltonian = torch.eye(2, dtype=torch.complex128).view(1, 2, 2)
    with pytest.raises(ValueError, match="l4_mix"):
        hopping_fourth_and_gradient(
            hamiltonian, neighbors, weights, torch.tensor(1.0), l4_mix=1.5
        )
    with pytest.raises(ValueError, match="l4_mix"):
        hopping_fourth_and_gradient(
            hamiltonian, neighbors, weights, torch.tensor(1.0), l4_mix=-0.1
        )
    with pytest.raises(TypeError, match="l4_mix"):
        hopping_fourth_and_gradient(
            hamiltonian, neighbors, weights, torch.tensor(1.0), l4_mix=True
        )  # type: ignore[arg-type]


def test_symmetrize_algebra_matches_an_explicit_group_sum() -> None:
    from qten.wannier import symmetrize_algebra

    torch.manual_seed(3)
    order, n_k, n_band = 4, 5, 2
    step = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    step = 0.5 * (step - step.conj().transpose(-1, -2))
    representation = torch.linalg.qr(
        torch.randn(order, n_k, n_band, n_band, dtype=torch.complex128)
    ).Q
    image = torch.stack([torch.randperm(n_k) for _element in range(order)])
    got = symmetrize_algebra(step, representation, image).data
    accumulated = torch.zeros_like(step)
    for element in range(order):
        dressed = representation[element]
        accumulated = (
            accumulated
            + dressed.conj().transpose(-1, -2) @ step[image[element]] @ dressed
        )
    expected = 0.5 * (
        accumulated / order - (accumulated / order).conj().transpose(-1, -2)
    )
    assert torch.allclose(got, expected, atol=1e-12, rtol=0.0)


def test_preconditioner_is_independent_of_mesh_order() -> None:
    from qten.wannier import mesh_preconditioner

    shape = (4, 6)
    fractions = np.stack(
        np.meshgrid(
            np.arange(shape[0]) / shape[0],
            np.arange(shape[1]) / shape[1],
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 2)
    shifts = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=int)
    weights = np.full(4, 0.25)
    order = np.random.default_rng(1).permutation(fractions.shape[0])
    field = torch.randn(fractions.shape[0], 2, 2, dtype=torch.complex128)
    field = 0.5 * (field - field.conj().transpose(-1, -2))
    plain = mesh_preconditioner(
        fractions, shape, shifts, weights, cell_area=1.0, h4_weight=0.7, n_band=2
    )
    shuffled = mesh_preconditioner(
        fractions[order], shape, shifts, weights, cell_area=1.0, h4_weight=0.7, n_band=2
    )
    left = plain(field).data
    right = shuffled(field[order]).data
    assert torch.allclose(left[order], right, atol=1e-10, rtol=0.0)


def _algebra_pair(n_k: int, n_band: int, project) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    fields = []
    for _side in range(2):
        raw = torch.randn(
            n_k, n_band, n_band, dtype=torch.complex128, generator=generator
        )
        raw = 0.5 * (raw - raw.conj().transpose(-1, -2))
        fields.append(project(raw))
    return fields[0], fields[1]


def _assert_preconditioner(precond, project, n_k: int, n_band: int, dims) -> None:
    del dims
    left, right = _algebra_pair(n_k, n_band, project)
    image_left = precond(left)
    image_right = precond(right)
    cross = algebra_inner(left, image_right)
    swapped = algebra_inner(image_left, right)
    scale = max(abs(float(cross)), abs(float(swapped)), 1.0)
    assert abs(float(cross - swapped)) / scale < 1e-8
    quadratic = float(algebra_inner(left, image_left))
    assert quadratic > 1e-8 * float(algebra_inner(left, left))
    covariant = float((image_left - project(image_left)).norm().item())
    assert covariant < 1e-6


def test_preconditioner_is_symmetric_on_cyclic_meshes() -> None:
    from qten.geometries import Lattice
    from qten.linalg.tensors import Tensor
    from qten.pointgroups import pointgroup
    from qten.symbolics import HilbertSpace, U1Basis, brillouin_zone
    from qten.wannier import (
        finite_difference_neighbors,
        mesh_preconditioner,
        subspace_sewing,
        symmetrize_algebra,
    )

    def _check(lattice, space, group, fixpoint, time_reversal: bool) -> None:
        momenta = brillouin_zone(lattice.dual)
        eye = (
            torch.eye(space.dim, dtype=torch.complex128)
            .expand(momenta.dim, -1, -1)
            .contiguous()
        )
        gauge = Tensor(data=eye, dims=(momenta, space, space))
        packed = subspace_sewing(
            gauge, point_group=group, fixpoint=fixpoint, time_reversal=time_reversal
        )
        vectors, bond_weights, bond_shifts = finite_difference_neighbors(
            packed["reciprocal_basis"],
            packed["shape"],
            group,
            time_reversal=time_reversal,
        )
        del vectors

        def project(step):
            if not isinstance(step, Tensor):
                step = Tensor(data=step, dims=(momenta, space, space))
            return symmetrize_algebra(
                step,
                packed["representations"],
                packed["images"],
                packed.get("theta"),
                packed.get("partner"),
            )

        area = characteristic_area(np.array(lattice.basis.evalf(), dtype=float))
        precond = mesh_preconditioner(
            packed["fractions"],
            tuple(int(size) for size in packed["shape"]),
            bond_shifts,
            bond_weights,
            cell_area=area,
            h4_weight=0.7,
            n_band=space.dim,
            project=project,
        )
        _assert_preconditioner(
            precond, project, momenta.dim, space.dim, (momenta, space, space)
        )

    half = sy.Rational(1, 2)
    hexagon = Lattice(
        basis=sy.ImmutableDenseMatrix([[1, half], [0, sy.sqrt(3) / 2]]),
        unit_cell={
            "A": sy.ImmutableDenseMatrix([sy.Rational(1, 3), sy.Rational(1, 3)]),
            "B": sy.ImmutableDenseMatrix([sy.Rational(2, 3), sy.Rational(2, 3)]),
        },
        shape=(6, 6),
    )
    carbons = HilbertSpace.new(
        [U1Basis.new(hexagon.at("A")), U1Basis.new(hexagon.at("B"))]
    )
    for name in ("C6", "C3"):
        _check(
            hexagon,
            carbons,
            pointgroup(name, plane="xy", spin="trivial"),
            (0, 0),
            False,
        )


def test_decoupled_spread_is_amplitude_plus_circular_variance() -> None:
    import math

    import torch

    n_k = 4
    unitary = torch.ones(n_k, 1, 1, dtype=torch.complex128)
    overlap = torch.full((n_k, 1, 1, 1), 0.5, dtype=torch.complex128)
    neighbors = torch.arange(n_k).view(1, -1)
    b_vectors = torch.zeros(1, 3, dtype=torch.float64)
    weights = torch.ones(1, dtype=torch.float64)
    omega, invariant, _centers, _gradient = spread_and_gradient(
        unitary, overlap, neighbors, b_vectors, weights
    )
    # Constant |M| = 1/2, so v = |M| M has |mean v| = 1/4.
    phase = 0.5 * (1.0 - 0.25 * 0.25)
    assert abs(float(omega) - (0.75 + phase)) < 1e-12
    assert abs(float(invariant) - 0.75) < 1e-12
    assert float(omega - invariant) >= -1e-12

    unitary = torch.ones(2, 1, 1, dtype=torch.complex128)
    unitary[1, 0, 0] = torch.exp(torch.tensor(0.2j, dtype=torch.complex128))
    overlap = torch.ones(2, 1, 1, 1, dtype=torch.complex128)
    neighbors = torch.tensor([[1, 0]], dtype=torch.int64)
    omega, invariant, _centers, _gradient = spread_and_gradient(
        unitary, overlap, neighbors, b_vectors, weights
    )
    # The two diagonals are exp(±i 0.2), and the phase weight carries a factor 1/2.
    aligned = 0.5 * math.sin(0.2) ** 2
    assert abs(float(omega) - aligned) < 1e-12
    assert abs(float(invariant)) < 1e-12
    assert float(omega - invariant) >= -1e-12

    unitary = torch.ones(2, 1, 1, dtype=torch.complex128)
    unitary[1, 0, 0] = 1j
    omega, invariant, _centers, gradient = spread_and_gradient(
        unitary, overlap, neighbors, b_vectors, weights
    )
    # Antipodal phases cancel mean v. Moving off that point lowers the penalty.
    assert abs(float(omega) - 0.5) < 1e-12
    assert abs(float(invariant)) < 1e-12
    assert float(torch.sqrt(algebra_inner(gradient, gradient))) < 1e-8
    nudged = unitary.clone()
    nudged[1, 0, 0] = torch.exp(
        torch.tensor(1j * (math.pi / 2.0 - 0.05), dtype=torch.complex128)
    )
    nudged_omega, *_rest = spread_and_gradient(
        nudged, overlap, neighbors, b_vectors, weights
    )
    assert float(nudged_omega) < float(omega) - 1e-3


def test_smoothed_phase_gradient_matches_through_a_zero_diagonal() -> None:
    import torch

    torch.manual_seed(3)
    n_k = 6
    n_band = 2
    swap = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    overlap = swap.expand(n_k, 2, n_band, n_band).contiguous()
    shift = torch.tensor([(index + 1) % n_k for index in range(n_k)])
    back = torch.tensor([(index - 1) % n_k for index in range(n_k)])
    neighbors = torch.stack((shift, back))
    b_vectors = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64)
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    eye = torch.eye(n_band, dtype=torch.complex128).expand(n_k, -1, -1).contiguous()
    _omega, invariant, _centers, flat = spread_and_gradient(
        eye, overlap, neighbors, b_vectors, weights
    )
    exact = _apply_gauge(eye, overlap, neighbors)
    assert float(torch.diagonal(exact, dim1=-2, dim2=-1).abs().amax()) < 1e-12
    assert torch.isfinite(flat).all()
    assert float(torch.sqrt(algebra_inner(flat, flat))) < 1e-12
    assert float(_omega - invariant) >= -1e-10

    generator = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    generator = 0.5 * (generator - generator.conj().transpose(-1, -2))
    unitary = torch.linalg.matrix_exp(0.02 * generator)
    omega, invariant, _centers, gradient = spread_and_gradient(
        unitary, overlap, neighbors, b_vectors, weights
    )
    mixed = _apply_gauge(unitary, overlap, neighbors)
    assert float(torch.diagonal(mixed, dim1=-2, dim2=-1).abs().amin()) < 0.05
    assert torch.isfinite(gradient).all()
    assert float(omega - invariant) >= -1e-10
    norm = torch.sqrt(algebra_inner(gradient, gradient))
    assert float(norm) > 1e-6

    def directional(step: float, probe: torch.Tensor) -> torch.Tensor:
        forward, *_rest = spread_and_gradient(
            unitary @ torch.linalg.matrix_exp(step * probe),
            overlap,
            neighbors,
            b_vectors,
            weights,
        )
        backward, *_rest = spread_and_gradient(
            unitary @ torch.linalg.matrix_exp(-step * probe),
            overlap,
            neighbors,
            b_vectors,
            weights,
        )
        return (forward - backward) / (2.0 * step)

    ascent = gradient / norm
    numeric = (4.0 * directional(5e-5, ascent) - directional(1e-4, ascent)) / 3.0
    analytic = algebra_inner(ascent, gradient)
    assert abs(float(numeric - analytic)) / abs(float(analytic)) < 1e-10

    _optimized, stats = minimize_spread(
        unitary, overlap, neighbors, b_vectors, weights, max_iter=30
    )
    assert stats["stop"] != "line_search_stalled"
    assert stats["objective_after"] <= stats["objective_before"]
    assert stats["grad"] == stats["grad"]


def test_line_search_retries_steepest_descent_before_it_stalls() -> None:
    import math

    import torch

    gradient = torch.zeros(1, 2, 2, dtype=torch.complex128)
    gradient[0, 0, 1] = 1.0
    gradient[0, 1, 0] = -1.0
    perpendicular = torch.zeros_like(gradient)
    perpendicular[0, 0, 0] = 1j
    direction = -gradient + 0.2 * perpendicular
    calls: list[tuple[float, float, bool]] = []

    def search(
        trial: torch.Tensor, alpha0: float, expand: bool, slope: float
    ) -> tuple[str, float] | None:
        trial_field = trial.data if isinstance(trial, Tensor) else trial
        calls.append((float(torch.linalg.norm(trial_field + gradient)), alpha0, expand))
        assert slope < 0.0
        if len(calls) == 1:
            return None
        return ("accepted", 0.5)

    base = -gradient
    _used, accepted, stalled = line_search_step(
        direction, gradient, float(torch.linalg.norm(gradient)), 1.0, search, base
    )
    assert stalled is None and accepted == ("accepted", 0.5)
    assert calls[0][0] > 1e-3 and calls[0][1] == 1.0 and calls[0][2] is False
    grad_norm = float(torch.linalg.norm(gradient))
    assert calls[1][0] < 1e-8
    assert calls[1][2] is False
    assert abs(calls[1][1] - min(1.0, 1.0 / max(grad_norm, 1.0))) < 1e-12

    def refuse(*_args: object) -> None:
        return None

    _used, accepted, stalled = line_search_step(
        direction, gradient, grad_norm, 1.0, refuse, base
    )
    assert accepted is None and stalled == "line_search_stalled"
    assert _trial_rejected(float("nan"), 1.0, -1.0, 1.0, 1.0)
    assert not _trial_rejected(0.0, 1.0, -1.0, 1.0, 1e-7)
    assert _trial_rejected(1.0, 1.0, -1.0, 0.5, 1.0)
    assert not _trial_rejected(0.5, 1.0, -1.0, 0.5, 1.0)

    def small_diag(updated: torch.Tensor) -> tuple[float, torch.Tensor, float]:
        return 0.0, gradient, 1e-7

    assert (
        _armijo(
            torch.eye(2, dtype=torch.complex128).unsqueeze(0),
            -gradient,
            small_diag,
            1.0,
            -1.0,
            expand=False,
        )
        is not None
    )

    def decreasing(updated: torch.Tensor) -> tuple[float, torch.Tensor, float]:
        return 0.5, gradient, 1.0

    accepted_step = _armijo(
        torch.eye(2, dtype=torch.complex128).unsqueeze(0),
        -gradient,
        decreasing,
        1.0,
        -1.0,
        expand=False,
    )
    assert accepted_step is not None
    _point, value, alpha, outcome = accepted_step
    assert value == 0.5 and alpha == 1.0
    assert outcome[0] == 0.5

    assert math.isfinite(float(algebra_inner(gradient, -gradient)))


def test_lbfgs_two_loop_and_curvature_guard() -> None:
    import torch

    axis = torch.zeros(1, 2, 2, dtype=torch.complex128)
    axis[0, 0, 0] = 1j
    other = torch.zeros_like(axis)
    other[0, 1, 1] = 1j
    assert abs(float(algebra_inner(axis, axis)) - 1.0) < 1e-12
    assert abs(float(algebra_inner(axis, other))) < 1e-12

    assert _lbfgs_direction(axis, (), None) is None
    empty, cleared, base = _descent_direction(axis, ())
    assert cleared == ()
    assert torch.linalg.norm(empty + axis) < 1e-12
    assert torch.linalg.norm(base + axis) < 1e-12
    scaled, kept, _base = _descent_direction(axis, ((axis, 4.0 * axis),))
    assert len(kept) == 1
    assert torch.linalg.norm(scaled + axis / 4.0) < 1e-10

    # One secant that is not a multiple of the gradient. Hand evaluation of
    # the two-loop recursion with y = E1 + 0.5 E2 and g = E2.
    step = axis
    change = axis + 0.5 * other
    direction = _lbfgs_direction(other, ((step, change),), None)
    expected = 0.4 * axis - 0.8 * other
    assert torch.linalg.norm(direction - expected) < 1e-10
    assert float(algebra_inner(other, direction)) < 0.0

    assert not _curvature_accepted(axis, -axis)
    history: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
    for _count in range(_LBFGS_MEMORY + 2):
        history = _remember_curvature(history, axis, 4.0 * axis)
    assert len(history) == _LBFGS_MEMORY
    assert len(_remember_curvature(history, axis, -axis)) == _LBFGS_MEMORY
    reset, cleared, _base = _descent_direction(
        other, history, project=lambda _field: other.clone()
    )
    assert cleared == ()
    assert torch.linalg.norm(reset + other) < 1e-12
    bad, cleared, _base = _descent_direction(axis, ((axis, -2.0 * axis),))
    assert cleared == ()
    assert torch.linalg.norm(bad + axis) < 1e-12


def test_lbfgs_minimizes_the_decoupled_spread() -> None:
    import torch

    torch.manual_seed(16)
    n_k = 8
    n_band = 2
    frames, _ = torch.linalg.qr(
        torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    )
    shift = torch.tensor([(index + 1) % n_k for index in range(n_k)])
    back = torch.tensor([(index - 1) % n_k for index in range(n_k)])
    neighbors = torch.stack((shift, back))
    overlap = torch.stack(
        [
            frames.conj().transpose(-1, -2) @ frames[neighbors[bond]]
            for bond in range(2)
        ],
        dim=1,
    )
    generator = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    generator = 0.5 * (generator - generator.conj().transpose(-1, -2))
    unitary = torch.linalg.matrix_exp(0.4 * generator)
    b_vectors = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64)
    weights = torch.ones(2, dtype=torch.float64)
    _optimized, stats = minimize_spread(
        unitary, overlap, neighbors, b_vectors, weights, max_iter=80
    )
    assert stats["extra_weight"] == 0.0
    assert stats["iters"] >= 1.0
    assert stats["objective_after"] < 1e-8
    assert stats["grad"] < 2e-6
    assert stats["stop"] in {"grad_tol", "relative_drop", "max_iters"}
    assert stats["tilde_before"] >= -1e-10
    assert stats["tilde_after"] >= -1e-10
    assert stats["invariant_change"] < 1e-12


def test_relative_drop_waits_for_three_steepest_steps() -> None:
    stop, streak, force = _convergence_decision(1e-16, 1.0, 0.2, False, 0)
    assert stop is None and streak == 0 and force is True
    stop, streak, force = _convergence_decision(1e-16, 1.0, 0.2, True, 0)
    assert stop is None and streak == 1 and force is True
    stop, streak, force = _convergence_decision(1e-16, 1.0, 0.2, True, 1)
    assert stop is None and streak == 2 and force is True
    stop, streak, force = _convergence_decision(1e-16, 1.0, 0.2, True, 2)
    assert stop == "relative_drop" and streak == 3 and force is False
    stop, streak, force = _convergence_decision(1e-16, 1.0, 1e-8, True, 0)
    assert stop == "grad_tol"
    stop, streak, force = _convergence_decision(0.1, 1.0, 0.2, True, 2)
    assert stop is None and streak == 0 and force is False


def test_localization_options_and_convergence_telemetry() -> None:
    """Formal LocalizationOptions controls stopping criteria and populates stats/on_step."""
    import dataclasses

    from qten.wannier import LocalizationOptions, LocalizationStep, minimize_spread

    # Validation checks
    opts_default = LocalizationOptions()
    assert opts_default.grad_tol == pytest.approx(1e-7)
    assert opts_default.relative_drop_tol == pytest.approx(1e-12)
    assert opts_default.stall_steps == 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        opts_default.grad_tol = 1e-9  # type: ignore[misc]
    with pytest.raises(ValueError, match="grad_tol"):
        LocalizationOptions(grad_tol=-1e-8)
    with pytest.raises(ValueError, match="relative_drop_tol"):
        LocalizationOptions(relative_drop_tol=-1.0)
    with pytest.raises(TypeError, match="stall_steps"):
        LocalizationOptions(stall_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stall_steps"):
        LocalizationOptions(stall_steps=0)

    # Construct a smooth 1D two-band toy overlap and compare loose / default / tight options
    torch.manual_seed(17)
    n_k, n_orb, n_band = 8, 4, 2
    angles = torch.linspace(0.0, 2.0 * math.pi, n_k + 1, dtype=torch.float64)[:-1]
    frames = torch.zeros((n_k, n_orb, n_band), dtype=torch.complex128)
    frames[:, 0, 0] = torch.cos(0.4 * torch.sin(angles))
    frames[:, 1, 0] = torch.sin(0.4 * torch.sin(angles)) * torch.exp(1j * angles)
    frames[:, 2, 1] = torch.cos(0.3 * torch.cos(angles))
    frames[:, 3, 1] = torch.sin(0.3 * torch.cos(angles)) * torch.exp(-1j * angles)
    idx = torch.arange(n_k, dtype=torch.long)
    neighbors = torch.stack([(idx + 1) % n_k, (idx - 1) % n_k], dim=0)
    overlap = torch.stack(
        [
            frames.conj().transpose(-1, -2) @ frames[neighbors[bond]]
            for bond in range(2)
        ],
        dim=1,
    )
    gen = torch.randn(n_k, n_band, n_band, dtype=torch.complex128)
    gen = 0.5 * (gen - gen.conj().transpose(-1, -2))
    unitary = torch.linalg.matrix_exp(0.45 * gen)
    b_vectors = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64)
    weights = torch.ones(2, dtype=torch.float64)

    loose_opts = LocalizationOptions(
        grad_tol=1e-2, relative_drop_tol=1e-12, stall_steps=3
    )
    tight_opts = LocalizationOptions(
        grad_tol=1e-11, relative_drop_tol=1e-15, stall_steps=6
    )

    steps_loose: list[LocalizationStep] = []
    _u_loose, stats_loose = minimize_spread(
        unitary,
        overlap,
        neighbors,
        b_vectors,
        weights,
        max_iter=500,
        options=loose_opts,
        on_step=steps_loose.append,
    )
    _u_default, stats_default = minimize_spread(
        unitary,
        overlap,
        neighbors,
        b_vectors,
        weights,
        max_iter=500,
    )
    steps_tight: list[LocalizationStep] = []
    _u_tight, stats_tight = minimize_spread(
        unitary,
        overlap,
        neighbors,
        b_vectors,
        weights,
        max_iter=500,
        options=tight_opts,
        on_step=steps_tight.append,
    )

    assert stats_loose["stop_reason"] == stats_loose["stop"] == "grad_tol"
    assert stats_loose["final_grad_norm"] == stats_loose["grad"] <= 1e-2
    assert stats_default["stop_reason"] in {"grad_tol", "relative_drop"}
    assert stats_tight["final_grad_norm"] < min(
        0.2 * stats_default["final_grad_norm"], 1e-7
    )
    assert stats_tight["iters"] > stats_default["iters"] > stats_loose["iters"]
    assert stats_tight["grad_tol"] == pytest.approx(1e-11)
    assert stats_tight["relative_drop_tol"] == pytest.approx(1e-15)
    assert stats_tight["stall_steps"] == 6
    assert len(steps_tight) == int(stats_tight["iters"])
    assert stats_tight["last_step_drop"] == pytest.approx(steps_tight[-1].drop)
    assert stats_tight["last_step_rel_drop"] == pytest.approx(
        steps_tight[-1].relative_drop
    )
    assert steps_tight[-1].decision == stats_tight["stop_reason"]

    # Also verify high-level optimize_gauge forwards LocalizationOptions & reaches grad_tol=1e-11
    from qten.geometries import Lattice, Offset
    from qten.symbolics import HilbertSpace, U1Basis, brillouin_zone
    from qten.wannier import optimize_gauge

    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(1),
        shape=(4,),
        unit_cell={"A": sy.ImmutableDenseMatrix([0])},
    )
    k_sp = brillouin_zone(lat.dual)
    o0 = Offset(sy.ImmutableDenseMatrix([0]), lat)
    orb_sp = HilbertSpace.new([U1Basis.new(o0, i) for i in range(2)])
    g4 = torch.randn(4, 2, 2, dtype=torch.complex128)
    g4 = 0.5 * (g4 - g4.conj().transpose(-1, -2))
    gauge_in = Tensor(
        data=torch.linalg.matrix_exp(0.35 * g4),
        dims=(k_sp, orb_sp, IndexSpace.linear(2)),
    )
    g_steps: list[LocalizationStep] = []
    _g_out_loose, g_stats_loose = optimize_gauge(
        gauge_in,
        max_iter=200,
        options=LocalizationOptions(
            grad_tol=1e-2, relative_drop_tol=1e-12, stall_steps=3
        ),
    )
    _g_out, g_stats = optimize_gauge(
        gauge_in,
        max_iter=200,
        options=LocalizationOptions(
            grad_tol=1e-6, relative_drop_tol=1e-15, stall_steps=6
        ),
        on_step=g_steps.append,
    )
    assert g_stats_loose["stop_reason"] == "grad_tol"
    assert g_stats_loose["final_grad_norm"] <= 1e-2
    assert g_stats["stop_reason"] == "grad_tol"
    assert g_stats["final_grad_norm"] <= 1e-6
    assert g_stats["iters"] > g_stats_loose["iters"]
    assert g_stats["grad_tol"] == pytest.approx(1e-6)
    assert g_stats["relative_drop_tol"] == pytest.approx(1e-15)
    assert g_stats["stall_steps"] == 6
    assert len(g_steps) == int(g_stats["iters"])
    assert g_stats["last_step_drop"] == pytest.approx(g_steps[-1].drop)

    with pytest.raises(TypeError, match="options"):
        minimize_spread(
            unitary,
            overlap,
            neighbors,
            b_vectors,
            weights,
            options={"grad_tol": 1e-8},  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="on_step"):
        minimize_spread(
            unitary,
            overlap,
            neighbors,
            b_vectors,
            weights,
            on_step="bad",  # type: ignore[arg-type]
        )


def test_optimize_magnetic_gauge_aligns_permuted_coarse_hamiltonian() -> None:
    from qten.geometries import Lattice, Offset
    from qten.pointgroups import bind_symmetry, pointgroup
    from qten.symbolics import HilbertSpace, MomentumBlockSpace, U1Basis, brillouin_zone
    from qten.wannier import optimize_magnetic_gauge

    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        unit_cell={"s": sy.ImmutableDenseMatrix([0, 0])},
        shape=(4, 4),
    )
    k_sp = brillouin_zone(lat.dual)
    orb = HilbertSpace.new([U1Basis.new(Offset(sy.ImmutableDenseMatrix([0, 0]), lat))])
    grp = pointgroup("C2", plane="xy", spin="trivial")
    action = bind_symmetry(
        grp, k_sp, orb, fixpoint=Offset(sy.ImmutableDenseMatrix([0, 0]), lat)
    )
    torch.manual_seed(23)
    n_k = k_sp.dim
    gauge = Tensor(
        data=torch.ones((n_k, 1, 1), dtype=torch.complex128),
        dims=(k_sp, orb, IndexSpace.linear(1)),
    )
    coords = np.asarray(k_sp.fractional_coords(), dtype=np.float64)
    vals = np.cos(2.0 * np.pi * coords[:, 0]) + 0.5 * np.cos(2.0 * np.pi * coords[:, 1])
    h_data = torch.tensor(vals, dtype=torch.complex128).reshape(n_k, 1, 1)
    h_ref = Tensor(data=h_data, dims=(k_sp, IndexSpace.linear(1), IndexSpace.linear(1)))

    perm = np.roll(np.arange(n_k, dtype=np.int64), 5)
    perm_space = MomentumBlockSpace.from_indexed_pairs(k_sp, k_sp, perm, perm)
    h_perm = Tensor(
        data=h_data[torch.as_tensor(perm, dtype=torch.long)],
        dims=(perm_space, IndexSpace.linear(1), IndexSpace.linear(1)),
    )

    out_ref, stats_ref = optimize_magnetic_gauge(
        gauge, action, coarse_hamiltonian=h_ref, h4_weight=0.1, max_iter=5
    )
    out_perm, stats_perm = optimize_magnetic_gauge(
        gauge, action, coarse_hamiltonian=h_perm, h4_weight=0.1, max_iter=5
    )
    assert torch.allclose(out_perm.data, out_ref.data, atol=1e-12)
    assert stats_perm["omega_after"] == pytest.approx(
        stats_ref["omega_after"], abs=1e-12
    )
