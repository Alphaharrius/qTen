"""Metamorphic invariants for extreme numerical scaling and spectral validation."""

from __future__ import annotations

from collections import OrderedDict

import pytest
from sympy import ImmutableDenseMatrix
import torch

from qten.bands.occupations import bandfillings
from qten.geometries import Lattice, PeriodicBoundary
from qten.linalg.ops import select_spectral_subspace, solve, verify_sector_decomposition
from qten.linalg.orthogonalize import lowdin_orthonormalize
from qten.linalg.tensors import Tensor
from qten.symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumSpace,
    U1Basis,
    brillouin_zone,
)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_extreme_scale_invariance_lowdin_and_solve(scale: float) -> None:
    s2 = IndexSpace.linear(2)
    eye2 = torch.eye(2, dtype=torch.float64)
    t_s = Tensor(data=scale * eye2, dims=(s2, s2))

    for method in ("svd", "eigh"):
        q = lowdin_orthonormalize(t_s, rank_tolerance=0.0, method=method)
        assert torch.allclose(q.data, eye2, atol=1e-14)

    sol = solve(t_s, t_s)
    assert torch.allclose(sol.data, eye2, atol=1e-14)


def test_solve_zero_rhs_autograd_and_mixed_scale_rhs() -> None:
    s2 = IndexSpace.linear(2)
    a = Tensor(data=torch.eye(2, dtype=torch.float64), dims=(s2, s2))
    rhs_data = torch.zeros((2, 1), dtype=torch.float64, requires_grad=True)
    rhs = Tensor(data=rhs_data, dims=(s2, IndexSpace.linear(1)))
    sol = solve(a, rhs)
    sol.data.sum().backward()
    assert rhs_data.grad is not None
    assert torch.allclose(
        rhs_data.grad, torch.ones((2, 1), dtype=torch.float64), atol=1e-14
    )

    mixed_a = Tensor(
        data=torch.diag(torch.tensor([1e200, 1e-200], dtype=torch.float64)),
        dims=(s2, s2),
    )
    mixed_b = Tensor(
        data=torch.tensor([[1e200], [1e-200]], dtype=torch.float64),
        dims=(s2, IndexSpace.linear(1)),
    )
    mixed_sol = solve(mixed_a, mixed_b)
    assert torch.allclose(
        mixed_sol.data, torch.tensor([[1.0], [1.0]], dtype=torch.float64), atol=1e-14
    )


@pytest.mark.parametrize("scale", [1e-80, 1.0, 1e80])
def test_energy_scale_covariance_for_bandfillings(scale: float) -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[2]])),
        unit_cell={"A": ImmutableDenseMatrix([[0]])},
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new([U1Basis.new(lat.at("A"), ("m", i)) for i in range(4)])
    h = Tensor(
        data=(
            scale
            * torch.diag(torch.tensor([-2.0, -0.5, 0.5, 2.0], dtype=torch.float64))
        )
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .clone(),
        dims=(k_space, orb, orb),
    )
    bf = bandfillings(h, 0.5)
    assert bf.data.shape == (k_space.dim, 4, 2)
    proj = bf.data @ bf.data.mH
    expected = torch.diag(
        torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=proj.dtype)
    ).unsqueeze(0)
    assert torch.allclose(proj, expected.expand_as(proj), atol=1e-13)


def test_select_spectral_subspace_and_verify_sector_decomposition_edge_cases() -> None:
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[2]])),
        unit_cell={"A": ImmutableDenseMatrix([[0]])},
    )
    k_space = brillouin_zone(lat.dual)
    orb = HilbertSpace.new(
        [U1Basis.new(lat.at("A"), ("m", 0)), U1Basis.new(lat.at("A"), ("m", 1))]
    )
    h = Tensor(
        data=torch.diag(torch.tensor([-1.0, 1.0], dtype=torch.float64))
        .unsqueeze(0)
        .expand(k_space.dim, -1, -1)
        .clone(),
        dims=(k_space, orb, orb),
    )

    with pytest.raises(ValueError, match="cutoff"):
        select_spectral_subspace(h, mode="outer_high", cutoff=-5.0)
    with pytest.raises(TypeError, match="energy_window"):
        select_spectral_subspace(h, mode="energy_window", energy_window=(False, True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rank"):
        select_spectral_subspace(h, mode="outer_high", rank=True)  # type: ignore[arg-type]

    # Empty momentum grid must raise cleanly rather than torch reduction RuntimeError
    k_empty = MomentumSpace(structure=OrderedDict())
    h_empty = Tensor(
        data=torch.zeros((0, 2, 2), dtype=torch.float64),
        dims=(k_empty, orb, orb),
    )
    with pytest.raises(ValueError, match="non-empty momentum axis"):
        select_spectral_subspace(
            h_empty, mode="energy_window", energy_window=(-1.0, 1.0)
        )

    # verify_sector_decomposition on empty batch must not crash with range step 0
    f_empty = Tensor(
        data=torch.zeros((0, 2, 1), dtype=torch.float64),
        dims=(k_empty, orb, IndexSpace.linear(1)),
    )
    info = verify_sector_decomposition([f_empty, f_empty], require_complete=True)
    assert info["orthogonality_err"] == 0.0
    assert info["completeness_err"] == 0.0
    assert info["is_complete"] is True
