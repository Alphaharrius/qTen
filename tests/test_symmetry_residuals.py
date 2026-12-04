"""Hermiticity, point-group, and time-reversal residuals on a small chain."""

import sympy as sy
import torch

import qten.ops as Q
from qten.geometries import Lattice, Offset
from qten.linalg.tensors import Tensor
from qten.phys import FFObservable, Spin
from qten.pointgroups import (
    hermiticity_error,
    pointgroup,
    polish_symmetry,
    time_reversal_error,
)
from qten.symbolics import FuncOpr, HilbertSpace, U1Basis, brillouin_zone


def _ssh(
    *,
    t1: sy.Expr = sy.Integer(1),
    t2: sy.Expr = sy.Integer(1),
    shape: tuple[int, ...] = (4,),
):
    chain = Lattice(
        basis=sy.ImmutableMatrix([[1]]),
        unit_cell={
            "a": sy.ImmutableMatrix([0]),
            "b": sy.ImmutableMatrix([sy.Rational(1, 2)]),
        },
        shape=shape,
    )
    (a1,) = chain.basis_vectors()
    hop = FuncOpr(Offset, lambda r: r + a1)
    a_up = U1Basis.new(chain.at("a"), Spin.up)
    a_dn = U1Basis.new(chain.at("a"), Spin.down)
    b_up = U1Basis.new(chain.at("b"), Spin.up)
    b_dn = U1Basis.new(chain.at("b"), Spin.down)
    table = FFObservable()
    for left, right in ((a_up, b_up), (a_dn, b_dn)):
        table.add_bond(-t1, left, right)
        table.add_bond(-t2, right, hop @ left)
    harmonic = table.to_tensor()
    space = HilbertSpace.new([a_up, a_dn, b_up, b_dn])
    k_space = brillouin_zone(chain.dual)
    fourier = Q.fourier_transform(k_space, space, harmonic.dims[0])
    bloch = fourier @ harmonic @ fourier.h(-2, -1)
    return chain, bloch


def test_ssh_chain_is_hermitian_and_time_reversal_symmetric() -> None:
    _chain, bloch = _ssh()
    assert hermiticity_error(bloch) < 1e-12
    residual = time_reversal_error(bloch)
    assert residual is not None and residual < 1e-12


def test_polish_clears_roundoff_and_rejects_a_real_break() -> None:
    chain, bloch = _ssh()
    identity = next(
        element
        for element in pointgroup("Cs", plane="x").elements()
        if element.irrep[0, 0] == 1
    )
    center = Offset(sy.ImmutableMatrix([0]), chain)
    data = bloch.data.to(dtype=torch.complex128)
    torch.manual_seed(3)
    noise = torch.randn(data.shape, dtype=torch.complex128)
    noise = 0.5 * (noise + noise.conj().transpose(-1, -2))
    scale = 1e-8 * torch.linalg.norm(data) / torch.linalg.norm(noise)
    noisy = Tensor(
        data=(data + scale * noise).to(dtype=bloch.data.dtype), dims=bloch.dims
    )
    polished, report = polish_symmetry(
        noisy,
        (identity,),
        fixpoint=center,
        time_reversal=True,
    )
    assert report["raw_point_group"] < 1e-8
    assert report["raw_tr"] < 1e-5
    assert report["point_group"] < 1e-13
    assert report["tr"] < 1e-13
    assert report["herm"] < 1e-14
    assert hermiticity_error(polished) < 1e-14

    # A large on-site spin imbalance breaks time reversal.
    kick = torch.zeros_like(data)
    kick[:, 0, 0] = 0.05
    kick[:, 1, 1] = -0.05
    damaged = Tensor(data=(data + kick).to(dtype=bloch.data.dtype), dims=bloch.dims)
    import pytest

    with pytest.raises(AssertionError, match="breaks symmetry before polish"):
        polish_symmetry(damaged, (identity,), fixpoint=center, time_reversal=True)
