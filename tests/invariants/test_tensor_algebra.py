"""Metamorphic invariants for symbolic Tensor algebra, eye(), and scalar division."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix, Rational
import torch

from qten.bands.transform import MomentumBlockTensor
from qten.geometries import Lattice, PeriodicBoundary
from qten.linalg.decompose import matrix_exp
from qten.linalg.tensors import Tensor, eye
from qten.phys.spin import Spin
from qten.symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    U1Basis,
    brillouin_zone,
)


def _two_orbital_spaces():
    lat = Lattice(
        basis=ImmutableDenseMatrix([[1]]),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix([[2]])),
        unit_cell={"A": ImmutableDenseMatrix([[0]])},
    )
    a = U1Basis.new(lat.at("A"), Spin.up)
    b = U1Basis.new(lat.at("A"), Spin.down)
    ha = HilbertSpace.new([a, b])
    hb = HilbertSpace.new([b, a])
    return lat, ha, hb


@pytest.mark.parametrize("scalar", [1.0, -2.5, 0.5 + 1.25j])
def test_scalar_identity_shifts_are_basis_permutation_covariant(
    scalar: complex,
) -> None:
    _lat, ha, hb = _two_orbital_spaces()
    raw = torch.tensor([[1.2, 0.3], [0.3, -0.7]], dtype=torch.complex128)
    h_ref = Tensor(data=raw, dims=(ha, ha))
    h_col_perm = h_ref.align(1, hb)
    h_row_perm = h_ref.align(0, hb)
    h_both_perm = h_ref.align(0, hb).align(1, hb)

    for op in (
        lambda t: t + scalar,
        lambda t: scalar + t,
        lambda t: t - scalar,
        lambda t: scalar - t,
    ):
        ref = op(h_ref)
        for variant in (h_col_perm, h_row_perm, h_both_perm):
            out = op(variant).align(0, ha).align(1, ha)
            assert torch.allclose(out.data, ref.data, atol=1e-14)


def test_eye_and_scalar_shift_reject_non_isomorphic_spaces() -> None:
    _lat, ha, hb = _two_orbital_spaces()
    id_perm = eye((ha, hb))
    assert torch.allclose(
        id_perm.align(1, ha).data, torch.eye(2, dtype=id_perm.data.dtype), atol=0.0
    )

    idx2 = IndexSpace.linear(2)
    idx3 = IndexSpace.linear(3)
    with pytest.raises(ValueError, match="same rays"):
        eye((ha, idx2))
    with pytest.raises(ValueError, match="same rays"):
        eye((idx2, idx3))

    t_non_iso = Tensor(data=torch.zeros((2, 2), dtype=torch.float64), dims=(ha, idx2))
    with pytest.raises(ValueError, match="same rays"):
        _ = t_non_iso + 1.0
    with pytest.raises(ValueError, match="same rays"):
        _ = 1.0 - t_non_iso


def test_tensor_scalar_division_subnormals_exactness_and_autograd() -> None:
    idx2 = IndexSpace.linear(2)
    tiny = 1e-310
    t_real = Tensor(data=torch.tensor([0.0, tiny], dtype=torch.float64), dims=(idx2,))
    q_real = t_real / tiny
    assert torch.isfinite(q_real.data).all()
    assert torch.allclose(
        q_real.data, torch.tensor([0.0, 1.0], dtype=torch.float64), atol=0.0
    )

    t_cplx = Tensor(
        data=torch.tensor([0.0 + 0.0j, tiny + 0.0j], dtype=torch.complex128),
        dims=(idx2,),
    )
    q_cplx = t_cplx / tiny
    assert torch.isfinite(q_cplx.data).all()
    assert torch.allclose(
        q_cplx.data,
        torch.tensor([0.0 + 0.0j, 1.0 + 0.0j], dtype=torch.complex128),
        atol=0.0,
    )

    q_cplx_div = t_real / complex(tiny, tiny)
    assert torch.isfinite(q_cplx_div.data).all()
    assert torch.allclose(
        q_cplx_div.data,
        torch.tensor([0.0 + 0.0j, 0.5 - 0.5j], dtype=torch.complex128),
        atol=1e-14,
    )

    t_49 = Tensor(
        data=torch.tensor([49.0], dtype=torch.float64), dims=(IndexSpace.linear(1),)
    )
    assert float((t_49 / 49.0).data[0].item()) == 1.0

    with pytest.raises(ZeroDivisionError):
        _ = t_real / 0.0

    # Autograd preservation across +, -, *, /
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    _lat, ha, hb = _two_orbital_spaces()
    tx = Tensor(data=x, dims=(ha, ha)).align(1, hb)
    loss = (((tx + 2.0) - 0.5) / 3.0).data.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.full_like(x, 1.0 / 3.0), atol=1e-14)


def test_momentum_block_tensor_subtype_preserved_under_scalar_ops() -> None:
    lat, ha, hb = _two_orbital_spaces()
    k_space = brillouin_zone(lat.dual)
    idx = np.arange(k_space.dim, dtype=np.int32)
    mb_space = MomentumBlockSpace.from_indexed_pairs(k_space, k_space, idx, idx)
    raw = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
    mbt = MomentumBlockTensor(data=raw, dims=(mb_space, ha, hb))

    shifted = mbt + 3.0
    scaled = shifted * 2.0
    divided = scaled / 6.0
    assert isinstance(shifted, MomentumBlockTensor)
    assert isinstance(scaled, MomentumBlockTensor)
    assert isinstance(divided, MomentumBlockTensor)
    aligned = divided.align(2, ha)
    expected = (
        torch.eye(2, dtype=torch.complex128).unsqueeze(0).expand(k_space.dim, -1, -1)
    )
    assert torch.allclose(aligned.data, expected, atol=1e-14)


def test_matrix_exp_row_col_permutation_and_unitarity_invariants() -> None:
    _lat, ha, hb = _two_orbital_spaces()
    h = Tensor(
        data=torch.tensor([[1.0, 0.4j], [-0.4j, -0.5]], dtype=torch.complex128),
        dims=(ha, ha),
    )
    h_perm = h.align(1, hb)
    u_ref = matrix_exp((-1j) * h)
    u_perm = matrix_exp((-1j) * h_perm).align(0, ha).align(1, ha)
    assert torch.allclose(u_perm.data, u_ref.data, atol=1e-13)
    assert torch.allclose(
        (u_perm.h(-2, -1) @ u_perm).data,
        torch.eye(2, dtype=torch.complex128),
        atol=1e-13,
    )
    exp_pos = matrix_exp(h_perm)
    exp_neg = matrix_exp(-h_perm)
    prod = (exp_pos @ exp_neg).align(0, ha).align(1, ha)
    assert torch.allclose(prod.data, torch.eye(2, dtype=torch.complex128), atol=1e-13)


def test_hilbert_space_rejects_duplicate_physical_rays() -> None:
    with pytest.raises(ValueError, match="unique physical rays"):
        HilbertSpace.new(
            [U1Basis(sy.Integer(1), ("a",)), U1Basis(sy.Integer(-1), ("a",))]
        )


@pytest.mark.parametrize(
    ("phase0", "phase1", "expect_complex"),
    [
        (sy.Integer(-1), sy.Integer(1), False),
        (sy.I, sy.Integer(-1), True),
        (sy.exp(sy.I * Rational(1, 5)), -sy.I, True),
    ],
)
def test_u1_phase_contract_across_eye_scalar_align_and_matmul(
    phase0: sy.Expr, phase1: sy.Expr, expect_complex: bool
) -> None:
    a0 = U1Basis(sy.Integer(1), ("orb", 0))
    a1 = U1Basis(sy.Integer(1), ("orb", 1))
    b0 = U1Basis(phase0, ("orb", 0))
    b1 = U1Basis(phase1, ("orb", 1))

    ha = HilbertSpace.new([a0, a1])
    hb = HilbertSpace.new([b1, b0])  # permuted AND U(1)-phased

    c0 = complex(sy.N(phase0))
    c1 = complex(sy.N(phase1))
    # I_{ij} = <a_i | b_j> with b = [b1, b0]
    expected_i_ab = (
        torch.tensor([[0.0, c0], [c1, 0.0]], dtype=torch.complex128)
        if expect_complex
        else torch.tensor([[0.0, c0.real], [c1.real, 0.0]], dtype=torch.float64)
    )

    id_ab = eye((ha, hb))
    assert id_ab.data.is_complex() is expect_complex
    assert torch.allclose(id_ab.data.to(expected_i_ab.dtype), expected_i_ab, atol=1e-13)
    assert torch.allclose(
        id_ab.align(1, ha).data.to(torch.complex128),
        torch.eye(2, dtype=torch.complex128),
        atol=1e-13,
    )
    assert torch.allclose(
        id_ab.align(0, hb).data.to(torch.complex128),
        torch.eye(2, dtype=torch.complex128),
        atol=1e-13,
    )

    # Scalar +, - on real tensor in (ha, hb) promotes dtype when phase is complex
    z_ab = Tensor(data=torch.zeros((2, 2), dtype=torch.float64), dims=(ha, hb))
    shifted_add = z_ab + 2.5
    shifted_radd = 2.5 + z_ab
    shifted_sub = z_ab - 2.5
    shifted_rsub = 2.5 - z_ab
    assert shifted_add.data.is_complex() is expect_complex
    assert torch.allclose(shifted_add.data, shifted_radd.data, atol=1e-14)
    assert torch.allclose(shifted_sub.data, -shifted_rsub.data, atol=1e-14)
    assert torch.allclose(
        shifted_add.align(1, ha).data.to(torch.complex128),
        2.5 * torch.eye(2, dtype=torch.complex128),
        atol=1e-13,
    )
    assert torch.allclose(
        (shifted_add @ eye((hb, ha))).data.to(torch.complex128),
        2.5 * torch.eye(2, dtype=torch.complex128),
        atol=1e-13,
    )

    # Consistent align, Hermitian conjugate commutation, and matmul across U(1) bases
    m_aa = Tensor(
        data=torch.tensor([[1.0, 0.5], [0.25, -2.0]], dtype=torch.float64),
        dims=(ha, ha),
    )
    m_ab = m_aa.align(1, hb)
    assert torch.allclose(
        m_ab.align(1, ha).data.to(torch.complex128),
        m_aa.data.to(torch.complex128),
        atol=1e-13,
    )
    # (M.align(1, hb)).h == (M.h).align(0, hb)
    assert torch.allclose(
        m_ab.h(-2, -1).data.to(torch.complex128),
        m_aa.h(-2, -1).align(0, hb).data.to(torch.complex128),
        atol=1e-13,
    )
    # Real-tensor matmul across mismatched U(1) bases auto-promotes and matches explicit change-of-basis
    u_ba = Tensor(
        data=torch.tensor([[0.7, -0.3], [0.4, 1.2]], dtype=torch.float64),
        dims=(hb, ha),
    )
    prod_auto = m_aa @ u_ba
    prod_explicit = m_aa @ (eye((ha, hb)) @ u_ba)
    assert torch.allclose(
        prod_auto.data.to(torch.complex128),
        prod_explicit.data.to(torch.complex128),
        atol=1e-13,
    )

    # Non-unit coefficient or free symbolic phase rejected for U(1) gauge alignment
    h_nonunit = HilbertSpace.new([U1Basis(sy.Integer(2), ("orb", 0)), a1])
    with pytest.raises(ValueError, match="unit-modulus"):
        eye((ha, h_nonunit))
    theta = sy.Symbol("theta", real=True)
    h_sym = HilbertSpace.new([U1Basis(sy.exp(sy.I * theta), ("orb", 0)), a1])
    with pytest.raises(ValueError, match="free symbols"):
        eye((ha, h_sym))
