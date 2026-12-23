"""Metamorphic invariants for finite, magnetic, and joint point-group representations."""

from __future__ import annotations

import pytest
import sympy as sy
from sympy import ImmutableDenseMatrix
import torch

from qten.geometries import Lattice, Offset, PeriodicBoundary
from qten.linalg.tensors import Tensor
from qten.pointgroups import (
    FinitePointGroup,
    MagneticPointElement,
    MagneticPointGroup,
    PointGroupBasis,
    PointGroupElement,
    PointGroupOpr,
    SpaceGroup,
    joint_point_group_column_symmetrize,
    pointgroup,
)
from qten.pointgroups.ops import _orthonormal_columns
from qten.symbolics import HilbertSpace, IndexSpace, U1Basis


def _layer_elements():
    x, y = sy.symbols("x y")
    e = PointGroupElement(
        irrep=ImmutableDenseMatrix.eye(2),
        axes=(x, y),
        rotation3=ImmutableDenseMatrix.eye(3),
    )
    sigma_z = PointGroupElement(
        irrep=ImmutableDenseMatrix.eye(2),
        axes=(x, y),
        rotation3=ImmutableDenseMatrix.diag(1, 1, -1),
    )
    c2x = PointGroupElement(
        irrep=ImmutableDenseMatrix.diag(1, -1),
        axes=(x, y),
        rotation3=ImmutableDenseMatrix.diag(1, -1, -1),
    )
    sigma_xz = PointGroupElement(
        irrep=ImmutableDenseMatrix.diag(1, -1),
        axes=(x, y),
        rotation3=ImmutableDenseMatrix.diag(1, -1, 1),
    )
    return e, sigma_z, c2x, sigma_xz


def test_low_dim_rotation3_finite_and_magnetic_group_closure() -> None:
    e, sigma_z, c2x, sigma_xz = _layer_elements()
    assert sigma_z.group_order() == 2

    g_sz = FinitePointGroup(generators=(sigma_z,), axes=sigma_z.axes)
    assert g_sz.order == 2
    assert g_sz.is_abelian() is True
    assert len(g_sz.conjugacy_classes()) == 2

    g_c2v = FinitePointGroup(generators=(c2x, sigma_xz), axes=c2x.axes)
    assert g_c2v.order == 4
    assert g_c2v.is_abelian() is True
    assert len(g_c2v.conjugacy_classes()) == 4

    # Antiunitary sigma_z * T generates a Type-III magnetic point group (not Type II!)
    sz_t = MagneticPointElement(sigma_z, antiunitary=True)
    mpg_iii = MagneticPointGroup.from_generators([sz_t])
    assert mpg_iii.order == 2
    assert mpg_iii.group_type == "III"
    assert mpg_iii.contains_time_reversal is False

    mpg_explicit_iii = MagneticPointGroup.type_iii([e], sz_t)
    assert mpg_explicit_iii.order == 2
    assert mpg_explicit_iii.group_type == "III"

    # Unitary magnetic point group <sigma_z> must retain order 2 in unitary_point_group()
    mpg_sz = MagneticPointGroup.from_generators([sigma_z])
    assert mpg_sz.order == 2
    assert mpg_sz.unitary_point_group().order == 2

    # 3D explicit vs implicit rotation3=None normalization must not double-count
    x, y, z = sy.symbols("x y z")
    inv_implicit = PointGroupElement(
        irrep=-ImmutableDenseMatrix.eye(3), axes=(x, y, z), rotation3=None
    )
    inv_explicit = PointGroupElement(
        irrep=-ImmutableDenseMatrix.eye(3),
        axes=(x, y, z),
        rotation3=-ImmutableDenseMatrix.eye(3),
    )
    g3 = FinitePointGroup(generators=(inv_implicit, inv_explicit), axes=(x, y, z))
    assert g3.order == 2

    # SpaceGroup closure with 2D C2x + sigma_xz keeps order 4
    lat = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={"A": ImmutableDenseMatrix([[0], [0]])},
    )
    zero_tau = Offset(ImmutableDenseMatrix([[0], [0]]), lat)
    sg = SpaceGroup.from_generators(
        [PointGroupOpr.seitz(c2x, zero_tau), PointGroupOpr.seitz(sigma_xz, zero_tau)]
    )
    assert sg.order == 4


def test_joint_point_group_column_symmetrize_keeps_complex_c3_sectors() -> None:
    g_s6 = pointgroup("-3")
    c3 = next(
        e
        for e in g_s6.elements()
        if e.group_order() == 3 and int(round(complex(sy.N(e.irrep.det())).real)) == 1
    )
    inv = next(e for e in g_s6.elements() if e.irrep == -ImmutableDenseMatrix.eye(3))
    x, y, z = g_s6.axes
    px = PointGroupBasis(
        expr=x, axes=(x, y, z), order=1, rep=ImmutableDenseMatrix([1, 0, 0])
    )
    py = PointGroupBasis(
        expr=y, axes=(x, y, z), order=1, rep=ImmutableDenseMatrix([0, 1, 0])
    )
    pz = PointGroupBasis(
        expr=z, axes=(x, y, z), order=1, rep=ImmutableDenseMatrix([0, 0, 1])
    )
    space = HilbertSpace.new([U1Basis.new(px), U1Basis.new(py), U1Basis.new(pz)])

    c3_opr = PointGroupOpr(c3)
    inv_opr = PointGroupOpr(inv)
    w_probe = Tensor(
        data=torch.tensor([[1.0], [0.5], [1.0]], dtype=torch.complex128),
        dims=(space, IndexSpace.linear(1)),
    )

    out_with_group = joint_point_group_column_symmetrize(
        [c3_opr, inv_opr], w_probe, full_sector=True, group=g_s6
    )
    out_no_group = joint_point_group_column_symmetrize(
        [c3_opr, inv_opr], w_probe, full_sector=True, group=None
    )
    assert out_with_group.data.shape == (3, 3)
    assert out_no_group.data.shape == (3, 3)


def test_orthonormal_columns_rank_detection_and_small_scale_invariance() -> None:
    v = torch.tensor([[1.0], [2.0]], dtype=torch.complex128)
    dup = torch.cat([v, v], dim=1)
    q_dup = _orthonormal_columns(dup)
    assert q_dup.shape == (2, 1)
    assert torch.allclose(
        q_dup.mH @ q_dup, torch.eye(1, dtype=torch.complex128), atol=1e-13
    )

    tiny_eye = 1e-9 * torch.eye(2, dtype=torch.complex128)
    q_tiny = _orthonormal_columns(tiny_eye)
    assert q_tiny.shape == (2, 2)
    assert torch.allclose(
        q_tiny.mH @ q_tiny, torch.eye(2, dtype=torch.complex128), atol=1e-13
    )

    zero_mat = torch.zeros((2, 2), dtype=torch.complex128)
    assert _orthonormal_columns(zero_mat).shape == (2, 0)

    bad_mat = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="non-finite"):
        _orthonormal_columns(bad_mat)


def test_low_dim_rotation3_character_tables_and_inversion_parity() -> None:
    import numpy as np

    from qten.pointgroups._characters import parse_class_character

    _e, sigma_z, c2x, sigma_xz = _layer_elements()

    # 1. Horizontal mirror group <sigma_z> (order 2): ordinary + spinor tables
    g_sz = FinitePointGroup(generators=(sigma_z,), axes=sigma_z.axes)
    ord_sz = g_sz.ordinary_table()
    assert ord_sz["class_labels"] == ["1", "m1"]
    assert sum(row["dim"] ** 2 for row in ord_sz["irreps"].values()) == 2
    spin_sz = g_sz.spinor_table()
    assert sum(row["dim"] ** 2 for row in spin_sz["irreps"].values()) == 2

    # 2. Order-4 group <C2x, sigma_xz>: C2x is proper rotation (C*), mirrors are m*
    g_c2v = FinitePointGroup(generators=(c2x, sigma_xz), axes=c2x.axes)
    ord_c2v = g_c2v.ordinary_table()
    labels = ord_c2v["class_labels"]
    assert labels[0] == "1"
    assert sum(lbl.startswith("C") for lbl in labels) == 1
    assert sum(lbl.startswith("m") for lbl in labels) == 2
    mults = np.asarray(ord_c2v["multiplicities"], dtype=np.float64)
    chi = np.asarray(
        [
            [parse_class_character(v) for v in row["characters"]]
            for row in ord_c2v["irreps"].values()
        ],
        dtype=np.complex128,
    )
    gram = (chi * mults[None, :]) @ chi.conj().T / g_c2v.order
    assert np.allclose(gram, np.eye(4), atol=1e-10)
    spin_c2v = g_c2v.spinor_table()
    assert sum(row["dim"] ** 2 for row in spin_c2v["irreps"].values()) == 4
    assert [row["dim"] for row in spin_c2v["irreps"].values()] == [2]

    # 3. 2D group carrying 3D inversion rotation3 = -I_3 gets "-1" and parity labels
    x, y = sigma_z.axes
    inv_2d = PointGroupElement(
        irrep=-ImmutableDenseMatrix.eye(2),
        axes=(x, y),
        rotation3=-ImmutableDenseMatrix.eye(3),
    )
    g_inv = FinitePointGroup(generators=(inv_2d,), axes=(x, y))
    ord_inv = g_inv.ordinary_table()
    assert "-1" in ord_inv["class_labels"]
    bilbao = {row["bilbao_label"] for row in ord_inv["irreps"].values()}
    assert bilbao == {"\u03931^+", "\u03931^-"}

    # 4. Existing 3D group tables remain orthogonal and unchanged
    g_3d = pointgroup("-3")
    ord_3d = g_3d.ordinary_table()
    assert sum(row["dim"] ** 2 for row in ord_3d["irreps"].values()) == g_3d.order
    spin_3d = g_3d.spinor_table()
    assert sum(row["dim"] ** 2 for row in spin_3d["irreps"].values()) == g_3d.order
