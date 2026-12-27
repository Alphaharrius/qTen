"""Tests for frame_chern_number, slice_chern_numbers, and high-rank FHS singularity."""

from __future__ import annotations

from collections import OrderedDict
import math
import os

import numpy as np
import pytest
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

from qten.geometries.boundary import PeriodicBoundary
from qten.geometries.spatials import Lattice
from qten.linalg import eigh
from qten.linalg.tensors import Tensor
from qten.symbolics.hilbert_space import HilbertSpace, U1Basis
from qten.symbolics.state_space import IndexSpace, MomentumSpace, brillouin_zone
from qten.topology import (
    chern_number,
    frame_chern_number,
    slice_chern_numbers,
)
from qten.topology.chern import _fhs_links_and_singularity


def _qwxz_2d(
    boundary: ImmutableDenseMatrix,
    *,
    mass: float = -1.0,
    flip_chirality: bool = False,
) -> Tensor:
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(boundary),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    k_space = brillouin_zone(lattice.dual)
    orb = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("b", i),)) for i in range(2)
    )
    coords = torch.tensor(np.asarray(k_space.fractional_coords(), dtype=np.float64))
    kx = 2.0 * math.pi * coords[:, 0]
    ky = 2.0 * math.pi * coords[:, 1]
    dx = -torch.sin(kx) if flip_chirality else torch.sin(kx)
    dy = torch.sin(ky)
    dz = mass + torch.cos(kx) + torch.cos(ky)
    h = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
    h[:, 0, 0] = dz
    h[:, 1, 1] = -dz
    h[:, 0, 1] = dx - 1j * dy
    h[:, 1, 0] = dx + 1j * dy
    return Tensor(data=h, dims=(k_space, orb, orb))


def _layered_3d_frame(
    shape: tuple[int, int, int],
    *,
    mode: str = "single",
    flip_orientation: bool = False,
) -> tuple[Tensor, MomentumSpace, np.ndarray]:
    """Build occupied frame of a 3D lattice with controllable slice-Chern jumps."""
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(3),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(*shape)),
        unit_cell={"r": ImmutableDenseMatrix([0, 0, 0])},
    )
    k_space = brillouin_zone(lattice.dual)
    coords = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    k0 = torch.tensor(2.0 * math.pi * coords[:, 0], dtype=torch.float64)
    k1 = torch.tensor(2.0 * math.pi * coords[:, 1], dtype=torch.float64)
    k2 = torch.tensor(2.0 * math.pi * coords[:, 2], dtype=torch.float64)
    if flip_orientation:
        k0, k1 = k1, k0

    if mode == "single":
        # Two gap closures at (0, 0, 1/3) and (0, 0, 2/3): |C| transitions between 0 and 1.
        n_orb, n_occ = 2, 1
        dx = torch.sin(k0)
        dy = torch.sin(k1)
        dz = -1.5 + torch.cos(k2) + torch.cos(k0) + torch.cos(k1)
        h = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
        h[:, 0, 0] = dz
        h[:, 1, 1] = -dz
        h[:, 0, 1] = dx - 1j * dy
        h[:, 1, 0] = dx + 1j * dy
    elif mode == "double":
        # Block-sum of two identical C = +/-1 copies -> |C| transitions between 0 and 2 (|dC| = 2).
        n_orb, n_occ = 4, 2
        dx = torch.sin(k0)
        dy = torch.sin(k1)
        dz = -1.5 + torch.cos(k2) + torch.cos(k0) + torch.cos(k1)
        h2 = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
        h2[:, 0, 0] = dz
        h2[:, 1, 1] = -dz
        h2[:, 0, 1] = dx - 1j * dy
        h2[:, 1, 0] = dx + 1j * dy
        h = torch.zeros((k_space.dim, 4, 4), dtype=torch.complex128)
        h[:, 0:2, 0:2] = h2
        h[:, 2:4, 2:4] = h2
    elif mode == "zero_pair":
        # Opposite Chern transitions inside a slab: |C| goes 0 -> 1 -> 0 with net dC = 0.
        n_orb, n_occ = 2, 1
        dx = torch.sin(k0)
        dy = torch.sin(k1)
        # m_eff(k2) = -2.0 + 0.4 * cos(k2) crosses -2.0 at k2=0.25 and k2=0.75 (only (0,0,k2) closes)
        # -> |C| is 1 for kz in (-1/4, 1/4) and 0 for kz in (1/4, 3/4), net dC across whole BZ = 0.
        dz = -2.0 + 0.4 * torch.cos(k2) + torch.cos(k0) + torch.cos(k1)
        h = torch.zeros((k_space.dim, 2, 2), dtype=torch.complex128)
        h[:, 0, 0] = dz
        h[:, 1, 1] = -dz
        h[:, 0, 1] = dx - 1j * dy
        h[:, 1, 0] = dx + 1j * dy
    else:
        raise ValueError(mode)

    orb = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("b", i),)) for i in range(n_orb)
    )
    evals, evecs = torch.linalg.eigh(h)
    gaps = (evals[:, n_occ] - evals[:, n_occ - 1]).numpy()
    frame = Tensor(
        data=evecs[:, :, :n_occ],
        dims=(k_space, orb, IndexSpace.linear(n_occ)),
    )
    return frame, k_space, gaps


def test_frame_chern_parity_shuffle_sheared_gauge_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")
    band1 = IndexSpace.linear(1)

    for boundary, mass, flip, expected_c in (
        (ImmutableDenseMatrix.diag(8, 8), -1.0, False, -1),
        (ImmutableDenseMatrix.diag(8, 8), 1.0, False, 1),
        (ImmutableDenseMatrix.diag(8, 8), -1.0, True, 1),
        (ImmutableDenseMatrix.diag(8, 8), 3.0, False, 0),
    ):
        ham = _qwxz_2d(boundary, mass=mass, flip_chirality=flip)
        ref = chern_number(ham, n_occupied=1, method="fhs")
        _ev, vec = eigh(ham)
        frame = Tensor(data=vec.data[:, :, :1], dims=(ham.dims[0], ham.dims[1], band1))
        got = frame_chern_number(frame)
        assert got["has_singular_links"] is False
        assert got["nearest_integer"] == expected_c
        assert got["nearest_integer"] == ref["nearest_integer"]
        assert got["chern"] == pytest.approx(ref["chern"], rel=1e-13, abs=1e-13)
        assert torch.allclose(
            got["berry_flux"].data, ref["berry_flux"].data, atol=1e-13
        )
        assert got["min_link_singular_value"] > 0.1
        assert math.isfinite(got["min_link_logabsdet"])

    # Gauge invariance under k-dependent U(1) rotation
    ham = _qwxz_2d(ImmutableDenseMatrix.diag(6, 6), mass=-1.0)
    _ev, vec = eigh(ham)
    u0 = vec.data[:, :, :1]
    rng = np.random.default_rng(123)
    phases = torch.exp(
        1j * torch.tensor(rng.uniform(-math.pi, math.pi, size=(ham.dims[0].dim, 1, 1)))
    )
    frame_rot = Tensor(data=u0 * phases, dims=(ham.dims[0], ham.dims[1], band1))
    res_0 = frame_chern_number(Tensor(data=u0, dims=(ham.dims[0], ham.dims[1], band1)))
    res_rot = frame_chern_number(frame_rot)
    assert res_rot["nearest_integer"] == res_0["nearest_integer"]
    assert torch.allclose(
        res_rot["berry_flux"].data, res_0["berry_flux"].data, atol=1e-13
    )

    # Shuffled MomentumSpace and sheared 2D boundary cell both preserve pointwise berry_flux
    ham_shuf_src = _qwxz_2d(ImmutableDenseMatrix.diag(6, 4), mass=-1.0)
    _ev_s, vec_s = eigh(ham_shuf_src)
    frame_ref = Tensor(
        data=vec_s.data[:, :, :1],
        dims=(ham_shuf_src.dims[0], ham_shuf_src.dims[1], band1),
    )
    res_ref = frame_chern_number(frame_ref)

    os.environ.pop("QTEN_FORBID_MOMENTUM_MATERIALIZE", None)
    try:
        k_elems = list(ham_shuf_src.dims[0].elements())
        perm = rng.permutation(len(k_elems))
        k_shuf = MomentumSpace(
            OrderedDict((k_elems[int(i)], p) for p, i in enumerate(perm))
        )
        ham_shear = _qwxz_2d(ImmutableDenseMatrix([[6, 2], [0, 6]]), mass=-1.0)
        _ev_sh, vec_sh = eigh(ham_shear)
        ref_shear = chern_number(ham_shear, n_occupied=1, method="fhs")
        frame_shear = Tensor(
            data=vec_sh.data[:, :, :1],
            dims=(ham_shear.dims[0], ham_shear.dims[1], band1),
        )
        got_shear = frame_chern_number(frame_shear)
        assert got_shear["nearest_integer"] == ref_shear["nearest_integer"]
        assert torch.allclose(
            got_shear["berry_flux"].data, ref_shear["berry_flux"].data, atol=1e-13
        )
    finally:
        os.environ["QTEN_FORBID_MOMENTUM_MATERIALIZE"] = "1"

    frame_shuf = Tensor(
        data=vec_s.data[perm, :, :1], dims=(k_shuf, ham_shuf_src.dims[1], band1)
    )
    res_shuf = frame_chern_number(frame_shuf)
    assert res_shuf["nearest_integer"] == res_ref["nearest_integer"]
    assert torch.allclose(
        res_shuf["berry_flux"].data, res_ref["berry_flux"].data[perm], atol=1e-13
    )

    # Reject non-orthonormal frame
    bad = Tensor(data=0.5 * u0, dims=(ham.dims[0], ham.dims[1], band1))
    with pytest.raises(ValueError, match="not orthonormal"):
        frame_chern_number(bad)


def test_high_rank_slogdet_vs_sigma_min_singularity_counterexamples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1. High-rank well-conditioned overlap: 0.5 * I_60 has |det| = 8.67e-19 < 1e-14 yet sigma_min = 0.5
    u_a = torch.zeros((2, 120, 60), dtype=torch.complex128)
    u_a[:, :60, :] = torch.eye(60, dtype=torch.complex128)
    u_b = torch.zeros((2, 120, 60), dtype=torch.complex128)
    u_b[:, :60, :] = 0.5 * torch.eye(60, dtype=torch.complex128)
    u_b[:, 60:, :] = (math.sqrt(3.0) / 2.0) * torch.eye(60, dtype=torch.complex128)
    sign1, log1, sing1, min_sv1 = _fhs_links_and_singularity(
        u_a, u_b, singular_tol=1e-14, ortho_slack=1e-4
    )
    assert not bool(sing1.any())
    assert min_sv1 == pytest.approx(0.5, rel=1e-13)
    assert float(log1[0].item()) == pytest.approx(60.0 * math.log(0.5), rel=1e-13)
    assert torch.allclose(sign1, torch.ones_like(sign1))

    # 2. Underflowing det = 1e-7^60 = 0 in det(), yet sigma_min = 1e-7 -> slogdet succeeds
    u_c = torch.zeros((2, 120, 60), dtype=torch.complex128)
    u_c[:, :60, :] = 1e-7 * torch.eye(60, dtype=torch.complex128)
    u_c[:, 60:, :] = math.sqrt(1.0 - 1e-14) * torch.eye(60, dtype=torch.complex128)
    sign2, log2, sing2, min_sv2 = _fhs_links_and_singularity(
        u_a, u_c, singular_tol=1e-14, ortho_slack=1e-4
    )
    assert not bool(sing2.any())
    assert min_sv2 == pytest.approx(1e-7, rel=1e-10)
    assert float(log2[0].item()) == pytest.approx(60.0 * math.log(1e-7), rel=1e-12)
    assert torch.allclose(sign2, torch.ones_like(sign2))

    # 3. Full frame_chern_number over 60 bands in 120 orbitals on a 2x2 grid (all x links have M = 0.5*I_60)
    lattice = Lattice(
        basis=ImmutableDenseMatrix.eye(2),
        boundaries=PeriodicBoundary(ImmutableDenseMatrix.diag(2, 2)),
        unit_cell={"r": ImmutableDenseMatrix([0, 0])},
    )
    k_space = brillouin_zone(lattice.dual)
    coords = np.asarray(k_space.fractional_coords(), dtype=float)
    orb120 = HilbertSpace.new(
        U1Basis(coef=sy.Integer(1), base=(("hi", i),)) for i in range(120)
    )
    band60 = IndexSpace.linear(60)
    u_grid = torch.zeros((4, 120, 60), dtype=torch.complex128)
    for k_i in range(4):
        if int(round(coords[k_i, 0] * 2)) % 2 == 0:
            u_grid[k_i, :60, :] = torch.eye(60, dtype=torch.complex128)
        else:
            u_grid[k_i, :60, :] = 0.5 * torch.eye(60, dtype=torch.complex128)
            u_grid[k_i, 60:, :] = (math.sqrt(3.0) / 2.0) * torch.eye(
                60, dtype=torch.complex128
            )

    res_60 = frame_chern_number(Tensor(data=u_grid, dims=(k_space, orb120, band60)))
    assert res_60["has_singular_links"] is False
    assert res_60["nearest_integer"] == 0
    assert res_60["min_link_singular_value"] == pytest.approx(0.5, rel=1e-12)
    assert res_60["min_link_logabsdet"] == pytest.approx(
        60.0 * math.log(0.5), rel=1e-12
    )

    # 4. True rank-1 singular overlap (sigma_min = 0) raises or returns NaN/None appropriately
    u_sing = u_grid.clone()
    row_x1 = next(
        i
        for i in range(4)
        if int(round(coords[i, 0] * 2)) == 1 and int(round(coords[i, 1] * 2)) == 0
    )
    # Replace column 0 at (1/2, 0) with orthogonal vector e_60 -> M[:, 0] == 0 so sigma_min == 0
    u_sing[row_x1, :, 0] = 0.0
    u_sing[row_x1, 60, 0] = 1.0
    u_sing[row_x1, :, :] = torch.linalg.qr(u_sing[row_x1]).Q
    frame_sing = Tensor(data=u_sing, dims=(k_space, orb120, band60))
    with pytest.raises(RuntimeError, match="singular"):
        frame_chern_number(frame_sing, on_singular="raise")
    res_nan = frame_chern_number(frame_sing, on_singular="nan")
    assert res_nan["has_singular_links"] is True
    assert res_nan["nearest_integer"] is None
    assert math.isnan(res_nan["chern"])
    assert res_nan["min_link_singular_value"] < 1e-12
    assert bool(torch.isnan(res_nan["berry_flux"].data).any())


def test_slice_chern_numbers_jumps_orientation_shuffle_and_singularity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # 1. Single Chern jump |dC| = 1
    frame_s, k_s, gaps_s = _layered_3d_frame((8, 8, 8), mode="single")
    res_s = slice_chern_numbers(frame_s, axis=2)
    g_s = gaps_s[res_s["canonical_order"]].reshape(8, 8, 8).min(axis=(0, 1)) > 1e-3
    assert res_s["axis"] == 2
    assert res_s["plane_axes"] == (0, 1)
    assert res_s["grid_shape"] == (8, 8, 8)
    assert not bool(np.any(res_s["singular_slices"]))
    c_single_gapped = [
        int(round(float(res_s["cherns"][z]))) for z in range(8) if g_s[z]
    ]
    assert set(c_single_gapped) == {-1, 0} or set(c_single_gapped) == {1, 0}
    # Step across gap closure kz = 1/3 (between z=2 (kz=0.25) and z=3 (kz=0.375)) has |dC| = 1
    assert (
        abs(
            int(res_s["nearest_integers"][2] or 0)
            - int(res_s["nearest_integers"][3] or 0)
        )
        == 1
    )

    # 2. Double Chern jump |dC| = 2
    frame_d, _k_d, gaps_d = _layered_3d_frame((8, 8, 8), mode="double")
    res_d = slice_chern_numbers(frame_d, axis=2)
    assert (
        abs(
            int(res_d["nearest_integers"][2] or 0)
            - int(res_d["nearest_integers"][3] or 0)
        )
        == 2
    )
    assert gaps_d.min() >= 0.0

    # 3. Opposite Chern jumps inside a slab (z=1..7 -> z=2 vs z=6) give net dC = 0
    frame_z, _k_z, gaps_z = _layered_3d_frame((8, 8, 8), mode="zero_pair")
    res_z = slice_chern_numbers(frame_z, axis=2)
    g_z = gaps_z[res_z["canonical_order"]].reshape(8, 8, 8).min(axis=(0, 1)) > 1e-3
    # At kz = 0 (z=0): non-zero Chern; across (kz=1/4, kz=3/4) jumps: both outer slices have C != 0,
    # Wait: inside (kz=1/4..3/4) Chern=0, while between z=1 (kz=1/8) and z=7 (kz=7/8) net jump is 0!
    assert g_z[1] and g_z[4] and g_z[7]
    assert res_z["nearest_integers"][1] == res_z["nearest_integers"][7]
    assert res_z["nearest_integers"][1] != res_z["nearest_integers"][4]

    # 4. In-plane orientation reversal flips Chern sign identically
    frame_flip, _kf, _gf = _layered_3d_frame(
        (8, 8, 8), mode="single", flip_orientation=True
    )
    res_flip = slice_chern_numbers(frame_flip, axis=2)
    assert np.allclose(res_flip["cherns"], -res_s["cherns"], atol=1e-13)

    # 5. Randomly shuffled MomentumSpace preserves slice Cherns and pointwise canonical Berry flux
    rng = np.random.default_rng(2026)
    perm = rng.permutation(k_s.dim)
    os.environ.pop("QTEN_FORBID_MOMENTUM_MATERIALIZE", None)
    try:
        k_elems = list(k_s.elements())
        k_shuf = MomentumSpace(
            OrderedDict((k_elems[int(i)], p) for p, i in enumerate(perm))
        )
    finally:
        os.environ["QTEN_FORBID_MOMENTUM_MATERIALIZE"] = "1"
    frame_shuf = Tensor(data=frame_s.data[perm], dims=frame_s.dims)
    frame_shuf = Tensor(
        data=frame_shuf.data, dims=(k_shuf, frame_s.dims[1], frame_s.dims[2])
    )
    res_shuf = slice_chern_numbers(frame_shuf, axis=2)
    assert np.allclose(res_shuf["cherns"], res_s["cherns"], atol=1e-13)
    flux_canon = (
        res_s["berry_flux"].data.numpy()[res_s["canonical_order"]].reshape(8, 8, 8)
    )
    flux_shuf_canon = (
        res_shuf["berry_flux"]
        .data.numpy()[res_shuf["canonical_order"]]
        .reshape(8, 8, 8)
    )
    assert np.allclose(flux_shuf_canon, flux_canon, atol=1e-13)

    # 6. Singular slice handling: poison one link in slice kz = 1 -> raise vs NaN while slice 0 & 4 stay exact
    u_bad = frame_s.data[res_s["canonical_order"]].reshape(8, 8, 8, 2, 1).clone()
    # Force <u(0,0,1)|u(1,0,1)> = 0 by setting u(1,0,1) orthogonal to u(0,0,1)
    v0 = u_bad[0, 0, 1, :, 0]
    u_bad[1, 0, 1, 0, 0] = -v0[1].conj()
    u_bad[1, 0, 1, 1, 0] = v0[0].conj()
    u_bad_flat = torch.empty_like(frame_s.data)
    u_bad_flat[res_s["canonical_order"]] = u_bad.reshape(-1, 2, 1)
    frame_bad = Tensor(data=u_bad_flat, dims=frame_s.dims)

    with pytest.raises(
        RuntimeError, match="Slice 1 along axis 2 has a singular overlap"
    ):
        slice_chern_numbers(frame_bad, axis=2, on_singular="raise")
    res_bad_nan = slice_chern_numbers(frame_bad, axis=2, on_singular="nan")
    assert res_bad_nan["singular_slices"].tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert math.isnan(float(res_bad_nan["cherns"][1]))
    assert res_bad_nan["nearest_integers"][1] is None
    assert res_bad_nan["min_link_singular_value"][1] < 1e-12
    assert res_bad_nan["cherns"][0] == pytest.approx(res_s["cherns"][0], abs=1e-13)
    assert res_bad_nan["cherns"][4] == pytest.approx(res_s["cherns"][4], abs=1e-13)


def test_frame_and_slice_chern_dtypes_and_bool_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    ham2 = _qwxz_2d(ImmutableDenseMatrix.diag(6, 6), mass=-1.0)
    evecs2 = eigh(ham2).eigenvectors.data[..., :1]
    dims2 = (ham2.dims[0], ham2.dims[1], IndexSpace.linear(1))

    res_c128 = chern_number(ham2)
    res_c64 = frame_chern_number(Tensor(data=evecs2.to(torch.complex64), dims=dims2))
    assert res_c64["has_singular_links"] is False
    assert res_c64["nearest_integer"] == res_c128["nearest_integer"] == -1
    assert res_c64["chern"] == pytest.approx(res_c128["chern"], abs=1e-5)

    basis2 = torch.zeros((ham2.dims[0].dim, 2, 1), dtype=torch.int64)
    basis2[:, 0, 0] = 1
    res_i64 = frame_chern_number(Tensor(data=basis2, dims=dims2))
    assert res_i64["has_singular_links"] is False
    assert res_i64["nearest_integer"] == 0

    res_f16_exact = frame_chern_number(
        Tensor(data=basis2.to(torch.float16), dims=dims2)
    )
    assert res_f16_exact["has_singular_links"] is False
    assert res_f16_exact["nearest_integer"] == 0

    # Non-trivial smooth float16 real frame (cosine/sine rotation over 2D BZ)
    coords2 = np.asarray(ham2.dims[0].fractional_coords(), dtype=np.float64)
    kx2 = torch.tensor(2.0 * math.pi * coords2[:, 0], dtype=torch.float64)
    f16_rot = (
        torch.stack((torch.cos(kx2), torch.sin(kx2)), dim=-1)
        .unsqueeze(-1)
        .to(torch.float16)
    )
    res_f16_rot = frame_chern_number(
        Tensor(data=f16_rot, dims=dims2), orthonormality_tol=1e-2
    )
    assert res_f16_rot["has_singular_links"] is False
    assert res_f16_rot["nearest_integer"] == 0

    with pytest.raises(TypeError, match="boolean"):
        frame_chern_number(Tensor(data=basis2.to(torch.bool), dims=dims2))

    frame3, _k3, _gaps3 = _layered_3d_frame((6, 6, 6), mode="single")
    ref3 = slice_chern_numbers(frame3, axis=2)
    res3_c64 = slice_chern_numbers(
        Tensor(data=frame3.data.to(torch.complex64), dims=frame3.dims), axis=2
    )
    assert not bool(np.any(res3_c64["singular_slices"]))
    assert np.allclose(res3_c64["cherns"], ref3["cherns"], atol=1e-5)

    basis3 = torch.zeros((frame3.dims[0].dim, 2, 1), dtype=torch.float16)
    basis3[:, 0, 0] = 1.0
    dims3 = (frame3.dims[0], frame3.dims[1], IndexSpace.linear(1))
    res3_f16 = slice_chern_numbers(Tensor(data=basis3, dims=dims3), axis=2)
    assert not bool(np.any(res3_f16["singular_slices"]))
    assert np.allclose(res3_f16["cherns"], 0.0, atol=1e-12)

    with pytest.raises(TypeError, match="boolean"):
        slice_chern_numbers(Tensor(data=basis3.to(torch.bool), dims=dims3), axis=2)


def test_slice_chern_numbers_chunk_slices_parity_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    frame_s, _k_s, _gaps_s = _layered_3d_frame((8, 8, 8), mode="single")
    ref = slice_chern_numbers(frame_s, axis=2)
    for chunk in (1, 3, 8, 16):
        got = slice_chern_numbers(frame_s, axis=2, chunk_slices=chunk)
        assert np.allclose(got["cherns"], ref["cherns"], atol=1e-14)
        assert got["nearest_integers"] == ref["nearest_integers"]
        assert torch.allclose(
            got["berry_flux"].data, ref["berry_flux"].data, atol=1e-14
        )
        assert np.allclose(
            got["min_link_singular_value"], ref["min_link_singular_value"], atol=1e-14
        )
        assert np.allclose(
            got["min_link_logabsdet"], ref["min_link_logabsdet"], atol=1e-14
        )
        assert np.array_equal(got["singular_slices"], ref["singular_slices"])

    u_bad = frame_s.data[ref["canonical_order"]].reshape(8, 8, 8, 2, 1).clone()
    v0 = u_bad[0, 0, 1, :, 0]
    u_bad[1, 0, 1, 0, 0] = -v0[1].conj()
    u_bad[1, 0, 1, 1, 0] = v0[0].conj()
    u_bad_flat = torch.empty_like(frame_s.data)
    u_bad_flat[ref["canonical_order"]] = u_bad.reshape(-1, 2, 1)
    frame_bad = Tensor(data=u_bad_flat, dims=frame_s.dims)

    ref_nan = slice_chern_numbers(frame_bad, axis=2, on_singular="nan")
    for chunk in (1, 3, 8):
        got_nan = slice_chern_numbers(
            frame_bad, axis=2, on_singular="nan", chunk_slices=chunk
        )
        assert np.array_equal(got_nan["singular_slices"], ref_nan["singular_slices"])
        assert np.allclose(
            got_nan["cherns"], ref_nan["cherns"], atol=1e-14, equal_nan=True
        )
        assert torch.allclose(
            got_nan["berry_flux"].data,
            ref_nan["berry_flux"].data,
            atol=1e-14,
            equal_nan=True,
        )
        with pytest.raises(
            RuntimeError, match="Slice 1 along axis 2 has a singular overlap"
        ):
            slice_chern_numbers(
                frame_bad, axis=2, on_singular="raise", chunk_slices=chunk
            )

    for bad_chunk in (0, -2, True):
        with pytest.raises(ValueError, match="chunk_slices"):
            slice_chern_numbers(frame_s, axis=2, chunk_slices=bad_chunk)


def test_high_rank_singularity_screener_matches_full_svdvals() -> None:
    from qten.topology.chern import _singularity_and_min_sv_from_overlaps

    rng = np.random.default_rng(13)
    n_links = 128
    n_band = 32
    mats = []
    for i in range(n_links):
        a = rng.normal(size=(n_band, n_band)) + 1j * rng.normal(size=(n_band, n_band))
        q, _ = np.linalg.qr(a)
        sv = np.ones(n_band, dtype=np.float64)
        if i == 17:
            sv[-1] = 1e-10
        elif i == 53:
            sv[-1] = 1e-15
        elif i == 91:
            sv[-1] = 0.0
        elif i < 20:
            sv[-1] = 0.4 + 0.02 * i
        mats.append((q * sv[None, :]) @ q.conj().T)
    mat_t = torch.tensor(np.stack(mats, axis=0), dtype=torch.complex128)
    _sign, log_t = torch.linalg.slogdet(mat_t)
    log_t = log_t.to(dtype=torch.float64)

    for slack in (None, 1e-3, 10.0):
        # Smooth subset (no zero singular values)
        smooth_m = mat_t[:40]
        smooth_l = log_t[:40]
        ref_sv = torch.linalg.svdvals(smooth_m)[:, -1].real
        got_sing, got_min = _singularity_and_min_sv_from_overlaps(
            smooth_m, smooth_l, singular_tol=1e-14, ortho_slack=slack
        )
        assert torch.equal(got_sing, ref_sv < 1e-14)
        assert got_min == pytest.approx(float(ref_sv.min().item()), abs=1e-14)

        # Full batch with near-singular (1e-10, 1e-15) and exact zero link
        ref_all = torch.linalg.svdvals(mat_t)[:, -1].real
        got_sing_all, got_min_all = _singularity_and_min_sv_from_overlaps(
            mat_t, log_t, singular_tol=1e-14, ortho_slack=slack
        )
        assert torch.equal(got_sing_all, ref_all < 1e-14)
        assert got_min_all == pytest.approx(float(ref_all.min().item()), abs=1e-14)

    # Extreme tiny / huge scales and NaN / Inf handling
    for scale in (1e-150, 1e120):
        scaled_m = mat_t[:80] * scale
        _s, scaled_l = torch.linalg.slogdet(scaled_m)
        ref_sc = torch.linalg.svdvals(scaled_m)[:, -1].real
        got_sc_sing, got_sc_min = _singularity_and_min_sv_from_overlaps(
            scaled_m, scaled_l.to(torch.float64), singular_tol=1e-14, ortho_slack=None
        )
        assert torch.equal(got_sc_sing, ref_sc < 1e-14)
        assert got_sc_min == pytest.approx(
            float(ref_sc.min().item()), rel=1e-12, abs=0.0
        )

    bad_m = mat_t[:80].clone()
    bad_m[12, 0, 0] = float("inf")
    _, bad_l = torch.linalg.slogdet(bad_m)
    got_inf_sing, got_inf_min = _singularity_and_min_sv_from_overlaps(
        bad_m, bad_l.to(torch.float64), singular_tol=1e-14, ortho_slack=None
    )
    assert bool(got_inf_sing[12])
    assert got_inf_min == 0.0

    nan_m = mat_t[:80].clone()
    nan_m[19, 0, 0] = float("nan")
    _, nan_l = torch.linalg.slogdet(nan_m)
    got_nan_sing, got_nan_min = _singularity_and_min_sv_from_overlaps(
        nan_m, nan_l.to(torch.float64), singular_tol=1e-14, ortho_slack=None
    )
    assert bool(got_nan_sing[19])
    assert math.isnan(got_nan_min)

    # Huge singular_tol > 1e100 must skip tau^2 without overflowing to inf/nan.
    huge_sing, huge_min = _singularity_and_min_sv_from_overlaps(
        mat_t[:80], log_t[:80], singular_tol=1e160, ortho_slack=None
    )
    assert bool(huge_sing.all())
    assert math.isfinite(huge_min)

