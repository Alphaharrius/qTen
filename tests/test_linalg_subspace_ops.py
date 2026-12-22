"""Unit tests for symbolic frame/sector/spectral ops and ordinary FinitePointGroup binding."""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sy
import torch

import qten
import qten.linalg as L
from qten.geometries import Lattice, Offset
from qten.pointgroups import (
    MagneticPointGroup,
    bind_symmetry,
    point_group_subspace_error,
    pointgroup,
)
from qten.symbolics import HilbertSpace, IndexSpace, MomentumSpace, U1Basis, brillouin_zone


def _chain_spaces(n_k: int = 4, n_orb: int = 4):
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix([[1]]),
        shape=(n_k,),
        unit_cell={f"o{i}": sy.ImmutableDenseMatrix([[sy.Rational(i, n_orb)]]) for i in range(n_orb)},
    )
    kspace = brillouin_zone(lat.dual)
    orbitals = [U1Basis.new(lat.at(f"o{i}")) for i in range(n_orb)]
    hspace = HilbertSpace.new(orbitals)
    return lat, kspace, hspace, orbitals


def test_concat_frames_aligns_permuted_orbitals_and_momenta():
    """P0-1 regression: permuted orbital/momentum spaces preserve exact Schur value."""
    lat, kspace, hspace, orbitals = _chain_spaces(n_k=4, n_orb=4)
    n_k = len(kspace)
    H_mat = torch.tensor(
        [
            [4.0, 0.0, 0.0, 1.0],
            [0.0, 5.0, 0.0, 2.0],
            [0.0, 0.0, 6.0, 1.0],
            [1.0, 2.0, 1.0, 10.0],
        ],
        dtype=torch.complex128,
    )
    H = qten.Tensor(data=H_mat.unsqueeze(0).expand(n_k, 4, 4).clone(), dims=(kspace, hspace, hspace))

    # Build 3 frozen single-column frames; permute BOTH orbital and momentum basis on frame 2.
    f0 = L.orbital_basis_frame(H, (0,))
    f1_std = L.orbital_basis_frame(H, (1,))
    f2 = L.orbital_basis_frame(H, (2,))
    wc = L.orbital_basis_frame(H, (3,))

    perm_orb = [2, 0, 3, 1]
    hspace_perm = HilbertSpace.new([orbitals[i] for i in perm_orb])
    k_frac = kspace.fractional_coords()
    nums = np.round(k_frac * n_k).astype(np.int32)
    perm_k = [2, 3, 0, 1]
    kspace_perm = MomentumSpace.from_rational_grid(lat.dual, nums[perm_k], (n_k,))
    f1_perm_data = f1_std.data[perm_k][:, perm_orb, :].clone()
    f1_perm = qten.Tensor(
        data=f1_perm_data,
        dims=(kspace_perm, hspace_perm, IndexSpace.linear(1)),
    )

    # Confirm symbolic overlap between standard and permuted frame is 1.
    ov = f1_std.h(-2, -1) @ f1_perm
    assert torch.allclose(ov.data.abs(), torch.ones_like(ov.data.abs()), atol=1e-12)

    # Concatenate with alignment and compute Schur complement manually.
    wf = L.concat_frames([f0, f1_perm, f2], check_orthogonality=True)
    h_ff = wf.h(-2, -1) @ H @ wf
    h_cc = wc.h(-2, -1) @ H @ wc
    h_fc = wf.h(-2, -1) @ H @ wc
    h_cf = wc.h(-2, -1) @ H @ wf
    schur = h_cc - h_cf @ L.solve(h_ff, h_fc)
    expected = 10.0 - 1.0 / 4.0 - 4.0 / 5.0 - 1.0 / 6.0
    assert torch.allclose(
        schur.data.real,
        torch.full((n_k, 1, 1), expected, dtype=torch.float64),
        atol=1e-12,
    )


def test_verify_sector_decomposition_nan_partial_and_chunked_parity():
    """P1-2 regression: reject NaN/Inf, support partial vs complete, and match chunked parity."""
    _lat, kspace, hspace, orbitals = _chain_spaces(n_k=6, n_orb=4)
    H = qten.Tensor(
        data=torch.eye(4, dtype=torch.complex128).unsqueeze(0).expand(6, 4, 4).clone(),
        dims=(kspace, hspace, hspace),
    )
    f0 = L.orbital_basis_frame(H, (0,))
    f1 = L.orbital_basis_frame(H, (1,))
    f23 = L.orbital_basis_frame(H, (2, 3))

    # Complete decomposition with chunk_k=2 matches full evaluation
    rep_full = L.verify_sector_decomposition([f0, f1, f23], require_complete=True)
    rep_chunk = L.verify_sector_decomposition([f0, f1, f23], require_complete=True, chunk_k=2)
    assert rep_full["orthogonality_err"] < 1e-12
    assert rep_full["completeness_err"] is not None and rep_full["completeness_err"] < 1e-12
    assert math.isclose(rep_chunk["completeness_err"], rep_full["completeness_err"], abs_tol=1e-12)
    assert rep_full["total_rank"] == 4

    # Partial decomposition allowed with require_complete=False, rejected with require_complete=True
    rep_partial = L.verify_sector_decomposition([f0, f1], require_complete=False)
    assert rep_partial["completeness_err"] is None
    assert rep_partial["total_rank"] == 2
    with pytest.raises(ValueError, match="Complete sector decomposition"):
        L.verify_sector_decomposition([f0, f1], require_complete=True)

    # NaN in any frame must be rejected loudly
    bad_data = f0.data.clone()
    bad_data[0, 0, 0] = float("nan")
    bad_frame = qten.Tensor(data=bad_data, dims=f0.dims)
    with pytest.raises(ValueError, match="non-finite"):
        L.verify_sector_decomposition([bad_frame, f1])

    # Permuted orbital basis still passes orthogonality and completeness
    perm = [3, 2, 1, 0]
    h_perm = HilbertSpace.new([orbitals[i] for i in perm])
    f1_perm = qten.Tensor(data=f1.data[:, perm, :].clone(), dims=(kspace, h_perm, f1.dims[2]))
    rep_perm = L.verify_sector_decomposition([f0, f1_perm, f23], require_complete=True, chunk_k=2)
    assert rep_perm["orthogonality_err"] < 1e-12
    assert rep_perm["completeness_err"] is not None and rep_perm["completeness_err"] < 1e-12


def test_select_spectral_subspace_strict_nearest_and_duplicates():
    """P1-1 regression: strict window rejection, explicit nearest_rank, and duplicate indices."""
    _lat, kspace, hspace, _orbs = _chain_spaces(n_k=4, n_orb=2)
    evals = torch.tensor([-2.0, 2.0], dtype=torch.float64)
    H_mat = torch.diag(evals.to(torch.complex128))
    H = qten.Tensor(data=H_mat.unsqueeze(0).expand(4, 2, 2).clone(), dims=(kspace, hspace, hspace))

    # Strict mode rejects empty windows & cutoffs with no bands
    with pytest.raises(ValueError, match="energy_window"):
        L.select_spectral_subspace(
            H, mode="energy_window", energy_window=(8.0, 9.0), rank=1, selection="strict"
        )
    with pytest.raises(ValueError, match="outer_high"):
        L.select_spectral_subspace(H, mode="outer_high", cutoff=10.0, selection="strict")

    # Explicit nearest_rank selects the closest band to window center
    frame_nr, info_nr = L.select_spectral_subspace(
        H, mode="energy_window", energy_window=(8.0, 9.0), rank=1, selection="nearest_rank"
    )
    assert frame_nr.data.shape[-1] == 1
    assert info_nr["selection"] == "nearest_rank"

    # Duplicate normalized band indices (0, -2) on 2-band model must be rejected
    with pytest.raises(ValueError, match="duplicate"):
        L.select_spectral_subspace(H, mode="band_indices", band_indices=(0, -2))

    # Valid distinct indices succeed
    frame_ok, info_ok = L.select_spectral_subspace(H, mode="band_indices", band_indices=(0, -1))
    assert frame_ok.data.shape[-1] == 2
    assert info_ok["outer_rank"] == 2


def test_bind_symmetry_and_subspace_error_analytical_normalization():
    """P1-2 + Arch P0: bind_symmetry keeps FinitePointGroup pure and matches analytical 0.28."""
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix([[1, 0], [0, 1]]),
        shape=(4, 4),
        unit_cell={
            "a": sy.ImmutableDenseMatrix([[sy.Rational(1, 4)], [sy.Rational(0)]]),
            "b": sy.ImmutableDenseMatrix([[sy.Rational(3, 4)], [sy.Rational(0)]]),
        },
    )
    kspace = brillouin_zone(lat.dual)
    orbs = [U1Basis.new(lat.at("a")), U1Basis.new(lat.at("b"))]
    hspace = HilbertSpace.new(orbs)
    origin = Offset(rep=sy.ImmutableDenseMatrix([[0], [0]]), space=lat)
    group = pointgroup("C2", plane="xy", spin="trivial")

    # FinitePointGroup must remain pure abstract group theory (no reverse binding methods)
    assert not hasattr(group, "bind")
    assert not hasattr(group, "fixpoint_at")

    n_k = len(kspace)
    sym_vec = torch.tensor([1.0, 1.0], dtype=torch.complex128) / math.sqrt(2.0)
    asym_vec = torch.tensor([0.8, 0.6], dtype=torch.complex128)
    f_sym = qten.Tensor(
        data=sym_vec.view(1, 2, 1).expand(n_k, 2, 1).clone(),
        dims=(kspace, hspace, IndexSpace.linear(1)),
    )
    f_asym = qten.Tensor(
        data=asym_vec.view(1, 2, 1).expand(n_k, 2, 1).clone(),
        dims=(kspace, hspace, IndexSpace.linear(1)),
    )

    action_direct = bind_symmetry(group, kspace, hspace, fixpoint=origin)
    action_type_i = bind_symmetry(
        MagneticPointGroup.type_i(group).fixpoint_at(origin), kspace, hspace
    )
    assert abs(action_direct.subspace_residual(f_sym) - action_type_i.subspace_residual(f_sym)) < 1e-14
    assert point_group_subspace_error(f_sym, group, fixpoint=origin) < 1e-13
    assert point_group_subspace_error(f_sym, group) < 1e-13  # default origin = 0

    # Analytical check for rank-1: A = (0.8, 0.6), C2 A = (0.6, 0.8), |<A, B>| = 0.96
    # Normalized distance: sqrt(1 - 0.96^2) = 0.28; unnormalized: 0.28 * sqrt(2).
    err_norm = point_group_subspace_error(f_asym, group, fixpoint=origin, normalized=True)
    err_unnorm = point_group_subspace_error(f_asym, group, fixpoint=origin, normalized=False)
    assert math.isclose(err_norm, 0.28, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(err_unnorm, 0.28 * math.sqrt(2.0), rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(err_unnorm, float(action_direct.subspace_residual(f_asym)), abs_tol=1e-14)

    # Orbital permutation invariance on non-zero residual
    hspace_perm = HilbertSpace.new([orbs[1], orbs[0]])
    f_asym_perm = qten.Tensor(
        data=f_asym.data[:, [1, 0], :].clone(),
        dims=(kspace, hspace_perm, IndexSpace.linear(1)),
    )
    err_perm = point_group_subspace_error(f_asym_perm, group, fixpoint=origin, normalized=True)
    assert math.isclose(err_perm, 0.28, rel_tol=0.0, abs_tol=1e-14)

    # Rank-2 analytical check on 4-orbital C2 model with two independent blocks (angles alpha, beta)
    lat4 = Lattice(
        basis=sy.ImmutableDenseMatrix([[1, 0], [0, 1]]),
        shape=(2, 2),
        unit_cell={
            "a1": sy.ImmutableDenseMatrix([[sy.Rational(1, 4)], [sy.Rational(0)]]),
            "b1": sy.ImmutableDenseMatrix([[sy.Rational(3, 4)], [sy.Rational(0)]]),
            "a2": sy.ImmutableDenseMatrix([[sy.Rational(0)], [sy.Rational(1, 4)]]),
            "b2": sy.ImmutableDenseMatrix([[sy.Rational(0)], [sy.Rational(3, 4)]]),
        },
    )
    ks4 = brillouin_zone(lat4.dual)
    hs4 = HilbertSpace.new([U1Basis.new(lat4.at(k)) for k in ("a1", "b1", "a2", "b2")])
    # Col 0: (0.8, 0.6, 0, 0) -> |<c0, C2 c0>| = 0.96, sin = 0.28
    # Col 1: (0, 0, 1.0, 0.0) -> |<c1, C2 c1>| = 0.0, sin = 1.0
    # Normalized rank-2 distance = sqrt((0.28^2 + 1.0^2) / 2)
    w2 = torch.tensor(
        [[0.8, 0.0], [0.6, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.complex128
    )
    f2 = qten.Tensor(
        data=w2.unsqueeze(0).expand(len(ks4), 4, 2).clone(),
        dims=(ks4, hs4, IndexSpace.linear(2)),
    )
    expected_r2 = math.sqrt((0.28**2 + 1.0**2) / 2.0)
    err_r2 = point_group_subspace_error(f2, group, normalized=True)
    assert math.isclose(err_r2, expected_r2, rel_tol=0.0, abs_tol=1e-14)


def test_tensor_mutation_token_and_streaming_content_digest():
    """P0-3 / Arch P1: Tensor.mutation_token() and Tensor.content_digest() contracts."""
    # Normal tensor: mutation_token tracks torch in-place op, content_digest tracks NumPy alias too
    base = qten.Tensor(
        data=torch.arange(12, dtype=torch.float64).reshape(3, 4),
        dims=(IndexSpace.linear(3), IndexSpace.linear(4)),
    )
    tok0 = base.mutation_token()
    dig0 = base.content_digest(chunk_bytes=32)
    assert tok0 is not None
    # Contiguous vs transposed-and-back / non-contiguous slice have identical digest to contiguous copy
    sub_nc = qten.Tensor(
        data=base.data.T,
        dims=(IndexSpace.linear(4), IndexSpace.linear(3)),
    )
    sub_c = qten.Tensor(
        data=base.data.T.contiguous(),
        dims=(IndexSpace.linear(4), IndexSpace.linear(3)),
    )
    assert sub_nc.content_digest(chunk_bytes=16) == sub_c.content_digest(chunk_bytes=16)

    # Shared-memory NumPy mutation does NOT change torch _version, MUST change content_digest
    arr = base.to_numpy(copy=False)
    arr.flat[1] += 1.0
    assert base.mutation_token() == tok0
    assert base.content_digest(chunk_bytes=32) != dig0

    # Large inference tensor (>16 MiB, 2.2M float64): mutation_token is None, content_digest catches [1]
    n_big = 2_200_000
    with torch.inference_mode():
        big_data = torch.zeros(n_big, dtype=torch.float64)
        big = qten.Tensor(data=big_data, dims=(IndexSpace.linear(n_big),))
    assert big.mutation_token() is None
    big_dig0 = big.content_digest(chunk_bytes=1024 * 1024)
    with torch.inference_mode():
        big.data[1] = 1.0
    big_dig1 = big.content_digest(chunk_bytes=1024 * 1024)
    assert big_dig1 != big_dig0

    # bfloat16 and complex conjugate view also hash cleanly without error
    bf = qten.Tensor(
        data=torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16),
        dims=(IndexSpace.linear(3),),
    )
    assert len(bf.content_digest()) == 64
    cz = qten.Tensor(
        data=torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex128).conj(),
        dims=(IndexSpace.linear(2),),
    )
    cz_res = qten.Tensor(
        data=torch.tensor([1.0 - 2.0j, 3.0 + 4.0j], dtype=torch.complex128),
        dims=(IndexSpace.linear(2),),
    )
    assert cz.content_digest() == cz_res.content_digest()
