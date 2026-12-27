"""Unit tests for symbolic frame/sector/spectral ops and ordinary FinitePointGroup binding."""

from __future__ import annotations

import math
from typing import Any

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
from qten.symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumSpace,
    U1Basis,
    brillouin_zone,
)


def _chain_spaces(n_k: int = 4, n_orb: int = 4):
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix([[1]]),
        shape=(n_k,),
        unit_cell={
            f"o{i}": sy.ImmutableDenseMatrix([[sy.Rational(i, n_orb)]])
            for i in range(n_orb)
        },
    )
    kspace = brillouin_zone(lat.dual)
    orbitals = [U1Basis.new(lat.at(f"o{i}")) for i in range(n_orb)]
    hspace = HilbertSpace.new(orbitals)
    return lat, kspace, hspace, orbitals


def test_concat_frames_aligns_permuted_orbitals_and_momenta():
    """Permuted orbital/momentum spaces must preserve the exact Schur complement value."""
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
    H = qten.Tensor(
        data=H_mat.unsqueeze(0).expand(n_k, 4, 4).clone(), dims=(kspace, hspace, hspace)
    )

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
    """Reject NaN/Inf, support partial vs complete checks, and match chunked parity."""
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
    rep_chunk = L.verify_sector_decomposition(
        [f0, f1, f23], require_complete=True, chunk_k=2
    )
    assert rep_full["orthogonality_err"] < 1e-12
    assert (
        rep_full["completeness_err"] is not None
        and rep_full["completeness_err"] < 1e-12
    )
    assert math.isclose(
        rep_chunk["completeness_err"], rep_full["completeness_err"], abs_tol=1e-12
    )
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
    f1_perm = qten.Tensor(
        data=f1.data[:, perm, :].clone(), dims=(kspace, h_perm, f1.dims[2])
    )
    rep_perm = L.verify_sector_decomposition(
        [f0, f1_perm, f23], require_complete=True, chunk_k=2
    )
    assert rep_perm["orthogonality_err"] < 1e-12
    assert (
        rep_perm["completeness_err"] is not None
        and rep_perm["completeness_err"] < 1e-12
    )


def test_select_spectral_subspace_strict_nearest_and_duplicates():
    """Strict spectral window rejection, explicit nearest_rank, and duplicate indices."""
    _lat, kspace, hspace, _orbs = _chain_spaces(n_k=4, n_orb=2)
    evals = torch.tensor([-2.0, 2.0], dtype=torch.float64)
    H_mat = torch.diag(evals.to(torch.complex128))
    H = qten.Tensor(
        data=H_mat.unsqueeze(0).expand(4, 2, 2).clone(), dims=(kspace, hspace, hspace)
    )

    # Strict mode rejects empty windows & cutoffs with no bands
    with pytest.raises(ValueError, match="energy_window"):
        L.select_spectral_subspace(
            H,
            mode="energy_window",
            energy_window=(8.0, 9.0),
            rank=1,
            selection="strict",
        )
    with pytest.raises(ValueError, match="outer_high"):
        L.select_spectral_subspace(
            H, mode="outer_high", cutoff=10.0, selection="strict"
        )

    # Explicit nearest_rank selects the closest band to window center
    frame_nr, info_nr = L.select_spectral_subspace(
        H,
        mode="energy_window",
        energy_window=(8.0, 9.0),
        rank=1,
        selection="nearest_rank",
    )
    assert frame_nr.data.shape[-1] == 1
    assert info_nr["selection"] == "nearest_rank"

    # Duplicate normalized band indices (0, -2) on 2-band model must be rejected
    with pytest.raises(ValueError, match="duplicate"):
        L.select_spectral_subspace(H, mode="band_indices", band_indices=(0, -2))

    # Valid distinct indices succeed
    frame_ok, info_ok = L.select_spectral_subspace(
        H, mode="band_indices", band_indices=(0, -1)
    )
    assert frame_ok.data.shape[-1] == 2
    assert info_ok["outer_rank"] == 2


def test_bind_symmetry_and_subspace_error_analytical_normalization():
    """bind_symmetry keeps FinitePointGroup pure and matches analytical residual 0.28."""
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
    assert (
        abs(
            action_direct.subspace_residual(f_sym)
            - action_type_i.subspace_residual(f_sym)
        )
        < 1e-14
    )
    assert point_group_subspace_error(f_sym, group, fixpoint=origin) < 1e-13
    assert point_group_subspace_error(f_sym, group) < 1e-13  # default origin = 0

    # Analytical check for rank-1: A = (0.8, 0.6), C2 A = (0.6, 0.8), |<A, B>| = 0.96
    # Normalized distance: sqrt(1 - 0.96^2) = 0.28; unnormalized: 0.28 * sqrt(2).
    err_norm = point_group_subspace_error(
        f_asym, group, fixpoint=origin, normalized=True
    )
    err_unnorm = point_group_subspace_error(
        f_asym, group, fixpoint=origin, normalized=False
    )
    assert math.isclose(err_norm, 0.28, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(err_unnorm, 0.28 * math.sqrt(2.0), rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(
        err_unnorm, float(action_direct.subspace_residual(f_asym)), abs_tol=1e-14
    )

    # Orbital permutation invariance on non-zero residual
    hspace_perm = HilbertSpace.new([orbs[1], orbs[0]])
    f_asym_perm = qten.Tensor(
        data=f_asym.data[:, [1, 0], :].clone(),
        dims=(kspace, hspace_perm, IndexSpace.linear(1)),
    )
    err_perm = point_group_subspace_error(
        f_asym_perm, group, fixpoint=origin, normalized=True
    )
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
    """Verify Tensor.mutation_token() and Tensor.content_digest() contracts."""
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


def test_momentum_block_space_lattice_inference_ops_zero_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lattice-inference MomentumBlockSpace works across project/distance/complement/transport."""
    import sympy as sy
    from qten.bands import svd_projection
    from qten.geometries import Lattice, Offset, PeriodicBoundary, ReciprocalLattice
    from qten.geometries.transport import _extract_momentum_mesh
    from qten.symbolics import HilbertSpace, MomentumBlockSpace, U1Basis
    from qten.symbolics.state_space import brillouin_zone

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    basis = sy.ImmutableDenseMatrix([[2, 0], [0, 2]])
    bounds = PeriodicBoundary(sy.ImmutableDenseMatrix([[4, 0], [0, 4]]))
    lat_parent = Lattice(
        basis=basis,
        unit_cell={
            "s0": sy.ImmutableDenseMatrix([0, 0]),
            "s1": sy.ImmutableDenseMatrix([sy.Rational(1, 2), 0]),
            "s2": sy.ImmutableDenseMatrix([0, sy.Rational(1, 2)]),
            "s3": sy.ImmutableDenseMatrix([sy.Rational(1, 2), sy.Rational(1, 2)]),
        },
        boundaries=bounds,
    )
    lat_child = Lattice(
        basis=basis,
        unit_cell={"c0": sy.ImmutableDenseMatrix([0, 0])},
        boundaries=bounds,
    )
    k_parent = brillouin_zone(lat_parent.dual)
    orb_parent = HilbertSpace.new(
        tuple(U1Basis.new(site) for site in lat_parent.unit_cell.values())
    )
    orb_child = HilbertSpace.new(
        (U1Basis.new(Offset(sy.ImmutableDenseMatrix([0, 0]), lat_child)),)
    )

    n_k = int(k_parent.dim)
    rng = torch.Generator().manual_seed(7)
    raw_h = torch.randn(
        (n_k, 4, 4), generator=rng, dtype=torch.float64
    ) + 1j * torch.randn((n_k, 4, 4), generator=rng, dtype=torch.float64)
    raw_h = 0.5 * (raw_h + raw_h.mH)
    h_op = qten.Tensor(data=raw_h, dims=(k_parent, orb_parent, orb_parent))

    # Build orthonormal 2-column ambient subspace and 1-column inferred-lattice frame via svd_projection
    q_all, _ = torch.linalg.qr(raw_h + 3.0 * torch.eye(4, dtype=torch.complex128))
    ambient = qten.Tensor(
        data=q_all[:, :, :2].contiguous(),
        dims=(k_parent, orb_parent, IndexSpace.linear(2)),
    )
    trial = qten.Tensor(
        data=q_all[:, :, :1].contiguous(),
        dims=(k_parent, orb_parent, orb_child),
    )
    frame_a = svd_projection(ambient, trial, infer_lattice=True)
    assert isinstance(frame_a.dims[0], MomentumBlockSpace)

    # 1. project(H, frame_a) MUST preserve inferred child lattice on output axis 0 (matching @)
    proj_fast = L.project(h_op, frame_a)
    proj_ref = frame_a.h(-2, -1) @ h_op @ frame_a
    assert proj_fast.dims == proj_ref.dims
    assert len(proj_fast.dims[0].extract(ReciprocalLattice).lattice.unit_cell) == 1
    assert torch.allclose(proj_fast.data, proj_ref.data, atol=1e-12)

    # 2. projector_distance between two MomentumBlockSpace frames must not materialize momenta
    trial_b = qten.Tensor(
        data=(0.8 * q_all[:, :, :1] + 0.6 * q_all[:, :, 1:2]).contiguous(),
        dims=(k_parent, orb_parent, orb_child),
    )
    frame_b = svd_projection(ambient, trial_b, infer_lattice=True)
    assert isinstance(frame_b.dims[0], MomentumBlockSpace)
    d_ab = L.projector_distance(frame_a, frame_b, reduction="max")
    assert float(d_ab) > 0.1
    assert float(L.projector_distance(frame_a, frame_a, reduction="max")) < 1e-12

    # 3. orthogonal_complement with MomentumBlockSpace frame + MomentumSpace ambient
    comp = L.orthogonal_complement(frame_a, ambient=ambient, rank=1, method="eigh")
    assert comp.dims[0] == k_parent
    assert float((frame_a.data.mH @ comp.data).abs().max().item()) < 1e-12

    # 4. _extract_momentum_mesh accepts diagonal lattice-inference MomentumBlockSpace
    rows, recip = _extract_momentum_mesh(frame_a.dims[0])
    assert rows.shape == (n_k, 2)
    assert recip.basis == k_parent.extract(ReciprocalLattice).basis

    # 5. schur_complement across lattice-bridged blocks (A on lat_child, D on lat_parent)
    from qten.linalg._mb_tensor import MomentumBlockTensor

    h_cc = L.project(h_op, frame_a)
    h_ff = L.project(h_op, comp)
    h_ff_shifted = L.diagonal_shift(h_ff, 5.0)
    h_cf = L.project(h_op, frame_a, comp)
    h_fc = L.project(h_op, comp, frame_a)
    assert isinstance(h_cf, MomentumBlockTensor)
    assert isinstance(h_fc, MomentumBlockTensor)
    assert h_cf.h(-2, -1).dims == h_fc.dims
    s_bridged = L.schur_complement(h_cc, h_cf, h_fc, h_ff_shifted)
    assert s_bridged.dims == h_cc.dims
    s_ref = h_cc.data - h_cf.data @ torch.linalg.solve(h_ff_shifted.data, h_fc.data)
    assert torch.allclose(s_bridged.data, s_ref, atol=1e-12)


def test_spinless_tr_non_diagonal_boundary_and_missing_partner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact spinless TR residual/polish on sheared non-diagonal periodic boundaries."""
    from collections import OrderedDict

    import numpy as np
    import sympy as sy
    from qten.geometries import Lattice, Momentum, PeriodicBoundary
    from qten.pointgroups.residuals import (
        polish_spinless_time_reversal,
        spinless_time_reversal_error,
        time_reversal_partner,
    )
    from qten.symbolics import HilbertSpace, MomentumSpace, U1Basis
    from qten.symbolics.state_space import brillouin_zone

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # Sheared non-diagonal boundary matrix B = [[2, -2], [0, 4]] (det = 8, diagonal_periods=None)
    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        unit_cell={
            "a": sy.ImmutableDenseMatrix([0, 0]),
            "b": sy.ImmutableDenseMatrix([sy.Rational(1, 2), sy.Rational(1, 2)]),
        },
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix([[2, -2], [0, 4]])),
    )
    assert lat.diagonal_periods is None
    k_space = brillouin_zone(lat.dual)
    orb_space = HilbertSpace.new(
        tuple(U1Basis.new(site) for site in lat.unit_cell.values())
    )
    n_k = int(k_space.dim)
    assert n_k == 8

    # Constant H(k) = sigma_y satisfies H(-k)* = -H(k), so residual MUST be exactly 2.0
    sigma_y = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128)
    h_sy = qten.Tensor(
        data=sigma_y.unsqueeze(0).expand(n_k, 2, 2).clone(),
        dims=(k_space, orb_space, orb_space),
    )
    partner = time_reversal_partner(h_sy)
    assert partner.shape == (n_k,)
    assert np.array_equal(partner[partner], np.arange(n_k))
    assert spinless_time_reversal_error(h_sy) == pytest.approx(2.0, abs=1e-14)
    polished = polish_spinless_time_reversal(h_sy)
    assert float(polished.data.abs().max().item()) < 1e-14

    # Constant H(k) = sigma_x is TR-symmetric, residual MUST be 0.0
    sigma_x = torch.tensor(
        [[0.0, 1.0 + 0.0j], [1.0 + 0.0j, 0.0]], dtype=torch.complex128
    )
    h_sx = qten.Tensor(
        data=sigma_x.unsqueeze(0).expand(n_k, 2, 2).clone(),
        dims=(k_space, orb_space, orb_space),
    )
    assert spinless_time_reversal_error(h_sx) < 1e-14

    # Mesh missing -k partner MUST raise ValueError rather than silently returning 0.0
    k_only_shifted = MomentumSpace(
        OrderedDict(
            [(Momentum(sy.ImmutableDenseMatrix([sy.Rational(1, 4), 0]), lat.dual), 0)]
        )
    )
    h_missing = qten.Tensor(
        data=sigma_y.unsqueeze(0).clone(),
        dims=(k_only_shifted, orb_space, orb_space),
    )
    with pytest.raises(ValueError, match="involutive"):
        time_reversal_partner(h_missing)
    with pytest.raises(ValueError, match="involutive"):
        spinless_time_reversal_error(h_missing)
    with pytest.raises(ValueError, match="involutive"):
        polish_spinless_time_reversal(h_missing)


def test_spinless_time_reversal_extreme_scales_and_pointgroups_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TR residual and polish stay exact at 1e-200 and 1e200 and are exported from pointgroups."""
    import numpy as np
    import sympy as sy
    import torch

    import qten
    from qten.geometries.boundary import PeriodicBoundary
    from qten.geometries.spatials import Lattice
    from qten.pointgroups import (
        polish_spinless_time_reversal,
        spinless_time_reversal_error,
        time_reversal_partner,
    )
    from qten.symbolics import HilbertSpace, U1Basis
    from qten.symbolics.state_space import brillouin_zone

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        unit_cell={
            "a": sy.ImmutableDenseMatrix([0, 0]),
            "b": sy.ImmutableDenseMatrix([sy.Rational(1, 2), sy.Rational(1, 2)]),
        },
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix([[2, -2], [0, 4]])),
    )
    k_space = brillouin_zone(lat.dual)
    orb_space = HilbertSpace.new(
        tuple(U1Basis.new(site) for site in lat.unit_cell.values())
    )
    n_k = int(k_space.dim)

    sigma_y = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128)
    sigma_x = torch.tensor(
        [[0.0, 1.0 + 0.0j], [1.0 + 0.0j, 0.0]], dtype=torch.complex128
    )

    for scale in (1.0, 1e-200, 1e200):
        h_sy = qten.Tensor(
            data=(sigma_y * scale).unsqueeze(0).expand(n_k, 2, 2).clone(),
            dims=(k_space, orb_space, orb_space),
        )
        partner = time_reversal_partner(h_sy)
        assert np.array_equal(partner[partner], np.arange(n_k))
        err_sy = spinless_time_reversal_error(h_sy)
        assert np.isfinite(err_sy)
        assert err_sy == pytest.approx(2.0, abs=1e-14)
        pol_sy = polish_spinless_time_reversal(h_sy)
        assert bool(torch.isfinite(pol_sy.data.real).all())
        assert bool(torch.isfinite(pol_sy.data.imag).all())
        assert float(pol_sy.data.abs().max().item()) <= 1e-14 * scale

        h_sx = qten.Tensor(
            data=(sigma_x * scale).unsqueeze(0).expand(n_k, 2, 2).clone(),
            dims=(k_space, orb_space, orb_space),
        )
        err_sx = spinless_time_reversal_error(h_sx)
        assert np.isfinite(err_sx)
        assert err_sx < 1e-14
        pol_sx = polish_spinless_time_reversal(h_sx)
        assert bool(torch.isfinite(pol_sx.data.real).all())
        assert bool(torch.isfinite(pol_sx.data.imag).all())
        rel_diff = float((pol_sx.data - h_sx.data).abs().max().item() / scale)
        assert rel_diff < 1e-14

    # Non-finite entries must raise ValueError immediately.
    bad = sigma_y.unsqueeze(0).expand(n_k, 2, 2).clone()
    bad[0, 0, 0] = float("nan")
    h_bad = qten.Tensor(data=bad, dims=(k_space, orb_space, orb_space))
    with pytest.raises(ValueError, match="non-finite"):
        spinless_time_reversal_error(h_bad)
    with pytest.raises(ValueError, match="non-finite"):
        polish_spinless_time_reversal(h_bad)


def test_spectral_projector_and_residuals_symbolic_covariance_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Property suite: arbitrary row/col & momentum permutations, dtypes, scales, and edges."""
    import itertools
    from collections import OrderedDict

    import numpy as np
    import sympy as sy
    import torch

    import qten
    import qten.linalg as L
    from qten.bands.occupations import assert_pure
    from qten.geometries.boundary import PeriodicBoundary
    from qten.geometries.spatials import Lattice, Momentum
    from qten.phys.spin import Spin
    from qten.pointgroups import (
        hermiticity_error,
        point_group_symmetry_error,
        pointgroup,
        polish_spinless_time_reversal,
        polish_symmetry,
        spinless_time_reversal_error,
        time_reversal_average,
        time_reversal_error,
    )
    from qten.symbolics import HilbertSpace, MomentumSpace, U1Basis
    from qten.symbolics.state_space import brillouin_zone

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    # --- 1. Exact 2x2 swapped-column counterexample for TR polish and spectral_projector ---
    lat2 = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        unit_cell={
            "a": sy.ImmutableDenseMatrix([0, 0]),
            "b": sy.ImmutableDenseMatrix([sy.Rational(1, 2), sy.Rational(1, 2)]),
        },
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix([[2, 0], [0, 2]])),
    )
    k_sp = brillouin_zone(lat2.dual)
    n_k = int(k_sp.dim)
    u_a, u_b = (U1Basis.new(site) for site in lat2.unit_cell.values())
    row_sp = HilbertSpace.new((u_a, u_b))
    col_swapped = HilbertSpace.new((u_b, u_a))

    # H = diag(-1, 3) in (row_sp, row_sp) has raw matrix [[0, -1], [3, 0]] in (row_sp, col_swapped)
    h_diag = torch.tensor([[-1.0, 0.0], [0.0, 3.0]], dtype=torch.complex128)
    h_ref = qten.Tensor(
        data=h_diag.unsqueeze(0).expand(n_k, 2, 2).clone(),
        dims=(k_sp, row_sp, row_sp),
    )
    h_swapped = h_ref.align(-1, col_swapped)
    assert h_swapped.dims == (k_sp, row_sp, col_swapped)

    pol_swapped = polish_spinless_time_reversal(h_swapped)
    assert pol_swapped.dims == h_swapped.dims
    pol_aligned = pol_swapped.align(-1, row_sp)
    evals = torch.linalg.eigvalsh(pol_aligned.data[0]).real
    assert torch.allclose(
        evals, torch.tensor([-1.0, 3.0], dtype=torch.float64), atol=1e-13
    )
    assert float((pol_aligned.data - h_ref.data).abs().max().item()) < 1e-14
    # Strict idempotency
    pol_twice = polish_spinless_time_reversal(pol_swapped)
    assert float((pol_twice.data - pol_swapped.data).abs().max().item()) < 1e-14
    assert spinless_time_reversal_error(h_swapped) < 1e-14
    assert hermiticity_error(h_swapped) < 1e-14

    # spectral_projector (n_occ=None AND n_occ=0,1,2) on swapped-column operator
    p_ref = L.spectral_projector(h_ref, zero_tol=1e-11)
    p_swapped = L.spectral_projector(h_swapped, zero_tol=1e-11)
    assert p_swapped.dims == (k_sp, row_sp, row_sp)
    assert float((p_swapped.data - p_ref.data).abs().max().item()) < 1e-14
    assert float((p_swapped.data - p_swapped.data.mH).abs().max().item()) < 1e-14
    assert (
        float((p_swapped.data @ p_swapped.data - p_swapped.data).abs().max().item())
        < 1e-14
    )
    for n_occ in (0, 1, 2):
        pn_ref = L.spectral_projector(h_ref, n_occ=n_occ)
        pn_sw = L.spectral_projector(h_swapped, n_occ=n_occ)
        assert float((pn_sw.data - pn_ref.data).abs().max().item()) < 1e-14
        assert float((pn_sw.data @ pn_sw.data - pn_sw.data).abs().max().item()) < 1e-14

    # Invalid zero_tol / threshold / n_occ / assert_pure threshold rejections
    for bad_tol in (float("nan"), float("inf"), float("-inf"), -1e-6, True, False):
        with pytest.raises((ValueError, TypeError)):
            L.spectral_projector(h_ref, zero_tol=bad_tol)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            assert_pure(p_ref, threshold=bad_tol)  # type: ignore[arg-type]
    mixed = qten.Tensor(
        data=(0.5 * torch.eye(2, dtype=torch.complex128))
        .unsqueeze(0)
        .expand(n_k, 2, 2)
        .clone(),
        dims=(k_sp, row_sp, row_sp),
    )
    with pytest.raises(ValueError):
        assert_pure(mixed, threshold=float("nan"))
    with pytest.raises(AssertionError):
        assert_pure(mixed, threshold=1e-6)
    assert_pure(p_ref, threshold=1e-10)

    # --- 2. Randomized 4-orbital independent row/col/k permutations, real & complex ---
    rng = np.random.default_rng(2026)
    lat4 = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        unit_cell={
            f"o{i}": sy.ImmutableDenseMatrix([sy.Rational(i, 4), sy.Rational(i, 4)])
            for i in range(4)
        },
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix([[2, 0], [0, 2]])),
    )
    k4 = brillouin_zone(lat4.dual)
    k4_fracs = k4.fractional_coords()
    k4_elems = [
        Momentum(
            sy.ImmutableDenseMatrix([sy.Rational(int(round(c * 2)), 2) for c in row]),
            lat4.dual,
        )
        for row in k4_fracs
    ]
    perm_k_idx = [2, 0, 3, 1]
    k4_perm = MomentumSpace(
        OrderedDict((k4_elems[i], idx) for idx, i in enumerate(perm_k_idx))
    )
    orb4 = tuple(U1Basis.new(site) for site in lat4.unit_cell.values())
    row4 = HilbertSpace.new(orb4)

    all_perms = list(itertools.permutations(range(4)))
    sampled_pairs = [
        (all_perms[0], all_perms[7]),
        (all_perms[5], all_perms[18]),
        (all_perms[11], all_perms[23]),
    ]

    for dtype in (torch.float64, torch.complex128):
        raw_np = rng.normal(size=(4, 4, 4))
        if dtype.is_complex:
            raw_np = raw_np + 1j * rng.normal(size=(4, 4, 4))
        h_np = 0.5 * (raw_np + np.swapaxes(raw_np.conj(), -1, -2))
        h_base = qten.Tensor(
            data=torch.as_tensor(h_np, dtype=dtype),
            dims=(k4, row4, row4),
        )
        p_base_fermi = L.spectral_projector(h_base, zero_tol=1e-11)
        tr_err_base = spinless_time_reversal_error(h_base)
        pol_base = polish_spinless_time_reversal(h_base)

        for r_perm, c_perm in sampled_pairs:
            r_sp = HilbertSpace.new(tuple(orb4[i] for i in r_perm))
            c_sp = HilbertSpace.new(tuple(orb4[i] for i in c_perm))
            h_rc = h_base.align(-2, r_sp).align(-1, c_sp)
            # Also independently permute momentum order
            h_rc_k = qten.Tensor(
                data=h_rc.data[perm_k_idx].clone(),
                dims=(k4_perm, r_sp, c_sp),
            )
            # Check spectral_projector covariance, Hermiticity, idempotency across all n_occ
            p_rc = L.spectral_projector(h_rc, zero_tol=1e-11)
            assert float((p_rc.data - p_rc.data.mH).abs().max().item()) < 1e-12
            assert float((p_rc.data @ p_rc.data - p_rc.data).abs().max().item()) < 1e-12
            p_rc_back = p_rc.align(-2, row4).align(-1, row4)
            assert (
                float((p_rc_back.data - p_base_fermi.data).abs().max().item()) < 1e-12
            )

            for n_occ in range(5):
                pn_ref = L.spectral_projector(h_base, n_occ=n_occ)
                pn_rc = (
                    L.spectral_projector(h_rc, n_occ=n_occ)
                    .align(-2, row4)
                    .align(-1, row4)
                )
                assert float((pn_rc.data - pn_ref.data).abs().max().item()) < 1e-12

            # Check TR error & polish covariance under both orbital and momentum permutations
            assert spinless_time_reversal_error(h_rc) == pytest.approx(
                tr_err_base, abs=1e-12
            )
            assert spinless_time_reversal_error(h_rc_k) == pytest.approx(
                tr_err_base, abs=1e-12
            )
            pol_rc = polish_spinless_time_reversal(h_rc)
            assert pol_rc.dims == h_rc.dims
            pol_rc_back = pol_rc.align(-2, row4).align(-1, row4)
            assert float((pol_rc_back.data - pol_base.data).abs().max().item()) < 1e-12
            # Idempotency of polish_spinless_time_reversal
            pol_rc_2 = polish_spinless_time_reversal(pol_rc)
            assert float((pol_rc_2.data - pol_rc.data).abs().max().item()) < 1e-13

    # --- 3. Spinful polish_symmetry & time_reversal_error: swapped columns + extreme scales ---
    lat_s = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(3),
        unit_cell={"a": sy.ImmutableDenseMatrix([0, 0, 0])},
        boundaries=PeriodicBoundary(2 * sy.ImmutableDenseMatrix.eye(3)),
    )
    ks = brillouin_zone(lat_s.dual)
    up = U1Basis.new(lat_s.at("a"), Spin.up)
    dn = U1Basis.new(lat_s.at("a"), Spin.down)
    s_row = HilbertSpace.new((up, dn))
    s_col_swap = HilbertSpace.new((dn, up))
    group_ci = pointgroup("-1")
    origin = lat_s.at("a")

    # Spinful TR- and inversion-invariant diagonal Hamiltonian H = 2 I_2
    h_spin_base = qten.Tensor(
        data=(2.0 * torch.eye(2, dtype=torch.complex128))
        .unsqueeze(0)
        .expand(int(ks.dim), 2, 2)
        .clone(),
        dims=(ks, s_row, s_row),
    )
    h_spin_swap = h_spin_base.align(-1, s_col_swap)
    assert time_reversal_error(h_spin_swap) == pytest.approx(0.0, abs=1e-14)
    avg_swap = time_reversal_average(h_spin_swap, h_spin_swap.data)
    assert float((avg_swap - h_spin_swap.data).abs().max().item()) < 1e-14

    for scale in (1.0, 1e-200, 1e200):
        hs_scaled = qten.Tensor(data=h_spin_swap.data * scale, dims=h_spin_swap.dims)
        assert hermiticity_error(hs_scaled) < 1e-14
        assert time_reversal_error(hs_scaled) == pytest.approx(0.0, abs=1e-14)
        assert point_group_symmetry_error(hs_scaled, group_ci, fixpoint=origin) < 1e-14
        pol_s, rep_s = polish_symmetry(
            hs_scaled, group_ci, fixpoint=origin, time_reversal=True
        )
        assert pol_s.dims == hs_scaled.dims
        pol_s_aligned = pol_s.align(-1, s_row)
        rel_err = float(
            (pol_s_aligned.data - h_spin_base.data * scale).abs().max().item() / scale
        )
        assert rel_err < 1e-13
        assert rep_s["herm"] < 1e-14
        assert rep_s["tr"] < 1e-14

    # Non-symmetric TR-breaking matrix H = c * sigma_z at 1e-200 / 1e200 must report err = 2.0
    sigma_z = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128)
    for scale in (1e-200, 1e200):
        hz = qten.Tensor(
            data=(sigma_z * scale).unsqueeze(0).expand(int(ks.dim), 2, 2).clone(),
            dims=(ks, s_row, s_row),
        )
        hz_swap = hz.align(-1, s_col_swap)
        assert time_reversal_error(hz_swap) == pytest.approx(2.0, abs=1e-13)
        # Non-Hermitian matrix at extreme scale must report nonzero hermiticity error (no underflow)
        nh = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.complex128) * scale
        h_nh = qten.Tensor(
            data=nh.unsqueeze(0).expand(int(ks.dim), 2, 2).clone(),
            dims=(ks, s_row, s_row),
        )
        assert hermiticity_error(h_nh) == pytest.approx(math.sqrt(2.0), abs=1e-13)


def test_spectral_projector_degenerate_cutoff_and_integer_tr_polish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify degenerate n_occ gap contract and integer-dtype TR polish promotion."""
    import sympy as sy
    import torch

    import qten
    import qten.linalg as L
    from qten.geometries.boundary import PeriodicBoundary
    from qten.geometries.spatials import Lattice
    from qten.pointgroups import (
        hermiticity_error,
        polish_spinless_time_reversal,
        spinless_time_reversal_error,
        time_reversal_partner,
    )
    from qten.symbolics import HilbertSpace, U1Basis
    from qten.symbolics.state_space import brillouin_zone

    monkeypatch.setenv("QTEN_FORBID_MOMENTUM_MATERIALIZE", "1")

    lat = Lattice(
        basis=sy.ImmutableDenseMatrix.eye(2),
        unit_cell={
            "a": sy.ImmutableDenseMatrix([0, 0]),
            "b": sy.ImmutableDenseMatrix([sy.Rational(1, 2), sy.Rational(1, 2)]),
        },
        boundaries=PeriodicBoundary(sy.ImmutableDenseMatrix([[3, 0], [0, 2]])),
    )
    k_sp = brillouin_zone(lat.dual)
    n_k = int(k_sp.dim)
    u_a, u_b = (U1Basis.new(site) for site in lat.unit_cell.values())
    row_sp = HilbertSpace.new((u_a, u_b))
    col_swap = HilbertSpace.new((u_b, u_a))

    # 1. Degenerate H = 0 with n_occ = 1: default produces a valid Hermitian idempotent rank-1
    #    projector (gauge not unique); require_gap=True explicitly rejects degenerate cutoff.
    h_zero = qten.Tensor(
        data=torch.zeros((n_k, 2, 2), dtype=torch.complex128),
        dims=(k_sp, row_sp, row_sp),
    )
    for h_in in (h_zero, h_zero.align(-1, col_swap)):
        proj = L.spectral_projector(h_in, n_occ=1)
        assert float((proj.data - proj.data.mH).abs().max().item()) < 1e-14
        assert float((proj.data @ proj.data - proj.data).abs().max().item()) < 1e-14
        traces = torch.einsum("kii->k", proj.data).real
        assert torch.allclose(traces, torch.ones(n_k, dtype=torch.float64), atol=1e-13)
        with pytest.raises(ValueError, match="degenerate"):
            L.spectral_projector(h_in, n_occ=1, require_gap=True)

    # Gapped H = diag(-1, 3) passes require_gap=True and stays strictly covariant.
    h_gap = qten.Tensor(
        data=torch.tensor([[-1.0, 0.0], [0.0, 3.0]], dtype=torch.complex128)
        .unsqueeze(0)
        .expand(n_k, 2, 2)
        .clone(),
        dims=(k_sp, row_sp, row_sp),
    )
    p_g1 = L.spectral_projector(h_gap, n_occ=1, require_gap=True)
    p_g2 = L.spectral_projector(h_gap.align(-1, col_swap), n_occ=1, require_gap=True)
    assert float((p_g1.data - p_g2.data).abs().max().item()) < 1e-14

    # 2. Integer dtype TR polish promotes to float64 without truncating half-integers (2.5 != 2).
    h_int_single = qten.Tensor(
        data=torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
        .unsqueeze(0)
        .expand(n_k, 2, 2)
        .clone(),
        dims=(k_sp, row_sp, row_sp),
    )
    pol_int = polish_spinless_time_reversal(h_int_single)
    assert pol_int.data.dtype == torch.float64
    expected_single = torch.tensor([[1.0, 2.5], [2.5, 4.0]], dtype=torch.float64)
    assert torch.allclose(pol_int.data[0], expected_single, atol=1e-14)

    # Cross-momentum Hermitian integer operator with non-TRIM partners (k, -k)
    partner = time_reversal_partner(h_int_single)
    non_trim = [i for i in range(n_k) if partner[i] != i]
    assert len(non_trim) >= 2
    k0, km0 = non_trim[0], int(partner[non_trim[0]])
    data_k = torch.zeros((n_k, 2, 2), dtype=torch.int64)
    data_k[k0] = torch.tensor([[2, 1], [1, 4]], dtype=torch.int64)
    data_k[km0] = torch.tensor([[3, 2], [2, 5]], dtype=torch.int64)
    h_int_k = qten.Tensor(data=data_k, dims=(k_sp, row_sp, row_sp))
    pol_k = polish_spinless_time_reversal(h_int_k)
    assert pol_k.data.dtype == torch.float64
    expected_pair = torch.tensor([[2.5, 1.5], [1.5, 4.5]], dtype=torch.float64)
    assert torch.allclose(pol_k.data[k0], expected_pair, atol=1e-14)
    assert torch.allclose(pol_k.data[km0], expected_pair, atol=1e-14)
    assert spinless_time_reversal_error(pol_k) < 1e-14
    assert hermiticity_error(pol_k) < 1e-14

    # Boolean tensor rejected cleanly
    h_bool = qten.Tensor(
        data=torch.ones((n_k, 2, 2), dtype=torch.bool),
        dims=(k_sp, row_sp, row_sp),
    )
    with pytest.raises(TypeError, match="boolean"):
        polish_spinless_time_reversal(h_bool)


def test_hermitize_overflow_safe_and_autograd():
    """hermitize preserves overflow safety near 1e308 and matches autograd."""
    for dtype in (torch.float64, torch.complex128):
        raw = torch.tensor([[1.0e308, 0.5e308], [1.0e308, -1.0e308]], dtype=dtype)
        if dtype.is_complex:
            raw = raw + 1j * torch.tensor(
                [[0.0, 0.2e308], [-0.4e308, 1.0e308]], dtype=torch.float64
            )
        t = qten.Tensor(data=raw, dims=(IndexSpace.linear(2), IndexSpace.linear(2)))
        h = L.hermitize(t)
        assert bool(torch.isfinite(h.data).all().item())
        assert torch.allclose(h.data, h.data.mH, rtol=1e-15, atol=0.0)
        assert float(h.data[0, 0].real.item()) == 1.0e308

    # Autograd parity on complex128
    x = torch.randn((3, 2, 2), dtype=torch.complex128, requires_grad=True)
    t_x = qten.Tensor(
        data=x, dims=(IndexSpace.linear(3), IndexSpace.linear(2), IndexSpace.linear(2))
    )
    loss = L.hermitize(t_x).data.real.square().sum()
    loss.backward()
    assert x.grad is not None
    x_ref = x.detach().clone().requires_grad_(True)
    (0.5 * x_ref + 0.5 * x_ref.mH).real.square().sum().backward()
    assert torch.allclose(x.grad, x_ref.grad, rtol=1e-13, atol=1e-13)


def test_project_large_batch_chunked_and_autograd():
    """project matches direct matmul when exceeding chunk target and keeps autograd."""
    # Choose m=n=p=q=64, batch=1100 -> inter_elems*16*1100 = 1100*64*64*16 = 72 MiB > 64 MiB
    n_b, m = 1100, 64
    rng = torch.Generator().manual_seed(11)
    op_d = torch.randn((n_b, m, m), generator=rng, dtype=torch.complex128)
    l_d = torch.randn((n_b, m, m), generator=rng, dtype=torch.complex128)
    r_d = torch.randn((n_b, m, m), generator=rng, dtype=torch.complex128)
    b_sp = IndexSpace.linear(n_b)
    o_sp = IndexSpace.linear(m)
    got = L.project(
        qten.Tensor(data=op_d, dims=(b_sp, o_sp, o_sp)),
        qten.Tensor(data=l_d, dims=(b_sp, o_sp, o_sp)),
        qten.Tensor(data=r_d, dims=(b_sp, o_sp, o_sp)),
    )
    ref = (l_d.mH @ op_d) @ r_d
    assert torch.equal(got.data, ref) or torch.allclose(
        got.data, ref, rtol=1e-13, atol=1e-13
    )

    # Small autograd check
    op_g = torch.randn((2, 3, 3), dtype=torch.complex128, requires_grad=True)
    l_g = torch.randn((2, 3, 2), dtype=torch.complex128, requires_grad=True)
    s_b, s_m, s_p = IndexSpace.linear(2), IndexSpace.linear(3), IndexSpace.linear(2)
    out_g = L.project(
        qten.Tensor(data=op_g, dims=(s_b, s_m, s_m)),
        qten.Tensor(data=l_g, dims=(s_b, s_m, s_p)),
    )
    out_g.data.real.sum().backward()
    assert op_g.grad is not None and l_g.grad is not None


def test_schur_complement_auto_chunked_parity():
    """Auto-chunked schur_complement matches explicit chunk_size=1 and full batch."""
    # p=64, batch=1100 -> 1100 * 64 * 64 * 16 = 72 MiB > 64 MiB (triggers auto-chunking)
    n_b, m, p = 1100, 4, 64
    rng = torch.Generator().manual_seed(17)
    a_d = torch.randn((n_b, m, m), generator=rng, dtype=torch.complex128)
    b_d = torch.randn((n_b, m, p), generator=rng, dtype=torch.complex128)
    c_d = b_d.mH.clone()
    eye_p = torch.eye(p, dtype=torch.complex128).unsqueeze(0)
    raw_d = torch.randn((n_b, p, p), generator=rng, dtype=torch.complex128)
    d_d = 0.5 * (raw_d + raw_d.mH) + 25.0 * eye_p

    b_sp, m_sp, p_sp = (
        IndexSpace.linear(n_b),
        IndexSpace.linear(m),
        IndexSpace.linear(p),
    )
    ta = qten.Tensor(data=a_d, dims=(b_sp, m_sp, m_sp))
    tb = qten.Tensor(data=b_d, dims=(b_sp, m_sp, p_sp))
    tc = qten.Tensor(data=c_d, dims=(b_sp, p_sp, m_sp))
    td = qten.Tensor(data=d_d, dims=(b_sp, p_sp, p_sp))

    st_auto: dict[str, object] = {}
    st_full: dict[str, object] = {}
    res_auto = L.schur_complement(ta, tb, tc, td, hermitian_d=True, stats=st_auto)
    res_full = L.schur_complement(
        ta, tb, tc, td, hermitian_d=True, chunk_size=n_b, stats=st_full
    )
    res_one = L.schur_complement(ta, tb, tc, td, hermitian_d=True, chunk_size=257)
    assert torch.allclose(res_auto.data, res_full.data, rtol=1e-13, atol=1e-13)
    assert torch.allclose(res_auto.data, res_one.data, rtol=1e-13, atol=1e-13)
    assert math.isclose(
        float(st_auto["min_singular_value"]),
        float(st_full["min_singular_value"]),
        rel_tol=1e-13,
    )
    assert math.isclose(
        float(st_auto["base_norm"]),
        float(st_full["base_norm"]),
        rel_tol=1e-13,
    )


def test_orthogonal_complement_auto_chunked_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-chunked orthogonal_complement matches explicit chunking on >64 MiB batches."""
    import qten.linalg.complement as comp_mod

    n_b, n_row, n_amb, n_frame = 1100, 64, 60, 16
    rng = torch.Generator().manual_seed(29)
    raw = torch.randn((n_b, n_row, n_row), generator=rng, dtype=torch.complex128)
    q_all, _ = torch.linalg.qr(raw)
    x_data = q_all[:, :, :n_frame].contiguous()
    u_data = q_all[:, :, :n_amb].contiguous()

    b_sp = IndexSpace.linear(n_b)
    r_sp = IndexSpace.linear(n_row)
    f_sp = IndexSpace.linear(n_frame)
    a_sp = IndexSpace.linear(n_amb)

    frame_t = qten.Tensor(data=x_data, dims=(b_sp, r_sp, f_sp))
    amb_t = qten.Tensor(data=u_data, dims=(b_sp, r_sp, a_sp))

    orig_eigh_chunk = comp_mod._complement_eigh_chunk
    recorded_chunks: list[int] = []

    def _spy_eigh_chunk(**kwargs):
        recorded_chunks.append(int(kwargs["x"].shape[0]))
        return orig_eigh_chunk(**kwargs)

    monkeypatch.setattr(comp_mod, "_complement_eigh_chunk", _spy_eigh_chunk)

    def _assert_projector_close(a: torch.Tensor, b: torch.Tensor) -> None:
        max_err = 0.0
        for st in range(0, int(a.shape[0]), 256):
            en = min(int(a.shape[0]), st + 256)
            pa = a[st:en] @ a[st:en].mH
            pb = b[st:en] @ b[st:en].mH
            cur = float((pa - pb).abs().amax().item())
            if cur > max_err:
                max_err = cur
        assert max_err < 1e-13

    stat_keys = (
        "max_input_orthonormality_error",
        "max_projector_spectral_error",
        "max_output_orthonormality_error",
        "max_output_cross_error",
        "max_cast_output_orthonormality_error",
    )

    for amb_arg, expected_first_chunk in ((None, 1024), (amb_t, 1092)):
        recorded_chunks.clear()
        st_auto: dict[str, Any] = {}
        st_full: dict[str, Any] = {}
        st_chunk: dict[str, Any] = {}

        res_auto = L.orthogonal_complement(frame_t, ambient=amb_arg, stats=st_auto)
        assert len(recorded_chunks) > 1
        assert sum(recorded_chunks) == n_b
        assert recorded_chunks[0] == expected_first_chunk

        res_full = L.orthogonal_complement(
            frame_t, ambient=amb_arg, chunk_size=n_b, stats=st_full
        )
        res_chunk = L.orthogonal_complement(
            frame_t, ambient=amb_arg, chunk_size=257, stats=st_chunk
        )

        _assert_projector_close(res_auto.data, res_full.data)
        _assert_projector_close(res_auto.data, res_chunk.data)

        for st_ref in (st_full, st_chunk):
            assert st_auto["n_items"] == st_ref["n_items"] == n_b
            assert st_auto["n_probe_success"] == st_ref["n_probe_success"] == 0
            assert st_auto["n_probe_fallback"] == st_ref["n_probe_fallback"] == 0
            assert st_auto["min_probe_gram_eig"] is None
            assert st_ref["min_probe_gram_eig"] is None
            for key in stat_keys:
                assert math.isclose(
                    float(st_auto[key]),
                    float(st_ref[key]),
                    rel_tol=0.0,
                    abs_tol=1e-13,
                )
            if amb_arg is None:
                assert st_auto["max_containment_error"] is None
                assert st_ref["max_containment_error"] is None
            else:
                assert math.isclose(
                    float(st_auto["max_containment_error"]),
                    float(st_ref["max_containment_error"]),
                    rel_tol=0.0,
                    abs_tol=1e-13,
                )

    # Small batch (<= 64 MiB) stays single-chunk and bit-exact.
    n_small = 8
    sm_sp = IndexSpace.linear(n_small)
    small_frame = qten.Tensor(
        data=x_data[:n_small].contiguous(), dims=(sm_sp, r_sp, f_sp)
    )
    recorded_chunks.clear()
    res_sm_auto = L.orthogonal_complement(small_frame)
    assert recorded_chunks == [n_small]
    res_sm_full = L.orthogonal_complement(small_frame, chunk_size=n_small)
    assert torch.equal(res_sm_auto.data, res_sm_full.data)
