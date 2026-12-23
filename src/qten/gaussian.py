r"""
Dimension-independent free-fermion Gaussian kernel algebra and Cayley/Pade
rational unitary primitives in forced double precision (``complex128`` /
``float64``).

This module provides stateless low-level mathematical building blocks shared by
renormalization-group and tensor-network workflows across arbitrary spatial
dimensions :math:`D`.

Design invariants
-----------------
- All public tensor interfaces accept and return
  [`Tensor`][qten.linalg.tensors.Tensor] objects and enforce
  ``dtype == torch.complex128``.
- Momentum-space operations read ``k_space.fractional_coords()`` directly and
  never materialize ``MomentumSpace.structure`` or ``.elements()``, so all
  routines operate cleanly under ``QTEN_FORBID_MOMENTUM_MATERIALIZE=1``.
- Bond displacements ``bond_deltas`` and supercell blocking matrices
  ``M_block`` are represented strictly with pure integers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations, product
import math
import sys
from typing import NamedTuple, cast

import numpy as np
import torch

from .geometries.fourier import _diagonal_mesh_shape, _k_grid_slots
from .linalg._numerics import require_finite_tensor, validate_nonneg_finite
from .linalg.decompose import svd, svdvals
from .linalg.orthogonalize import lowdin_orthonormalize
from .linalg.tensors import Tensor
from .symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumSpace,
    StateSpace,
    permutation_order,
    same_rays,
)


class GaussianKernel(NamedTuple):
    r"""
    Immutable local Gaussian kernel representing a momentum-dependent unitary
    or linear operator via a Schur complement:

    .. math::
        \tilde{U}(\mathbf{k}) = Q_{cc}
        - Q_{cv}\big(\Lambda_{\text{bond}}(\mathbf{k}) + Q_{vv}\big)^{-1} Q_{vc},

    where :math:`\Lambda_{\text{bond}}(\mathbf{k}) = \bigoplus_{\boldsymbol{\delta}}
    e^{-i 2\pi \mathbf{k}_{\text{frac}} \cdot \boldsymbol{\delta}} I_{r_{\boldsymbol{\delta}}}`.
    """

    Q_cc: Tensor
    Q_cv: Tensor
    Q_vc: Tensor
    Q_vv: Tensor
    bond_deltas: tuple[tuple[int, ...], ...]
    bond_ranks: tuple[int, ...]


def _require_complex128_tensor(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a qten.Tensor, got {type(tensor).__name__}.")
    if tensor.data.dtype != torch.complex128:
        raise TypeError(
            f"{name} must have dtype torch.complex128, got {tensor.data.dtype}."
        )
    return tensor


def _as_complex128_matrix(
    value: Tensor | torch.Tensor,
    name: str,
) -> Tensor:
    if isinstance(value, Tensor):
        _require_complex128_tensor(value, name)
        if value.rank() != 2:
            raise ValueError(f"{name} must be rank 2, got rank {value.rank()}.")
        return value
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.complex128:
            raise TypeError(
                f"{name} must have dtype torch.complex128, got {value.dtype}."
            )
        if value.ndim != 2:
            raise ValueError(f"{name} must be 2D, got ndim={value.ndim}.")
        return Tensor(
            data=value,
            dims=(
                IndexSpace.linear(int(value.shape[0])),
                IndexSpace.linear(int(value.shape[1])),
            ),
        )
    raise TypeError(
        f"{name} must be a qten.Tensor or 2D torch.Tensor, got {type(value).__name__}."
    )


def _normalize_delta(delta: Sequence[int]) -> tuple[int, ...]:
    out: list[int] = []
    for component in delta:
        if isinstance(component, bool) or not isinstance(component, (int, np.integer)):
            raise TypeError(
                f"bond_deltas entries must be integers, got {type(component).__name__}."
            )
        out.append(int(component))
    return tuple(out)


def _require_square_last_two(tensor: Tensor, name: str) -> None:
    if tensor.rank() < 2:
        raise ValueError(f"{name} must have rank >= 2, got rank {tensor.rank()}.")
    row_dim, col_dim = tensor.dims[-2], tensor.dims[-1]
    if row_dim.dim != col_dim.dim:
        raise ValueError(
            f"{name} must be square on its last two axes, got "
            f"({row_dim.dim}, {col_dim.dim})."
        )


def unitary_winding(W_k: Tensor) -> tuple[int, ...]:
    r"""
    Compute the winding numbers of :math:`\det W(\mathbf{k})` along each
    primitive reciprocal lattice vector :math:`\mathbf{b}_1, \dots, \mathbf{b}_D`
    on an arbitrary-dimensional diagonal PBC momentum grid.

    Reads only ``k_space.fractional_coords()`` and the boundary basis matrix;
    never materializes ``MomentumSpace``.
    """
    _require_complex128_tensor(W_k, "W_k")
    if W_k.rank() != 3:
        raise ValueError(f"W_k must be rank 3, got rank {W_k.rank()}.")
    k_space = W_k.dims[0]
    if not isinstance(k_space, MomentumSpace):
        raise TypeError(
            f"W_k.dims[0] must be MomentumSpace, got {type(k_space).__name__}."
        )
    _require_square_last_two(W_k, "W_k")

    shape = _diagonal_mesh_shape(k_space)
    if shape is None:
        raise ValueError(
            "unitary_winding requires a MomentumSpace on a positive diagonal PBC mesh."
        )
    linear = _k_grid_slots(k_space, shape)
    if linear is None:
        raise ValueError(
            "unitary_winding requires momenta to cover the full diagonal PBC mesh."
        )

    data = W_k.data
    n_k = int(k_space.dim)
    if int(data.shape[0]) != n_k:
        raise ValueError("W_k.data leading size does not match k_space.dim.")

    if np.array_equal(linear, np.arange(n_k)):
        grid = data.reshape(*shape, *data.shape[1:])
    else:
        ordered = data.new_empty(data.shape)
        ordered.index_copy_(
            0, torch.as_tensor(linear, dtype=torch.long, device=data.device), data
        )
        grid = ordered.reshape(*shape, *data.shape[1:])

    det_grid = torch.linalg.det(grid)
    windings: list[int] = []
    for axis in range(len(shape)):
        z_next = torch.roll(det_grid, shifts=-1, dims=axis)
        dtheta = torch.angle(z_next * det_grid.conj())
        w_per_line = dtheta.sum(dim=axis) / (2.0 * math.pi)
        w_mean = float(w_per_line.mean().item())
        windings.append(int(round(w_mean)))
    return tuple(windings)


def factor_onsite_unitary(W_k: Tensor) -> tuple[Tensor, Tensor]:
    r"""
    Extract the on-site unitary polar factor :math:`U_0` from the momentum
    average :math:`U_{\mathbf{r}=\mathbf{0}} = \frac{1}{N_k}\sum_{\mathbf{k}} W(\mathbf{k})`
    via :func:`qten.linalg.orthogonalize.lowdin_orthonormalize`, and return
    ``(U_0, U_0† @ W_k)``.
    """
    _require_complex128_tensor(W_k, "W_k")
    if W_k.rank() != 3:
        raise ValueError(f"W_k must be rank 3, got rank {W_k.rank()}.")
    if not isinstance(W_k.dims[0], MomentumSpace):
        raise TypeError(
            f"W_k.dims[0] must be MomentumSpace, got {type(W_k.dims[0]).__name__}."
        )
    _require_square_last_two(W_k, "W_k")

    u_r0 = Tensor(
        data=W_k.data.mean(dim=0),
        dims=(W_k.dims[1], W_k.dims[2]),
    )
    u_0 = lowdin_orthonormalize(u_r0)
    w_tilde = cast(Tensor, u_0.h(-2, -1) @ W_k)
    return u_0, w_tilde


def _align_square_last_two(
    tensor: Tensor, name: str
) -> tuple[Tensor, StateSpace, StateSpace]:
    """Verify square last two axes and align axis -1 onto axis -2 when needed."""
    _require_square_last_two(tensor, name)
    row_dim, col_dim = tensor.dims[-2], tensor.dims[-1]
    if isinstance(row_dim, HilbertSpace) or isinstance(col_dim, HilbertSpace):
        if not same_rays(row_dim, col_dim):
            raise ValueError(f"{name} last two axes must span the same rays.")
    aligned = (
        tensor
        if (col_dim is row_dim or col_dim == row_dim)
        else tensor.align(-1, row_dim)
    )
    return aligned, row_dim, col_dim


def cayley_generator(V_k: Tensor) -> tuple[Tensor, float]:
    r"""
    Compute the Hermitian Cayley generator

    .. math::
        K(\mathbf{k}) = -i \big(V(\mathbf{k}) - I\big)\big(V(\mathbf{k}) + I\big)^{-1}

    using ``torch.linalg.solve``, enforce Hermiticity
    :math:`K \leftarrow \frac{1}{2}(K + K^\dagger)`, and return
    ``(K_k, sigma_min)`` where
    :math:`\sigma_{\min} = \min_{\mathbf{k}} \sigma_{\min}(V(\mathbf{k}) + I)`.

    The column axis is aligned onto the row axis prior to adding :math:`\pm I`
    and restored on return so the generator is covariant under symbolic basis
    permutations.
    """
    _require_complex128_tensor(V_k, "V_k")
    require_finite_tensor(V_k.data, "V_k")
    v_al, row_dim, col_dim = _align_square_last_two(V_k, "V_k")

    n = v_al.dims[-1].dim
    eye = torch.eye(n, dtype=torch.complex128, device=v_al.data.device)
    v_plus_i = v_al.data + eye
    v_minus_i = v_al.data - eye

    svals = svdvals(Tensor(data=v_plus_i, dims=v_al.dims))
    sigma_min = float(svals.data.amin().item())

    # Solve K (V + I) = -i (V - I)  <=>  (V + I)^T K^T = -i (V - I)^T
    k_t = torch.linalg.solve(
        v_plus_i.transpose(-2, -1),
        (-1j * v_minus_i).transpose(-2, -1),
    )
    k_data = k_t.transpose(-2, -1)
    k_data = 0.5 * (k_data + k_data.mH)
    k_t_out = Tensor(data=k_data, dims=v_al.dims)
    if col_dim is not row_dim and col_dim != row_dim:
        k_t_out = k_t_out.align(-1, col_dim)
    return k_t_out, sigma_min


def cayley_unitary(K_k: Tensor, alpha: complex = 1j) -> Tensor:
    r"""
    Evaluate the generalized Cayley unitary

    .. math::
        U(\mathbf{k}) = (I + \alpha^* K(\mathbf{k}))^{-1} (I + \alpha K(\mathbf{k}))

    via ``torch.linalg.solve`` (without explicit matrix inversion), preserving
    PyTorch autograd gradients through ``K_k``. Aligns row and column symbolic
    bases before adding :math:`I` and restores the input column ordering.
    """
    _require_complex128_tensor(K_k, "K_k")
    require_finite_tensor(K_k.data, "K_k")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, complex)):
        raise ValueError(f"alpha must be a finite numeric scalar, got {alpha!r}.")
    alpha_c = complex(alpha)
    if not (math.isfinite(alpha_c.real) and math.isfinite(alpha_c.imag)):
        raise ValueError(f"alpha must be finite, got {alpha!r}.")
    k_al, row_dim, col_dim = _align_square_last_two(K_k, "K_k")

    n = k_al.dims[-1].dim
    eye = torch.eye(n, dtype=torch.complex128, device=k_al.data.device)
    alpha_conj = alpha_c.conjugate()

    lhs = eye + alpha_conj * k_al.data
    rhs = eye + alpha_c * k_al.data
    u_data = torch.linalg.solve(lhs, rhs)
    u_out = Tensor(data=u_data, dims=k_al.dims)
    if col_dim is not row_dim and col_dim != row_dim:
        u_out = u_out.align(-1, col_dim)
    return u_out


def pade_unitary_roots(order: int) -> tuple[complex, ...]:
    r"""
    Compute the roots :math:`\{\alpha_q\}_{q=1}^M` for the :math:`[M, M]`
    diagonal Padé approximant

    .. math::
        e^{iz} \approx \frac{P_M(iz)}{P_M(-iz)}
        = \prod_{q=1}^{M} \frac{1 + \alpha_q z}{1 + \alpha_q^* z},

    where :math:`P_M(w) = \sum_{k=0}^M \frac{(2M-k)! M!}{(2M)! k! (M-k)!} w^k`.
    All returned roots satisfy :math:`\operatorname{Im}(\alpha_q) > 0`, so
    every Cayley factor is pole-free for any Hermitian generator.
    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}.")

    coeffs = np.empty(order + 1, dtype=np.float64)
    coeffs[0] = 1.0
    for k in range(1, order + 1):
        coeffs[k] = coeffs[k - 1] * (order - k + 1) / (k * (2 * order - k + 1))

    poly_roots = np.roots(coeffs[::-1])
    alphas = [complex(-1j / complex(r)) for r in poly_roots]
    alphas.sort(key=lambda a: (round(a.real, 12), round(a.imag, 12)))
    return tuple(alphas)


def bond_svd_to_kernel(
    B_0: Tensor | torch.Tensor,
    B_deltas: Mapping[Sequence[int], Tensor | torch.Tensor]
    | Sequence[tuple[Sequence[int], Tensor | torch.Tensor]],
    *,
    alpha: complex = 1j,
    U_out: Tensor | torch.Tensor | None = None,
    svd_tol: float = 0.0,
    sym_groups: Sequence[Sequence[Sequence[int]]] | None = None,
) -> GaussianKernel:
    r"""
    Assemble an exact local :class:`GaussianKernel` from the Fourier-mode
    decomposition :math:`B(\mathbf{k}) = B_0 + \sum_{\boldsymbol{\delta}}
    B_{\boldsymbol{\delta}} e^{i 2\pi \mathbf{k}_{\text{frac}} \cdot \boldsymbol{\delta}}`.

    Each bond matrix :math:`B_{\boldsymbol{\delta}}` is factored by SVD. If
    ``sym_groups`` is provided, every bond in the same symmetry orbit uses the
    same truncation rank :math:`r` (the maximum rank within the orbit) to
    preserve exact point-group symmetry.
    """
    svd_tol_f = validate_nonneg_finite(svd_tol, "svd_tol")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, complex)):
        raise ValueError(
            f"alpha must be a finite nonzero complex scalar, got {alpha!r}."
        )
    alpha_c = complex(alpha)
    if (
        not (math.isfinite(alpha_c.real) and math.isfinite(alpha_c.imag))
        or abs(alpha_c) == 0.0
    ):
        raise ValueError(f"alpha must be finite and nonzero, got {alpha!r}.")

    b0_t = _as_complex128_matrix(B_0, "B_0")
    require_finite_tensor(b0_t.data, "B_0")
    b0_al, canon_space, orig_in_space = _align_square_last_two(b0_t, "B_0")
    n_in = canon_space.dim
    device = b0_al.data.device

    if U_out is None:
        out_space: StateSpace = canon_space
        u_out_data = torch.eye(n_in, dtype=torch.complex128, device=device)
    else:
        u_out_t = _as_complex128_matrix(U_out, "U_out")
        require_finite_tensor(u_out_t.data, "U_out")
        if u_out_t.dims[1].dim != canon_space.dim:
            raise ValueError(
                "U_out column dimension must match B_0 row dimension, got "
                f"{u_out_t.dims[1].dim} and {canon_space.dim}."
            )
        if isinstance(u_out_t.dims[1], HilbertSpace) and isinstance(
            canon_space, HilbertSpace
        ):
            if not same_rays(u_out_t.dims[1], canon_space):
                raise ValueError(
                    "U_out column HilbertSpace must span the same rays as B_0."
                )
            if u_out_t.dims[1] != canon_space:
                u_out_t = u_out_t.align(1, canon_space)
        out_space = u_out_t.dims[0]
        u_out_data = u_out_t.data.to(device=device)
    n_out = out_space.dim

    items = list(B_deltas.items()) if isinstance(B_deltas, Mapping) else list(B_deltas)
    deltas_list: list[tuple[int, ...]] = []
    mats_list: list[Tensor] = []
    spatial_dim: int | None = None
    for raw_delta, raw_mat in items:
        delta = _normalize_delta(raw_delta)
        if spatial_dim is None:
            spatial_dim = len(delta)
        elif len(delta) != spatial_dim:
            raise ValueError(
                f"Inconsistent bond_delta dimension: expected {spatial_dim}, got {len(delta)}."
            )
        mat_t = _as_complex128_matrix(raw_mat, f"B_deltas[{delta}]")
        require_finite_tensor(mat_t.data, f"B_deltas[{delta}]")
        if mat_t.data.shape != (n_in, n_in):
            raise ValueError(
                f"B_deltas[{delta}] must have shape ({n_in}, {n_in}), "
                f"got {tuple(mat_t.data.shape)}."
            )
        for ax in (0, 1):
            if isinstance(mat_t.dims[ax], HilbertSpace) and isinstance(
                canon_space, HilbertSpace
            ):
                if not same_rays(mat_t.dims[ax], canon_space):
                    raise ValueError(
                        f"B_deltas[{delta}] axis {ax} must span the same rays as B_0."
                    )
                if mat_t.dims[ax] != canon_space:
                    mat_t = mat_t.align(ax, canon_space)
        if mat_t.data.device != device:
            mat_t = Tensor(data=mat_t.data.to(device=device), dims=mat_t.dims)
        deltas_list.append(delta)
        mats_list.append(mat_t)

    # Compute SVD for each bond matrix and initial kept rank.
    svds = [svd(mat, full_matrices=False) for mat in mats_list]
    if svd_tol_f > 0.0:
        ranks = [int((dec.S.data > svd_tol_f).sum().item()) for dec in svds]
    else:
        ranks = [int((dec.S.data > 0.0).sum().item()) for dec in svds]

    # Enforce uniform rank within each symmetry group.
    if sym_groups is not None:
        delta_to_idx = {d: i for i, d in enumerate(deltas_list)}
        if len(delta_to_idx) != len(deltas_list):
            raise ValueError("Duplicate bond_deltas are not allowed with sym_groups.")
        for group in sym_groups:
            group_indices: list[int] = []
            for raw_d in group:
                d = _normalize_delta(raw_d)
                if d not in delta_to_idx:
                    raise ValueError(f"sym_groups references unknown bond delta {d}.")
                group_indices.append(delta_to_idx[d])
            if group_indices:
                uniform_r = max(ranks[idx] for idx in group_indices)
                for idx in group_indices:
                    ranks[idx] = uniform_r

    kept_deltas: list[tuple[int, ...]] = []
    kept_ranks: list[int] = []
    left_blocks: list[torch.Tensor] = []
    right_blocks: list[torch.Tensor] = []

    for delta, dec, r in zip(deltas_list, svds, ranks):
        if r <= 0:
            continue
        sqrt_s = torch.sqrt(dec.S.data[:r])
        l_tilde = dec.U.data[:, :r] * sqrt_s.unsqueeze(0)
        rh_tilde = sqrt_s.unsqueeze(1) * dec.Vh.data[:r, :]
        kept_deltas.append(delta)
        kept_ranks.append(r)
        left_blocks.append(l_tilde)
        right_blocks.append(rh_tilde)

    gamma = alpha_c / alpha_c.conjugate()
    eye_in = torch.eye(n_in, dtype=torch.complex128, device=device)
    b0_inv = torch.linalg.solve(b0_al.data, eye_in)
    q_cc_data = u_out_data @ (gamma * eye_in + (1.0 - gamma) * b0_inv)

    if left_blocks:
        l_cat = torch.cat(left_blocks, dim=1)
        rh_cat = torch.cat(right_blocks, dim=0)
        b0_inv_l = torch.linalg.solve(b0_al.data, l_cat)
        q_cv_data = u_out_data @ b0_inv_l
        q_vc_data = (1.0 - gamma) * (rh_cat @ b0_inv)
        q_vv_data = rh_cat @ b0_inv_l
    else:
        q_cv_data = torch.zeros((n_out, 0), dtype=torch.complex128, device=device)
        q_vc_data = torch.zeros((0, n_in), dtype=torch.complex128, device=device)
        q_vv_data = torch.zeros((0, 0), dtype=torch.complex128, device=device)

    virt_space = IndexSpace.linear(sum(kept_ranks))
    q_cc_t = Tensor(data=q_cc_data, dims=(out_space, canon_space))
    q_vc_t = Tensor(data=q_vc_data, dims=(virt_space, canon_space))
    if orig_in_space is not canon_space and orig_in_space != canon_space:
        q_cc_t = q_cc_t.align(1, orig_in_space)
        q_vc_t = q_vc_t.align(1, orig_in_space)
    return GaussianKernel(
        Q_cc=q_cc_t,
        Q_cv=Tensor(data=q_cv_data, dims=(out_space, virt_space)),
        Q_vc=q_vc_t,
        Q_vv=Tensor(data=q_vv_data, dims=(virt_space, virt_space)),
        bond_deltas=tuple(kept_deltas),
        bond_ranks=tuple(kept_ranks),
    )


def schur_complement(kernel: GaussianKernel, k_space: MomentumSpace) -> Tensor:
    r"""
    Evaluate the Bloch-space Schur complement of ``kernel`` on ``k_space``:

    .. math::
        \tilde{U}(\mathbf{k}) = Q_{cc}
        - Q_{cv}\big(\Lambda_{\text{bond}}(\mathbf{k}) + Q_{vv}\big)^{-1} Q_{vc}.

    Reads ``k_space.fractional_coords()`` directly without materializing
    ``MomentumSpace``.
    """
    if not isinstance(k_space, MomentumSpace):
        raise TypeError(f"k_space must be MomentumSpace, got {type(k_space).__name__}.")
    q_cc = _as_complex128_matrix(kernel.Q_cc, "kernel.Q_cc")
    q_cv = _as_complex128_matrix(kernel.Q_cv, "kernel.Q_cv")
    q_vc = _as_complex128_matrix(kernel.Q_vc, "kernel.Q_vc")
    q_vv = _as_complex128_matrix(kernel.Q_vv, "kernel.Q_vv")

    out_space, in_space = q_cc.dims
    n_k = int(k_space.dim)
    n_out, n_in = out_space.dim, in_space.dim
    device = q_cc.data.device

    if len(kernel.bond_deltas) != len(kernel.bond_ranks):
        raise ValueError("kernel.bond_deltas and kernel.bond_ranks length mismatch.")
    r_tot = sum(kernel.bond_ranks)
    if q_vv.data.shape != (r_tot, r_tot):
        raise ValueError(
            f"kernel.Q_vv shape {tuple(q_vv.data.shape)} does not match "
            f"sum(bond_ranks)={r_tot}."
        )

    if r_tot == 0:
        u_data = q_cc.data.unsqueeze(0).expand(n_k, n_out, n_in).clone()
        return Tensor(data=u_data, dims=(k_space, out_space, in_space))

    k_frac = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    if k_frac.ndim != 2 or k_frac.shape[0] != n_k:
        raise ValueError(
            f"Unexpected k_space.fractional_coords() shape {k_frac.shape}."
        )
    deltas_np = np.asarray(kernel.bond_deltas, dtype=np.int64)
    if deltas_np.ndim != 2 or deltas_np.shape[1] != k_frac.shape[1]:
        raise ValueError(
            f"bond_deltas spatial dimension {deltas_np.shape} incompatible with "
            f"k_space dimension {k_frac.shape[1]}."
        )

    phases_np = np.exp(-2j * np.pi * (k_frac @ deltas_np.astype(np.float64).T))
    phases = torch.from_numpy(phases_np).to(device=device, dtype=torch.complex128)
    repeats = torch.tensor(kernel.bond_ranks, dtype=torch.long, device=device)
    diag_phases = torch.repeat_interleave(phases, repeats, dim=1)

    u_data = torch.empty((n_k, n_out, n_in), dtype=torch.complex128, device=device)

    def _solve_schur(m_mat: torch.Tensor, rhs_mat: torch.Tensor) -> torch.Tensor:
        if (
            sys.platform == "win32"
            and r_tot > 64
            and m_mat.device.type == "cpu"
            and rhs_mat.device.type == "cpu"
            and not m_mat.requires_grad
            and not rhs_mat.requires_grad
        ):
            # Use NumPy/OpenBLAS on Windows CPU when r_tot > 64 to avoid Intel
            # oneMKL batched ZLASWP pivot corruption and >256 solve deadlocks.
            sol = np.linalg.solve(m_mat.detach().numpy(), rhs_mat.detach().numpy())
            return torch.from_numpy(sol)
        return torch.linalg.solve(m_mat, rhs_mat)

    if r_tot > 256:
        for k_idx in range(n_k):
            m_k = q_vv.data + torch.diag(diag_phases[k_idx])
            x_k = _solve_schur(m_k, q_vc.data)
            u_data[k_idx] = q_cc.data - q_cv.data @ x_k
        return Tensor(data=u_data, dims=(k_space, out_space, in_space))

    # Chunk along k so peak temporary allocation stays bounded (~128-256 MiB) even at large r_tot.
    chunk = max(1, int(128 * 1024 * 1024 // (r_tot * r_tot * 16 * 2)))
    q_cc_unsq = q_cc.data.unsqueeze(0)
    q_cv_unsq = q_cv.data.unsqueeze(0)
    q_vc_unsq = q_vc.data.unsqueeze(0)
    q_vv_unsq = q_vv.data.unsqueeze(0)
    for k_start in range(0, n_k, chunk):
        k_end = min(n_k, k_start + chunk)
        m_k = q_vv_unsq + torch.diag_embed(diag_phases[k_start:k_end])
        rhs = q_vc_unsq.expand(k_end - k_start, r_tot, n_in)
        x_k = _solve_schur(m_k, rhs)
        u_data[k_start:k_end] = q_cc_unsq - torch.matmul(q_cv_unsq, x_k)
    return Tensor(data=u_data, dims=(k_space, out_space, in_space))


def compose_gaussian_kernels(
    kernel_a: GaussianKernel, kernel_b: GaussianKernel
) -> GaussianKernel:
    r"""
    Exact vertical composition of two Gaussian kernels (``A`` followed by
    ``B``, corresponding to :math:`\tilde{U}_A(\mathbf{k}) \tilde{U}_B(\mathbf{k})`)
    with zero matrix inversions.
    """
    a_cc = _as_complex128_matrix(kernel_a.Q_cc, "kernel_a.Q_cc")
    a_cv = _as_complex128_matrix(kernel_a.Q_cv, "kernel_a.Q_cv")
    a_vc = _as_complex128_matrix(kernel_a.Q_vc, "kernel_a.Q_vc")
    a_vv = _as_complex128_matrix(kernel_a.Q_vv, "kernel_a.Q_vv")

    b_cc = _as_complex128_matrix(kernel_b.Q_cc, "kernel_b.Q_cc")
    b_cv = _as_complex128_matrix(kernel_b.Q_cv, "kernel_b.Q_cv")
    b_vc = _as_complex128_matrix(kernel_b.Q_vc, "kernel_b.Q_vc")
    b_vv = _as_complex128_matrix(kernel_b.Q_vv, "kernel_b.Q_vv")

    if a_cc.dims[1].dim != b_cc.dims[0].dim or not same_rays(
        a_cc.dims[1], b_cc.dims[0]
    ):
        raise ValueError(
            "Incompatible inner spaces for kernel composition: "
            f"{a_cc.dims[1]} vs {b_cc.dims[0]}."
        )

    device = a_cc.data.device
    r_a = int(a_vv.data.shape[0])
    r_b = int(b_vv.data.shape[0])

    if a_cc.dims[1] != b_cc.dims[0]:
        perm = permutation_order(b_cc.dims[0], a_cc.dims[1])
        perm_t = torch.tensor(perm, dtype=torch.long, device=b_cc.data.device)
        b_cc_data = b_cc.data.index_select(0, perm_t)
        b_cv_data = b_cv.data.index_select(0, perm_t)
    else:
        b_cc_data = b_cc.data
        b_cv_data = b_cv.data

    q_cc_data = a_cc.data @ b_cc_data
    q_cv_data = torch.cat([a_cv.data, a_cc.data @ b_cv_data], dim=1)
    q_vc_data = torch.cat([a_vc.data @ b_cc_data, b_vc.data], dim=0)

    top_right = a_vc.data @ b_cv_data
    bot_left = torch.zeros((r_b, r_a), dtype=torch.complex128, device=device)
    top = torch.cat([a_vv.data, top_right], dim=1)
    bot = torch.cat([bot_left, b_vv.data], dim=1)
    q_vv_data = torch.cat([top, bot], dim=0)

    out_space = a_cc.dims[0]
    in_space = b_cc.dims[1]
    virt_space = IndexSpace.linear(r_a + r_b)
    return GaussianKernel(
        Q_cc=Tensor(data=q_cc_data, dims=(out_space, in_space)),
        Q_cv=Tensor(data=q_cv_data, dims=(out_space, virt_space)),
        Q_vc=Tensor(data=q_vc_data, dims=(virt_space, in_space)),
        Q_vv=Tensor(data=q_vv_data, dims=(virt_space, virt_space)),
        bond_deltas=kernel_a.bond_deltas + kernel_b.bond_deltas,
        bond_ranks=kernel_a.bond_ranks + kernel_b.bond_ranks,
    )


def _parse_int_matrix(
    M_block: np.ndarray | Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray, int]:
    arr = np.asarray(M_block)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(
            f"M_block must be a non-empty square 2D integer matrix, got shape {arr.shape}."
        )
    if not np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.floating) and np.all(arr == np.rint(arr)):
            arr = arr.astype(np.int64)
        else:
            raise TypeError(f"M_block must contain integers, got dtype {arr.dtype}.")
    else:
        arr = arr.astype(np.int64)

    det_float = float(np.linalg.det(arr.astype(np.float64)))
    det_int = int(round(det_float))
    if det_int == 0 or not math.isclose(det_float, float(det_int), abs_tol=1e-9):
        raise ValueError("M_block must be an invertible integer matrix.")

    # Exact integer adjugate: M_adj = det(M) * M^{-1}.
    m_inv = np.linalg.inv(arr.astype(np.float64))
    m_adj = np.rint(det_int * m_inv).astype(np.int64)
    if not np.array_equal(arr @ m_adj, det_int * np.eye(arr.shape[0], dtype=np.int64)):
        raise ValueError("Failed to compute exact integer adjugate for M_block.")
    return arr, m_adj, det_int


def _default_subcell_offsets(
    m_block: np.ndarray, m_adj: np.ndarray, det_int: int
) -> tuple[tuple[int, ...], ...]:
    """
    Enumerate integer subcell offsets ``r`` with ``M^{-1} r in [0, 1)^D``,
    sorted lexicographically by ``M^{-1} r`` to match ``qten.bands.bandfold``.
    """
    d = m_block.shape[0]
    abs_det = abs(det_int)
    sgn = 1 if det_int > 0 else -1

    corners = np.array(list(product([0, 1], repeat=d)), dtype=np.int64)
    mapped = corners @ m_block.T
    mins = mapped.min(axis=0) - 1
    maxs = mapped.max(axis=0) + 1

    grids = [
        np.arange(int(mins[axis]), int(maxs[axis]) + 1, dtype=np.int64)
        for axis in range(d)
    ]
    mesh = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, d)
    scaled = (mesh @ m_adj.T) * sgn
    mask = np.all((scaled >= 0) & (scaled < abs_det), axis=1)
    selected = mesh[mask]
    selected_scaled = scaled[mask]
    if selected.shape[0] != abs_det:
        raise RuntimeError(
            f"Expected {abs_det} subcell offsets, found {selected.shape[0]}."
        )

    order = sorted(
        range(abs_det), key=lambda idx: tuple(int(v) for v in selected_scaled[idx])
    )
    return tuple(tuple(int(v) for v in selected[idx]) for idx in order)


def block_gaussian_kernel(
    kernel: GaussianKernel,
    M_block: np.ndarray | Sequence[Sequence[int]],
    *,
    subcell_offsets: Sequence[Sequence[int]] | None = None,
) -> GaussianKernel:
    r"""
    Pack :math:`N_{\text{sub}} = |\det M_{\text{block}}|` identical fine-lattice
    :class:`GaussianKernel` copies into a single coarse-cell kernel.

    Internal virtual bonds (:math:`\boldsymbol{\Delta} = \mathbf{0}`) are
    eliminated via a single exact Schur complement, while external virtual bonds
    (:math:`\boldsymbol{\Delta} \neq \mathbf{0}`) become the coarse-cell bonds.
    Subcell ordering and Fourier phase conventions match
    :func:`qten.bands.bandfold`.
    """
    q_cc = _as_complex128_matrix(kernel.Q_cc, "kernel.Q_cc")
    q_cv = _as_complex128_matrix(kernel.Q_cv, "kernel.Q_cv")
    q_vc = _as_complex128_matrix(kernel.Q_vc, "kernel.Q_vc")
    q_vv = _as_complex128_matrix(kernel.Q_vv, "kernel.Q_vv")

    m_block, m_adj, det_int = _parse_int_matrix(M_block)
    d = m_block.shape[0]
    abs_det = abs(det_int)
    sgn = 1 if det_int > 0 else -1

    if subcell_offsets is None:
        offsets = _default_subcell_offsets(m_block, m_adj, det_int)
    else:
        offsets = tuple(_normalize_delta(off) for off in subcell_offsets)
        if len(offsets) != abs_det:
            raise ValueError(f"Expected {abs_det} subcell_offsets, got {len(offsets)}.")
        for off in offsets:
            if len(off) != d:
                raise ValueError(
                    f"subcell_offsets entry {off} has length {len(off)}, expected {d}."
                )

    n_out, n_in = q_cc.data.shape
    r_tot = sum(kernel.bond_ranks)
    device = q_cc.data.device

    eye_sub = torch.eye(abs_det, dtype=torch.complex128, device=device)
    tilde_cc = torch.kron(eye_sub, q_cc.data)
    tilde_cv = torch.kron(eye_sub, q_cv.data)
    tilde_vc = torch.kron(eye_sub, q_vc.data)
    tilde_vv = torch.kron(eye_sub, q_vv.data)

    out_space = IndexSpace.linear(abs_det * n_out)
    in_space = IndexSpace.linear(abs_det * n_in)

    if r_tot == 0:
        virt_space = IndexSpace.linear(0)
        return GaussianKernel(
            Q_cc=Tensor(data=tilde_cc, dims=(out_space, in_space)),
            Q_cv=Tensor(data=tilde_cv, dims=(out_space, virt_space)),
            Q_vc=Tensor(data=tilde_vc, dims=(virt_space, in_space)),
            Q_vv=Tensor(data=tilde_vv, dims=(virt_space, virt_space)),
            bond_deltas=(),
            bond_ranks=(),
        )

    # Validate bond_deltas dimension.
    for delta in kernel.bond_deltas:
        if len(delta) != d:
            raise ValueError(
                f"bond_delta {delta} has length {len(delta)}, expected {d}."
            )

    # Build offset lookup by integer coset residue (M_adj @ r) mod |det|.
    offsets_arr = np.asarray(offsets, dtype=np.int64)
    offset_residues = (offsets_arr @ m_adj.T) % abs_det
    residue_to_subcell = {
        tuple(int(v) for v in offset_residues[a]): a for a in range(abs_det)
    }
    if len(residue_to_subcell) != abs_det:
        raise ValueError("subcell_offsets are not distinct modulo M_block Z^D.")

    # Compute bond offsets inside one fine kernel.
    bond_starts: list[int] = []
    pos = 0
    for r in kernel.bond_ranks:
        bond_starts.append(pos)
        pos += r

    # For each (b, bond_idx), decompose r_b + delta = M_block @ Delta + r_a.
    perm_src_idx: list[int] = []  # index a * r_tot + bond_offset + k
    int_indices: list[int] = []
    ext_groups: dict[tuple[int, ...], list[int]] = {}

    for b in range(abs_det):
        r_b = offsets_arr[b]
        for bond_idx, (delta, r_rank) in enumerate(
            zip(kernel.bond_deltas, kernel.bond_ranks)
        ):
            if r_rank == 0:
                continue
            v = r_b + np.asarray(delta, dtype=np.int64)
            v_res = tuple(int(x) for x in ((m_adj @ v) % abs_det))
            a = residue_to_subcell[v_res]
            r_a = offsets_arr[a]
            diff = v - r_a
            # Exact integer solve: M_block @ Delta = diff => Delta = (M_adj @ diff) // det_int
            delta_num = (m_adj @ diff) * sgn
            if not np.all(delta_num % abs_det == 0):
                raise RuntimeError("Internal integer lattice division failed.")
            coarse_delta = tuple(int(x) for x in (delta_num // abs_det))

            dst_base = b * r_tot + bond_starts[bond_idx]
            src_base = a * r_tot + bond_starts[bond_idx]
            for k_local in range(r_rank):
                perm_src_idx.append(src_base + k_local)
                dst_idx = dst_base + k_local
                if all(c == 0 for c in coarse_delta):
                    int_indices.append(dst_idx)
                else:
                    ext_groups.setdefault(coarse_delta, []).append(dst_idx)

    # Apply Pi^T on rows of tilde_vc and tilde_vv.
    perm_t = torch.as_tensor(perm_src_idx, dtype=torch.long, device=device)
    hat_vc = tilde_vc.index_select(0, perm_t)
    hat_vv = tilde_vv.index_select(0, perm_t)
    hat_cv = tilde_cv

    ext_deltas = tuple(ext_groups.keys())
    ext_ranks = tuple(len(ext_groups[k]) for k in ext_deltas)
    ext_indices = [idx for k in ext_deltas for idx in ext_groups[k]]

    int_t = torch.as_tensor(int_indices, dtype=torch.long, device=device)
    ext_t = torch.as_tensor(ext_indices, dtype=torch.long, device=device)

    if len(int_indices) == 0:
        q_cc_out = tilde_cc
        q_cv_out = hat_cv.index_select(1, ext_t)
        q_vc_out = hat_vc.index_select(0, ext_t)
        q_vv_out = hat_vv.index_select(0, ext_t).index_select(1, ext_t)
    else:
        cv_int = hat_cv.index_select(1, int_t)
        vc_int = hat_vc.index_select(0, int_t)
        vv_int_int = hat_vv.index_select(0, int_t).index_select(1, int_t)
        m_int = (
            torch.eye(len(int_indices), dtype=torch.complex128, device=device)
            + vv_int_int
        )

        m_int_inv_vc_int = torch.linalg.solve(m_int, vc_int)
        q_cc_out = tilde_cc - cv_int @ m_int_inv_vc_int

        if len(ext_indices) == 0:
            q_cv_out = torch.zeros(
                (abs_det * n_out, 0), dtype=torch.complex128, device=device
            )
            q_vc_out = torch.zeros(
                (0, abs_det * n_in), dtype=torch.complex128, device=device
            )
            q_vv_out = torch.zeros((0, 0), dtype=torch.complex128, device=device)
        else:
            cv_ext = hat_cv.index_select(1, ext_t)
            vc_ext = hat_vc.index_select(0, ext_t)
            vv_int_ext = hat_vv.index_select(0, int_t).index_select(1, ext_t)
            vv_ext_int = hat_vv.index_select(0, ext_t).index_select(1, int_t)
            vv_ext_ext = hat_vv.index_select(0, ext_t).index_select(1, ext_t)

            m_int_inv_vv_ie = torch.linalg.solve(m_int, vv_int_ext)
            q_cv_out = cv_ext - cv_int @ m_int_inv_vv_ie
            q_vc_out = vc_ext - vv_ext_int @ m_int_inv_vc_int
            q_vv_out = vv_ext_ext - vv_ext_int @ m_int_inv_vv_ie

    virt_space = IndexSpace.linear(len(ext_indices))
    return GaussianKernel(
        Q_cc=Tensor(data=q_cc_out, dims=(out_space, in_space)),
        Q_cv=Tensor(data=q_cv_out, dims=(out_space, virt_space)),
        Q_vc=Tensor(data=q_vc_out, dims=(virt_space, in_space)),
        Q_vv=Tensor(data=q_vv_out, dims=(virt_space, virt_space)),
        bond_deltas=ext_deltas,
        bond_ranks=ext_ranks,
    )


def gaussian_kernel_to_fock(kernel: GaussianKernel) -> dict[int, torch.Tensor]:
    r"""
    Convert a small :class:`GaussianKernel` into explicit :math:`U(1)`
    particle-number-conserving Fock-space blocks via Slater minors:

    .. math::
        \langle I | \hat{Q}_{\text{loc}} | J \rangle
        = \sigma_{\text{ferm}}(I, J) \det\big(Q_{\text{loc}}[I, J]\big),

    where :math:`Q_{\text{loc}} = \begin{pmatrix} Q_{cc} & Q_{cv} \\ Q_{vc} & Q_{vv} \end{pmatrix}`
    and basis states :math:`I, J` are ordered ascending :math:`k`-subsets of
    modes (for which :math:`\sigma_{\text{ferm}}(I, J) = +1`). Intended for
    small-system verification only.
    """
    q_cc = _as_complex128_matrix(kernel.Q_cc, "kernel.Q_cc")
    q_cv = _as_complex128_matrix(kernel.Q_cv, "kernel.Q_cv")
    q_vc = _as_complex128_matrix(kernel.Q_vc, "kernel.Q_vc")
    q_vv = _as_complex128_matrix(kernel.Q_vv, "kernel.Q_vv")

    top = torch.cat([q_cc.data, q_cv.data], dim=1)
    bot = torch.cat([q_vc.data, q_vv.data], dim=1)
    q_loc = torch.cat([top, bot], dim=0)

    n_rows, n_cols = q_loc.shape
    if n_rows != n_cols:
        raise ValueError(
            f"gaussian_kernel_to_fock requires square Q_loc, got {(n_rows, n_cols)}."
        )
    n_modes = n_rows
    device = q_loc.device

    blocks: dict[int, torch.Tensor] = {
        0: torch.ones((1, 1), dtype=torch.complex128, device=device)
    }
    if n_modes == 0:
        return blocks

    blocks[1] = q_loc.clone()
    for k in range(2, n_modes):
        combos = list(combinations(range(n_modes), k))
        idx = torch.tensor(combos, dtype=torch.long, device=device)  # (C, k)
        submats = q_loc[idx[:, None, :, None], idx[None, :, None, :]]  # (C, C, k, k)
        blocks[k] = torch.linalg.det(submats)
    if n_modes >= 2:
        blocks[n_modes] = torch.linalg.det(q_loc).reshape(1, 1)
    return blocks


def slater_fidelity(P_exact_k: Tensor, P_approx_k: Tensor) -> float:
    r"""
    Compute the exact many-body Slater determinant squared-overlap fidelity

    .. math::
        \mathcal{F} = |\langle \Psi_{\text{exact}} \mid \Psi_{\text{approx}} \rangle|^2
        = \prod_{\mathbf{k}}
        \det\big(I - P(\mathbf{k}) - \tilde{P}(\mathbf{k})
        + 2 P(\mathbf{k}) \tilde{P}(\mathbf{k})\big)

    for equal-rank Hermitian occupied-band projectors, evaluated via
    ``torch.linalg.slogdet`` to prevent overflow and underflow. Both inputs are
    aligned onto a common momentum and orbital symbolic basis before evaluation;
    non-finite entries raise ``ValueError``.
    """
    _require_complex128_tensor(P_exact_k, "P_exact_k")
    _require_complex128_tensor(P_approx_k, "P_approx_k")
    if P_exact_k.rank() != 3 or P_approx_k.rank() != 3:
        raise ValueError("P_exact_k and P_approx_k must be rank-3 Tensors.")
    require_finite_tensor(P_exact_k.data, "P_exact_k")
    require_finite_tensor(P_approx_k.data, "P_approx_k")

    p_ex_al, orb_dim, _ = _align_square_last_two(P_exact_k, "P_exact_k")
    p_ap_al, ap_row, _ = _align_square_last_two(P_approx_k, "P_approx_k")
    if p_ap_al.dims[0] is not p_ex_al.dims[0] and p_ap_al.dims[0] != p_ex_al.dims[0]:
        p_ap_al = p_ap_al.align(0, p_ex_al.dims[0])
    if isinstance(orb_dim, HilbertSpace) or isinstance(ap_row, HilbertSpace):
        if not same_rays(orb_dim, ap_row):
            raise ValueError(
                "P_exact_k and P_approx_k orbital spaces must span the same rays."
            )
    if p_ap_al.dims[1] is not orb_dim and p_ap_al.dims[1] != orb_dim:
        p_ap_al = p_ap_al.align(1, orb_dim)
    if p_ap_al.dims[2] is not orb_dim and p_ap_al.dims[2] != orb_dim:
        p_ap_al = p_ap_al.align(2, orb_dim)

    if p_ex_al.data.shape != p_ap_al.data.shape:
        raise ValueError(
            f"Shape mismatch: {tuple(p_ex_al.data.shape)} vs "
            f"{tuple(p_ap_al.data.shape)}."
        )

    n = p_ex_al.dims[-1].dim
    eye = torch.eye(n, dtype=torch.complex128, device=p_ex_al.data.device)
    p_ex = p_ex_al.data
    p_ap = p_ap_al.data.to(device=p_ex.device)
    m_k = eye - p_ex - p_ap + 2.0 * (p_ex @ p_ap)

    _sign, logabsdet = torch.linalg.slogdet(m_k)
    if bool(torch.isnan(logabsdet).any().item()):
        raise ValueError("slater_fidelity encountered NaN log-determinant.")
    if bool((logabsdet == float("-inf")).any().item()):
        return 0.0
    total_log = float(logabsdet.sum().item())
    if not math.isfinite(total_log):
        if total_log < 0.0:
            return 0.0
        raise ValueError(f"slater_fidelity overflowed (total_log={total_log!r}).")
    if total_log < -745.0:
        return 0.0
    return float(math.exp(total_log))
