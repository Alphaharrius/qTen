r"""
Fourier-transform helpers connecting finite real-space and momentum-space geometry.

This module provides the Fourier phase-factor machinery used to move between
discrete momentum points and finite real-space offsets in QTen. Its core role
is to build the finite Fourier kernel associated with a bounded lattice and to
package that kernel into
[`Tensor`][qten.linalg.tensors.Tensor] objects whose legs are labeled by the
repository's symbolic
[`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] and
[`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] objects.

Two related APIs are defined here:

- [`fourier_kernel`][qten.geometries.fourier.fourier_kernel] computes the raw
  phase matrix \(\exp(-\mathrm{i}\, k \cdot r)\) for momentum points and
  real-space offsets.
- [`fourier_transform`][qten.geometries.fourier.fourier_transform] lifts that
  kernel into a labeled `(K, B, R)` tensor that maps a region basis into a
  Bloch basis.
- [`region_restrict`][qten.geometries.fourier.region_restrict] rebuilds an
  existing Fourier-transform tensor on a different real-space region while
  preserving the momentum and Bloch-space structure.

The implementation follows the repository's reciprocal-lattice convention:
[`Momentum.to_vec()`][qten.geometries.spatials.Momentum.to_vec] already uses
Cartesian reciprocal coordinates containing the \(2\pi\) factor induced by
[`Lattice.dual`][qten.geometries.spatials.Lattice.dual]. As a result, the
Fourier phase is evaluated as
\(\exp(-\mathrm{i}\, k_{\mathrm{cart}}\cdot r_{\mathrm{cart}})\), which is
equivalent to \(\exp(-2\pi\mathrm{i}\,\kappa\cdot n)\) in fractional
direct/reciprocal coordinates. In code, the exponent is assembled from the
Cartesian arrays as `-1j * torch.matmul(ten_K, ten_R)`.

In matrix form, the sampled kernel has entries
\(K_{\alpha\beta} = \exp(-\mathrm{i}\, k_\alpha \cdot r_\beta)
= \exp(-2\pi\mathrm{i}\, \kappa_\alpha \cdot n_\beta)\).

Repository usage
----------------
This module sits at the junction of geometry and tensor assembly:

- Finite-region Hilbert spaces contribute the real-space offsets whose phases
  are sampled against a discrete
  [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace].
- Bloch-space labeling is recovered through
  [`mapping_matrix`][qten.linalg.tensors.mapping_matrix], allowing the raw
  Fourier kernel to be embedded into a tensor with explicit symbolic legs.
- Region-changing workflows can rebuild the rightmost real-space leg without
  modifying the momentum grid or Bloch labeling by calling
  [`region_restrict`][qten.geometries.fourier.region_restrict].

Notes
-----
The functions in this module assume a finite sampled momentum set and a finite
real-space region supplied by the surrounding geometry/symbolics layers. They
therefore implement the discrete Fourier transform conventions used by the
repository's bounded-lattice workflows rather than a continuum transform API.
"""

from dataclasses import dataclass
from ..utils.devices import Device
from typing import Dict, Sequence, Tuple, Union, overload, Optional, Literal
from typing import cast

from multimethod import multimethod

import math
import numpy as np
import torch
from ..precision import get_precision_config

from . import Momentum, Offset, ReciprocalLattice
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    U1Basis,
    region_hilbert,
    same_rays,
)
from ..linalg.tensors import Tensor
from ..linalg.tensors import mapping_matrix
from ..utils.collections_ext import matchby


def _bloch_key(state: U1Basis) -> Tuple[Offset, Tuple[object, ...]]:
    """
    Build a stable matching key for Bloch/region basis states.

    States are matched by wrapped real-space offset and all non-offset irreps,
    which avoids collisions when multiple internal DOFs (e.g. spin/orbital)
    share the same offset.
    """
    offset = state.irrep_of(Offset).fractional()
    internal = tuple(irrep for irrep in state.base if not isinstance(irrep, Offset))
    return offset, internal


def fourier_kernel(
    K: Union[MomentumSpace, Sequence[Momentum]],
    R: Tuple[Offset, ...],
    *,
    device: Optional[Device] = None,
) -> torch.Tensor:
    r"""
    Compute the raw discrete Fourier kernel for momentum points and offsets.

    `Momentum.to_vec()` uses the reciprocal basis, which already carries the
    \(2\pi\) convention via `Lattice.dual`, so the phase is computed as
    \(\exp(-\mathrm{i}\, k_{\mathrm{cart}}\cdot r_{\mathrm{cart}})\).
    Equivalently, in fractional coordinates this is
    \(\exp(-2\pi\mathrm{i}\,\kappa\cdot n)\).
    In code this is the `torch.exp` of `-1j * torch.matmul(ten_K, ten_R)`.

    The returned matrix is
    \(K_{\alpha\beta} = \exp(-\mathrm{i}\, k_\alpha \cdot r_\beta)\).

    Parameters
    ----------
    K : Tuple[Momentum, ...]
        Momentum points for the raw-kernel form
        [`fourier_kernel(K, R)`][qten.geometries.fourier.fourier_kernel].
    R : Tuple[Offset, ...]
        Real-space offsets for the raw-kernel form
        [`fourier_kernel(K, R)`][qten.geometries.fourier.fourier_kernel].

    Returns
    -------
    torch.Tensor
        Complex tensor of shape `(len(K), len(R))` with elements
        \(\exp(-\mathrm{i}\, k_{\mathrm{cart}}\cdot r_{\mathrm{cart}})\)
        (equivalently \(\exp(-2\pi\mathrm{i}\,\kappa\cdot n)\) in
        fractional coordinates).
    """
    precision = get_precision_config()
    torch_device = device.torch_device() if device is not None else None

    # Batch-extract K Cartesian coordinates via numpy matrix multiply
    # instead of per-element sympy to_vec calls. A MomentumSpace uses its
    # cached fractional coordinates.
    if isinstance(K, MomentumSpace) and K.dim == 0:
        K = ()
    if isinstance(K, MomentumSpace):
        reciprocal = K.extract(ReciprocalLattice)
        k_dim = reciprocal.dim
        k_basis_np = np.array(reciprocal.basis.evalf(), dtype=precision.np_float)
        k_frac = np.asarray(K.fractional_coords(), dtype=precision.np_float)
    else:
        reciprocal = K[0].space
        k_dim = reciprocal.dim
        k_basis_np = np.array(reciprocal.basis.evalf(), dtype=precision.np_float)
        k_frac = np.empty((len(K), k_dim), dtype=precision.np_float)
        for row, momentum in enumerate(K):
            rep = momentum.rep
            for axis in range(k_dim):
                k_frac[row, axis] = float(rep[axis, 0])
    ten_K = torch.from_numpy(np.ascontiguousarray(k_frac @ k_basis_np.T)).to(  # (K, d)
        device=torch_device
    )

    ten_R = torch.from_numpy(  # (d, R)
        np.stack(
            [
                np.array(
                    (r - r.fractional()).to_vec(np.ndarray), dtype=precision.np_float
                ).reshape(-1)
                for r in R
            ],
            axis=1,
        )
    ).to(device=torch_device)
    # `ten_K` is already in Cartesian reciprocal coordinates (includes 2π),
    # so multiplying by `2π` here would double count the phase.
    exponent = -1j * torch.matmul(ten_K, ten_R)  # (K, R)
    return torch.exp(exponent)  # (K, R)


def fourier_transform(
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    region_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> Tensor:
    """
    Build the labeled Fourier transform tensor for symbolic Hilbert spaces.

    This function is the high-level symbolic wrapper around
    [`fourier_kernel`][qten.geometries.fourier.fourier_kernel]. It enumerates
    momentum points from `k_space`, collects real-space offsets from
    `region_space`, evaluates the raw Fourier kernel, and maps region modes
    into `bloch_space` with
    [`mapping_matrix`][qten.linalg.tensors.mapping_matrix].

    Parameters
    ----------
    k_space : MomentumSpace
        Momentum space defining the k points.
    bloch_space : HilbertSpace
        Bloch space to map region modes into.
    region_space : HilbertSpace
        Real-space region defining offsets.

    Returns
    -------
    Tensor
        Tensor with data shape `(K, B, R)` and dims
        (k_space, bloch_space, region_space).

    See Also
    --------
    [`fourier_kernel`][qten.geometries.fourier.fourier_kernel]
        Low-level Fourier phase matrix used internally by this function.
    """
    R: Tuple[Offset, ...] = tuple(
        cast(U1Basis, el).irrep_of(Offset) for el in region_space.elements()
    )
    f = fourier_kernel(k_space, R, device=device)  # (K, R)

    region_to_bloch: Dict[U1Basis, U1Basis] = matchby(
        region_space,
        bloch_space,
        lambda psi: _bloch_key(cast(U1Basis, psi)),
    )

    map = mapping_matrix(
        region_space, bloch_space, region_to_bloch, device=device
    ).transpose(0, 1)  # (B, R)
    # (K, 1, R) * (1, B, R)
    f = f.to(map.data.device).unsqueeze(1) * map.data.unsqueeze(0)
    return Tensor(data=f, dims=(k_space, bloch_space, region_space))  # (K, B, R)


@dataclass(frozen=True)
class FourierApplyPlan:
    """Reusable sparse factorized forward Fourier transform plan.

    Encapsulates only the non-zero ``(K, nnz)`` weighted Fourier kernel and
    grouped Bloch orbital mappings so repeated applications on seed matrices
    avoid allocating the dense ``(K, B, R)`` transform tensor.
    """

    k_space: MomentumSpace
    bloch_space: HilbertSpace
    region_space: HilbertSpace
    w_phase: torch.Tensor
    b_idx: torch.Tensor
    r_idx: torch.Tensor
    groups: tuple[tuple[int, int, int], ...]

    def apply_matrix(
        self,
        mat: torch.Tensor,
        *,
        indices: torch.Tensor | slice | None = None,
        dtype: torch.dtype | None = None,
        chunk_k: int = 1024,
    ) -> torch.Tensor:
        """Apply the planned transform to a raw ``(R, M)`` matrix."""
        if mat.ndim != 2 or int(mat.shape[0]) != int(self.region_space.dim):
            raise ValueError(
                f"Expected matrix of shape ({self.region_space.dim}, M), got {tuple(mat.shape)}."
            )
        if isinstance(chunk_k, bool) or not isinstance(chunk_k, int) or chunk_k < 1:
            raise ValueError(f"chunk_k must be a positive integer, got {chunk_k!r}.")

        ph = self.w_phase if indices is None else self.w_phase[indices]
        out_dtype = dtype if dtype is not None else torch.result_type(ph, mat)
        n_k_sel = int(ph.shape[0])
        n_bloch = int(self.bloch_space.dim)
        n_col = int(mat.shape[1])

        if n_k_sel == 0 or n_bloch == 0 or n_col == 0 or self.r_idx.numel() == 0:
            return torch.zeros(
                (n_k_sel, n_bloch, n_col), dtype=out_dtype, device=ph.device
            )

        r_idx = (
            self.r_idx
            if mat.device == self.r_idx.device
            else self.r_idx.to(device=mat.device)
        )
        m_sel = mat[r_idx].to(device=ph.device, dtype=out_dtype)
        step = int(chunk_k)
        if n_col == 1:
            out_1 = torch.zeros((n_k_sel, n_bloch), dtype=out_dtype, device=ph.device)
            col_vec = m_sel[:, 0].unsqueeze(0)
            for st in range(0, n_k_sel, step):
                en = min(n_k_sel, st + step)
                ph_chunk = (
                    ph[st:en]
                    if ph.dtype == out_dtype
                    else ph[st:en].to(dtype=out_dtype)
                )
                out_1[st:en].index_add_(1, self.b_idx, ph_chunk * col_vec)
            return out_1.unsqueeze(-1)

        out = torch.zeros((n_k_sel, n_bloch, n_col), dtype=out_dtype, device=ph.device)
        for st in range(0, n_k_sel, step):
            en = min(n_k_sel, st + step)
            ph_chunk = (
                ph[st:en] if ph.dtype == out_dtype else ph[st:en].to(dtype=out_dtype)
            )
            for b_row, start, stop in self.groups:
                out[st:en, b_row, :] = torch.matmul(
                    ph_chunk[:, start:stop], m_sel[start:stop, :]
                )
        return out

    def apply(
        self,
        seeds: Tensor,
        *,
        indices: torch.Tensor | slice | None = None,
        dtype: torch.dtype | None = None,
        chunk_k: int = 1024,
    ) -> Tensor:
        """Apply this plan to rank-2 symbolic ``seeds`` on ``(region_space, col)``.

        When ``indices`` is provided, the returned leading axis is a linear
        ``IndexSpace`` and no longer retains the original ``MomentumSpace`` labels.
        """
        if seeds.rank() != 2:
            raise ValueError("seeds must be a rank-2 Tensor.")
        seed_region = seeds.dims[0]
        if not isinstance(seed_region, HilbertSpace):
            raise TypeError(
                "The first dimension of seeds must be a HilbertSpace, "
                f"got {type(seed_region).__name__}."
            )
        if seed_region is not self.region_space and seed_region != self.region_space:
            seeds = seeds.align(0, self.region_space)
        out = self.apply_matrix(
            seeds.data, indices=indices, dtype=dtype, chunk_k=chunk_k
        )
        k_dim: MomentumSpace | IndexSpace = (
            self.k_space if indices is None else IndexSpace.linear(int(out.shape[0]))
        )
        return Tensor(data=out, dims=(k_dim, self.bloch_space, seeds.dims[1]))


def prepare_fourier_apply(
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    region_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> FourierApplyPlan:
    """Precompute a sparse factorized :class:`FourierApplyPlan` for repeated calls."""
    if not isinstance(k_space, MomentumSpace):
        raise TypeError(
            f"k_space must be a MomentumSpace, got {type(k_space).__name__}."
        )
    if not isinstance(bloch_space, HilbertSpace):
        raise TypeError(
            f"bloch_space must be a HilbertSpace, got {type(bloch_space).__name__}."
        )
    if not isinstance(region_space, HilbertSpace):
        raise TypeError(
            f"region_space must be a HilbertSpace, got {type(region_space).__name__}."
        )

    precision = get_precision_config()
    torch_device = device.torch_device() if device is not None else None
    if int(region_space.dim) == 0:
        return FourierApplyPlan(
            k_space=k_space,
            bloch_space=bloch_space,
            region_space=region_space,
            w_phase=torch.zeros(
                (int(k_space.dim), 0),
                dtype=precision.torch_complex,
                device=torch_device,
            ),
            b_idx=torch.zeros((0,), dtype=torch.long, device=torch_device),
            r_idx=torch.zeros((0,), dtype=torch.long, device=torch_device),
            groups=(),
        )

    offsets: Tuple[Offset, ...] = tuple(
        cast(U1Basis, element).irrep_of(Offset) for element in region_space.elements()
    )
    phase = fourier_kernel(k_space, offsets, device=device)
    region_to_bloch: Dict[U1Basis, U1Basis] = matchby(
        region_space,
        bloch_space,
        lambda psi: _bloch_key(cast(U1Basis, psi)),
    )
    map_br = (
        mapping_matrix(region_space, bloch_space, region_to_bloch, device=device)
        .transpose(0, 1)
        .data.to(device=phase.device)
    )
    nz = torch.nonzero(map_br.abs() > 0, as_tuple=False)
    b_idx = nz[:, 0].contiguous()
    r_idx = nz[:, 1].contiguous()
    weights = map_br[b_idx, r_idx]
    w_phase = (phase[:, r_idx] * weights.unsqueeze(0)).contiguous()

    groups: list[tuple[int, int, int]] = []
    nnz = int(b_idx.numel())
    if nnz > 0:
        b_list = b_idx.tolist()
        start = 0
        cur_b = int(b_list[0])
        for pos, b_val in enumerate(b_list[1:], start=1):
            if int(b_val) != cur_b:
                groups.append((cur_b, start, pos))
                cur_b = int(b_val)
                start = pos
        groups.append((cur_b, start, nnz))

    return FourierApplyPlan(
        k_space=k_space,
        bloch_space=bloch_space,
        region_space=region_space,
        w_phase=w_phase,
        b_idx=b_idx,
        r_idx=r_idx,
        groups=tuple(groups),
    )


def fourier_apply(
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    seeds: Tensor,
    *,
    device: Optional[Device] = None,
    indices: torch.Tensor | slice | None = None,
    dtype: torch.dtype | None = None,
    chunk_k: int = 1024,
) -> Tensor:
    """Apply a Fourier transform to seed columns without a dense ``(K, B, R)`` tensor.

    ``fourier_transform(...) @ seeds`` multiplies a phase kernel by a mapping
    that sends each real-space orbital ``r`` to one Bloch orbital ``b(r)``.
    Almost every entry of that rank-3 tensor is zero. This routine builds a
    sparse factorized :class:`FourierApplyPlan` and accumulates each Bloch row
    in memory-bounded momentum chunks.

    Parameters
    ----------
    k_space : MomentumSpace
        Momentum samples. A regular mesh uses cached fractional coordinates.
    bloch_space : HilbertSpace
        Bloch orbitals that label the output rows.
    seeds : Tensor
        Rank-2 tensor with dims ``(region_space, column_space)``.
    device : Device or None, optional
        Target device for computing the transform.
    indices : torch.Tensor or slice or None, optional
        Optional subset of momentum indices along axis 0. When provided, the
        returned leading axis is a linear :class:`IndexSpace`.
    dtype : torch.dtype or None, optional
        Explicit output/accumulation dtype.
    chunk_k : int, default=1024
        Momentum chunk size controlling intermediate buffer size.

    Returns
    -------
    Tensor
        Rank-3 tensor with dims ``(k_dim, bloch_space, seeds.dims[1])``,
        equal to ``fourier_transform(k_space, bloch_space, region_space) @ seeds``
        (sliced by ``indices`` when provided).
    """
    if seeds.rank() != 2:
        raise ValueError("seeds must be a rank-2 Tensor.")
    region_space = seeds.dims[0]
    if not isinstance(region_space, HilbertSpace):
        raise TypeError(
            "The first dimension of seeds must be a HilbertSpace, "
            f"got {type(region_space).__name__}."
        )
    plan = prepare_fourier_apply(k_space, bloch_space, region_space, device=device)
    return plan.apply(seeds, indices=indices, dtype=dtype, chunk_k=chunk_k)


def _integer_cell(offset: Offset) -> np.ndarray:
    """Integer cell ``n`` in ``offset = n + offset.fractional()``."""
    delta = offset.rep - offset.fractional().rep
    return np.fromiter(
        (int(component) for component in delta),
        dtype=np.int64,
        count=int(delta.rows),
    )


def _offset_dimension(space: HilbertSpace) -> int:
    for state in space.elements():
        return int(cast(U1Basis, state).irrep_of(Offset).rep.rows)
    return 0


def region_bloch_map(
    bloch_space: HilbertSpace,
    region_space: HilbertSpace,
) -> tuple[np.ndarray, np.ndarray]:
    """Bloch row ``b(r)`` and integer cell ``n_r`` for each region orbital.

    ``n_r`` is the integer translation in ``r - r.fractional()``. An empty
    region returns arrays of shape ``(0,)`` and ``(0, D)``.
    """
    dimension = _offset_dimension(region_space)
    if dimension == 0:
        dimension = _offset_dimension(bloch_space)
    count = int(region_space.dim)
    bloch_idx = np.zeros((count,), dtype=np.int64)
    cells = np.zeros((count, dimension), dtype=np.int64)
    if count == 0:
        return bloch_idx, cells
    region_to_bloch: Dict[U1Basis, U1Basis] = matchby(
        region_space,
        bloch_space,
        lambda psi: _bloch_key(cast(U1Basis, psi)),
    )
    for row, state in enumerate(region_space.elements()):
        basis = cast(U1Basis, state)
        partner = region_to_bloch[basis]
        bloch_idx[row] = int(bloch_space.structure[partner])
        cells[row] = _integer_cell(basis.irrep_of(Offset))
    return bloch_idx, cells


def _diagonal_mesh_shape(k_space: MomentumSpace) -> tuple[int, ...] | None:
    """Positive diagonal PBC periods, or ``None`` when the mesh is not one."""
    try:
        reciprocal = k_space.extract(ReciprocalLattice)
        periods = reciprocal.diagonal_periods
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return None
    if periods is None or math.prod(periods) != int(k_space.dim):
        return None
    return periods


def _k_grid_slots(k_space: MomentumSpace, shape: tuple[int, ...]) -> np.ndarray | None:
    """Flat C-order index of each momentum, or ``None`` if ``k`` is off-grid."""
    fractional = np.asarray(k_space.fractional_coords(), dtype=np.float64)
    if fractional.ndim != 2 or fractional.shape != (int(k_space.dim), len(shape)):
        return None
    scaled = fractional * np.asarray(shape, dtype=np.float64)
    nearest = np.rint(scaled)
    if not np.allclose(scaled, nearest, rtol=0.0, atol=1e-6):
        return None
    slots = np.mod(nearest.astype(np.int64), np.asarray(shape, dtype=np.int64))
    linear = np.ravel_multi_index(
        tuple(slots[:, axis] for axis in range(len(shape))), shape
    )
    if int(np.unique(linear).size) != int(k_space.dim):
        return None
    return linear


class _RealSpaceOperatorCache(tuple):
    """2-tuple ``(transformed, shape)`` tagged with the aligned Bloch ``HilbertSpace``."""

    bloch_space: HilbertSpace

    def __new__(
        cls,
        transformed: torch.Tensor,
        shape: tuple[int, ...],
        *,
        bloch_space: HilbertSpace,
    ) -> "_RealSpaceOperatorCache":
        obj = super().__new__(cls, (transformed, shape))
        obj.bloch_space = bloch_space
        return obj


def real_space_operator(
    operator: Tensor,
) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """One ``ifftn`` of a Bloch operator on a positive diagonal PBC mesh.

    Aligns the column axis onto the row ``HilbertSpace`` before transforming.
    Returns ``(p_real, shape)`` with ``p_real`` shaped ``(*shape, B, B)`` in
    the row ``HilbertSpace`` ordering. A mesh that is not a regular diagonal
    grid, whose momenta are not the full set of grid points, or whose band axes
    do not span the same rays returns ``None``.
    """
    if operator.rank() != 3:
        return None
    k_space, row_space, column_space = operator.dims
    if not isinstance(k_space, MomentumSpace):
        return None
    if not isinstance(row_space, HilbertSpace) or not isinstance(
        column_space, HilbertSpace
    ):
        return None
    if not same_rays(row_space, column_space):
        return None
    shape = _diagonal_mesh_shape(k_space)
    if shape is None:
        return None
    linear = _k_grid_slots(k_space, shape)
    if linear is None:
        return None
    if column_space is not row_space and column_space != row_space:
        operator = operator.align(2, row_space)
    data = operator.data
    if int(data.shape[0]) != int(k_space.dim):
        return None
    if np.array_equal(linear, np.arange(int(k_space.dim))):
        grid = data.reshape(*shape, *data.shape[1:])
    else:
        flat = data.reshape(int(k_space.dim), *data.shape[1:])
        ordered = flat.new_empty(flat.shape)
        ordered.index_copy_(
            0, torch.as_tensor(linear, dtype=torch.long, device=flat.device), flat
        )
        grid = ordered.reshape(*shape, *flat.shape[1:])
    transformed = torch.fft.ifftn(grid, dim=tuple(range(len(shape))))
    return _RealSpaceOperatorCache(transformed, shape, bloch_space=row_space)


def _phase_matrix(
    k_space: MomentumSpace,
    region_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> torch.Tensor:
    offsets: Tuple[Offset, ...] = tuple(
        cast(U1Basis, element).irrep_of(Offset) for element in region_space.elements()
    )
    if not offsets:
        precision = get_precision_config()
        torch_device = device.torch_device() if device is not None else None
        return torch.zeros(
            (int(k_space.dim), 0), dtype=precision.torch_complex, device=torch_device
        )
    return fourier_kernel(k_space, offsets, device=device)


def fourier_sandwich(
    operator: Tensor,
    region_space: HilbertSpace,
    *,
    real_cache: tuple[torch.Tensor, tuple[int, ...]] | None = None,
) -> Tensor:
    """``(Rᴴ operator R).mean(dim=0)`` without a dense ``(K, B, R)`` tensor.

    Aligns ``operator.dims[2]`` onto ``operator.dims[1]`` (rejecting
    incompatible band spaces) before applying either the cached/fresh ``ifftn``
    fast path or the irregular-grid phase kernel fallback.
    """
    if operator.rank() != 3 or not isinstance(operator.dims[0], MomentumSpace):
        raise TypeError(
            "operator must have dims (MomentumSpace, HilbertSpace, HilbertSpace)."
        )
    bloch_space = operator.dims[1]
    col_space = operator.dims[2]
    if not isinstance(bloch_space, HilbertSpace):
        raise TypeError("operator.dims[1] must be a HilbertSpace.")
    if not isinstance(col_space, HilbertSpace):
        raise TypeError("operator.dims[2] must be a HilbertSpace.")
    if not same_rays(bloch_space, col_space):
        raise ValueError(
            "operator row and column HilbertSpaces must span the same rays."
        )
    k_space = operator.dims[0]
    col_was_misaligned = col_space is not bloch_space and col_space != bloch_space
    if col_was_misaligned:
        operator = operator.align(2, bloch_space)

    count = int(region_space.dim)
    cache_bloch_space = bloch_space
    cache: tuple[torch.Tensor, tuple[int, ...]] | None
    if real_cache is not None:
        if isinstance(real_cache, _RealSpaceOperatorCache):
            if not same_rays(real_cache.bloch_space, bloch_space):
                raise ValueError(
                    "real_cache HilbertSpace does not span the same rays as operator."
                )
            cache_bloch_space = real_cache.bloch_space
            cache = real_cache
        elif col_was_misaligned:
            # An untagged external (transformed, shape) tuple cannot certify
            # whether it was built before or after aligning mismatched columns;
            # recompute from the aligned operator instead of silently indexing
            # a stale column ordering.
            cache = real_space_operator(operator)
        else:
            transformed_ext, shape_ext = real_cache
            if tuple(transformed_ext.shape[: len(shape_ext)]) != tuple(shape_ext) or (
                tuple(transformed_ext.shape[len(shape_ext) :])
                != (int(bloch_space.dim), int(bloch_space.dim))
            ):
                raise ValueError(
                    "real_cache tensor shape does not match (shape, B, B)."
                )
            cache = real_cache
    else:
        cache = real_space_operator(operator)

    bloch_idx, cells = region_bloch_map(
        cache_bloch_space if cache is not None else bloch_space, region_space
    )
    if count == 0:
        values = operator.data.new_zeros((0, 0))
    elif cache is not None:
        transformed, shape = cache
        delta = np.mod(
            cells[:, None, :] - cells[None, :, :],
            np.asarray(shape, dtype=np.int64),
        )
        indexers = [
            torch.as_tensor(
                delta[..., axis], dtype=torch.long, device=transformed.device
            )
            for axis in range(len(shape))
        ]
        left = torch.as_tensor(bloch_idx, dtype=torch.long, device=transformed.device)
        indexers.append(left[:, None])
        indexers.append(left[None, :])
        values = transformed[tuple(indexers)]
    else:
        kernel = _phase_matrix(k_space, region_space, device=operator.device)
        rows = torch.as_tensor(bloch_idx, dtype=torch.long, device=operator.data.device)
        values = torch.zeros((count, count), dtype=kernel.dtype, device=kernel.device)
        for column in range(count):
            orbital = int(bloch_idx[column])
            picked = operator.data[:, :, orbital].index_select(1, rows)
            weight = kernel.conj() * kernel[:, column : column + 1]
            values[:, column] = (weight * picked.to(kernel.device)).mean(dim=0)
    return Tensor(data=values, dims=(region_space, region_space))


def fourier_restrict_columns(columns: Tensor, region_space: HilbertSpace) -> Tensor:
    """``Rᴴ columns`` by phasing the Bloch row ``b(r)``, with no ``(K, B, R)`` tensor."""
    if columns.rank() != 3 or not isinstance(columns.dims[0], MomentumSpace):
        raise TypeError(
            "columns must have dims (MomentumSpace, HilbertSpace, column space)."
        )
    bloch_space = columns.dims[1]
    if not isinstance(bloch_space, HilbertSpace):
        raise TypeError("columns.dims[1] must be a HilbertSpace.")
    k_space = columns.dims[0]
    bloch_idx, _cells = region_bloch_map(bloch_space, region_space)
    kernel = _phase_matrix(k_space, region_space, device=columns.device)
    rows = torch.as_tensor(bloch_idx, dtype=torch.long, device=columns.data.device)
    picked = columns.data.index_select(1, rows.to(columns.data.device))
    if picked.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        out_dtype = torch.complex64
    else:
        out_dtype = torch.complex128
    phase = kernel.conj().to(device=picked.device, dtype=out_dtype)
    data = phase.unsqueeze(-1) * picked.to(dtype=out_dtype)
    return Tensor(data=data, dims=(k_space, region_space, columns.dims[2]))


def region_transfer(
    src_region: HilbertSpace,
    dst_region: HilbertSpace,
    k_space: MomentumSpace,
    bloch_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> Tensor:
    """``(R_dstᴴ R_src).mean(dim=0)``, including periodic images of a large ball.

    On a diagonal mesh the entry is one when ``b`` matches and
    ``(n_dst - n_src)`` is a period of the mesh. Otherwise the same average is
    the phase-kernel product masked by ``b_dst == b_src``.
    """
    b_src, n_src = region_bloch_map(bloch_space, src_region)
    b_dst, n_dst = region_bloch_map(bloch_space, dst_region)
    shape = _diagonal_mesh_shape(k_space)
    slots = None if shape is None else _k_grid_slots(k_space, shape)
    precision = get_precision_config()
    torch_device = device.torch_device() if device is not None else None
    if shape is not None and slots is not None:
        delta = np.mod(
            n_dst[:, None, :] - n_src[None, :, :],
            np.asarray(shape, dtype=np.int64),
        )
        same_cell = np.all(delta == 0, axis=-1)
        same_orbital = b_dst[:, None] == b_src[None, :]
        mask = torch.as_tensor(same_cell & same_orbital, device=torch_device)
        values = torch.zeros(
            (int(dst_region.dim), int(src_region.dim)),
            dtype=precision.torch_complex,
            device=torch_device,
        )
        values[mask] = 1
    else:
        src_offsets = tuple(
            cast(U1Basis, element).irrep_of(Offset) for element in src_region.elements()
        )
        dst_offsets = tuple(
            cast(U1Basis, element).irrep_of(Offset) for element in dst_region.elements()
        )
        kernel_src = (
            fourier_kernel(k_space, src_offsets, device=device)
            if src_offsets
            else _phase_matrix(k_space, src_region, device=device)
        )
        kernel_dst = (
            fourier_kernel(k_space, dst_offsets, device=device)
            if dst_offsets
            else _phase_matrix(k_space, dst_region, device=device)
        )
        count = max(int(kernel_src.shape[0]), 1)
        values = kernel_dst.conj().transpose(0, 1) @ kernel_src
        values = values / count
        if b_dst.size and b_src.size:
            same_orbital = torch.as_tensor(
                b_dst[:, None] == b_src[None, :], device=values.device
            )
            values = values * same_orbital
    return Tensor(data=values, dims=(dst_region, src_region))


def _region_restrict_spaces(
    tensor: Tensor, side: Literal["left", "right"]
) -> tuple[MomentumSpace, HilbertSpace]:
    if tensor.rank() != 3:
        raise ValueError("region_restrict requires a rank-3 tensor.")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}.")

    leading_space = tensor.dims[0]
    if side == "left":
        bloch_space = tensor.dims[1]
        bloch_label = "second"
    else:
        bloch_space = tensor.dims[2]
        bloch_label = "third"

    if isinstance(leading_space, MomentumSpace):
        k_space = leading_space
    elif isinstance(leading_space, MomentumBlockSpace):
        k_space = leading_space.left() if side == "left" else leading_space.right()
    else:
        raise TypeError(
            "Expected first dim to be MomentumSpace or MomentumBlockSpace, "
            f"got {type(leading_space).__name__}"
        )
    if not isinstance(bloch_space, HilbertSpace):
        raise TypeError(
            f"Expected {bloch_label} dim to be HilbertSpace, got {type(bloch_space).__name__}"
        )
    return k_space, bloch_space


@overload
def region_restrict(
    tensor: Tensor,
    R: HilbertSpace,
    *,
    side: Literal["left", "right"] = "left",
    device: Optional[Device] = None,
) -> Tensor:
    """
    Rebuild a Fourier transform tensor on a different real-space region.

    Supported forms
    ---------------
    [`region_restrict(tensor, R)`][qten.geometries.fourier.region_restrict]
        Rebuild the Fourier transform tensor on the target real-space
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] `R`, reusing the momentum and Bloch spaces from
        `tensor`.

    [`region_restrict(tensor, region)`][qten.geometries.fourier.region_restrict]
        Accept a tuple of [`Offset`][qten.geometries.spatials.Offset] values, construct the corresponding real-
        space [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] via [`region_hilbert`][qten.symbolics.ops.region_hilbert], then rebuild the transform
        on that region.

    Parameters
    ----------
    tensor : Tensor
        Fourier transform tensor whose dims are expected to be
        `(MomentumSpace, HilbertSpace, HilbertSpace)` or a rank-3 block tensor
        whose leading dim is a
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace].
    R : HilbertSpace
        Target real-space region for the form
        [`region_restrict(tensor, R)`][qten.geometries.fourier.region_restrict].
    region : tuple[Offset, ...]
        Offsets defining the target real-space region for the form
        [`region_restrict(tensor, region)`][qten.geometries.fourier.region_restrict]. These are converted to a
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] via [`region_hilbert`][qten.symbolics.ops.region_hilbert] before rebuilding the transform.

    Returns
    -------
    Tensor
        Plain Fourier tensor with dims `(K, B, R)`, where `B` is the
        side-selected Hilbert space, `R` is either the provided Hilbert space
        or the Hilbert space generated from `region`, and `K` is either
        `tensor.dims[0]` or the unique left/right projection of a leading
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace].
    """
    ...


@overload
def region_restrict(
    tensor: Tensor,
    region: Tuple[Offset, ...],
    *,
    side: Literal["left", "right"] = "left",
    device: Optional[Device] = None,
) -> Tensor:
    """
    Rebuild a Fourier transform tensor on a region specified by offsets.

    This overload accepts a tuple of [`Offset`][qten.geometries.spatials.Offset]
    values, converts it into the matching real-space
    [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace], and then
    dispatches to the main [`region_restrict`][qten.geometries.fourier.region_restrict]
    implementation.
    """
    ...


@multimethod
def region_restrict(
    tensor: Tensor,
    R: HilbertSpace,
    *,
    side: Literal["left", "right"] = "left",
    device: Optional[Device] = None,
) -> Tensor:
    """
    Rebuild a Fourier transform tensor on a different real-space region.

    Supported forms
    ---------------
    [`region_restrict(tensor, R)`][qten.geometries.fourier.region_restrict]
        Rebuild the Fourier transform tensor on the target real-space
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] `R`,
        reusing the momentum and Bloch spaces from `tensor`.

    [`region_restrict(tensor, region)`][qten.geometries.fourier.region_restrict]
        Accept a tuple of
        [`Offset`][qten.geometries.spatials.Offset] values, construct the
        corresponding real-space
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] via
        [`region_hilbert`][qten.symbolics.ops.region_hilbert], then rebuild
        the transform on that region. Here `region` means the target finite
        real-space region written explicitly as an ordered tuple of offsets,
        for example `(r0, r1, r2)`, rather than as a preconstructed
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace].

    Parameters
    ----------
    tensor : Tensor
        Fourier transform tensor with dims
        `(MomentumSpace, HilbertSpace, HilbertSpace)`, or a rank-3 tensor whose
        leading dim is a
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace].
    R : HilbertSpace
        Target real-space region used as the new rightmost dimension for the
        form [`region_restrict(tensor, R)`][qten.geometries.fourier.region_restrict].
    side : Literal["left", "right"], optional
        Which Fourier-transform side to sample from `tensor`.
        `side="left"` uses `tensor.dims[1]`; `side="right"` uses
        `tensor.dims[2]`. If the leading dim is a
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace],
        the corresponding unique momentum projection is used:
        [`MomentumBlockSpace.left()`][qten.symbolics.state_space.MomentumBlockSpace.left]
        for `side="left"` and
        [`MomentumBlockSpace.right()`][qten.symbolics.state_space.MomentumBlockSpace.right]
        for `side="right"`. The default is `"left"`.
    device : Optional[Device], optional
        Device on which to construct the rebuilt transform.

    Returns
    -------
    Tensor
        Plain Fourier transform tensor with dims `(K, B, R)` where `B` is
        taken from the selected Hilbert leg of `tensor` and `K` is either the
        leading [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] or
        the side-selected unique projection of a leading
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace].

    Raises
    ------
    ValueError
        If `tensor` is not rank 3.
    TypeError
        If the side-selected dims of `tensor` are not
        `MomentumSpace`/`MomentumBlockSpace` and `HilbertSpace`,
        respectively.

    Notes
    -----
    The generated API docs for this module show overload signatures, but the
    prose is rendered from this public implementation docstring. The overload
    accepting a tuple of [`Offset`][qten.geometries.spatials.Offset] first
    converts that tuple into a
    [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] and then
    dispatches here. In that overload, `region` is the explicit tuple of
    target real-space offsets.

    When the input tensor has a leading
    [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace], this
    function still returns a plain Fourier
    [`Tensor`][qten.linalg.tensors.Tensor]. The block-pair axis is projected to
    a unique [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] using
    the side selected by `side`, which makes the result suitable for products
    such as `F @ MBT` or `MBT @ F.h(...)`.
    """
    K, B = _region_restrict_spaces(tensor, side)
    return fourier_transform(K, B, R, device=device)


@region_restrict.register
def _region_restrict_from_offsets(
    tensor: Tensor,
    region: Tuple[Offset, ...],
    *,
    side: Literal["left", "right"] = "left",
    device: Optional[Device] = None,
) -> Tensor:
    _, B = _region_restrict_spaces(tensor, side)
    R = region_hilbert(B, region)
    return region_restrict(tensor, R, side=side, device=device)
