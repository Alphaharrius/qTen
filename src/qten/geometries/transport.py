r"""
Quantum-geometry parallel-transport primitives for momentum-resolved spaces.

This module defines a shared transport abstraction for computing link overlaps,
gauge-invariant spreads, FHS Chern numbers, and quantum geometric tensors across
different Hilbert-space geometry conventions.

Bloch convention
----------------
Consistent with [`qten.geometries.fourier`][qten.geometries.fourier] and
[`qten.wannier`][qten.wannier], QTen uses the **Type-II (cell-periodic)** Bloch
basis where Hamiltonians are periodic across reciprocal lattice translations
\(H(k + G) = H(k)\) and the physical (Type-I) cell-periodic state is

\[
|u_{k,n}\rangle = V(k)^\dagger U_n(k),
\qquad
V(k) = \operatorname{diag}\!\left(e^{+i k \cdot r_\alpha}\right).
\]

Given an unwrapped Cartesian reciprocal displacement \(b\) from \(k\) to
\(k + b\), a transport operator \(T(k, b) : \mathcal{H}_{k+b} \to \mathcal{H}_k\)
defines the link overlap

\[
M(k, b) = U(k)^\dagger\, T(k, b)\, U(k + b).
\]

Concrete transports
-------------------
- [`PeriodicTransport`][qten.geometries.transport.PeriodicTransport]:
  \(T(k, b) = I\). Backward-compatible default (ignores intra-cell orbital
  positions).
- [`OrbitalEmbedding`][qten.geometries.transport.OrbitalEmbedding]:
  \(T(k, b) = \operatorname{diag}(e^{-i b \cdot r_\alpha})\). Encodes exact
  real-space orbital positions \(r_\alpha\) and satisfies the Type-II to
  Type-I Brillouin-zone boundary sewing identity when \(k_0 + b = k_1 + G\).
- [`ProjectedTransport`][qten.geometries.transport.ProjectedTransport]:
  \(T(k, b) = W(k)^\dagger\, T_{\mathrm{parent}}(k, b)\, W(k + b)\) for an
  isometry \(W(k)\) into a parent space carrying \(T_{\mathrm{parent}}\).
  Projected transports are generally **contractive and non-unitary**
  (\(T^\dagger T \preceq I\)); raw overlaps and singular values are preserved
  without automatic polar unitarization.

Note on coordinate wrapping
---------------------------
[`OrbitalEmbedding.from_space`][qten.geometries.transport.OrbitalEmbedding.from_space]
evaluates stored `Offset` coordinates without calling `.fractional()`. However,
an `Offset` attached to a finite `Lattice` is already wrapped modulo the
supercell boundary upon construction. To retain arbitrary unwrapped integer
translations beyond a finite supercell period, attach `Offset` objects to an
`AffineSpace` or pass Cartesian `positions` directly to `OrbitalEmbedding`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from .spatials import Offset, ReciprocalLattice

if TYPE_CHECKING:
    from ..linalg.tensors import Tensor
    from ..symbolics import (
        HilbertSpace,
        IndexSpace,
        MomentumBlockSpace,
        MomentumSpace,
        StateSpace,
    )


def _symbolics() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    from ..symbolics import (
        HilbertSpace,
        IndexSpace,
        MomentumBlockSpace,
        MomentumSpace,
        same_rays,
    )
    from ..symbolics.state_space import lazy_momentum_block, permutation_order

    return (
        HilbertSpace,
        IndexSpace,
        MomentumBlockSpace,
        MomentumSpace,
        same_rays,
        lazy_momentum_block,
        permutation_order,
    )


def _tensor_cls() -> Any:
    from ..linalg.tensors import Tensor

    return Tensor


def _freeze_float64(array: np.ndarray) -> np.ndarray:
    copy = np.array(array, dtype=np.float64, copy=True, order="C")
    copy.setflags(write=False)
    return copy


def _extract_momentum_mesh(
    k_axis: MomentumSpace | MomentumBlockSpace,
) -> tuple[np.ndarray, ReciprocalLattice]:
    """Return ``(fractional_coords, reciprocal_lattice)`` without materializing ``MomentumSpace``."""
    _hs, _ix, MomentumBlockSpace, MomentumSpace, _sr, lazy_momentum_block, _po = (
        _symbolics()
    )
    if isinstance(k_axis, MomentumSpace):
        return (
            np.asarray(k_axis.fractional_coords(), dtype=np.float64),
            k_axis.extract(ReciprocalLattice),
        )
    if isinstance(k_axis, MomentumBlockSpace):
        block = lazy_momentum_block(k_axis)
        if block is not None:
            left_recip = block.left_space.extract(ReciprocalLattice)
            if (
                block.left_space is not block.right_space
                and block.left_space != block.right_space
            ):
                right_recip = block.right_space.extract(ReciprocalLattice)
                same_mesh = (
                    left_recip.basis == right_recip.basis
                    and left_recip.lattice.boundaries == right_recip.lattice.boundaries
                    and int(block.left_space.dim) == int(block.right_space.dim)
                    and bool(
                        np.allclose(
                            np.asarray(
                                block.left_space.fractional_coords(), dtype=np.float64
                            ),
                            np.asarray(
                                block.right_space.fractional_coords(), dtype=np.float64
                            ),
                            atol=1e-12,
                        )
                    )
                )
                if not same_mesh:
                    raise ValueError(
                        "MomentumBlockSpace for transport must pair identical left and right momentum spaces."
                    )
            if not np.array_equal(block.left_idx, block.right_idx):
                raise ValueError(
                    "MomentumBlockSpace for transport must be diagonal in momentum (left_idx == right_idx)."
                )
            base = np.asarray(block.left_space.fractional_coords(), dtype=np.float64)
            rows = base[np.asarray(block.left_idx, dtype=np.int64)]
            return rows, left_recip
        elems = list(k_axis.elements())
        if not elems:
            raise ValueError("MomentumBlockSpace must not be empty.")
        left_list = []
        for pair in elems:
            k_left, k_right = pair
            if k_left != k_right:
                same_k = (
                    k_left.space.basis == k_right.space.basis
                    and k_left.space.lattice.boundaries
                    == k_right.space.lattice.boundaries
                    and k_left.rep == k_right.rep
                )
                if not same_k:
                    raise ValueError(
                        "MomentumBlockSpace for transport must be diagonal in momentum."
                    )
            left_list.append(k_left)
        recip = left_list[0].space
        coords = np.empty((len(left_list), recip.dim), dtype=np.float64)
        for row, momentum in enumerate(left_list):
            if momentum.space != recip:
                raise ValueError(
                    "MomentumBlockSpace mixes momenta from different reciprocal lattices."
                )
            for axis in range(recip.dim):
                coords[row, axis] = float(momentum.rep[axis, 0])
        return coords, recip
    raise TypeError(
        f"Expected MomentumSpace or MomentumBlockSpace, got {type(k_axis).__name__}."
    )


def _match_momentum_indices(
    target_k: MomentumSpace | MomentumBlockSpace,
    source_k: MomentumSpace | MomentumBlockSpace,
    *,
    tol: float = 1e-9,
) -> np.ndarray | None:
    """Return ``k_map`` with ``source_k[k_map[i]] == target_k[i]``, or ``None`` for identity."""
    if type(target_k) is type(source_k) and target_k == source_k:
        return None
    f_target, lat_target = _extract_momentum_mesh(target_k)
    f_source, lat_source = _extract_momentum_mesh(source_k)
    if lat_target != lat_source:
        raise ValueError(
            "Transport momentum space lives on a different reciprocal lattice."
        )
    if f_target.shape != f_source.shape:
        raise ValueError(
            f"Transport momentum grid shape {f_source.shape} does not match target shape {f_target.shape}."
        )
    w_target = np.mod(f_target, 1.0)
    w_source = np.mod(f_source, 1.0)
    diff_direct = w_target - w_source
    diff_direct = diff_direct - np.rint(diff_direct)
    if np.all(np.abs(diff_direct) <= tol):
        return None

    # Snap values within tol of 1.0 back to 0.0 before rounding to integer hash keys.
    def _quantize(rows: np.ndarray) -> np.ndarray:
        snapped = np.where(rows >= 1.0 - tol, 0.0, rows)
        snapped = np.where(snapped <= tol, 0.0, snapped)
        return np.mod(np.rint(snapped * 1e9).astype(np.int64), 1_000_000_000)

    q_source = _quantize(w_source)
    q_target = _quantize(w_target)
    lookup: dict[tuple[int, ...], int] = {}
    for idx, row in enumerate(q_source):
        key = tuple(int(v) for v in row)
        if key in lookup:
            raise ValueError(
                "Source momentum space contains duplicate wrapped momentum points."
            )
        lookup[key] = idx

    k_map = np.empty(f_target.shape[0], dtype=np.int64)
    for i, row in enumerate(q_target):
        key = tuple(int(v) for v in row)
        src_idx = lookup.get(key)
        if src_idx is None:
            raise ValueError(
                "Target momentum space contains a point absent from transport momentum space."
            )
        delta = w_target[i] - w_source[src_idx]
        delta = delta - np.rint(delta)
        if not np.all(np.abs(delta) <= tol):
            raise ValueError("Matched momentum points differ beyond tolerance.")
        k_map[i] = src_idx
    if np.array_equal(k_map, np.arange(k_map.shape[0], dtype=np.int64)):
        return None
    return k_map


def _validate_b_vectors(
    b_vectors: np.ndarray | torch.Tensor,
    *,
    expected_dim: int | None = None,
) -> tuple[np.ndarray | None, torch.Tensor | None]:
    """Validate unwrapped Cartesian reciprocal displacement vectors of shape ``(..., d)``."""
    if isinstance(b_vectors, torch.Tensor):
        if b_vectors.dtype == torch.bool or b_vectors.is_complex():
            raise TypeError(
                f"b_vectors must be a real floating/integer tensor, got {b_vectors.dtype}."
            )
        if b_vectors.ndim < 1:
            raise ValueError(
                f"b_vectors must have shape (..., d), got scalar shape {tuple(b_vectors.shape)}."
            )
        if expected_dim is not None and int(b_vectors.shape[-1]) != expected_dim:
            raise ValueError(
                f"b_vectors spatial dimension {int(b_vectors.shape[-1])} does not match "
                f"expected dimension {expected_dim}."
            )
        b_f64 = (
            b_vectors
            if b_vectors.dtype == torch.float64
            else b_vectors.to(dtype=torch.float64)
        )
        if not bool(torch.isfinite(b_f64).all().item()):
            raise ValueError("b_vectors must contain only finite values.")
        return None, b_f64

    arr = np.asarray(b_vectors)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr):
        raise TypeError(
            f"b_vectors must be real numeric values, got dtype {arr.dtype}."
        )
    arr_f64 = np.asarray(arr, dtype=np.float64)
    if arr_f64.ndim < 1:
        raise ValueError(
            f"b_vectors must have shape (..., d), got scalar shape {arr_f64.shape}."
        )
    if expected_dim is not None and int(arr_f64.shape[-1]) != expected_dim:
        raise ValueError(
            f"b_vectors spatial dimension {int(arr_f64.shape[-1])} does not match "
            f"expected dimension {expected_dim}."
        )
    if not bool(np.all(np.isfinite(arr_f64))):
        raise ValueError("b_vectors must contain only finite values.")
    return arr_f64, None


def _b_leading_shape(b_vectors: np.ndarray | torch.Tensor) -> tuple[int, ...]:
    if isinstance(b_vectors, torch.Tensor):
        return tuple(int(s) for s in b_vectors.shape[:-1])
    return tuple(int(s) for s in np.asarray(b_vectors).shape[:-1])


def _resolve_complex_dtype(base: torch.dtype) -> torch.dtype:
    if base.is_complex:
        return base
    if base in (torch.float16, torch.bfloat16, torch.float32):
        return torch.complex64
    return torch.complex128


def _b_is_nonzero(b_vectors: np.ndarray | torch.Tensor) -> bool:
    """Validate ``b_vectors`` and return whether any displacement component is nonzero."""
    b_np, b_t = _validate_b_vectors(b_vectors)
    if b_np is not None:
        return bool(np.any(b_np != 0.0))
    assert b_t is not None
    return bool((b_t != 0.0).any().item())


def _gather_k_nd(data: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather along axis 0 for an arbitrary-shape integer index tensor."""
    idx = indices.to(device=data.device, dtype=torch.long)
    flat = idx.reshape(-1)
    gathered = torch.index_select(data, 0, flat)
    return gathered.reshape(*idx.shape, *data.shape[1:])


def _resolve_high_level_endpoints(
    n_k: int,
    b_nonzero: bool,
    src_indices: torch.Tensor | None,
    dst_indices: torch.Tensor | None,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve and validate ``(src_indices, dst_indices)`` for full-tensor APIs."""
    if src_indices is None and dst_indices is None:
        if b_nonzero:
            raise ValueError(
                "Nonzero displacement b_vectors requires explicit endpoint indices "
                "(dst_indices, or both src_indices and dst_indices)."
            )
        all_k = torch.arange(n_k, dtype=torch.long, device=device)
        return all_k, all_k
    if src_indices is not None and dst_indices is None:
        raise ValueError(
            "dst_indices must be provided whenever src_indices is specified."
        )
    dst_t = _as_index_tensor(dst_indices, device=device, name="dst_indices")
    assert dst_t is not None
    if src_indices is None:
        if dst_t.ndim != 1 or int(dst_t.shape[0]) != n_k:
            raise ValueError(
                f"When src_indices is omitted, dst_indices must be 1D of length n_k={n_k}, "
                f"got shape {tuple(dst_t.shape)}."
            )
        src_t = torch.arange(n_k, dtype=torch.long, device=device)
    else:
        src_opt = _as_index_tensor(src_indices, device=device, name="src_indices")
        assert src_opt is not None
        src_t = src_opt
        if src_t.shape != dst_t.shape:
            raise ValueError(
                f"src_indices shape {tuple(src_t.shape)} does not match "
                f"dst_indices shape {tuple(dst_t.shape)}."
            )
    if src_t.numel() > 0:
        s_min, s_max = int(src_t.min().item()), int(src_t.max().item())
        d_min, d_max = int(dst_t.min().item()), int(dst_t.max().item())
        if s_min < 0 or s_max >= n_k:
            raise IndexError(
                f"src_indices out of range [0, {n_k}): min={s_min}, max={s_max}."
            )
        if d_min < 0 or d_max >= n_k:
            raise IndexError(
                f"dst_indices out of range [0, {n_k}): min={d_min}, max={d_max}."
            )
    return src_t, dst_t


def _validate_projected_endpoints(
    b_vectors: np.ndarray | torch.Tensor,
    src_indices: torch.Tensor | None,
    dst_indices: torch.Tensor | None,
) -> None:
    """Reject missing or mismatched endpoint indices on ProjectedTransport nonzero steps."""
    b_nonzero = _b_is_nonzero(b_vectors)
    if (src_indices is None) != (dst_indices is None):
        raise ValueError(
            "ProjectedTransport requires both src_indices and dst_indices when specifying endpoints."
        )
    if src_indices is None and dst_indices is None:
        if b_nonzero:
            raise ValueError(
                "ProjectedTransport requires explicit src_indices and dst_indices "
                "for nonzero displacement b_vectors."
            )
        return
    assert src_indices is not None and dst_indices is not None
    if src_indices.shape != dst_indices.shape:
        raise ValueError(
            f"src_indices shape {tuple(src_indices.shape)} does not match "
            f"dst_indices shape {tuple(dst_indices.shape)}."
        )


def _promote_work_dtype(
    *dtypes: torch.dtype,
    explicit: torch.dtype | None = None,
    require_complex: bool = False,
) -> torch.dtype:
    for dt in dtypes:
        if dt == torch.bool:
            raise TypeError("Boolean tensors are not supported by GeometryTransport.")
    any_complex = require_complex or any(dt.is_complex for dt in dtypes)
    if explicit is not None:
        if explicit == torch.bool:
            raise TypeError("Boolean tensors are not supported by GeometryTransport.")
        if not explicit.is_floating_point and not explicit.is_complex:
            raise TypeError(
                f"Explicit dtype must be floating or complex, got {explicit}."
            )
        if any_complex and not explicit.is_complex:
            raise TypeError(
                f"Explicit real dtype {explicit} cannot be used with complex inputs "
                "or complex transport (would discard imaginary parts)."
            )
        return explicit
    if not dtypes:
        return torch.complex128 if any_complex else torch.float64
    out = dtypes[0]
    for dt in dtypes[1:]:
        out = torch.promote_types(out, dt)
    if not out.is_floating_point and not out.is_complex:
        out = torch.complex128 if any_complex else torch.float64
    elif any_complex and not out.is_complex:
        out = _resolve_complex_dtype(out)
    return out


def _is_lossless_cast(src_dtype: torch.dtype, dst_dtype: torch.dtype) -> bool:
    """Return True if casting ``src_dtype -> dst_dtype`` cannot lower mantissa precision."""
    if src_dtype == dst_dtype:
        return True
    if src_dtype == torch.float16:
        return dst_dtype in (
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        )
    if src_dtype == torch.bfloat16:
        return dst_dtype in (
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        )
    if src_dtype == torch.float32:
        return dst_dtype in (torch.float64, torch.complex64, torch.complex128)
    if src_dtype == torch.float64:
        return dst_dtype == torch.complex128
    if src_dtype == torch.complex64:
        return dst_dtype == torch.complex128
    if src_dtype == torch.complex128:
        return False
    if src_dtype in (torch.int8, torch.uint8, torch.int16):
        return dst_dtype in (
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        )
    if src_dtype in (torch.int32, torch.int64):
        return dst_dtype in (torch.float64, torch.complex128)
    return False


def _as_index_tensor(
    indices: torch.Tensor | None,
    *,
    device: torch.device,
    name: str,
) -> torch.Tensor | None:
    if indices is None:
        return None
    if not isinstance(indices, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor or None, got {type(indices).__name__}."
        )
    if indices.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError(f"{name} must be an integer tensor, got {indices.dtype}.")
    return indices.to(device=device, dtype=torch.long)


class BoundGeometryTransport(ABC):
    """Geometry transport bound to a concrete momentum/orbital axis ordering.

    Created via :meth:`GeometryTransport.bind` so streaming loops can evaluate
    overlaps and operators repeatedly without repeating symbolic alignment checks.

    All tensor methods (``overlap``, ``apply_left``, ``transport_operator``)
    expect **pre-gathered** raw tensors: ``left`` must already be indexed at
    ``src_indices`` and ``right`` / ``operator_right`` must already be indexed
    at ``dst_indices``. For full symbolic tensors with automatic alignment and
    endpoint gathering, call the methods on :class:`GeometryTransport` directly.
    """

    @property
    @abstractmethod
    def source(self) -> "GeometryTransport":
        """Unbound :class:`GeometryTransport` that produced this binding."""

    @property
    def is_unitary(self) -> bool:
        return self.source.is_unitary

    @property
    def is_flat(self) -> bool:
        return self.source.is_flat

    @property
    def has_hilbert_space_lift(self) -> bool:
        return self.source.has_hilbert_space_lift

    @property
    def log_norm_bound(self) -> float | None:
        """Upper bound on ``log(||T(k, b)||_2)`` under the bound default dtype.

        For per-call ``dtype`` overrides (such as ``link_matrix(..., dtype=...)``),
        query :meth:`log_norm_bound_for` instead.
        """
        return self.source.log_norm_bound

    def log_norm_bound_for(self, dtype: torch.dtype | None = None) -> float | None:
        """Guaranteed upper bound on ``log(||T(k, b)||_2)`` when evaluated at ``dtype``."""
        return self.log_norm_bound

    @property
    def norm_slack(self) -> float | None:
        bound = self.log_norm_bound
        if bound is None:
            return None
        return math.expm1(bound)

    def norm_slack_for(self, dtype: torch.dtype | None = None) -> float | None:
        """Exact multiplicative norm slack ``exp(log_norm_bound_for(dtype)) - 1``."""
        bound = self.log_norm_bound_for(dtype)
        if bound is None:
            return None
        return math.expm1(bound)

    def _lift_to_root(
        self,
        frame: torch.Tensor,
        indices: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, "BoundGeometryTransport", torch.Tensor] | None:
        """Lift a pre-gathered frame into the root Hilbert space, if supported."""
        return None

    @property
    def requires_complex(self) -> bool:
        return self.source.requires_complex

    @abstractmethod
    def overlap(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``left^H @ T(k_src, b) @ right`` for pre-gathered raw tensors."""

    @abstractmethod
    def apply_left(
        self,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``T(k_src, b) @ right`` for a pre-gathered raw tensor."""

    @abstractmethod
    def transport_operator(
        self,
        operator_right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``T(k_src, b) @ operator_right @ T(k_src, b)^H`` for a pre-gathered operator."""

    @abstractmethod
    def link_matrix(
        self,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
        dim: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Materialize ``T(k_src, b)`` explicitly as a matrix tensor.

        When overriding ``dtype`` to a narrower precision than the bound default,
        check :meth:`log_norm_bound_for` for the norm bound valid at that ``dtype``.
        """


class GeometryTransport(ABC):
    r"""Abstract parallel transport :math:`T(k, b)` along reciprocal displacement :math:`b`."""

    @property
    @abstractmethod
    def is_unitary(self) -> bool:
        """Whether ``T(k, b)`` is guaranteed unitary for all ``(k, b)``."""

    @property
    @abstractmethod
    def is_flat(self) -> bool:
        """Whether ``T(k, b)`` is guaranteed to define a flat cocycle."""

    @property
    def has_hilbert_space_lift(self) -> bool:
        """Whether links admit a consistent lift into a shared flat Hilbert space.

        Defaults to ``False`` so custom user subclasses cannot implicitly claim
        joint Gram consistency required by triangle-loop QGT formulas.
        """
        return False

    @property
    def log_norm_bound(self) -> float | None:
        """Guaranteed upper bound on ``log(||T(k, b)||_2)``, or ``None`` if unverified.

        For :class:`ProjectedTransport`, PyTorch's tensor version counter detects
        standard in-place mutations on normal tensors, but cannot detect external
        shared-storage mutations (e.g., mutating a NumPy array backing
        ``torch.from_numpy``) or track inference tensors. Callers requiring strict
        singularity bounds should fall back to full singular-value checks when
        this property is ``None`` or re-validate before use.
        """
        return None

    @property
    def norm_slack(self) -> float | None:
        """Exact multiplicative norm slack ``exp(log_norm_bound) - 1``, or ``None``."""
        bound = self.log_norm_bound
        if bound is None:
            return None
        return math.expm1(bound)

    @property
    def requires_complex(self) -> bool:
        """Whether this transport introduces complex phases or complex isometries."""
        return False

    @property
    def _intrinsic_dtype(self) -> torch.dtype | None:
        """Promoted dtype intrinsic to transport parameters, if any."""
        return None

    @property
    def orbital_space(self) -> StateSpace[Any] | None:
        """Optional symbolic space on which the transport acts."""
        return None

    @abstractmethod
    def bind(
        self,
        k_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: StateSpace[Any],
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> BoundGeometryTransport:
        """Align this transport to ``(k_space, orbital_space)`` for repeated calls."""

    def overlap(
        self,
        left: Tensor[Any],
        right: Tensor[Any],
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``left^H @ T(k_src, b) @ right`` from full rank-3 labeled tensors.

        Automatically aligns ``right`` onto ``left``'s momentum and orbital axes
        and gathers ``left`` at ``src_indices`` and ``right`` at ``dst_indices``.
        For nonzero ``b_vectors``, explicit endpoint indices are required
        (either ``dst_indices`` for a full-mesh shift or both ``src_indices``
        and ``dst_indices``). Callers must ensure ``k_dst = k_src + b (mod G)``.
        """
        Tensor = _tensor_cls()
        _hs, _ix, MomentumBlockSpace, MomentumSpace, same_rays, _lmb, _po = _symbolics()
        if not isinstance(left, Tensor) or not isinstance(right, Tensor):
            raise TypeError(
                "overlap expects qten Tensor inputs; use bind() for raw torch.Tensor."
            )
        if left.rank() != 3 or right.rank() != 3:
            raise ValueError(
                f"overlap expects rank-3 tensors (k, orb, band), got ranks {left.rank()} and {right.rank()}."
            )
        if not isinstance(left.dims[0], (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                f"left dims[0] must be MomentumSpace or MomentumBlockSpace, got {type(left.dims[0]).__name__}."
            )
        if not isinstance(right.dims[0], (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                f"right dims[0] must be MomentumSpace or MomentumBlockSpace, got {type(right.dims[0]).__name__}."
            )
        if not same_rays(left.dims[1], right.dims[1]):
            raise ValueError(
                "left and right tensors must share the same orbital space rays."
            )
        if int(left.data.shape[0]) != int(right.data.shape[0]):
            raise ValueError(
                f"left and right momentum lengths differ ({left.data.shape[0]} vs {right.data.shape[0]})."
            )
        k_map_r = _match_momentum_indices(left.dims[0], right.dims[0])
        right_al = (
            right if right.dims[1] == left.dims[1] else right.align(1, left.dims[1])
        )
        b_nonzero = _b_is_nonzero(b_vectors)
        src_t, dst_t = _resolve_high_level_endpoints(
            int(left.data.shape[0]),
            b_nonzero,
            src_indices,
            dst_indices,
            device=left.data.device,
        )
        if k_map_r is None:
            dst_r = dst_t
        else:
            k_map_t = torch.from_numpy(np.array(k_map_r, dtype=np.int64, copy=True)).to(
                device=right_al.data.device
            )
            dst_r = k_map_t[dst_t.to(device=right_al.data.device)]
        left_g = _gather_k_nd(left.data, src_t)
        right_g = _gather_k_nd(right_al.data, dst_r)
        bound = self.bind(left.dims[0], left.dims[1], device=left.data.device)
        return bound.overlap(
            left_g,
            right_g,
            b_vectors,
            src_indices=src_t,
            dst_indices=dst_t,
        )

    def apply_left(
        self,
        right: Tensor[Any],
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``T(k_src, b) @ right`` from a full rank-3 labeled tensor.

        Gathers ``right`` at ``dst_indices`` before applying the bound transport.
        Callers must ensure ``k_dst = k_src + b (mod G)``.
        """
        Tensor = _tensor_cls()
        _hs, _ix, MomentumBlockSpace, MomentumSpace, _sr, _lmb, _po = _symbolics()
        if not isinstance(right, Tensor):
            raise TypeError(
                "apply_left expects a qten Tensor; use bind() for raw torch.Tensor."
            )
        if right.rank() != 3:
            raise ValueError(
                f"apply_left expects a rank-3 tensor (k, orb, band), got rank {right.rank()}."
            )
        if not isinstance(right.dims[0], (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                f"right dims[0] must be MomentumSpace or MomentumBlockSpace, got {type(right.dims[0]).__name__}."
            )
        b_nonzero = _b_is_nonzero(b_vectors)
        src_t, dst_t = _resolve_high_level_endpoints(
            int(right.data.shape[0]),
            b_nonzero,
            src_indices,
            dst_indices,
            device=right.data.device,
        )
        right_g = _gather_k_nd(right.data, dst_t)
        bound = self.bind(right.dims[0], right.dims[1], device=right.data.device)
        return bound.apply_left(
            right_g,
            b_vectors,
            src_indices=src_t,
            dst_indices=dst_t,
        )

    def transport_operator(
        self,
        operator_right: Tensor[Any],
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``T(k_src, b) @ operator_right @ T(k_src, b)^H`` from a full rank-3 operator.

        Gathers ``operator_right`` at ``dst_indices`` before applying the bound transport.
        Callers must ensure ``k_dst = k_src + b (mod G)``.
        """
        Tensor = _tensor_cls()
        _hs, _ix, MomentumBlockSpace, MomentumSpace, same_rays, _lmb, _po = _symbolics()
        if not isinstance(operator_right, Tensor):
            raise TypeError(
                "transport_operator expects a qten Tensor; use bind() for raw torch.Tensor."
            )
        if operator_right.rank() != 3:
            raise ValueError(
                f"transport_operator expects a rank-3 tensor (k, orb, orb), got rank {operator_right.rank()}."
            )
        if not isinstance(operator_right.dims[0], (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                "operator_right dims[0] must be MomentumSpace or MomentumBlockSpace, "
                f"got {type(operator_right.dims[0]).__name__}."
            )
        if not same_rays(operator_right.dims[1], operator_right.dims[2]):
            raise ValueError("operator_right must be square on its orbital space.")
        op_al = (
            operator_right
            if operator_right.dims[1] == operator_right.dims[2]
            else operator_right.align(2, operator_right.dims[1])
        )
        b_nonzero = _b_is_nonzero(b_vectors)
        src_t, dst_t = _resolve_high_level_endpoints(
            int(op_al.data.shape[0]),
            b_nonzero,
            src_indices,
            dst_indices,
            device=op_al.data.device,
        )
        op_g = _gather_k_nd(op_al.data, dst_t)
        bound = self.bind(op_al.dims[0], op_al.dims[1], device=op_al.data.device)
        return bound.transport_operator(
            op_g,
            b_vectors,
            src_indices=src_t,
            dst_indices=dst_t,
        )


class _BoundPeriodicTransport(BoundGeometryTransport):
    def __init__(
        self,
        source: "PeriodicTransport",
        *,
        orbital_dim: int,
        default_device: torch.device | None,
        default_dtype: torch.dtype | None,
    ) -> None:
        self._source = source
        self._orbital_dim = orbital_dim
        self._default_device = default_device
        self._default_dtype = default_dtype

    @property
    def source(self) -> "PeriodicTransport":
        return self._source

    def _lift_to_root(
        self,
        frame: torch.Tensor,
        indices: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, BoundGeometryTransport, torch.Tensor]:
        f_t = (
            frame
            if (frame.device == device and frame.dtype == dtype)
            else frame.to(device=device, dtype=dtype)
        )
        idx_t = (
            indices
            if (indices.device == device and indices.dtype == torch.long)
            else indices.to(device=device, dtype=torch.long)
        )
        return f_t, self, idx_t

    def overlap(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_b_vectors(b_vectors)
        dev = self._default_device or left.device
        dtype = _promote_work_dtype(
            left.dtype, right.dtype, explicit=self._default_dtype
        )
        l_t = (
            left
            if (left.device == dev and left.dtype == dtype)
            else left.to(device=dev, dtype=dtype)
        )
        r_t = (
            right
            if (right.device == dev and right.dtype == dtype)
            else right.to(device=dev, dtype=dtype)
        )
        return torch.matmul(l_t.mH, r_t)

    def apply_left(
        self,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_b_vectors(b_vectors)
        dev = self._default_device or right.device
        dtype = _promote_work_dtype(right.dtype, explicit=self._default_dtype)
        return (
            right
            if (right.device == dev and right.dtype == dtype)
            else right.to(device=dev, dtype=dtype)
        )

    def transport_operator(
        self,
        operator_right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_b_vectors(b_vectors)
        dev = self._default_device or operator_right.device
        dtype = _promote_work_dtype(operator_right.dtype, explicit=self._default_dtype)
        return (
            operator_right
            if (operator_right.device == dev and operator_right.dtype == dtype)
            else operator_right.to(device=dev, dtype=dtype)
        )

    def link_matrix(
        self,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
        dim: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        _validate_b_vectors(b_vectors)
        n_dim = self._orbital_dim if dim is None else int(dim)
        if n_dim < 1:
            raise ValueError(f"dim must be positive, got {n_dim}.")
        dev = device or self._default_device or torch.device("cpu")
        out_dtype = dtype or self._default_dtype or torch.complex128
        lead_shapes: list[tuple[int, ...]] = [_b_leading_shape(b_vectors)]
        if src_indices is not None:
            lead_shapes.append(tuple(int(s) for s in src_indices.shape))
        if dst_indices is not None:
            lead_shapes.append(tuple(int(s) for s in dst_indices.shape))
        lead = torch.broadcast_shapes(*lead_shapes)
        eye = torch.eye(n_dim, dtype=out_dtype, device=dev)
        if not lead:
            return eye
        return eye.expand(*lead, n_dim, n_dim).clone()


@dataclass(frozen=True)
class PeriodicTransport(GeometryTransport):
    """Trivial cell-periodic transport ``T(k, b) = I``."""

    _orbital_space: HilbertSpace | IndexSpace | None = field(default=None, repr=True)

    def __post_init__(self) -> None:
        HilbertSpace, IndexSpace, _mbs, _ms, _sr, _lmb, _po = _symbolics()
        if self._orbital_space is not None and not isinstance(
            self._orbital_space, (HilbertSpace, IndexSpace)
        ):
            raise TypeError(
                "PeriodicTransport orbital_space must be a HilbertSpace, IndexSpace, or None."
            )

    @property
    def is_unitary(self) -> bool:
        return True

    @property
    def is_flat(self) -> bool:
        return True

    @property
    def has_hilbert_space_lift(self) -> bool:
        return True

    @property
    def log_norm_bound(self) -> float:
        return 0.0

    @property
    def requires_complex(self) -> bool:
        return False

    @property
    def orbital_space(self) -> StateSpace[Any] | None:
        return self._orbital_space

    def bind(
        self,
        k_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: StateSpace[Any],
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> BoundGeometryTransport:
        HilbertSpace, IndexSpace, _mbs, _ms, same_rays, _lmb, _po = _symbolics()
        if not isinstance(orbital_space, (HilbertSpace, IndexSpace)):
            raise TypeError(
                f"PeriodicTransport requires a HilbertSpace or IndexSpace, got {type(orbital_space).__name__}."
            )
        if self._orbital_space is not None and not same_rays(
            self._orbital_space, orbital_space
        ):
            raise ValueError(
                "PeriodicTransport orbital_space does not match target orbital_space."
            )
        return _BoundPeriodicTransport(
            self,
            orbital_dim=int(orbital_space.dim),
            default_device=device,
            default_dtype=dtype,
        )


def _compute_phases_from_positions(
    positions: np.ndarray,
    b_vectors: np.ndarray | torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
    pos_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] | None = None,
) -> torch.Tensor:
    spatial_dim = int(positions.shape[1])
    b_np, b_t = _validate_b_vectors(b_vectors, expected_dim=spatial_dim)
    if b_np is not None:
        dot = b_np @ positions.T
        phases_np = np.exp(-1j * dot)
        out = torch.from_numpy(np.ascontiguousarray(phases_np))
        if out.device != device or out.dtype != dtype:
            out = out.to(device=device, dtype=dtype)
        return out
    assert b_t is not None
    b_dev = b_t if b_t.device == device else b_t.to(device=device)
    key = (device, torch.float64)
    if pos_cache is not None and key in pos_cache:
        pos_t = pos_cache[key]
    else:
        pos_t = torch.from_numpy(np.array(positions, dtype=np.float64, copy=True)).to(
            device=device, dtype=torch.float64
        )
        if pos_cache is not None:
            pos_cache[key] = pos_t
    dot_t = torch.matmul(b_dev, pos_t.T)
    phases_t = torch.exp(-1j * dot_t.to(dtype=torch.complex128))
    return phases_t if phases_t.dtype == dtype else phases_t.to(dtype=dtype)


class _BoundOrbitalEmbedding(BoundGeometryTransport):
    def __init__(
        self,
        source: "OrbitalEmbedding",
        positions: np.ndarray,
        *,
        default_device: torch.device | None,
        default_dtype: torch.dtype | None,
    ) -> None:
        self._source = source
        self._positions = positions
        self._default_device = default_device
        self._default_dtype = default_dtype
        self._pos_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    @property
    def source(self) -> "OrbitalEmbedding":
        return self._source

    def phases_numpy(self, b_vectors: np.ndarray) -> np.ndarray:
        b_np, _b_t = _validate_b_vectors(
            b_vectors, expected_dim=int(self._positions.shape[1])
        )
        assert b_np is not None
        return np.exp(-1j * (b_np @ self._positions.T))

    def _phases_for(
        self,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return _compute_phases_from_positions(
            self._positions,
            b_vectors,
            dtype=dtype,
            device=device,
            pos_cache=self._pos_cache,
        )

    def phases_for(
        self,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        dtype: torch.dtype = torch.complex128,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Evaluate aligned orbital phases ``exp(-i b · r_alpha)`` for ``b_vectors``."""
        dev = device or self._default_device or torch.device("cpu")
        out_dtype = _promote_work_dtype(explicit=dtype, require_complex=True)
        return self._phases_for(b_vectors, dtype=out_dtype, device=dev)

    def _lift_to_root(
        self,
        frame: torch.Tensor,
        indices: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, BoundGeometryTransport, torch.Tensor]:
        f_t = (
            frame
            if (frame.device == device and frame.dtype == dtype)
            else frame.to(device=device, dtype=dtype)
        )
        idx_t = (
            indices
            if (indices.device == device and indices.dtype == torch.long)
            else indices.to(device=device, dtype=torch.long)
        )
        return f_t, self, idx_t

    def overlap(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = self._default_device or left.device
        dtype = _promote_work_dtype(
            left.dtype,
            right.dtype,
            explicit=self._default_dtype,
            require_complex=True,
        )
        l_t = (
            left
            if (left.device == dev and left.dtype == dtype)
            else left.to(device=dev, dtype=dtype)
        )
        r_t = (
            right
            if (right.device == dev and right.dtype == dtype)
            else right.to(device=dev, dtype=dtype)
        )
        eb = self._phases_for(b_vectors, dtype=dtype, device=dev)
        return torch.matmul(l_t.mH, eb.unsqueeze(-1) * r_t)

    def apply_left(
        self,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = self._default_device or right.device
        dtype = _promote_work_dtype(
            right.dtype,
            explicit=self._default_dtype,
            require_complex=True,
        )
        r_t = (
            right
            if (right.device == dev and right.dtype == dtype)
            else right.to(device=dev, dtype=dtype)
        )
        eb = self._phases_for(b_vectors, dtype=dtype, device=dev)
        return eb.unsqueeze(-1) * r_t

    def transport_operator(
        self,
        operator_right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = self._default_device or operator_right.device
        dtype = _promote_work_dtype(
            operator_right.dtype,
            explicit=self._default_dtype,
            require_complex=True,
        )
        op_t = (
            operator_right
            if (operator_right.device == dev and operator_right.dtype == dtype)
            else operator_right.to(device=dev, dtype=dtype)
        )
        eb = self._phases_for(b_vectors, dtype=dtype, device=dev)
        return eb.unsqueeze(-1) * op_t * eb.conj().unsqueeze(-2)

    def link_matrix(
        self,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
        dim: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        n_orb = int(self._positions.shape[0])
        if dim is not None and int(dim) != n_orb:
            raise ValueError(
                f"OrbitalEmbedding has {n_orb} orbitals, cannot build link matrix of size {dim}."
            )
        dev = device or self._default_device or torch.device("cpu")
        out_dtype = _promote_work_dtype(
            explicit=dtype or self._default_dtype or torch.complex128,
            require_complex=True,
        )
        eb = self._phases_for(b_vectors, dtype=out_dtype, device=dev)
        lead_shapes: list[tuple[int, ...]] = [tuple(int(s) for s in eb.shape[:-1])]
        if src_indices is not None:
            lead_shapes.append(tuple(int(s) for s in src_indices.shape))
        if dst_indices is not None:
            lead_shapes.append(tuple(int(s) for s in dst_indices.shape))
        lead = torch.broadcast_shapes(*lead_shapes)
        if tuple(int(s) for s in eb.shape[:-1]) != lead:
            eb = eb.expand(*lead, n_orb)
        return torch.diag_embed(eb)


@dataclass(frozen=True)
class OrbitalEmbedding(GeometryTransport):
    r"""Diagonal orbital-position transport :math:`T(k, b) = \operatorname{diag}(e^{-i b \cdot r_\alpha})`.

    Parameters
    ----------
    positions : np.ndarray
        Real-space Cartesian orbital positions of shape ``(n_orb, d)``. Stored
        as a read-only ``float64`` copy.
    orbital_space : HilbertSpace | None, optional
        Symbolic orbital axis matching the rows of ``positions``. When supplied,
        :meth:`bind` automatically permutes positions if a target space carries
        the same rays in a different order.
    """

    positions: np.ndarray
    _orbital_space: HilbertSpace | None = field(default=None, repr=True)

    def __init__(
        self,
        positions: np.ndarray,
        *,
        orbital_space: HilbertSpace | None = None,
    ) -> None:
        raw = np.asarray(positions)
        if raw.dtype == np.bool_ or np.iscomplexobj(raw):
            raise TypeError(
                f"positions must be real numeric values, got dtype {raw.dtype}."
            )
        arr = _freeze_float64(raw)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(
                f"positions must be a non-empty 2D array (n_orb, d), got shape {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("positions must contain only finite values.")
        if orbital_space is not None:
            HilbertSpace, _ix, _mbs, _ms, _sr, _lmb, _po = _symbolics()
            if not isinstance(orbital_space, HilbertSpace):
                raise TypeError(
                    f"orbital_space must be a HilbertSpace or None, got {type(orbital_space).__name__}."
                )
            if int(orbital_space.dim) != int(arr.shape[0]):
                raise ValueError(
                    f"orbital_space dimension ({orbital_space.dim}) does not match "
                    f"positions row count ({arr.shape[0]})."
                )
        object.__setattr__(self, "positions", arr)
        object.__setattr__(self, "_orbital_space", orbital_space)

    @property
    def n_orbitals(self) -> int:
        return int(self.positions.shape[0])

    @property
    def spatial_dim(self) -> int:
        return int(self.positions.shape[1])

    @property
    def is_unitary(self) -> bool:
        return True

    @property
    def is_flat(self) -> bool:
        return True

    @property
    def has_hilbert_space_lift(self) -> bool:
        return True

    @property
    def log_norm_bound(self) -> float:
        return 0.0

    @property
    def requires_complex(self) -> bool:
        return True

    @property
    def orbital_space(self) -> HilbertSpace | None:
        return self._orbital_space

    @classmethod
    def from_space(
        cls,
        orbital_space: HilbertSpace,
        *,
        wrap_to_unit_cell: bool = False,
        missing: Literal["raise", "zero"] = "raise",
        spatial_dim: int | None = None,
    ) -> "OrbitalEmbedding":
        """Build an :class:`OrbitalEmbedding` from ``Offset`` irreps on ``orbital_space``.

        By default, ``missing="raise"`` forbids silent fallback to the origin and
        ``wrap_to_unit_cell=False`` preserves stored integer cell displacements
        (note that an `Offset` attached to a finite `Lattice` has already been
        wrapped modulo the supercell boundary at construction time).
        """
        HilbertSpace, _ix, _mbs, _ms, _sr, _lmb, _po = _symbolics()
        if not isinstance(orbital_space, HilbertSpace):
            raise TypeError(
                f"orbital_space must be a HilbertSpace, got {type(orbital_space).__name__}."
            )
        if orbital_space.dim < 1:
            raise ValueError("orbital_space must be non-empty.")
        if not isinstance(wrap_to_unit_cell, bool):
            raise TypeError(
                f"wrap_to_unit_cell must be a bool, got {wrap_to_unit_cell!r}."
            )
        if missing not in ("raise", "zero"):
            raise ValueError(f"missing must be 'raise' or 'zero', got {missing!r}.")
        if spatial_dim is not None and (
            isinstance(spatial_dim, bool)
            or not isinstance(spatial_dim, int)
            or spatial_dim < 1
        ):
            raise ValueError(
                f"spatial_dim must be a positive integer or None, got {spatial_dim!r}."
            )

        rows: list[np.ndarray | None] = []
        inferred_dim: int | None = spatial_dim
        for idx, state in enumerate(orbital_space.elements()):
            try:
                off = state.irrep_of(Offset)
            except (AttributeError, ValueError, KeyError, TypeError):
                if missing == "raise":
                    raise ValueError(
                        f"Basis state {idx} in orbital_space has no Offset irrep; "
                        "pass missing='zero' or an explicit OrbitalEmbedding(positions=...)."
                    ) from None
                rows.append(None)
                continue
            use_off = off.fractional() if wrap_to_unit_cell else off
            vec_mat = (use_off.space.basis @ use_off.rep).evalf()
            vec = np.array(vec_mat, dtype=np.float64).reshape(-1)
            if not bool(np.all(np.isfinite(vec))):
                raise ValueError(
                    f"Basis state {idx} has non-finite Offset Cartesian coordinates."
                )
            if inferred_dim is None:
                inferred_dim = int(vec.shape[0])
            elif int(vec.shape[0]) != inferred_dim:
                raise ValueError(
                    f"Inconsistent Offset spatial dimensions: expected {inferred_dim}, "
                    f"got {int(vec.shape[0])} at basis state {idx}."
                )
            rows.append(vec)

        if inferred_dim is None:
            raise ValueError(
                "Cannot infer spatial_dim because no basis state carries an Offset irrep; "
                "specify spatial_dim explicitly when using missing='zero'."
            )
        filled = np.stack(
            [
                np.zeros(inferred_dim, dtype=np.float64) if row is None else row
                for row in rows
            ],
            axis=0,
        )
        return cls(filled, orbital_space=orbital_space)

    def phases_numpy(self, b_vectors: np.ndarray) -> np.ndarray:
        """Evaluate ``exp(-i b · r_alpha)`` in ``complex128`` NumPy."""
        b_np, _b_t = _validate_b_vectors(b_vectors, expected_dim=self.spatial_dim)
        assert b_np is not None
        return np.exp(-1j * (b_np @ self.positions.T))

    def phases(
        self,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        dtype: torch.dtype = torch.complex128,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Evaluate ``exp(-i b · r_alpha)`` as a torch tensor of shape ``(..., n_orb)``."""
        dev = device or (
            b_vectors.device
            if isinstance(b_vectors, torch.Tensor)
            else torch.device("cpu")
        )
        out_dtype = _promote_work_dtype(dtype, require_complex=True)
        return _compute_phases_from_positions(
            self.positions, b_vectors, dtype=out_dtype, device=dev
        )

    def bind(
        self,
        k_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: StateSpace[Any],
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> _BoundOrbitalEmbedding:
        HilbertSpace, IndexSpace, _mbs, _ms, same_rays, _lmb, permutation_order = (
            _symbolics()
        )
        if not isinstance(orbital_space, (HilbertSpace, IndexSpace)):
            raise TypeError(
                f"OrbitalEmbedding requires a HilbertSpace or IndexSpace, got {type(orbital_space).__name__}."
            )
        if self._orbital_space is None:
            if int(orbital_space.dim) != self.n_orbitals:
                raise ValueError(
                    f"OrbitalEmbedding has {self.n_orbitals} orbitals, but target space "
                    f"has dimension {orbital_space.dim}."
                )
            positions = self.positions
        elif self._orbital_space == orbital_space:
            positions = self.positions
        elif same_rays(self._orbital_space, orbital_space):
            order = permutation_order(self._orbital_space, orbital_space)
            positions = _freeze_float64(self.positions[list(order)])
        else:
            raise ValueError(
                "OrbitalEmbedding orbital_space does not share the same rays as target orbital_space."
            )
        if dtype is not None:
            _promote_work_dtype(explicit=dtype, require_complex=self.requires_complex)
        return _BoundOrbitalEmbedding(
            self,
            positions,
            default_device=device,
            default_dtype=dtype,
        )


class _BoundProjectedTransport(BoundGeometryTransport):
    def __init__(
        self,
        source: "ProjectedTransport",
        parent_bound: BoundGeometryTransport,
        *,
        k_map: np.ndarray | None,
        orb_perm: tuple[int, ...] | None,
        default_device: torch.device | None,
        default_dtype: torch.dtype | None,
    ) -> None:
        self._source = source
        self._parent_bound = parent_bound
        self._k_map_np = k_map
        self._orb_perm = orb_perm
        self._default_device = default_device
        self._default_dtype = default_dtype
        self._k_map_cache: dict[torch.device, torch.Tensor] = {}
        self._orb_perm_cache: dict[torch.device, torch.Tensor] = {}

    @property
    def source(self) -> "ProjectedTransport":
        return self._source

    def log_norm_bound_for(self, dtype: torch.dtype | None = None) -> float | None:
        src = self._source
        if src._validated_version is None or torch.is_inference(src.isometry.data):
            return None
        if int(src.isometry.data._version) != src._validated_version:
            return None
        eff_dtype = self._default_dtype if dtype is None else dtype
        if eff_dtype is not None and not _is_lossless_cast(
            src.isometry.data.dtype, eff_dtype
        ):
            return None
        parent_bound = self._parent_bound.log_norm_bound_for(eff_dtype)
        if parent_bound is None:
            return None
        return parent_bound + math.log1p(float(src.orthonormality_tol))

    @property
    def log_norm_bound(self) -> float | None:
        return self.log_norm_bound_for(None)

    def _lift_to_root(
        self,
        frame: torch.Tensor,
        indices: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, BoundGeometryTransport, torch.Tensor] | None:
        w_sel, p_idx = self._gather_isometry(
            indices, device=device, dtype=dtype, name="indices"
        )
        assert p_idx is not None
        f_t = (
            frame
            if (frame.device == device and frame.dtype == dtype)
            else frame.to(device=device, dtype=dtype)
        )
        lifted = torch.matmul(w_sel, f_t)
        return self._parent_bound._lift_to_root(
            lifted, p_idx, device=device, dtype=dtype
        )

    def _k_map_on(self, device: torch.device) -> torch.Tensor | None:
        if self._k_map_np is None:
            return None
        cached = self._k_map_cache.get(device)
        if cached is None:
            cached = torch.from_numpy(
                np.array(self._k_map_np, dtype=np.int64, copy=True)
            ).to(device=device)
            self._k_map_cache[device] = cached
        return cached

    def _mapped_indices(
        self,
        indices: torch.Tensor | None,
        *,
        device: torch.device,
        name: str,
    ) -> torch.Tensor | None:
        idx = _as_index_tensor(indices, device=device, name=name)
        k_map = self._k_map_on(device)
        if idx is None:
            return k_map
        if k_map is None:
            return idx
        return k_map[idx]

    def _gather_isometry(
        self,
        indices: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        w_raw = self._source.isometry.data
        src_dev = w_raw.device
        parent_idx_src = self._mapped_indices(indices, device=src_dev, name=name)
        w_sel = w_raw if parent_idx_src is None else _gather_k_nd(w_raw, parent_idx_src)
        if self._orb_perm is not None:
            perm_t = self._orb_perm_cache.get(src_dev)
            if perm_t is None:
                perm_t = torch.tensor(self._orb_perm, dtype=torch.long, device=src_dev)
                self._orb_perm_cache[src_dev] = perm_t
            w_sel = torch.index_select(w_sel, -1, perm_t)
        if w_sel.device != device or w_sel.dtype != dtype:
            w_sel = w_sel.to(device=device, dtype=dtype)
        parent_idx = (
            parent_idx_src
            if (parent_idx_src is None or parent_idx_src.device == device)
            else parent_idx_src.to(device=device)
        )
        return w_sel, parent_idx

    def _work_dtype(
        self, *input_dtypes: torch.dtype, explicit: torch.dtype | None = None
    ) -> torch.dtype:
        intrinsic = self._source._intrinsic_dtype
        all_dtypes = (
            (*input_dtypes, self._source.isometry.data.dtype, intrinsic)
            if intrinsic is not None
            else (*input_dtypes, self._source.isometry.data.dtype)
        )
        return _promote_work_dtype(
            *all_dtypes,
            explicit=self._default_dtype if explicit is None else explicit,
            require_complex=self._source.requires_complex,
        )

    def overlap(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_projected_endpoints(b_vectors, src_indices, dst_indices)
        dev = self._default_device or left.device
        dtype = self._work_dtype(left.dtype, right.dtype)
        l_t = (
            left
            if (left.device == dev and left.dtype == dtype)
            else left.to(device=dev, dtype=dtype)
        )
        r_t = (
            right
            if (right.device == dev and right.dtype == dtype)
            else right.to(device=dev, dtype=dtype)
        )
        w_src, p_src = self._gather_isometry(
            src_indices, device=dev, dtype=dtype, name="src_indices"
        )
        w_dst, p_dst = self._gather_isometry(
            dst_indices, device=dev, dtype=dtype, name="dst_indices"
        )
        lifted_left = torch.matmul(w_src, l_t)
        lifted_right = torch.matmul(w_dst, r_t)
        return self._parent_bound.overlap(
            lifted_left,
            lifted_right,
            b_vectors,
            src_indices=p_src,
            dst_indices=p_dst,
        )

    def apply_left(
        self,
        right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_projected_endpoints(b_vectors, src_indices, dst_indices)
        dev = self._default_device or right.device
        dtype = self._work_dtype(right.dtype)
        r_t = (
            right
            if (right.device == dev and right.dtype == dtype)
            else right.to(device=dev, dtype=dtype)
        )
        w_src, p_src = self._gather_isometry(
            src_indices, device=dev, dtype=dtype, name="src_indices"
        )
        w_dst, p_dst = self._gather_isometry(
            dst_indices, device=dev, dtype=dtype, name="dst_indices"
        )
        lifted_right = torch.matmul(w_dst, r_t)
        transported = self._parent_bound.apply_left(
            lifted_right, b_vectors, src_indices=p_src, dst_indices=p_dst
        )
        if transported.dtype != w_src.dtype:
            out_dt = torch.promote_types(w_src.dtype, transported.dtype)
            w_src = w_src.to(dtype=out_dt)
            transported = transported.to(dtype=out_dt)
        return torch.matmul(w_src.mH, transported)

    def link_matrix(
        self,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
        dim: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        _validate_projected_endpoints(b_vectors, src_indices, dst_indices)
        n_child = int(self._source.isometry.data.shape[2])
        if dim is not None and int(dim) != n_child:
            raise ValueError(
                f"ProjectedTransport has child dimension {n_child}, cannot build link matrix of size {dim}."
            )
        dev = device or self._default_device or self._source.isometry.data.device
        out_dtype = self._work_dtype(explicit=dtype)
        parent_bound_eff = self._parent_bound
        if dtype is not None and out_dtype != self._default_dtype:
            (
                _hs,
                _ix,
                MomentumBlockSpace,
                MomentumSpace,
                _sr,
                _lmb,
                _po,
            ) = _symbolics()
            iso_k, iso_parent, _iso_child = self._source.isometry.dims
            if not isinstance(iso_k, (MomentumSpace, MomentumBlockSpace)):
                raise TypeError(
                    "isometry dims[0] must be MomentumSpace or MomentumBlockSpace, "
                    f"got {type(iso_k).__name__}."
                )
            parent_bound_eff = self._source.parent.bind(
                iso_k,
                iso_parent,
                device=dev,
                dtype=out_dtype,  # type: ignore[arg-type]
            )
        w_src, p_src = self._gather_isometry(
            src_indices, device=dev, dtype=out_dtype, name="src_indices"
        )
        w_dst, p_dst = self._gather_isometry(
            dst_indices, device=dev, dtype=out_dtype, name="dst_indices"
        )
        return parent_bound_eff.overlap(
            w_src, w_dst, b_vectors, src_indices=p_src, dst_indices=p_dst
        )

    def transport_operator(
        self,
        operator_right: torch.Tensor,
        b_vectors: np.ndarray | torch.Tensor,
        *,
        src_indices: torch.Tensor | None = None,
        dst_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_projected_endpoints(b_vectors, src_indices, dst_indices)
        dev = self._default_device or operator_right.device
        dtype = self._work_dtype(operator_right.dtype)
        op_t = (
            operator_right
            if (operator_right.device == dev and operator_right.dtype == dtype)
            else operator_right.to(device=dev, dtype=dtype)
        )
        t_mat = self.link_matrix(
            b_vectors,
            src_indices=src_indices,
            dst_indices=dst_indices,
            dtype=dtype,
            device=dev,
        )
        if t_mat.dtype != op_t.dtype:
            out_dt = torch.promote_types(t_mat.dtype, op_t.dtype)
            t_mat = t_mat.to(dtype=out_dt)
            op_t = op_t.to(dtype=out_dt)
        return torch.matmul(torch.matmul(t_mat, op_t), t_mat.mH)


@dataclass(frozen=True)
class ProjectedTransport(GeometryTransport):
    r"""Contractive projected transport :math:`T(k, b) = W(k)^\dagger T_{\mathrm{parent}}(k, b) W(k + b)`.

    ``parent`` is required (no implicit default) to prevent silently dropping
    parent-space geometry such as orbital embeddings. Nested projected
    transports are supported natively.

    Raw overlaps and singular values are always preserved without automatic
    polar unitarization. PyTorch's tensor version counter invalidates
    :attr:`log_norm_bound` on standard in-place mutations of ``isometry.data``;
    however, inference tensors do not track version counters (yielding
    ``log_norm_bound = None``), and external shared-storage mutations (such as
    mutating a NumPy array backing ``torch.from_numpy``) or direct replacement
    of ``isometry.data`` cannot be detected and are unsupported.
    """

    isometry: Tensor[Any]
    parent: GeometryTransport
    check_orthonormal: bool = True
    orthonormality_tol: float = 1e-6
    _validated_version: int | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        Tensor = _tensor_cls()
        HilbertSpace, IndexSpace, MomentumBlockSpace, MomentumSpace, _sr, _lmb, _po = (
            _symbolics()
        )
        if not isinstance(self.isometry, Tensor):
            raise TypeError(
                f"isometry must be a qten Tensor, got {type(self.isometry).__name__}."
            )
        if not isinstance(self.parent, GeometryTransport):
            raise TypeError(
                f"parent must be a GeometryTransport, got {type(self.parent).__name__}."
            )
        if not isinstance(self.check_orthonormal, bool):
            raise TypeError(
                f"check_orthonormal must be a bool, got {self.check_orthonormal!r}."
            )
        if (
            isinstance(self.orthonormality_tol, bool)
            or not isinstance(self.orthonormality_tol, (int, float))
            or not math.isfinite(float(self.orthonormality_tol))
            or float(self.orthonormality_tol) <= 0.0
        ):
            raise ValueError(
                f"orthonormality_tol must be positive and finite, got {self.orthonormality_tol!r}."
            )
        if self.isometry.rank() != 3:
            raise ValueError(
                f"isometry must be rank-3 (MomentumSpace, parent_space, child_space), "
                f"got rank {self.isometry.rank()}."
            )
        k_axis, parent_axis, child_axis = self.isometry.dims
        if not isinstance(k_axis, (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                "isometry dims[0] must be a MomentumSpace or MomentumBlockSpace, "
                f"got {type(k_axis).__name__}."
            )
        if not isinstance(parent_axis, (HilbertSpace, IndexSpace)):
            raise TypeError(
                "isometry dims[1] must be a HilbertSpace or IndexSpace, "
                f"got {type(parent_axis).__name__}."
            )
        if not isinstance(child_axis, (HilbertSpace, IndexSpace)):
            raise TypeError(
                "isometry dims[2] must be a HilbertSpace or IndexSpace, "
                f"got {type(child_axis).__name__}."
            )
        data = self.isometry.data
        if data.dtype == torch.bool:
            raise TypeError("ProjectedTransport does not support boolean isometries.")
        n_k, n_parent, n_child = (
            int(data.shape[0]),
            int(data.shape[1]),
            int(data.shape[2]),
        )
        if n_k == 0:
            raise ValueError("isometry momentum axis must be non-empty.")
        if not (0 < n_child <= n_parent):
            raise ValueError(
                f"isometry child dimension ({n_child}) must satisfy 0 < m <= n_parent ({n_parent})."
            )
        # Validate parent compatibility eagerly without allocating tensors.
        self.parent.bind(k_axis, parent_axis)

        validated_version: int | None = None
        if self.check_orthonormal:
            check_dtype = torch.complex128 if data.is_complex() else torch.float64
            ident = torch.eye(n_child, dtype=check_dtype, device=data.device)
            tol = float(self.orthonormality_tol)
            max_err = 0.0
            with torch.no_grad():
                for k0 in range(0, n_k, 1024):
                    blk = data[k0 : min(k0 + 1024, n_k)]
                    if blk.dtype != check_dtype:
                        blk = blk.to(dtype=check_dtype)
                    if not bool(torch.isfinite(blk).all().item()):
                        raise ValueError("isometry contains non-finite values.")
                    gram = torch.matmul(blk.mH, blk)
                    err = float(torch.linalg.matrix_norm(gram - ident).amax().item())
                    if not math.isfinite(err):
                        raise ValueError(
                            "isometry Gram matrix contains non-finite values."
                        )
                    if err > max_err:
                        max_err = err
            if max_err > tol:
                raise ValueError(
                    f"isometry columns are not orthonormal within tolerance {tol:.3e} "
                    f"(max ||W^H W - I||_F = {max_err:.3e})."
                )
            validated_version = None if torch.is_inference(data) else int(data._version)
        object.__setattr__(self, "_validated_version", validated_version)

    @property
    def is_unitary(self) -> bool:
        return False

    @property
    def is_flat(self) -> bool:
        return False

    @property
    def has_hilbert_space_lift(self) -> bool:
        return self.parent.has_hilbert_space_lift

    @property
    def log_norm_bound(self) -> float | None:
        if self._validated_version is None or torch.is_inference(self.isometry.data):
            return None
        if int(self.isometry.data._version) != self._validated_version:
            return None
        parent_bound = self.parent.log_norm_bound
        if parent_bound is None:
            return None
        return parent_bound + math.log1p(float(self.orthonormality_tol))

    @property
    def requires_complex(self) -> bool:
        return bool(self.isometry.data.is_complex()) or self.parent.requires_complex

    @property
    def _intrinsic_dtype(self) -> torch.dtype | None:
        parent_dt = self.parent._intrinsic_dtype
        iso_dt = self.isometry.data.dtype
        if parent_dt is None:
            return iso_dt
        return torch.promote_types(iso_dt, parent_dt)

    @property
    def orbital_space(self) -> StateSpace[Any]:
        return self.isometry.dims[2]

    def bind(
        self,
        k_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: StateSpace[Any],
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> _BoundProjectedTransport:
        (
            HilbertSpace,
            IndexSpace,
            MomentumBlockSpace,
            MomentumSpace,
            same_rays,
            _lmb,
            permutation_order,
        ) = _symbolics()
        iso_k, iso_parent, iso_child = self.isometry.dims
        if not isinstance(iso_k, (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                f"isometry dims[0] must be MomentumSpace or MomentumBlockSpace, got {type(iso_k).__name__}."
            )
        k_map = _match_momentum_indices(k_space, iso_k)
        if not isinstance(orbital_space, (HilbertSpace, IndexSpace)):
            raise TypeError(
                f"ProjectedTransport requires a HilbertSpace or IndexSpace, got {type(orbital_space).__name__}."
            )
        if iso_child == orbital_space:
            orb_perm: tuple[int, ...] | None = None
        elif type(iso_child) is type(orbital_space) and same_rays(
            iso_child, orbital_space
        ):
            order = permutation_order(iso_child, orbital_space)
            orb_perm = None if order == tuple(range(int(iso_child.dim))) else order
        else:
            raise ValueError(
                "ProjectedTransport child space does not match target orbital_space."
            )
        if dtype is not None:
            intrinsic = self._intrinsic_dtype
            _promote_work_dtype(
                *((intrinsic,) if intrinsic is not None else ()),
                explicit=dtype,
                require_complex=self.requires_complex,
            )
        parent_bound = self.parent.bind(iso_k, iso_parent, device=device, dtype=dtype)
        return _BoundProjectedTransport(
            self,
            parent_bound,
            k_map=k_map,
            orb_perm=orb_perm,
            default_device=device,
            default_dtype=dtype,
        )


TransportSpec = GeometryTransport | Literal["periodic", "orbital"] | None


def resolve_transport(
    transport: TransportSpec,
    orbital_space: HilbertSpace | None = None,
    *,
    default: Literal["periodic", "orbital"] = "periodic",
) -> GeometryTransport:
    """Resolve a transport specification into a concrete :class:`GeometryTransport`."""
    if default not in ("periodic", "orbital"):
        raise ValueError(f"default must be 'periodic' or 'orbital', got {default!r}.")
    if isinstance(transport, GeometryTransport):
        return transport
    spec = default if transport is None else transport
    if spec == "periodic":
        return PeriodicTransport()
    if spec == "orbital":
        HilbertSpace, _ix, _mbs, _ms, _sr, _lmb, _po = _symbolics()
        if not isinstance(orbital_space, HilbertSpace):
            raise TypeError(
                "transport='orbital' requires a HilbertSpace orbital_space."
            )
        return OrbitalEmbedding.from_space(orbital_space)
    raise ValueError(
        f"Unsupported transport specification {transport!r}; expected GeometryTransport, "
        "'periodic', 'orbital', or None."
    )


__all__ = [
    "BoundGeometryTransport",
    "GeometryTransport",
    "OrbitalEmbedding",
    "PeriodicTransport",
    "ProjectedTransport",
    "TransportSpec",
    "resolve_transport",
]
