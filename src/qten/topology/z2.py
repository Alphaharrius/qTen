r"""Two- and three-dimensional \(\mathbb{Z}_2\) invariants of time-reversal
invariant insulators.

A gapped 2-D occupied bundle with even filling carries one Kane--Mele index
\(\nu\). A gapped 3-D bundle carries four Fu--Kane indices
\((\nu_0; \nu_1\nu_2\nu_3)\). This module evaluates them from a rank-3
[`Tensor`][qten.linalg.tensors.Tensor] with dims
``(MomentumSpace, HilbertSpace, HilbertSpace)`` (or a
[`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace] of
diagonal \((k,k)\) blocks whose momenta form a complete 2-D or 3-D grid).

The input mesh is Fourier-interpolated to a tight-binding hopping tensor so
that time-reversal invariant momenta (TRIM) and Wilson-loop strings can be
sampled independently of whether those points sit on the original grid.

Core API
--------
- [`z2_indices`][qten.topology.z2_indices]
  Fu--Kane inversion parities at the \(2^d\) TRIM, hybrid-Wannier Wilson
  loops, or both.
- [`Z2ParityResult`][qten.topology.Z2ParityResult],
  [`Z2WilsonResult`][qten.topology.Z2WilsonResult],
  [`Z2CombinedResult`][qten.topology.Z2CombinedResult]
  Result mappings returned by ``method="parity"``, ``"wilson"``, and
  ``"both"``.

Mathematical convention
-----------------------
TRIM are the points \(\Gamma_i=n/2\) with \(n\in\{0,1\}^d\). At each TRIM
the occupied inversion eigenvalues \(\xi_n(\Gamma_i)=\pm 1\) come in
Kramers pairs. Their pair product is

\[
\delta(\Gamma_i)=\prod_{m=1}^{N_{\mathrm{occ}}/2}\xi_{2m}(\Gamma_i)
=(-1)^{N_-(\Gamma_i)/2},
\]

where \(N_-\) is the number of occupied negative parities. In two
dimensions the returned index satisfies
\((-1)^\nu=\prod_{i=1}^{4}\delta(\Gamma_i)\). In three dimensions

\[
(-1)^{\nu_0}=\prod_{i=1}^{8}\delta(\Gamma_i),
\qquad
(-1)^{\nu_j}=\prod_{\Gamma_i:\,k_j=\pi}\delta(\Gamma_i).
\]

Without inversion, hybrid Wannier charge centers give the same invariants.
Along a closed string at fixed \(k_\perp\),

\[
W(k_\perp)=\prod_\ell
\operatorname{polar}\!\left[
U^\dagger(k_\ell)\,e^{-2\pi i\,\tau\cdot\Delta k}\,U(k_{\ell+1})
\right],
\qquad
\bar{x}_n(k_\perp)=-\frac{\operatorname{Arg}\lambda_n(W)}{2\pi}\bmod 1,
\]

where \(U(k)\) holds occupied eigenvectors and \(\tau\) is the orbital
fractional offset. The plane invariant is the Soluyanov--Vanderbilt
largest-gap crossing count of those centers. In 2-D that single plane is
\(\nu\); the two loop orientations should agree. In 3-D each TRIM plane
\(k_j=0\) or \(k_j=\pi\) carries a 2-D invariant, and

\[
\nu_0=\nu(k_j=0)+\nu(k_j=\pi)\pmod{2},
\qquad
\nu_j=\nu(k_j=\pi).
\]

If the three 3-D axes disagree on \(\nu_0\), the majority vote is returned.

Fourier interpolation
---------------------
Sampled Bloch matrices are placed on the rectangular reciprocal quotient
and inverted with an FFT. Evaluation at fractional \(k\) is the
trigonometric polynomial

\[
H(k)=\sum_R t(R)\,e^{-2\pi i\,k\cdot R},
\qquad
t=\mathcal{F}^{-1}[H_{\mathrm{mesh}}].
\]

On an even axis the Nyquist coefficient is split evenly between
\(R=\pm N/2\), so the interpolant stays Hermitian and time-reversal
symmetric between grid points.

The same interpolant is used for an explicit inversion tensor. When
inversion is assembled from orbital offsets about a center \(c\),

\[
I_{\alpha\beta}(k)=(I_0)_{\alpha\beta}
\exp\bigl(-i[(r_\alpha-c)+(r_\beta-c)]\cdot k_{\mathrm{cart}}\bigr).
\]

The periodic cell must be diagonal in the primitive basis.

Numerical methods
-----------------
- ``method="parity"`` uses Fu--Kane products of inversion eigenvalues at the
  TRIM. It requires an inversion operator: either an explicit rank-3 tensor
  whose matrices are paired to \(H(k)\) by momentum labels, or orbital
  [`Offset`][qten.geometries.spatials.Offset] labels from which spatial
  inversion about ``inversion_center`` is assembled.
- ``method="wilson"`` tracks hybrid Wannier charge centers. It does not need
  inversion symmetry.
- ``method="auto"`` tries parity first and falls back to Wilson loops if
  inversion cannot be resolved.
- ``method="both"`` runs both constructions. Parity must succeed; the
  returned indices are the parity values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal, overload, TypedDict
import math
import warnings

import numpy as np
import sympy as sy
import torch
from sympy import ImmutableDenseMatrix

from ..geometries import Lattice, Momentum, Offset, PeriodicBoundary, ReciprocalLattice
from ..linalg._numerics import (
    div_real_scalar,
    max_component_abs,
    require_finite_tensor,
    validate_nonneg_finite,
)
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.tensors import Tensor
from ..phys import Spin, as_spin, contains_spin
from ..pointgroups import pointgroup
from ..pointgroups.elements import PointGroupElement, PointGroupOpr
from ..pointgroups.finite import FinitePointGroup
from ..pointgroups.ops import hilbert_repr, inversion_indicators
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    same_rays,
)


class Z2ParityTrimDiagnostics(TypedDict):
    r"""Inversion-parity diagnostics at one time-reversal invariant momentum.

    This mapping is one value in
    [`Z2ParityResult`][qten.topology.Z2ParityResult] ``"diagnostics"``.
    TRIM are labeled by bits \(n\in\{0,1\}^d\) with \(k=n/2\).

    Attributes
    ----------
    delta : int
        Fu--Kane pair-parity product \(\delta(\Gamma)=\pm 1\). Equal to
        \((-1)^{N_-/2}\), where \(N_-\) is the number of occupied negative
        inversion eigenvalues.
    parity_eigenvalues : Tensor
        Occupied inversion eigenvalues \(\xi_n(\Gamma)\) as a labeled
        [`Tensor`][qten.linalg.tensors.Tensor] with dims
        ``(IndexSpace(n_occupied),)`` and shape ``(n_occupied,)``.
    commutator_error : float
        Relative residual \(\|HI-IH\|/\|H\|\) at this TRIM. Large values mean
        the supplied or assembled inversion does not commute with \(H(\Gamma)\).
    direct_gap : float
        Occupied-to-empty direct gap at this TRIM. ``nan`` if the occupied
        count leaves no empty band.
    """

    delta: int
    parity_eigenvalues: Tensor
    commutator_error: float
    direct_gap: float


class Z2ParityResult(TypedDict):
    r"""Result of [`z2_indices(..., method="parity")`][qten.topology.z2_indices].

    Fu--Kane indices from inversion eigenvalues at the \(2^d\) TRIM. The
    runtime object is a plain ``dict``; keys below are required.

    Attributes
    ----------
    indices : tuple[int, ...]
        \(\mathbb{Z}_2\) indices as integers in \(\{0,1\}\). Length 1 in two
        dimensions, \((\nu,)\). Length 4 in three dimensions,
        \((\nu_0, \nu_1, \nu_2, \nu_3)\).
    method : {"parity"}
        Construction that produced ``indices``.
    parity_products : dict[tuple[int, ...], int]
        TRIM bit-tuple \(n\) to \(\delta(\Gamma_n)=\pm 1\). Each key has one
        ``0``/``1`` entry per spatial axis, with \(k_j=n_j/2\).
    diagnostics : dict[tuple[int, ...], Z2ParityTrimDiagnostics]
        Per-TRIM
        [`Z2ParityTrimDiagnostics`][qten.topology.Z2ParityTrimDiagnostics]
        with the same keys as ``parity_products``.
    direct_gap : float
        Minimum finite occupied-to-empty gap over the TRIM. ``nan`` if none
        of those gaps are finite.

    See Also
    --------
    [`z2_indices`][qten.topology.z2_indices]
        Public constructor of this mapping.
    """

    indices: tuple[int, ...]
    method: Literal["parity"]
    parity_products: dict[tuple[int, ...], int]
    diagnostics: dict[tuple[int, ...], Z2ParityTrimDiagnostics]
    direct_gap: float


class Z2WilsonPlaneResult(TypedDict):
    r"""Hybrid-Wannier data on one Wilson-loop plane.

    In two dimensions this is one loop orientation over the Brillouin zone.
    In three dimensions it is one TRIM plane \(k_{\mathrm{normal}}=0\) or
    \(1/2\).

    Attributes
    ----------
    z2 : int
        Plane \(\mathbb{Z}_2\) invariant in \(\{0,1\}\), from the
        Soluyanov--Vanderbilt largest-gap crossing count of the Wannier
        centers.
    wcc : Tensor
        Hybrid Wannier charge centers \(\bar x_n(k_\perp)\in[0,1)\) as a
        labeled [`Tensor`][qten.linalg.tensors.Tensor] with dims
        ``(IndexSpace(n_perp), IndexSpace(n_occupied))`` and shape
        ``(n_perp, n_occupied)``. The first axis follows ``sweep``.
    gap_pos : Tensor
        Largest-gap position on the Wannier circle at each sweep sample, as a
        labeled tensor with dims ``(IndexSpace(n_perp),)``.
    sweep : Tensor
        Fractional \(k_\perp\) samples from \(0\) to \(1/2\), labeled by the
        same ``IndexSpace(n_perp)`` as ``wcc`` and ``gap_pos``.
    min_gap : float
        Minimum occupied-to-empty direct gap along the Wilson strings on this
        plane. ``nan`` if no finite gap is available.
    kramers_resolved : bool
        Whether Wannier centers at the TRIM-plane endpoints pair into Kramers
        partners within ``kramers_tolerance``.
    """

    z2: int
    wcc: Tensor
    gap_pos: Tensor
    sweep: Tensor
    min_gap: float
    kramers_resolved: bool


class Z2WilsonResult(TypedDict):
    r"""Result of [`z2_indices(..., method="wilson")`][qten.topology.z2_indices].

    Hybrid-Wannier \(\mathbb{Z}_2\) indices. The runtime object is a plain
    ``dict``; keys below are required.

    Attributes
    ----------
    indices : tuple[int, ...]
        Same layout as
        [`Z2ParityResult.indices`][qten.topology.Z2ParityResult]: \((\nu,)\)
        in 2-D or \((\nu_0, \nu_1, \nu_2, \nu_3)\) in 3-D.
    method : {"wilson"}
        Construction that produced ``indices``.
    planes : dict[tuple[int, float], Z2WilsonPlaneResult]
        Plane-resolved hybrid-Wannier data. In 2-D the key is
        ``(loop_axis, 0.0)`` for each loop orientation. In 3-D the key is
        ``(normal, trim)`` with ``trim`` in ``{0.0, 0.5}``.
    axis_z2 : tuple[tuple[int, ...], ...]
        Per-axis plane invariants. In 2-D each entry is ``(ν,)`` for one loop
        orientation. In 3-D each entry is ``(ν(k_j=0), ν(k_j=π))``.
    min_gap : float
        Minimum ``min_gap`` over ``planes``. ``nan`` if none are finite.

    See Also
    --------
    [`Z2WilsonPlaneResult`][qten.topology.Z2WilsonPlaneResult]
        Value type stored in ``planes``.
    [`z2_indices`][qten.topology.z2_indices]
        Public constructor of this mapping.
    """

    indices: tuple[int, ...]
    method: Literal["wilson"]
    planes: dict[tuple[int, float], Z2WilsonPlaneResult]
    axis_z2: tuple[tuple[int, ...], ...]
    min_gap: float


class Z2CombinedResult(TypedDict):
    """Result of [`z2_indices(..., method="both")`][qten.topology.z2_indices].

    Both constructions are run. ``indices`` follows the Fu--Kane parity
    values; a mismatch with Wilson emits a `RuntimeWarning`.

    Attributes
    ----------
    indices : tuple[int, ...]
        Copy of ``parity["indices"]``.
    method : {"both"}
        Construction tag for this combined mapping.
    parity : Z2ParityResult
        Full Fu--Kane
        [`Z2ParityResult`][qten.topology.Z2ParityResult].
    wilson : Z2WilsonResult
        Full hybrid-Wannier
        [`Z2WilsonResult`][qten.topology.Z2WilsonResult].

    See Also
    --------
    [`z2_indices`][qten.topology.z2_indices]
        Public constructor of this mapping.
    """

    indices: tuple[int, ...]
    method: Literal["both"]
    parity: Z2ParityResult
    wilson: Z2WilsonResult


def _rep_key(rep: ImmutableDenseMatrix) -> tuple[sy.Expr, ...]:
    return tuple(sy.sympify(rep[i, 0]) for i in range(rep.rows))


def _bloch_momenta(bloch_hamiltonian: Tensor) -> tuple[Momentum, ...]:
    k_dim = bloch_hamiltonian.dims[0]
    if isinstance(k_dim, MomentumSpace):
        return tuple(k_dim.elements())
    if isinstance(k_dim, MomentumBlockSpace):
        momenta: list[Momentum] = []
        for left, right in k_dim.elements():
            if left != right:
                raise ValueError(
                    "Z2 requires a diagonal momentum-block Hamiltonian "
                    "(left and right momenta equal at every block)."
                )
            momenta.append(left)
        return tuple(momenta)
    raise TypeError(
        "The first dimension must be a MomentumSpace or MomentumBlockSpace."
    )


def _unravel_index(index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coords = [0] * len(shape)
    remainder = int(index)
    for i in range(len(shape) - 1, -1, -1):
        coords[i] = remainder % shape[i]
        remainder //= shape[i]
    return tuple(coords)


def _mesh_coordinates(
    bloch_hamiltonian: Tensor,
) -> tuple[np.ndarray, ReciprocalLattice]:
    """Fractional rows and their reciprocal lattice, without building every momentum."""
    space = bloch_hamiltonian.dims[0]
    if isinstance(space, MomentumSpace):
        return (
            np.asarray(space.fractional_coords(), dtype=np.float64),
            space.extract(ReciprocalLattice),
        )
    if isinstance(space, MomentumBlockSpace):
        from ..symbolics.state_space import lazy_momentum_block

        block = lazy_momentum_block(space)
        if block is not None and (
            block.left_space is block.right_space
            or block.left_space == block.right_space
        ):
            if np.array_equal(block.left_idx, block.right_idx):
                base = np.asarray(
                    block.left_space.fractional_coords(), dtype=np.float64
                )
                return (
                    base[np.asarray(block.left_idx, dtype=np.int64)],
                    block.left_space.extract(ReciprocalLattice),
                )
    momenta = _bloch_momenta(bloch_hamiltonian)
    if not momenta:
        raise ValueError("The momentum grid must not be empty.")
    dimension = int(momenta[0].rep.rows)
    coords = np.empty((len(momenta), dimension), dtype=np.float64)
    for row, momentum in enumerate(momenta):
        for axis in range(dimension):
            coords[row, axis] = float(momentum.rep[axis, 0])
    reciprocal = momenta[0].space
    if not isinstance(reciprocal, ReciprocalLattice):
        raise TypeError("Momentum points must belong to a ReciprocalLattice.")
    return coords, reciprocal


def _diagonal_integer_rows(
    coords: np.ndarray, direct_boundary: PeriodicBoundary
) -> np.ndarray | None:
    """Integer cell of each fractional momentum when the boundary is diagonal."""
    basis = direct_boundary.basis
    if not basis.is_diagonal() or coords.ndim != 2 or coords.shape[1] != basis.rows:
        return None
    periods = np.array(
        [int(basis[axis, axis]) for axis in range(basis.rows)], dtype=np.float64
    )
    if np.any(periods <= 0):
        return None
    scaled = coords * periods
    nearest = np.rint(scaled)
    if not np.allclose(scaled, nearest, rtol=0.0, atol=1e-6):
        return None
    return np.mod(nearest, periods).astype(np.int64)


def _scatter_integer_rows(
    data: torch.Tensor, rows: np.ndarray, grid_shape: tuple[int, ...]
) -> torch.Tensor:
    """Place Bloch matrices on the C-order reciprocal grid."""
    n_k = math.prod(grid_shape)
    if rows.shape != (n_k, len(grid_shape)):
        raise ValueError(
            f"Found {rows.shape[0]} momenta, but the lattice shape is {grid_shape}."
        )
    flat = np.ravel_multi_index(np.ascontiguousarray(rows.T), grid_shape)
    if int(np.unique(flat).size) != n_k:
        raise ValueError("Momentum points do not form a complete reciprocal grid.")
    grid = data.new_zeros((*grid_shape, data.shape[-2], data.shape[-1]))
    grid.reshape(n_k, data.shape[-2], data.shape[-1])[
        torch.as_tensor(flat, dtype=torch.long, device=data.device)
    ] = data
    return grid


def _scatter_to_grid(
    data: torch.Tensor,
    momenta: Sequence[Momentum],
    *,
    direct_boundary: PeriodicBoundary,
    dual_boundary: PeriodicBoundary,
    grid_shape: tuple[int, ...],
    canonical_position: dict[tuple[sy.Expr, ...], int],
) -> torch.Tensor:
    """Place Bloch matrices onto the rectangular FFT grid by momentum labels."""
    n_k = math.prod(grid_shape)
    if len(momenta) != n_k:
        raise ValueError(
            f"Found {len(momenta)} momenta, but the lattice shape is {grid_shape}."
        )
    grid = data.new_zeros((*grid_shape, data.shape[-2], data.shape[-1]))
    seen: set[tuple[int, ...]] = set()
    for sector, momentum in enumerate(momenta):
        integer_rep = ImmutableDenseMatrix(direct_boundary.basis.T @ momentum.rep)
        if any(not sy.sympify(value).is_integer for value in integer_rep):
            raise ValueError(
                "Momentum grid contains a point outside the reciprocal quotient."
            )
        key = _rep_key(dual_boundary.wrap(integer_rep))
        if key not in canonical_position:
            raise ValueError(
                f"Duplicate or incomplete momentum quotient representative {key}."
            )
        index = _unravel_index(canonical_position[key], grid_shape)
        if index in seen:
            raise ValueError(f"Duplicate momentum grid point {index}.")
        seen.add(index)
        grid[index] = data[sector]
    if len(seen) != n_k:
        raise ValueError("Momentum points do not form a complete reciprocal grid.")
    return grid


def _fourier_interpolate(
    hoppings: torch.Tensor,
    k_frac: torch.Tensor | Sequence[float],
    r_axes: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    dim = len(r_axes)
    real_dtype = hoppings.real.dtype
    k_frac = torch.as_tensor(k_frac, device=hoppings.device, dtype=real_dtype)
    batched = k_frac.ndim == 2
    if not batched:
        k_frac = k_frac[None, :]
    if k_frac.shape[-1] != dim:
        raise ValueError(f"k_frac must have {dim} components.")
    phase = hoppings.new_tensor(-2j * math.pi)
    letters = "xyz"[:dim]
    spatial = "".join(letters)
    phase_ids = ",".join(f"k{axis}" for axis in letters)
    phases = [
        torch.exp(phase * k_frac[:, i, None] * r_axes[i][None, :]) for i in range(dim)
    ]
    values = torch.einsum(f"{spatial}ab,{phase_ids}->kab", hoppings, *phases)
    return values if batched else values[0]


def _split_nyquist(
    hoppings: torch.Tensor, grid_shape: tuple[int, ...]
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    r"""Return hoppings and their R axes with each even Nyquist slice split.

    `fftfreq` puts the whole \(R=N/2\) coefficient at \(-N/2\), which breaks
    Hermiticity of the interpolant off the grid. Half of it is moved to
    \(+N/2\); on-grid values do not change.
    """
    real_dtype = hoppings.real.dtype
    r_axes: list[torch.Tensor] = []
    for axis, size in enumerate(grid_shape):
        r = (torch.fft.fftfreq(size, dtype=real_dtype) * size).to(hoppings.device)
        if size % 2 == 0:
            nyquist = size // 2
            half = hoppings.narrow(axis, nyquist, 1) / 2
            hoppings = torch.cat(
                (
                    hoppings.narrow(axis, 0, nyquist),
                    half,
                    hoppings.narrow(axis, nyquist + 1, size - nyquist - 1),
                    half,
                ),
                dim=axis,
            )
            r = torch.cat((r, r.new_tensor([float(nyquist)])))
        r_axes.append(r)
    return hoppings, tuple(r_axes)


def _indices_from_parity_counts(
    odd_counts: dict[tuple[int, ...], int],
    n_occupied: int,
    dim: int,
) -> tuple[int, ...]:
    indicators = inversion_indicators(
        [
            (tuple(sy.Rational(bit, 2) for bit in bits), n_occupied - odd, odd)
            for bits, odd in odd_counts.items()
        ]
    )
    if dim == 2:
        return (indicators.nu0,)
    return (indicators.nu0, *indicators.weak)


def _largest_gap_position(wcc: torch.Tensor) -> float:
    wcc = wcc.real % 1.0
    wcc, _ = torch.sort(wcc)
    extended = torch.cat((wcc, wcc[:1] + 1.0))
    gaps = extended[1:] - extended[:-1]
    index = int(torch.argmax(gaps).item())
    return float(((extended[index] + 0.5 * gaps[index]) % 1.0).item())


def _sgng(gap_left: float, gap_right: float, wcc_pos: float) -> int:
    dz = (gap_right - gap_left) % 1.0
    dx = (wcc_pos - gap_left) % 1.0
    if dz == 0.0:
        return 1
    if dz <= 0.5:
        crossed = 0.0 < dx < dz
    else:
        crossed = dx > dz
    return -1 if crossed else 1


def _kramers_pairs(wcc: torch.Tensor, tolerance: float) -> bool:
    wcc, _ = torch.sort(wcc.real % 1.0)
    n = int(wcc.numel())
    if n % 2:
        return False
    used = torch.zeros(n, dtype=torch.bool, device=wcc.device)
    for i in range(n):
        if bool(used[i].item()):
            continue
        delta = torch.minimum((wcc - wcc[i]) % 1.0, (wcc[i] - wcc) % 1.0)
        delta = delta.clone()
        delta[i] = torch.inf
        delta[used] = torch.inf
        partner = int(torch.argmin(delta).item())
        if (
            not bool(torch.isfinite(delta[partner]).item())
            or float(delta[partner].item()) > tolerance
        ):
            return False
        used[i] = True
        used[partner] = True
    return True


def _kramers_spectrum(energies: torch.Tensor, tolerance: float) -> bool:
    values, _ = torch.sort(energies.real)
    if int(values.numel()) % 2:
        return False
    pairs = values.reshape(-1, 2)
    return bool((pairs[:, 1] - pairs[:, 0]).max().item() <= tolerance)


def _cartesian_components(offset: Offset) -> list[float]:
    vector = offset.to_vec(ImmutableDenseMatrix)
    return [float(component) for component in vector]


def _time_reversal_matrix(
    space: HilbertSpace, like: torch.Tensor
) -> torch.Tensor | None:
    if not contains_spin(space):
        return None
    theta = like.new_zeros((space.dim, space.dim))
    index_of: dict[tuple[tuple[object, ...], Spin], int] = {}
    parsed: list[tuple[tuple[object, ...], Spin, int]] = []
    for psi in space.elements():
        try:
            labeled = psi.irrep_of(Spin)
        except ValueError:
            return None
        spin = as_spin(labeled)
        if spin is None:
            return None
        nons = tuple(rep for rep in psi.base if as_spin(rep) is None)
        index = space.structure[psi]
        index_of[(nons, spin)] = index
        parsed.append((nons, spin, index))
    for nons, spin, index in parsed:
        partner = Spin.down if spin.is_up else Spin.up
        other = index_of.get((nons, partner))
        if other is None:
            return None
        theta[other, index] = 1.0 if spin.is_up else -1.0
    return theta


def _inversion_element(dim: int) -> PointGroupElement:
    if dim == 2:
        # In 2-D, r -> -r is a pi rotation. Use a trivial spin lift so the
        # operator is spatial inversion, not a spinful C2.
        element = pointgroup("c2-xy:xy", spin="trivial")
        if isinstance(element, FinitePointGroup):
            raise RuntimeError("Expected a single 2-D inversion element.")
        return element
    group = pointgroup("-1")
    if not isinstance(group, FinitePointGroup):
        raise RuntimeError("Point group -1 did not return a finite group.")
    for element in group.elements():
        irrep_dim = element.irrep.rows
        if sy.simplify(element.irrep + sy.eye(irrep_dim)) == sy.zeros(irrep_dim):
            return element
    raise RuntimeError("Point group -1 does not contain spatial inversion.")


def _as_inversion_center(
    inversion_center: Offset | Sequence[float],
    lattice,
) -> Offset:
    if isinstance(inversion_center, Offset):
        return inversion_center.rebase(lattice)
    values = [sy.sympify(value) for value in inversion_center]
    if len(values) != lattice.dim:
        raise ValueError(
            f"inversion_center must have length {lattice.dim}, got {len(values)}."
        )
    return Offset(rep=ImmutableDenseMatrix(values), space=lattice)


@dataclass
class _Z2Engine:
    hoppings: torch.Tensor
    r_axes: tuple[torch.Tensor, ...]
    tau: torch.Tensor
    n_occupied: int
    n_bands: int
    lattice: Lattice
    inversion_hoppings: torch.Tensor | None
    inversion_i0: torch.Tensor | None
    inversion_center_vec: torch.Tensor | None
    positions_cart: torch.Tensor | None
    inversion_error: Exception | None = None
    time_reversal: torch.Tensor | None = None

    @property
    def dim(self) -> int:
        return len(self.r_axes)

    def hamiltonians_at(self, k_frac: torch.Tensor | Sequence[float]) -> torch.Tensor:
        ham = _fourier_interpolate(self.hoppings, k_frac, self.r_axes)
        return 0.5 * (ham + ham.transpose(-1, -2).conj())

    def inversion_at_trim(self, trim_frac: torch.Tensor) -> torch.Tensor:
        if self.inversion_hoppings is not None:
            return _fourier_interpolate(self.inversion_hoppings, trim_frac, self.r_axes)
        if (
            self.inversion_i0 is None
            or self.inversion_center_vec is None
            or self.positions_cart is None
        ):
            if self.inversion_error is not None:
                raise RuntimeError(
                    "Cannot build inversion from orbital Offset labels: "
                    f"{self.inversion_error}"
                ) from self.inversion_error
            raise RuntimeError(
                "Cannot build inversion without Offset-labeled orbitals "
                "or an explicit inversion tensor."
            )
        k_cart = torch.tensor(
            _cartesian_components(
                Momentum(
                    rep=ImmutableDenseMatrix(
                        [float(x) for x in trim_frac.detach().cpu().reshape(-1)]
                    ),
                    space=self.lattice.dual,
                )
            ),
            dtype=self.inversion_i0.real.dtype,
            device=self.inversion_i0.device,
        )
        relative = (
            self.positions_cart.to(
                device=self.inversion_i0.device, dtype=self.inversion_i0.real.dtype
            )
            - self.inversion_center_vec.to(
                device=self.inversion_i0.device, dtype=self.inversion_i0.real.dtype
            )
        ) @ k_cart
        return self.inversion_i0 * torch.exp(
            -1j * (relative[:, None] + relative[None, :])
        )

    def run_parity(self, parity_tolerance: float) -> Z2ParityResult:
        parity_tol = validate_nonneg_finite(parity_tolerance, "parity_tolerance")
        parity_products: dict[tuple[int, ...], int] = {}
        odd_counts: dict[tuple[int, ...], int] = {}
        diagnostics: dict[tuple[int, ...], Z2ParityTrimDiagnostics] = {}
        real_dtype = self.hoppings.real.dtype
        device = self.hoppings.device
        for bits in product((0, 1), repeat=self.dim):
            k_frac = torch.tensor(bits, dtype=real_dtype, device=device) / 2
            ham = self.hamiltonians_at(k_frac)
            inv_matrix = self.inversion_at_trim(k_frac)
            ham = ham.to(dtype=inv_matrix.dtype)
            require_finite_tensor(ham, f"TRIM {bits} Hamiltonian")
            require_finite_tensor(inv_matrix, f"TRIM {bits} inversion matrix")
            h_scale = max_component_abs(ham)
            if h_scale == 0.0:
                raise RuntimeError(
                    f"Hamiltonian vanishes at TRIM {bits}; Z2 parity is undefined."
                )
            ham_s = (
                div_real_scalar(ham * (2.0**512), h_scale * (2.0**512))
                if h_scale < 1e-300
                else div_real_scalar(ham, h_scale)
            )
            ham_s_norm = float(torch.linalg.matrix_norm(ham_s).item())
            if not math.isfinite(ham_s_norm) or ham_s_norm == 0.0:
                raise RuntimeError(
                    f"Hamiltonian norm is invalid at TRIM {bits}; Z2 parity is undefined."
                )
            comm = float(
                (
                    torch.linalg.matrix_norm(ham_s @ inv_matrix - inv_matrix @ ham_s)
                    / ham_s_norm
                ).item()
            )
            energies_s, vectors = torch.linalg.eigh(ham_s)
            occupied = vectors[:, : self.n_occupied]
            parity_matrix = occupied.conj().transpose(-2, -1) @ inv_matrix @ occupied
            parity_matrix = 0.5 * (
                parity_matrix + parity_matrix.conj().transpose(-2, -1)
            )
            peig = torch.linalg.eigvalsh(parity_matrix).real
            require_finite_tensor(peig, f"TRIM {bits} parity eigenvalues")
            parity_error = float((peig.abs() - 1).abs().max().item())
            if (
                not math.isfinite(comm)
                or not math.isfinite(parity_error)
                or comm > parity_tol
                or parity_error > parity_tol
            ):
                raise RuntimeError(
                    f"Inversion is not resolved at TRIM {bits}: "
                    f"commutator={comm:.3e}, parity error={parity_error:.3e}."
                )
            n_odd = int((peig < 0).sum().item())
            if n_odd % 2:
                raise RuntimeError(
                    f"TRIM {bits} has an odd number of negative parities."
                )
            delta = -1 if (n_odd // 2) % 2 else 1
            parity_products[bits] = delta
            odd_counts[bits] = n_odd
            if self.n_occupied < self.n_bands:
                gap = (
                    float(
                        (
                            energies_s[self.n_occupied]
                            - energies_s[self.n_occupied - 1]
                        ).item()
                    )
                    * h_scale
                )
            else:
                gap = float("nan")
            diagnostics[bits] = {
                "delta": delta,
                "parity_eigenvalues": Tensor(
                    data=peig.detach(),
                    dims=(IndexSpace.linear(self.n_occupied),),
                ),
                "commutator_error": comm,
                "direct_gap": gap,
            }
        gaps = [item["direct_gap"] for item in diagnostics.values()]
        finite_gaps = [gap for gap in gaps if math.isfinite(gap)]
        direct_gap = min(finite_gaps) if finite_gaps else float("nan")
        return {
            "indices": _indices_from_parity_counts(
                odd_counts, self.n_occupied, self.dim
            ),
            "method": "parity",
            "parity_products": parity_products,
            "diagnostics": diagnostics,
            "direct_gap": direct_gap,
        }

    def _unitary_overlap(
        self, left: torch.Tensor, right: torch.Tensor, dk: torch.Tensor
    ) -> torch.Tensor:
        phases = torch.exp(
            1j
            * (2.0 * math.pi)
            * (self.tau @ dk.to(dtype=self.tau.dtype, device=self.tau.device))
        )
        left = left * phases[:, None].to(dtype=left.dtype)
        matrix = left.conj().transpose(-2, -1) @ right
        u_svd, _, vh = torch.linalg.svd(matrix, full_matrices=False)
        return u_svd @ vh

    def _wilson_wcc(
        self, k_string: torch.Tensor, loop_axis: int
    ) -> tuple[torch.Tensor, float]:
        ham = self.hamiltonians_at(k_string)
        require_finite_tensor(ham, "Wilson loop Hamiltonian")
        h_scale = max_component_abs(ham)
        if h_scale > 0.0:
            ham_s = (
                div_real_scalar(ham * (2.0**512), h_scale * (2.0**512))
                if h_scale < 1e-300
                else div_real_scalar(ham, h_scale)
            )
            energies_s, vectors = batched_cpu_linalg(torch.linalg.eigh, ham_s)
            energies = energies_s * h_scale
        else:
            energies, vectors = batched_cpu_linalg(torch.linalg.eigh, ham)
        occupied = vectors[..., : self.n_occupied]
        if self.n_occupied < self.n_bands:
            gaps = energies[:, self.n_occupied] - energies[:, self.n_occupied - 1]
            min_gap = float(gaps.min().real.item())
        else:
            min_gap = float("nan")
        n_pts = occupied.shape[0]
        wilson = None
        dk = occupied.new_zeros(self.dim, dtype=self.tau.dtype)
        dk[loop_axis] = 1.0 / n_pts
        for i in range(n_pts):
            step = self._unitary_overlap(occupied[i], occupied[(i + 1) % n_pts], dk)
            wilson = step if wilson is None else wilson @ step
        evals = torch.linalg.eigvals(wilson)
        wcc = (-torch.angle(evals) / (2 * math.pi)) % 1.0
        wcc, _ = torch.sort(wcc.real)
        return wcc, min_gap

    def _plane_z2(
        self,
        loop_axis: int,
        sweep_axis: int,
        n_loop: int,
        n_perp: int,
        kramers_tolerance: float,
        *,
        fixed: dict[int, float] | None = None,
    ) -> Z2WilsonPlaneResult:
        real_dtype = self.hoppings.real.dtype
        device = self.hoppings.device
        sweep = torch.linspace(0.0, 0.5, n_perp, dtype=real_dtype, device=device)
        loop = torch.arange(n_loop, dtype=real_dtype, device=device) / n_loop
        wcc_list: list[torch.Tensor] = []
        min_gap = math.inf
        for ky in sweep:
            k_string = torch.zeros((n_loop, self.dim), dtype=real_dtype, device=device)
            if fixed:
                for axis, value in fixed.items():
                    k_string[:, axis] = value
            k_string[:, sweep_axis] = ky
            k_string[:, loop_axis] = loop
            wcc, gap = self._wilson_wcc(k_string, loop_axis)
            wcc_list.append(wcc)
            if math.isfinite(gap):
                min_gap = min(min_gap, gap)
        kramers_resolved = _kramers_pairs(
            wcc_list[0], kramers_tolerance
        ) and _kramers_pairs(wcc_list[-1], kramers_tolerance)
        gap_pos = torch.tensor(
            [_largest_gap_position(wcc) for wcc in wcc_list],
            dtype=real_dtype,
            device=device,
        )
        invariant = 1
        for left, right, wcc_right in zip(gap_pos, gap_pos[1:], wcc_list[1:]):
            for pos in wcc_right:
                invariant *= _sgng(float(left), float(right), float(pos))
        sweep_space = IndexSpace.linear(n_perp)
        wcc_space = IndexSpace.linear(self.n_occupied)
        return {
            "z2": 1 if invariant == -1 else 0,
            "wcc": Tensor(data=torch.stack(wcc_list), dims=(sweep_space, wcc_space)),
            "gap_pos": Tensor(data=gap_pos, dims=(sweep_space,)),
            "sweep": Tensor(data=sweep, dims=(sweep_space,)),
            "min_gap": min_gap if math.isfinite(min_gap) else float("nan"),
            "kramers_resolved": kramers_resolved,
        }

    def run_wilson(
        self, n_loop: int, n_perp: int, kramers_tolerance: float
    ) -> Z2WilsonResult:
        kramers_tol = validate_nonneg_finite(kramers_tolerance, "kramers_tolerance")
        if (
            isinstance(n_loop, bool)
            or not isinstance(n_loop, int)
            or isinstance(n_perp, bool)
            or not isinstance(n_perp, int)
            or n_loop < 8
            or n_perp < 5
        ):
            raise ValueError("n_loop must be >= 8 and n_perp must be >= 5.")
        planes: dict[tuple[int, float], Z2WilsonPlaneResult] = {}
        axis_z2: list[tuple[int, ...]] = []
        if self.dim == 2:
            for loop_axis in range(2):
                sweep_axis = 1 - loop_axis
                plane = self._plane_z2(
                    loop_axis, sweep_axis, n_loop, n_perp, kramers_tol
                )
                planes[(loop_axis, 0.0)] = plane
                axis_z2.append((plane["z2"],))
            values = [item[0] for item in axis_z2]
            if len(set(values)) == 1:
                indices: tuple[int, ...] = (values[0],)
            else:
                warnings.warn(
                    "Two-dimensional Wilson-loop orientations disagree: "
                    f"{values}. Increase n_loop / n_perp.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                indices = (values[0],)
        else:
            for normal in range(self.dim):
                loop_axis = (normal + 1) % self.dim
                sweep_axis = (normal + 2) % self.dim
                zero = self._plane_z2(
                    loop_axis,
                    sweep_axis,
                    n_loop,
                    n_perp,
                    kramers_tol,
                    fixed={normal: 0.0},
                )
                pi = self._plane_z2(
                    loop_axis,
                    sweep_axis,
                    n_loop,
                    n_perp,
                    kramers_tol,
                    fixed={normal: 0.5},
                )
                planes[(normal, 0.0)] = zero
                planes[(normal, 0.5)] = pi
                axis_z2.append((zero["z2"], pi["z2"]))
            strong = [int((z0 + zpi) % 2) for z0, zpi in axis_z2]
            if len(set(strong)) == 1:
                strong_index = strong[0]
            else:
                strong_index = int(sum(strong) >= 2)
                warnings.warn(
                    "Strong-index estimates from the three Wilson-loop axes disagree: "
                    f"{strong}. Increase n_loop / n_perp.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            indices = (strong_index, axis_z2[0][1], axis_z2[1][1], axis_z2[2][1])
        min_gap = min(plane["min_gap"] for plane in planes.values())
        result: Z2WilsonResult = {
            "indices": indices,
            "method": "wilson",
            "planes": planes,
            "axis_z2": tuple(axis_z2),
            "min_gap": min_gap,
        }
        unresolved = [
            key for key, plane in planes.items() if not plane["kramers_resolved"]
        ]
        if unresolved:
            warnings.warn(
                "Kramers pairing of Wannier charge centers is not resolved on "
                f"TRIM planes {unresolved}.",
                RuntimeWarning,
                stacklevel=3,
            )
        return result

    def check_time_reversal(self, *, stacklevel: int = 3) -> None:
        """Run a lightweight, scale-invariant time-reversal diagnostic.

        Checks Kramers degeneracy of the spectrum at Gamma and compares
        ``H(-k)`` against ``Theta H(k)^* Theta^H`` at a single generic
        momentum ``k = (0.2, 0.3[, 0.1])``. This is a fast sanity check rather
        than an exhaustive proof of time-reversal symmetry across the full
        Brillouin zone.
        """
        origin = self.hoppings.new_zeros(self.dim, dtype=self.hoppings.real.dtype)
        ham_0 = self.hamiltonians_at(origin)
        require_finite_tensor(ham_0, "Gamma Hamiltonian")
        s0 = max_component_abs(ham_0)
        if s0 > 0.0:
            ham_0_s = (
                div_real_scalar(ham_0 * (2.0**512), s0 * (2.0**512))
                if s0 < 1e-300
                else div_real_scalar(ham_0, s0)
            )
            energies_s = torch.linalg.eigvalsh(ham_0_s)
            span_s = float((energies_s.max() - energies_s.min()).item())
            pair_tol_s = max(1e-12, 1e-4 * span_s)
            if not _kramers_spectrum(energies_s, pair_tol_s):
                warnings.warn(
                    "Eigenvalues at Gamma are not Kramers-degenerate; "
                    "the Hamiltonian may break time-reversal, so its Z2 indices "
                    "are not well-defined.",
                    RuntimeWarning,
                    stacklevel=stacklevel,
                )
        if self.time_reversal is None:
            return
        sample_frac = [0.2, 0.3, 0.1][: self.dim]
        sample = torch.tensor(
            sample_frac,
            dtype=self.hoppings.real.dtype,
            device=self.hoppings.device,
        )
        ham_k = self.hamiltonians_at(sample)
        ham_minus = self.hamiltonians_at(-sample)
        theta = self.time_reversal
        require_finite_tensor(ham_k, "sample k Hamiltonian")
        require_finite_tensor(ham_minus, "sample -k Hamiltonian")
        require_finite_tensor(theta, "time-reversal matrix")
        sk = max(max_component_abs(ham_k), max_component_abs(ham_minus))
        if sk == 0.0:
            return
        if sk < 1e-300:
            hk_s = div_real_scalar(ham_k * (2.0**512), sk * (2.0**512))
            hm_s = div_real_scalar(ham_minus * (2.0**512), sk * (2.0**512))
        else:
            hk_s = div_real_scalar(ham_k, sk)
            hm_s = div_real_scalar(ham_minus, sk)
        reconstructed_s = theta @ hk_s.conj() @ theta.conj().transpose(-2, -1)
        denom = max(
            float(torch.linalg.matrix_norm(hk_s).item()),
            float(torch.linalg.matrix_norm(hm_s).item()),
        )
        error = float(torch.linalg.matrix_norm(hm_s - reconstructed_s).item()) / denom
        if not math.isfinite(error) or error > 1e-4:
            warnings.warn(
                f"Time-reversal check failed (relative error {error:.3e}); "
                "Z2 indices are not well-defined.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )


def _orbital_geometry(
    space,
    lattice,
    n_bands: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    tau = torch.zeros((n_bands, lattice.dim), dtype=dtype, device=device)
    if not isinstance(space, HilbertSpace):
        return tau, None
    states = list(space.elements())
    offsets: list[Offset | None] = []
    missing = 0
    for state in states:
        try:
            offsets.append(state.irrep_of(Offset))
        except ValueError:
            offsets.append(None)
            missing += 1
    if missing == len(states):
        return tau, None
    if missing:
        raise ValueError(
            "Hilbert space has Offset labels on only some orbitals; "
            "label every basis state or none."
        )

    positions: list[torch.Tensor | None] = [None] * n_bands
    for state, offset in zip(states, offsets):
        assert offset is not None
        index = space.structure[state]
        positions[index] = torch.tensor(
            _cartesian_components(offset),
            dtype=torch.float64,
        )
        rebased = offset.rebase(lattice)
        for j in range(lattice.dim):
            tau[index, j] = float(rebased.rep[j])
    resolved = [item for item in positions if item is not None]
    if len(resolved) != n_bands:
        raise RuntimeError("Offset labels do not cover every orbital index.")
    return tau, torch.stack(resolved)


def _spatial_inversion_matrix(
    space: HilbertSpace,
    center: Offset,
    hoppings: torch.Tensor,
) -> torch.Tensor:
    inv_op = PointGroupOpr(_inversion_element(center.space.dim)).fixpoint_at(center)
    matrix = hilbert_repr(inv_op, space)
    return matrix.data.to(device=hoppings.device, dtype=hoppings.dtype)


def _build_engine(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None,
    inversion: Tensor | None,
    inversion_center: Offset | Sequence[float] | None,
) -> _Z2Engine:
    if bloch_hamiltonian.rank() != 3:
        raise ValueError("bloch_hamiltonian must have dimensions (k, band, band).")
    if not isinstance(bloch_hamiltonian.dims[1], HilbertSpace):
        raise TypeError("The second dimension must be a HilbertSpace.")
    if not isinstance(bloch_hamiltonian.dims[2], HilbertSpace):
        raise TypeError("The third dimension must be a HilbertSpace.")
    row_space = bloch_hamiltonian.dims[1]
    if not same_rays(row_space, bloch_hamiltonian.dims[2]):
        raise ValueError(
            "The last two dimensions of the tensor must span the same Hilbert space."
        )
    bloch_hamiltonian = bloch_hamiltonian.align(-1, row_space)

    data = bloch_hamiltonian.data
    if data.dtype == torch.bool:
        raise TypeError("bloch_hamiltonian must have numeric dtype, not bool.")
    require_finite_tensor(data, "bloch_hamiltonian")
    if data.shape[-2] != data.shape[-1]:
        raise ValueError("The Hamiltonian must be square at every momentum.")
    n_bands = int(data.shape[-1])

    coords, reciprocal_lattice = _mesh_coordinates(bloch_hamiltonian)
    if coords.shape[0] == 0:
        raise ValueError("The momentum grid must not be empty.")
    momentum_dim = int(coords.shape[1])
    if momentum_dim not in (2, 3):
        raise ValueError("A two- or three-dimensional momentum grid is required.")

    if n_occupied is None:
        n_occupied = n_bands // 2
    if isinstance(n_occupied, bool) or not isinstance(n_occupied, int):
        raise ValueError(f"n_occupied must be an integer or None, got {n_occupied!r}.")
    if not 0 < n_occupied < n_bands:
        raise ValueError("n_occupied must lie strictly between 0 and n_bands.")
    if n_occupied % 2:
        raise ValueError("Z2 requires an even occupied count (Kramers pairs).")

    lattice = reciprocal_lattice.lattice
    direct_boundary = lattice.boundaries
    if not isinstance(direct_boundary, PeriodicBoundary):
        raise ValueError("The momentum grid requires periodic lattice boundaries.")
    diag_periods = lattice.diagonal_periods
    if diag_periods is None:
        raise ValueError(
            "Z2 Fourier interpolation requires a positive diagonal periodic cell; "
            "sheared boundaries are not supported."
        )
    dual_boundary = PeriodicBoundary(ImmutableDenseMatrix(direct_boundary.basis.T))
    grid_shape = diag_periods
    if len(grid_shape) != momentum_dim:
        raise ValueError("A two- or three-dimensional momentum grid is required.")
    n_k = math.prod(grid_shape)
    if n_k != coords.shape[0]:
        raise ValueError(
            f"Found {coords.shape[0]} momenta, but the lattice shape is {grid_shape}."
        )

    canonical_reps = dual_boundary.representatives()
    if len(canonical_reps) != n_k:
        raise ValueError("Momentum points do not form a complete reciprocal grid.")
    canonical_position = {
        _rep_key(rep): position for position, rep in enumerate(canonical_reps)
    }
    integer_rows = _diagonal_integer_rows(coords, direct_boundary)
    periods = diag_periods
    if integer_rows is not None and periods == grid_shape:
        h_grid = _scatter_integer_rows(data, integer_rows, grid_shape)
    else:
        h_grid = _scatter_to_grid(
            data,
            _bloch_momenta(bloch_hamiltonian),
            direct_boundary=direct_boundary,
            dual_boundary=dual_boundary,
            grid_shape=grid_shape,
            canonical_position=canonical_position,
        )

    h_grid = 0.5 * (h_grid + h_grid.transpose(-1, -2).conj())
    hoppings, r_axes = _split_nyquist(
        torch.fft.ifftn(h_grid, dim=tuple(range(momentum_dim))), grid_shape
    )
    device = hoppings.device
    real_dtype = hoppings.real.dtype

    space = bloch_hamiltonian.dims[1]
    tau, positions_cart = _orbital_geometry(space, lattice, n_bands, device, real_dtype)

    inversion_hoppings = None
    inversion_i0 = None
    inversion_center_vec = None
    inversion_error: Exception | None = None
    if inversion is not None:
        if inversion.rank() != 3:
            raise ValueError("inversion must match bloch_hamiltonian's rank and shape.")
        if not same_rays(inversion.dims[1], row_space) or not same_rays(
            inversion.dims[2], row_space
        ):
            raise ValueError(
                "inversion band axes must span the Hamiltonian Hilbert space."
            )
        inversion = inversion.align(-2, row_space).align(-1, row_space)
        if inversion.data.dtype == torch.bool:
            raise TypeError("inversion must have numeric dtype, not bool.")
        require_finite_tensor(inversion.data, "inversion")
        if inversion.data.shape[-2:] != (n_bands, n_bands):
            raise ValueError("inversion must match bloch_hamiltonian's rank and shape.")
        inv_coords, _inv_reciprocal = _mesh_coordinates(inversion)
        inv_rows = _diagonal_integer_rows(inv_coords, direct_boundary)
        if inv_rows is not None and periods == grid_shape:
            inv_grid = _scatter_integer_rows(inversion.data, inv_rows, grid_shape)
        else:
            inv_grid = _scatter_to_grid(
                inversion.data,
                _bloch_momenta(inversion),
                direct_boundary=direct_boundary,
                dual_boundary=dual_boundary,
                grid_shape=grid_shape,
                canonical_position=canonical_position,
            )
        inversion_hoppings, _ = _split_nyquist(
            torch.fft.ifftn(inv_grid, dim=tuple(range(momentum_dim))), grid_shape
        )
    elif isinstance(space, HilbertSpace) and positions_cart is not None:
        if inversion_center is None:
            unique_reps: list[tuple[sy.Expr, ...]] = []
            for state in space.elements():
                frac = state.irrep_of(Offset).rebase(lattice).fractional()
                rep = tuple(sy.simplify(frac.rep[j]) for j in range(lattice.dim))
                if rep not in unique_reps:
                    unique_reps.append(rep)
            n_sites = len(unique_reps)
            center_rep = sy.Matrix(
                [
                    sy.simplify(sum(rep[j] for rep in unique_reps) / n_sites)
                    for j in range(lattice.dim)
                ]
            )
            center = Offset(rep=ImmutableDenseMatrix(center_rep), space=lattice)
        else:
            center = _as_inversion_center(inversion_center, lattice)
        try:
            inversion_i0 = _spatial_inversion_matrix(space, center, hoppings)
            inversion_center_vec = torch.tensor(
                _cartesian_components(center), dtype=torch.float64
            )
        except (RuntimeError, ValueError) as exc:
            inversion_i0 = None
            inversion_center_vec = None
            inversion_error = exc

    return _Z2Engine(
        hoppings=hoppings,
        r_axes=r_axes,
        tau=tau,
        n_occupied=n_occupied,
        n_bands=n_bands,
        lattice=lattice,
        inversion_hoppings=inversion_hoppings,
        inversion_i0=inversion_i0,
        inversion_center_vec=inversion_center_vec,
        positions_cart=positions_cart,
        inversion_error=inversion_error,
        time_reversal=_time_reversal_matrix(space, hoppings)
        if isinstance(space, HilbertSpace)
        else None,
    )


@overload
def z2_indices(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    *,
    method: Literal["auto"] = "auto",
    inversion: Tensor | None = None,
    inversion_center: Offset | Sequence[float] | None = None,
    n_loop: int = 32,
    n_perp: int = 17,
    parity_tolerance: float = 1e-5,
    kramers_tolerance: float = 0.08,
    gap_tolerance: float = 1e-8,
) -> Z2ParityResult | Z2WilsonResult: ...


@overload
def z2_indices(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    *,
    method: Literal["parity"],
    inversion: Tensor | None = None,
    inversion_center: Offset | Sequence[float] | None = None,
    n_loop: int = 32,
    n_perp: int = 17,
    parity_tolerance: float = 1e-5,
    kramers_tolerance: float = 0.08,
    gap_tolerance: float = 1e-8,
) -> Z2ParityResult: ...


@overload
def z2_indices(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    *,
    method: Literal["wilson"],
    inversion: Tensor | None = None,
    inversion_center: Offset | Sequence[float] | None = None,
    n_loop: int = 32,
    n_perp: int = 17,
    parity_tolerance: float = 1e-5,
    kramers_tolerance: float = 0.08,
    gap_tolerance: float = 1e-8,
) -> Z2WilsonResult: ...


@overload
def z2_indices(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    *,
    method: Literal["both"],
    inversion: Tensor | None = None,
    inversion_center: Offset | Sequence[float] | None = None,
    n_loop: int = 32,
    n_perp: int = 17,
    parity_tolerance: float = 1e-5,
    kramers_tolerance: float = 0.08,
    gap_tolerance: float = 1e-8,
) -> Z2CombinedResult: ...


def z2_indices(
    bloch_hamiltonian: Tensor,
    n_occupied: int | None = None,
    *,
    method: Literal["auto", "parity", "wilson", "both"] = "auto",
    inversion: Tensor | None = None,
    inversion_center: Offset | Sequence[float] | None = None,
    n_loop: int = 32,
    n_perp: int = 17,
    parity_tolerance: float = 1e-5,
    kramers_tolerance: float = 0.08,
    gap_tolerance: float = 1e-8,
) -> Z2ParityResult | Z2WilsonResult | Z2CombinedResult:
    r"""Compute the 2-D or 3-D \(\mathbb{Z}_2\) indices of an occupied band
    subspace.

    The ``n_occupied`` lowest-energy eigenstates, which must form an even
    number of Kramers pairs, define an occupied bundle over a complete
    two- or three-dimensional periodic momentum grid. Two numerical methods
    are available:

    - ``method="parity"`` evaluates Fu--Kane inversion eigenvalues at the
      \(2^d\) TRIM. Two dimensions return \((\nu,)\); three dimensions return
      \((\nu_0; \nu_1\nu_2\nu_3)\).
    - ``method="wilson"`` computes hybrid Wannier charge centers. In 2-D the
      two loop orientations should agree on \(\nu\). In 3-D the strong index
      is \(\nu_0=\nu(k_i=0)+\nu(k_i=\pi)\bmod 2\) and the weak indices are the
      three \(k_i=\pi\) plane invariants. If the three axes disagree on
      \(\nu_0\), the majority vote is returned.

    The Hamiltonian is Fourier-interpolated from the supplied mesh, so TRIM
    and Wilson strings need not coincide with sampled \(k\)-points. This is
    the construction used for odd meshes such as \(27^3\) or \(9^2\). The
    periodic cell must be diagonal in the primitive basis.

    Parameters
    ----------
    bloch_hamiltonian : Tensor
        Rank-3 Hermitian [`Tensor`][qten.linalg.tensors.Tensor] with dims
        ``(MomentumSpace, HilbertSpace, HilbertSpace)``, or with a
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace]
        of diagonal \((k,k)\) blocks whose momenta form a complete 2-D or 3-D
        reciprocal quotient. The last two axes are square Bloch-Hamiltonian
        matrices and are aligned onto a common Hilbert space.
    n_occupied : int | None, optional
        Number of lowest-energy bands defining the occupied subspace. It must
        be even and lie strictly between zero and the total band count.
        Defaults to half the bands using integer division.
    method : {"auto", "parity", "wilson", "both"}, optional
        Numerical construction. ``"auto"`` tries Fu--Kane parity and falls
        back to Wilson loops if inversion cannot be resolved
        (`RuntimeError`). ``"both"`` requires parity to succeed. Defaults to
        ``"auto"``.
    inversion : Tensor | None, optional
        Optional rank-3 inversion operator with dims
        ``(MomentumSpace, HilbertSpace, HilbertSpace)``, or with a diagonal
        `MomentumBlockSpace` of \((k,k)\) blocks. Band axes are aligned onto
        the Hamiltonian Hilbert space. Each momentum is paired with
        \(H(k)\) by its label, not by data-axis order, and the labeled
        points must form the same complete reciprocal quotient. If omitted,
        spatial inversion is assembled from orbital
        [`Offset`][qten.geometries.spatials.Offset] labels about
        ``inversion_center``.
    inversion_center : Offset | Sequence[float] | None, optional
        Fixed point of spatial inversion, as an `Offset` or a \(d\)-vector in
        the Hamiltonian's direct-lattice coordinates. Defaults to the centroid
        of the unique orbital offsets.
    n_loop : int, optional
        Number of Wilson-loop samples around each closed \(k\)-string.
        Must be at least 8 when Wilson loops are evaluated. Defaults to 32.
    n_perp : int, optional
        Number of hybrid-Wannier samples from a TRIM plane's \(k_\perp=0\)
        edge to \(k_\perp=\pi\). Must be at least 5 when Wilson loops are
        evaluated. Defaults to 17.
    parity_tolerance : float, optional
        Maximum relative \([H,I]\) commutator and inversion-eigenvalue
        deviation accepted at a TRIM. Defaults to ``1e-5``.
    kramers_tolerance : float, optional
        Maximum Wannier-center separation allowed when pairing Kramers
        partners on TRIM-plane endpoints. Defaults to ``0.08``.
    gap_tolerance : float, optional
        Warning threshold for the minimum sampled occupied-to-empty direct
        gap. Defaults to ``1e-8``.

    Returns
    -------
    Z2ParityResult or Z2WilsonResult or Z2CombinedResult
        Result mapping. Every method returns:

        - ``"indices"``: \((\nu,)\) in 2-D or \((\nu_0, \nu_1, \nu_2, \nu_3)\)
          in 3-D, as integers in \(\{0,1\}\).
        - ``"method"``: the construction that produced those indices.

        For ``method="parity"`` the mapping also contains Fu--Kane
        ``"parity_products"`` at each TRIM, per-TRIM ``"diagnostics"``
        (including a labeled ``"parity_eigenvalues"``
        [`Tensor`][qten.linalg.tensors.Tensor] of shape
        ``(n_occupied,)``), and ``"direct_gap"``.

        For ``method="wilson"`` it contains hybrid-Wannier ``"planes"`` whose
        ``"wcc"`` (shape ``(n_perp, n_occupied)``), ``"gap_pos"``, and
        ``"sweep"`` values are labeled
        [`Tensor`][qten.linalg.tensors.Tensor] objects, per-axis plane
        invariants ``"axis_z2"``, and ``"min_gap"``.

        For ``method="both"`` it contains both ``"parity"`` and ``"wilson"``
        sub-results; ``"indices"`` follows the parity values.

    Raises
    ------
    TypeError
        If the Hamiltonian or inversion first dimension is not a
        `MomentumSpace` or `MomentumBlockSpace`, or either Hamiltonian
        matrix dimension is not a `HilbertSpace`.
    ValueError
        If ``method`` is unsupported; the input is not a rank-3 square Bloch
        Hamiltonian; ``n_occupied`` is invalid; the momentum space is not
        two- or three-dimensional and periodic with a diagonal cell; a
        `MomentumBlockSpace` contains off-diagonal \((k,k')\) blocks;
        Hamiltonian or inversion momenta do not form a unique complete
        reciprocal quotient; inversion band axes do not span the Hamiltonian
        Hilbert space; or ``n_loop`` / ``n_perp`` are below the Wilson-loop
        minima.
    RuntimeError
        For ``method="parity"`` or ``method="both"``, if inversion cannot be
        constructed or is not resolved at a TRIM.

    Warns
    -----
    RuntimeWarning
        If the sampled minimum direct gap is no larger than ``gap_tolerance``;
        if ``method="auto"`` falls back from parity to Wilson loops; if the
        two 2-D Wilson orientations disagree; if the three 3-D Wilson axes
        disagree on \(\nu_0\) (majority vote is used); if Kramers pairing of
        Wannier centers is unresolved; if parity and Wilson indices disagree;
        or if the sampled spectrum is not time-reversal / Kramers consistent.

    Notes
    -----
    In 2-D, Fu--Kane gives \((-1)^\nu=\prod_i\delta(\Gamma_i)\). In 3-D,
    \((-1)^{\nu_0}=\prod_i\delta(\Gamma_i)\) and
    \((-1)^{\nu_j}=\prod_{k_j=\pi}\delta(\Gamma_i)\). Wilson indices use the
    hybrid-Wannier plane invariants described in the module docstring. Both
    constructions evaluate the Fourier interpolant of the input mesh rather
    than requiring TRIM or Wilson strings to sit on sampled \(k\)-points.

    Examples
    --------
    Use Fu--Kane parities when an inversion tensor is available:

    ```python
    result = z2_indices(hamiltonian, n_occupied=2, inversion=inversion, method="parity")
    indices = result["indices"]
    ```

    Fall back to Wilson loops on a system without inversion:

    ```python
    wilson = z2_indices(hamiltonian, n_occupied=2, method="wilson")
    ```

    See Also
    --------
    [`chern_number`][qten.topology.chern_number]
        First Chern number of a 2-D occupied bundle.
    """
    method_name = str(method).lower()
    if method_name not in {"auto", "parity", "wilson", "both"}:
        raise ValueError("method must be 'auto', 'parity', 'wilson', or 'both'.")
    if isinstance(n_loop, bool) or not isinstance(n_loop, int):
        raise ValueError(f"n_loop must be an integer, got {n_loop!r}.")
    if isinstance(n_perp, bool) or not isinstance(n_perp, int):
        raise ValueError(f"n_perp must be an integer, got {n_perp!r}.")
    parity_tol = validate_nonneg_finite(parity_tolerance, "parity_tolerance")
    kramers_tol = validate_nonneg_finite(kramers_tolerance, "kramers_tolerance")
    gap_tol = validate_nonneg_finite(gap_tolerance, "gap_tolerance")

    engine = _build_engine(bloch_hamiltonian, n_occupied, inversion, inversion_center)
    engine.check_time_reversal(stacklevel=2)
    parity_result: Z2ParityResult | None = None
    wilson_result: Z2WilsonResult | None = None

    if method_name in {"parity", "both"}:
        parity_result = engine.run_parity(parity_tol)
    elif method_name == "auto":
        try:
            parity_result = engine.run_parity(parity_tol)
        except RuntimeError as exc:
            warnings.warn(
                f"Parity method unavailable ({exc}). Falling back to Wilson loops.",
                RuntimeWarning,
                stacklevel=2,
            )

    if (
        method_name == "wilson"
        or method_name == "both"
        or (method_name == "auto" and parity_result is None)
    ):
        wilson_result = engine.run_wilson(n_loop, n_perp, kramers_tol)

    if method_name == "both":
        if parity_result is None or wilson_result is None:
            raise RuntimeError("method='both' requires parity and Wilson results.")
        if parity_result["indices"] != wilson_result["indices"]:
            warnings.warn(
                f"Parity {parity_result['indices']} and Wilson "
                f"{wilson_result['indices']} disagree.",
                RuntimeWarning,
                stacklevel=2,
            )
        chosen: Z2ParityResult | Z2WilsonResult | Z2CombinedResult = {
            "indices": parity_result["indices"],
            "method": "both",
            "parity": parity_result,
            "wilson": wilson_result,
        }
    elif parity_result is not None and wilson_result is None:
        chosen = parity_result
    elif wilson_result is not None:
        chosen = wilson_result
    else:
        raise RuntimeError("Z2 calculation produced no result.")

    if chosen["method"] == "parity":
        min_gap = chosen["direct_gap"]
    elif chosen["method"] == "wilson":
        min_gap = chosen["min_gap"]
    else:
        sampled = [chosen["parity"]["direct_gap"], chosen["wilson"]["min_gap"]]
        finite = [gap for gap in sampled if math.isfinite(gap)]
        min_gap = min(finite) if finite else float("nan")
    if math.isfinite(min_gap) and min_gap <= gap_tol:
        warnings.warn(
            f"Minimum sampled direct gap is {min_gap:.6e}; the occupied "
            "bundle is not isolated, so its Z2 indices are not well-defined.",
            RuntimeWarning,
            stacklevel=2,
        )
    return chosen


__all__ = [
    "Z2CombinedResult",
    "Z2ParityResult",
    "Z2ParityTrimDiagnostics",
    "Z2WilsonPlaneResult",
    "Z2WilsonResult",
    "z2_indices",
]
